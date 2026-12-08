use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use spancall_model::{BackboneKind, ResolveConfig};
use spancall_pipeline::{
    validate_candidate_matrices, validate_shapes, LeanResolveResult, ResolveRequest, ShapeError,
};

use crate::batcher::WorkerHandle;

#[derive(Clone)]
pub struct AppState {
    pub worker: WorkerHandle,
    pub resolve_config: Arc<ResolveConfig>,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    model_loaded: bool,
    device: String,
    dtype: String,
}

#[derive(Serialize)]
struct InfoResponse {
    backbone_type: String,
    backbone_name: String,
    hidden_dim: usize,
    head_dim: usize,
    max_seq_len: usize,
    max_span_width: usize,
    max_cands: Option<usize>,
    min_joint_margin: Option<f64>,
    template_stamp: Option<String>,
}

#[derive(Deserialize)]
pub struct Step1Request {
    pub input_ids: Vec<Vec<u32>>,
    pub attention_mask: Vec<Vec<u32>>,
    pub tool_positions: Vec<Vec<i64>>,
    #[serde(default)]
    pub cls_position: Option<Vec<i64>>,
}

#[derive(Serialize)]
pub struct Step1Response {
    pub tool_logits: Vec<Vec<f32>>,
    pub enc_ms: f64,
    pub heads_ms: f64,
}

#[derive(Deserialize)]
pub struct Step2Request {
    pub input_ids: Vec<Vec<u32>>,
    pub attention_mask: Vec<Vec<u32>>,
    pub param_positions: Vec<Vec<i64>>,
    pub cand_starts: Vec<Vec<Vec<i64>>>,
    pub cand_ends: Vec<Vec<Vec<i64>>>,
}

#[derive(Serialize)]
pub struct Step2Response {
    pub span_logits: Vec<Vec<Vec<f32>>>,
    pub enc_ms: f64,
    pub heads_ms: f64,
}

#[derive(Deserialize)]
pub struct ResolveBatchRequest {
    pub requests: Vec<ResolveRequest>,
}

#[derive(Serialize)]
pub struct ResolveBatchResponse {
    pub results: Vec<LeanResolveResult>,
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/info", get(info))
        .route("/v1/forward/step1", post(forward_step1))
        .route("/v1/forward/step2", post(forward_step2))
        .route("/v1/resolve", post(resolve_one))
        .route("/v1/resolve/batch", post(resolve_batch))
        .with_state(state)
}

/// Maps a pipeline result onto an HTTP status. Model abstains stay 200; only
/// genuine infrastructure failures (`status == "error"`, including any failing
/// call in a multi-call resolution) become a 503 so clients can distinguish
/// "no tool matched" from "the engine broke".
fn result_status(res: &LeanResolveResult) -> StatusCode {
    if res.status == "error" || res.calls.iter().any(|c| c.status == "error") {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    }
}

/// Rejects a request whose token batch exceeds the model's context window.
fn check_seq_len(state: &AppState, seq_len: usize) -> Result<(), (StatusCode, String)> {
    let max = state.resolve_config.max_seq_len;
    if seq_len > max {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("sequence length {seq_len} exceeds model max_seq_len {max}"),
        ));
    }
    Ok(())
}

fn bad_request(e: ShapeError) -> (StatusCode, String) {
    (StatusCode::BAD_REQUEST, e.to_string())
}

async fn health(State(state): State<AppState>) -> impl IntoResponse {
    Json(HealthResponse {
        status: "ok",
        model_loaded: true,
        device: state.worker.device_label.as_ref().clone(),
        dtype: state.worker.dtype_label.as_ref().clone(),
    })
}

async fn info(State(state): State<AppState>) -> impl IntoResponse {
    let rc = &state.resolve_config;
    let bb_type = rc
        .backbone_type
        .clone()
        .or_else(|| {
            rc.backbone_kind().ok().map(|k| match k {
                BackboneKind::ModernBert => "modernbert".to_string(),
                BackboneKind::UltraBert => "ultrabert".to_string(),
            })
        })
        .unwrap_or_else(|| "unknown".to_string());
    Json(InfoResponse {
        backbone_type: bb_type,
        backbone_name: rc.backbone_name.clone(),
        hidden_dim: rc.hidden_dim,
        head_dim: rc.head_dim,
        max_seq_len: rc.max_seq_len,
        max_span_width: rc.max_span_width,
        max_cands: rc.max_cands,
        min_joint_margin: rc.min_joint_margin,
        template_stamp: rc.template_stamp.clone(),
    })
}

async fn forward_step1(
    State(state): State<AppState>,
    Json(req): Json<Step1Request>,
) -> Result<Json<Step1Response>, (StatusCode, String)> {
    let seq_len =
        validate_shapes(&req.input_ids, &req.attention_mask, &req.tool_positions, "tool_positions")
            .map_err(bad_request)?;
    check_seq_len(&state, seq_len)?;
    if let Some(ref cls) = req.cls_position {
        if cls.len() != req.input_ids.len() {
            return Err((
                StatusCode::BAD_REQUEST,
                format!(
                    "cls_position batch size {} does not match input batch size {}",
                    cls.len(),
                    req.input_ids.len()
                ),
            ));
        }
        for (i, &p) in cls.iter().enumerate() {
            if p < 0 || (p as usize) >= seq_len {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("cls_position row {i} index {p} out of range (seq_len={seq_len})"),
                ));
            }
        }
    }
    let out = state
        .worker
        .step1(req.input_ids, req.attention_mask, req.tool_positions, req.cls_position)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(Step1Response {
        tool_logits: out.tool_logits,
        enc_ms: out.enc_ms,
        heads_ms: out.heads_ms,
    }))
}

async fn forward_step2(
    State(state): State<AppState>,
    Json(req): Json<Step2Request>,
) -> Result<Json<Step2Response>, (StatusCode, String)> {
    let seq_len =
        validate_shapes(&req.input_ids, &req.attention_mask, &req.param_positions, "param_positions")
            .map_err(bad_request)?;
    check_seq_len(&state, seq_len)?;
    let k = validate_candidate_matrices(&req.input_ids, &req.cand_starts, &req.cand_ends)
        .map_err(bad_request)?;
    if k != req.param_positions.first().map(|r| r.len()).unwrap_or(0) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "candidate param-count {k} does not match param_positions per-row length {}",
                req.param_positions.first().map(|r| r.len()).unwrap_or(0)
            ),
        ));
    }
    if k > 0 {
        for (row, (s_row, e_row)) in req.cand_starts.iter().zip(req.cand_ends.iter()).enumerate() {
            for (pi, (sc, ec)) in s_row.iter().zip(e_row.iter()).enumerate() {
                for (ci, (&s, &e)) in sc.iter().zip(ec.iter()).enumerate() {
                    if s < -1 || s >= seq_len as i64 || e < -1 || e >= seq_len as i64 {
                        return Err((
                            StatusCode::BAD_REQUEST,
                            format!(
                                "candidate span out of range at row {row} param {pi} cand {ci}: \
                                 start={s} end={e} (seq_len={seq_len})"
                            ),
                        ));
                    }
                }
            }
        }
    }
    let out = state
        .worker
        .step2(
            req.input_ids,
            req.attention_mask,
            req.param_positions,
            req.cand_starts,
            req.cand_ends,
        )
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(Step2Response {
        span_logits: out.span_logits,
        enc_ms: out.enc_ms,
        heads_ms: out.heads_ms,
    }))
}

async fn resolve_one(
    State(state): State<AppState>,
    Json(req): Json<ResolveRequest>,
) -> Result<(StatusCode, Json<LeanResolveResult>), (StatusCode, String)> {
    let out = state
        .worker
        .resolve(req)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let code = result_status(&out);
    Ok((code, Json(out)))
}

async fn resolve_batch(
    State(state): State<AppState>,
    Json(req): Json<ResolveBatchRequest>,
) -> Result<(StatusCode, Json<ResolveBatchResponse>), (StatusCode, String)> {
    if req.requests.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "requests must contain at least one entry".to_string(),
        ));
    }
    let results = state
        .worker
        .resolve_batch(req.requests)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let any_error = results
        .iter()
        .any(|r| result_status(r) == StatusCode::SERVICE_UNAVAILABLE);
    let code = if any_error {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };
    Ok((code, Json(ResolveBatchResponse { results })))
}
