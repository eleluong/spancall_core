use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as ServerBuilder;
use serde_json::{json, Value};
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::{AddedToken, Tokenizer};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tower::Service;

use spancall_model::config::ResolveConfig;
use spancall_model::{
    BackboneEncoder, LeanPointerHead, ModernBertEncoder, SpanCallEngine, ToolHead,
};
use spancall_pipeline::{RustResolver, SchemaCache};
use spancall_server::api::{build_router, AppState};
use spancall_server::batcher::{BatcherConfig, WorkerHandle};
use spancall_server::metrics::GatewayMetrics;
use spancall_server::openai::{build_synthetic_sse_response, UpstreamConfig};
use spancall_server::policy::PolicyConfig;

fn temp_dir(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    p.push(format!("spancall_srv_test_{tag}_{nanos}"));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn build_test_resolver(tag: &str) -> (PathBuf, RustResolver, Arc<ResolveConfig>) {
    let dir = temp_dir(tag);

    let special_markers = [
        "<|cls|>",
        "<|sep|>",
        "<|eos|>",
        "<|tool|>",
        "<|param|>",
        "<|none|>",
        "<|null|>",
        "<|unresolved|>",
        "<|bar|>",
        "<|eq|>",
        "<|q|>",
        "<|ctx_meta|>",
        "<|ctx_time|>",
        "<|ctx_enum|>",
        "<|ctx_recent|>",
    ];
    let mut vocab: ahash::AHashMap<String, u32> = ahash::AHashMap::new();
    let words = [
        "<unk>", "pad", "weather", "in", "hanoi", "cancel", "order", "123", "get_weather",
        "city", "items", "lookup", "a", "b", "string", "array", "required", "optional", "today",
        "2026-12-11", "user", "query",
    ];
    for (i, w) in words.iter().enumerate() {
        vocab.insert((*w).to_string(), i as u32);
    }
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("<unk>".to_string())
        .build()
        .unwrap();
    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(Whitespace {}));
    let added: Vec<AddedToken> = special_markers
        .iter()
        .map(|s| AddedToken::from((*s).to_string(), true))
        .collect();
    tok.add_special_tokens(&added);
    tok.save(dir.join("tokenizer.json"), false).unwrap();

    let vocab_size = tok.get_vocab_size(true);
    let cfg_json = format!(
        r#"{{
            "vocab_size": {vocab_size},
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "max_position_embeddings": 512,
            "local_attention": 16,
            "global_attn_every_n_layers": 2
        }}"#
    );
    let rc_json = r#"{
        "backbone_type": "modernbert",
        "backbone_name": "synthetic-test",
        "hidden_dim": 32,
        "head_dim": 16,
        "max_span_width": 8,
        "max_seq_len": 512,
        "min_joint_margin": 0.0
    }"#;
    let rc: ResolveConfig = serde_json::from_str(rc_json).unwrap();

    let dev = Device::Cpu;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
    let enc = ModernBertEncoder::load(vb.clone(), &cfg_json).unwrap();
    let th = ToolHead::load(vb.pp("tool_head"), 32).unwrap();
    let ph = LeanPointerHead::load(vb.pp("pointer_head"), 32, 16, 8).unwrap();

    for (name, var) in varmap.data().lock().unwrap().iter() {
        let n = var.elem_count();
        let vals: Vec<f32> = (0..n)
            .map(|i| (((i * 29 + name.len() * 13) % 23) as f32 - 11.0) * 0.03)
            .collect();
        var.set(&Tensor::from_vec(vals, var.shape(), &dev).unwrap())
            .unwrap();
    }

    let engine = SpanCallEngine::from_parts(
        rc.clone(),
        dev,
        DType::F32,
        BackboneEncoder::ModernBert(enc),
        th,
        ph,
    );
    let resolver = RustResolver::from_engine(&dir, engine).unwrap();
    (dir, resolver, Arc::new(rc))
}

async fn serve_unix(sock_path: PathBuf, app: Router) {
    if sock_path.exists() {
        let _ = std::fs::remove_file(&sock_path);
    }
    let listener = UnixListener::bind(&sock_path).unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let svc = app.clone();
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let hyper_svc = hyper::service::service_fn(move |req| {
                    let mut s = svc.clone();
                    async move { s.call(req).await }
                });
                let _ = ServerBuilder::new(TokioExecutor::new())
                    .serve_connection(io, hyper_svc)
                    .await;
            });
        }
    });
}

async fn start_mock_upstream(dir: &PathBuf) -> String {
    async fn handler(Json(body): Json<Value>) -> Response {
        let stream = body
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let is_json_fill = body
            .get("response_format")
            .and_then(|r| r.get("type"))
            .and_then(|t| t.as_str())
            == Some("json_object");

        if is_json_fill {
            return Json(json!({
                "id": "chatcmpl-upstream-fill",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "{\"items\": [\"a\", \"b\"]}"
                    },
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
            }))
            .into_response();
        }

        if stream {
            let sse = "data: {\"id\":\"up-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hello\"},\"finish_reason\":null}]}\n\n\
                       data: {\"id\":\"up-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
                       data: [DONE]\n\n";
            let mut resp = Response::new(Body::from(sse));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                axum::http::header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            );
            return resp;
        }

        Json(json!({
            "id": "chatcmpl-upstream-1",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "upstream response"
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50}
        }))
        .into_response()
    }

    let app = Router::new().route("/v1/chat/completions", post(handler));
    let sock_path = dir.join("upstream.sock");
    serve_unix(sock_path.clone(), app).await;
    format!("unix://{}#/v1", sock_path.display())
}

async fn http_call(
    sock_path: &PathBuf,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&Value>,
) -> (u16, HashMap<String, String>, String) {
    let stream = UnixStream::connect(sock_path).await.unwrap();
    let (r, mut w) = stream.into_split();
    let body_bytes = body
        .map(|b| serde_json::to_vec(b).unwrap())
        .unwrap_or_default();
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
    );
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    if body.is_some() {
        head.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body_bytes.len()
        ));
    }
    head.push_str("\r\n");
    w.write_all(head.as_bytes()).await.unwrap();
    if !body_bytes.is_empty() {
        w.write_all(&body_bytes).await.unwrap();
    }
    w.flush().await.unwrap();

    let mut reader = BufReader::new(r);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).await.unwrap();
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let mut resp_headers = HashMap::new();
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await.unwrap();
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim().to_string();
            if kl == "transfer-encoding" && vt.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
            resp_headers.insert(kl, vt);
        }
    }
    let body_str = if is_chunked {
        let mut out = Vec::new();
        loop {
            let mut sz = String::new();
            if reader.read_line(&mut sz).await.unwrap() == 0 {
                break;
            }
            let len = usize::from_str_radix(sz.trim(), 16).unwrap_or(0);
            if len == 0 {
                break;
            }
            let mut buf = vec![0u8; len];
            reader.read_exact(&mut buf).await.unwrap();
            out.extend_from_slice(&buf);
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf).await;
        }
        String::from_utf8(out).unwrap()
    } else {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf).await.unwrap();
        String::from_utf8(buf).unwrap()
    };
    (code, resp_headers, body_str)
}

#[tokio::test]
async fn test_gateway_profile_batching_shadow_and_openai_routes() {
    let (dir, resolver, resolve_config) = build_test_resolver("gw");
    let upstream_url = start_mock_upstream(&dir).await;

    let metrics = Arc::new(GatewayMetrics::default());
    let batcher_cfg = BatcherConfig {
        max_batch_size: 4,
        max_tokens_per_batch: 4096,
        max_wait_ms: 5,
        max_queue_depth: 32,
        replicas: 1,
        queue_capacity: 32,
    };
    let worker = WorkerHandle::spawn_with_config(
        vec![resolver],
        batcher_cfg,
        "Cpu".into(),
        "F32".into(),
        metrics.clone(),
    );

    let app = build_router(AppState {
        worker,
        resolve_config,
        metrics: metrics.clone(),
        schema_cache: Arc::new(SchemaCache::new(64)),
        policy: PolicyConfig::default(),
        upstream: UpstreamConfig {
            base_url: Some(upstream_url),
            api_key: None,
        },
    });

    let addr = dir.join("gateway.sock");
    serve_unix(addr.clone(), app).await;

    // 1. /health and /v1/info
    let (code, _, body) = http_call(&addr, "GET", "/health", &[], None).await;
    assert_eq!(code, 200);
    assert!(body.contains("model_loaded"));

    // 2. /v1/resolve with X-SpanCall-Profile: ops
    let resolve_req = json!({
        "utterance": "weather in hanoi",
        "tools": [{
            "name": "get_weather",
            "description": "Get weather",
            "parameters": [
                {"name": "city", "description": "city name", "param_type": "string", "required": true}
            ]
        }],
        "recent_context": [],
        "now": "2026-12-11"
    });
    let (code, _, body) = http_call(
        &addr,
        "POST",
        "/v1/resolve",
        &[("X-SpanCall-Profile", "ops")],
        Some(&resolve_req),
    )
    .await;
    assert_eq!(code, 200);
    let parsed: Value = serde_json::from_str(&body).unwrap();
    assert!(parsed.get("profile").and_then(|p| p.get("pipeline")).is_some());
    assert!(parsed
        .get("profile")
        .and_then(|p| p.get("model"))
        .and_then(|m| m.get("ops"))
        .is_some());

    // 3. Concurrent /v1/resolve micro-batching check
    let mut futs = Vec::new();
    for _ in 0..4 {
        let a = addr.clone();
        let req = resolve_req.clone();
        futs.push(tokio::spawn(async move {
            http_call(&a, "POST", "/v1/resolve", &[], Some(&req)).await
        }));
    }
    for f in futs {
        let (c, _, _) = f.await.unwrap();
        assert_eq!(c, 200);
    }

    // 4. OpenAI /v1/chat/completions: llm_only & router_schema stream=true SSE passthrough
    let oai_req = json!({
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "weather in hanoi"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }]
    });
    let (code, hdrs, body) = http_call(
        &addr,
        "POST",
        "/v1/chat/completions",
        &[("X-SpanCall-Policy", "llm_only")],
        Some(&oai_req),
    )
    .await;
    assert_eq!(code, 200);
    assert_eq!(hdrs.get("x-spancall-source").map(String::as_str), Some("llm"));
    assert!(body.contains("upstream response"));

    let mut oai_stream = oai_req.clone();
    oai_stream["stream"] = json!(true);
    let (code, hdrs, body) = http_call(
        &addr,
        "POST",
        "/v1/chat/completions",
        &[("X-SpanCall-Policy", "llm_only")],
        Some(&oai_stream),
    )
    .await;
    assert_eq!(code, 200);
    assert!(hdrs.get("content-type").unwrap().contains("text/event-stream"));
    assert!(body.contains("data: [DONE]"));

    // 5. Shadow mode (returns upstream immediately + increments shadow_comparisons_total)
    let (code, hdrs, body) = http_call(
        &addr,
        "POST",
        "/v1/chat/completions",
        &[("X-SpanCall-Policy", "shadow")],
        Some(&oai_req),
    )
    .await;
    assert_eq!(code, 200);
    assert_eq!(
        hdrs.get("x-spancall-decision").map(String::as_str),
        Some("shadow_comparison")
    );
    assert!(body.contains("upstream response"));
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    // 6. Complex schema under hybrid_fill_schema calls upstream JSON fill and merges
    let complex_req = json!({
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "lookup a b"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "batch_lookup",
                "description": "Batch lookup",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "items": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["items"]
                }
            }
        }]
    });
    let (code, hdrs, body) = http_call(
        &addr,
        "POST",
        "/v1/chat/completions",
        &[("X-SpanCall-Policy", "hybrid_fill_schema")],
        Some(&complex_req),
    )
    .await;
    assert_eq!(code, 200);
    assert_eq!(
        hdrs.get("x-spancall-source").map(String::as_str),
        Some("spancall+llm_fill")
    );
    assert!(body.contains("batch_lookup"));

    // 7. /metrics Prometheus output
    let (code, _, metrics_body) = http_call(&addr, "GET", "/metrics", &[], None).await;
    assert_eq!(code, 200);
    assert!(metrics_body.contains("spancall_requests_total"));
    assert!(metrics_body.contains("spancall_batch_count_total"));
    assert!(metrics_body.contains("spancall_shadow_comparisons_total 1"));
    assert!(metrics_body.contains("spancall_hybrid_fill_total 1"));

    // 8. Synthetic SSE frame contract check
    let sse_resp = build_synthetic_sse_response(
        "gpt-4o-mini",
        "get_weather",
        &json!({"city": "Hanoi"}),
        "call_spancall_99",
        "spancall",
        "spancall_hit",
        12.5,
        Some(0.42),
    );
    assert_eq!(sse_resp.status(), StatusCode::OK);
    assert_eq!(
        sse_resp.headers().get("x-spancall-source").unwrap(),
        "spancall"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_load_shedding_rejects_when_queue_saturated() {
    let (dir, resolver, _rc) = build_test_resolver("shed");
    let metrics = Arc::new(GatewayMetrics::default());
    // Set max_queue_depth = 0 to verify immediate fail-open shedding behavior.
    let cfg = BatcherConfig {
        max_batch_size: 2,
        max_tokens_per_batch: 1024,
        max_wait_ms: 1,
        max_queue_depth: 0,
        replicas: 1,
        queue_capacity: 8,
    };
    let worker = WorkerHandle::spawn_with_config(
        vec![resolver],
        cfg,
        "Cpu".into(),
        "F32".into(),
        metrics.clone(),
    );
    let req = spancall_pipeline::ResolveRequest {
        utterance: "weather in hanoi".into(),
        tools: vec![],
        recent_context: vec![],
        now: None,
        options: Default::default(),
    };
    let err = worker.resolve(req).await.unwrap_err();
    assert!(err.to_string().contains("shed"));
    assert_eq!(
        metrics
            .load_shed_total
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
    let _ = std::fs::remove_dir_all(&dir);
}
