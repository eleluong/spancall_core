use std::collections::HashMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::Instant;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
#[cfg(unix)]
use tokio::net::UnixStream;
use tokio::sync::mpsc;

use spancall_pipeline::cast::SchemaValidator;
use spancall_pipeline::{ResolveOptions, ResolveRequest, ToolDefinition};

use crate::api::AppState;
use crate::policy::{
    canonical_args_string, coerce_openai_tools, executed_calls_from_messages, latest_user_utterance,
    merge_filled_arguments, pre_h1_filter_tools, prior_spancall_exec_error, rows_from_messages,
    PolicyMode,
};

static CALL_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpstreamConfig {
    pub base_url: Option<String>,
    pub api_key: Option<String>,
}

#[derive(Debug, Clone)]
enum ParsedUpstream {
    Tcp {
        host: String,
        port: u16,
        base_path: String,
    },
    #[cfg(unix)]
    Unix {
        socket_path: String,
        base_path: String,
    },
}

fn parse_http_base_url(url: &str) -> anyhow::Result<ParsedUpstream> {
    let trimmed = url.trim().trim_end_matches('/');
    #[cfg(unix)]
    if let Some(rest) = trimmed.strip_prefix("unix://") {
        let (socket_path, base_path) = match rest.split_once('#') {
            Some((s, bp)) => (s.to_string(), bp.trim_end_matches('/').to_string()),
            None => (rest.to_string(), "/v1".to_string()),
        };
        return Ok(ParsedUpstream::Unix {
            socket_path,
            base_path,
        });
    }
    let rest = if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else if trimmed.starts_with("https://") {
        anyhow::bail!("https:// upstream requires TLS proxy; use an http:// local/sidecar upstream or HTTP terminator for now");
    } else {
        anyhow::bail!("Unsupported upstream URL '{url}' (expected http://host:port[/base] or unix:///path[#base])");
    };
    let (host_port, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, String::new()),
    };
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.parse::<u16>()?),
        None => (host_port.to_string(), 80u16),
    };
    Ok(ParsedUpstream::Tcp {
        host,
        port,
        base_path,
    })
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

fn apply_spancall_headers(
    headers: &mut HeaderMap,
    source: &str,
    decision: &str,
    latency_ms: f64,
    joint_margin: Option<f64>,
    abstain_reason: Option<&str>,
) {
    let insert_hdr = |hdrs: &mut HeaderMap, k: &'static str, v: String| {
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            hdrs.insert(hn, hv);
        }
    };
    insert_hdr(headers, "x-spancall-source", source.to_string());
    insert_hdr(headers, "x-spancall-decision", decision.to_string());
    insert_hdr(headers, "x-spancall-latency-ms", format!("{latency_ms:.2}"));
    if let Some(m) = joint_margin {
        insert_hdr(headers, "x-spancall-joint-margin", format!("{m:.4}"));
    }
    if let Some(r) = abstain_reason {
        insert_hdr(headers, "x-spancall-abstain-reason", r.to_string());
    }
}

fn next_call_id() -> String {
    let n = CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("call_spancall_{n}")
}

fn build_completion_json(
    model: &str,
    tool_name: &str,
    arguments: &Value,
    call_id: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
) -> Value {
    let args_str = serde_json::to_string(arguments).unwrap_or_else(|_| "{}".to_string());
    json!({
        "id": format!("chatcmpl-spancall-{call_id}"),
        "object": "chat.completion",
        "created": 1700000000u64,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": args_str,
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    })
}

fn build_abstain_completion_json(model: &str, reason: &str) -> Value {
    json!({
        "id": format!("chatcmpl-spancall-abstain"),
        "object": "chat.completion",
        "created": 1700000000u64,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "",
            },
            "finish_reason": "stop"
        }],
        "spancall_abstain_reason": reason,
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    })
}

pub fn build_synthetic_sse_response(
    model: &str,
    tool_name: &str,
    arguments: &Value,
    call_id: &str,
    source: &str,
    decision: &str,
    latency_ms: f64,
    joint_margin: Option<f64>,
) -> Response {
    let args_str = serde_json::to_string(arguments).unwrap_or_else(|_| "{}".to_string());
    let chunk1 = json!({
        "id": format!("chatcmpl-spancall-{call_id}"),
        "object": "chat.completion.chunk",
        "created": 1700000000u64,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {
                "role": "assistant",
                "tool_calls": [{
                    "index": 0,
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": args_str,
                    }
                }]
            },
            "finish_reason": null
        }]
    });
    let chunk2 = json!({
        "id": format!("chatcmpl-spancall-{call_id}"),
        "object": "chat.completion.chunk",
        "created": 1700000000u64,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "tool_calls"
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    });
    let sse_text = format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n");
    let mut resp = Response::new(Body::from(sse_text));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    apply_spancall_headers(
        resp.headers_mut(),
        source,
        decision,
        latency_ms,
        joint_margin,
        None,
    );
    resp
}

struct ChannelBody {
    rx: mpsc::Receiver<Result<Bytes, std::io::Error>>,
}

impl hyper::body::Body for ChannelBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(Ok(bytes))) => Poll::Ready(Some(Ok(hyper::body::Frame::data(bytes)))),
            Poll::Ready(Some(Err(err))) => Poll::Ready(Some(Err(err))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

type BoxReader = Box<dyn AsyncRead + Send + Unpin>;
type BoxWriter = Box<dyn AsyncWrite + Send + Unpin>;

struct UpstreamRawResponse {
    status: StatusCode,
    content_type: HeaderValue,
    is_chunked: bool,
    content_length: Option<usize>,
    reader: BufReader<BoxReader>,
}

async fn send_upstream_request(
    upstream: &UpstreamConfig,
    client_headers: &HeaderMap,
    payload: &Value,
) -> anyhow::Result<UpstreamRawResponse> {
    let base_url = upstream
        .base_url
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("No --upstream-base-url configured for LLM fallback"))?;
    let parsed = parse_http_base_url(base_url)?;
    let (read_half, mut write_half, host_hdr, base_path): (BoxReader, BoxWriter, String, String) =
        match parsed {
            ParsedUpstream::Tcp {
                host,
                port,
                base_path,
            } => {
                let addr = format!("{host}:{port}");
                let stream = TcpStream::connect(&addr).await?;
                let (r, w) = stream.into_split();
                (Box::new(r), Box::new(w), format!("{host}:{port}"), base_path)
            }
            #[cfg(unix)]
            ParsedUpstream::Unix {
                socket_path,
                base_path,
            } => {
                let stream = UnixStream::connect(&socket_path).await?;
                let (r, w) = stream.into_split();
                (Box::new(r), Box::new(w), "localhost".to_string(), base_path)
            }
        };

    let body_bytes = serde_json::to_vec(payload)?;
    let path = format!("{base_path}/chat/completions");
    let mut req_head = format!(
        "POST {path} HTTP/1.1\r\n\
         Host: {host_hdr}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n",
        body_bytes.len()
    );
    if let Some(auth) = header_str(client_headers, "authorization") {
        req_head.push_str(&format!("Authorization: {auth}\r\n"));
    } else if let Some(ref key) = upstream.api_key {
        req_head.push_str(&format!("Authorization: Bearer {key}\r\n"));
    }
    req_head.push_str("\r\n");

    write_half.write_all(req_head.as_bytes()).await?;
    write_half.write_all(&body_bytes).await?;
    write_half.flush().await?;

    let mut reader = BufReader::new(read_half);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).await?;
    let code_num: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(502);
    let status = StatusCode::from_u16(code_num).unwrap_or(StatusCode::BAD_GATEWAY);

    let mut content_type = HeaderValue::from_static("application/json");
    let mut is_chunked = false;
    let mut content_length: Option<usize> = None;

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim();
            if kl == "content-type" {
                if let Ok(hv) = HeaderValue::from_str(vt) {
                    content_type = hv;
                }
            } else if kl == "transfer-encoding" && vt.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            } else if kl == "content-length" {
                content_length = vt.parse::<usize>().ok();
            }
        }
    }

    Ok(UpstreamRawResponse {
        status,
        content_type,
        is_chunked,
        content_length,
        reader,
    })
}

async fn read_chunked_next(reader: &mut BufReader<BoxReader>) -> std::io::Result<Option<Bytes>> {
    let mut size_line = String::new();
    let n = reader.read_line(&mut size_line).await?;
    if n == 0 {
        return Ok(None);
    }
    let hex_str = size_line.trim().split(';').next().unwrap_or("0");
    let chunk_len = usize::from_str_radix(hex_str, 16).unwrap_or(0);
    if chunk_len == 0 {
        return Ok(None);
    }
    let mut buf = vec![0u8; chunk_len];
    reader.read_exact(&mut buf).await?;
    let mut crlf = [0u8; 2];
    let _ = reader.read_exact(&mut crlf).await;
    Ok(Some(Bytes::from(buf)))
}

async fn collect_upstream_body(mut resp: UpstreamRawResponse) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    if resp.is_chunked {
        while let Some(chunk) = read_chunked_next(&mut resp.reader).await? {
            out.extend_from_slice(&chunk);
        }
    } else if let Some(len) = resp.content_length {
        out.resize(len, 0);
        resp.reader.read_exact(&mut out).await?;
    } else {
        resp.reader.read_to_end(&mut out).await?;
    }
    Ok(out)
}

async fn proxy_to_upstream(
    state: &AppState,
    client_headers: &HeaderMap,
    payload: &Value,
    stream: bool,
    source: &str,
    decision: &str,
    spancall_ms: f64,
    joint_margin: Option<f64>,
    abstain_reason: Option<&str>,
) -> Result<Response, (StatusCode, String)> {
    let mut upstream_resp = send_upstream_request(&state.upstream, client_headers, payload)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("upstream_error: {e}")))?;
    let status = upstream_resp.status;
    let content_type = upstream_resp.content_type.clone();

    if stream {
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
        tokio::spawn(async move {
            if upstream_resp.is_chunked {
                loop {
                    match read_chunked_next(&mut upstream_resp.reader).await {
                        Ok(Some(b)) => {
                            if tx.send(Ok(b)).await.is_err() {
                                break;
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            let _ = tx.send(Err(e)).await;
                            break;
                        }
                    }
                }
            } else {
                let mut buf = vec![0u8; 4096];
                loop {
                    match upstream_resp.reader.read(&mut buf).await {
                        Ok(0) => break,
                        Ok(n) => {
                            if tx.send(Ok(Bytes::copy_from_slice(&buf[..n]))).await.is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e)).await;
                            break;
                        }
                    }
                }
            }
        });
        let mut resp = Response::new(Body::new(ChannelBody { rx }));
        *resp.status_mut() = status;
        resp.headers_mut()
            .insert(axum::http::header::CONTENT_TYPE, content_type);
        apply_spancall_headers(
            resp.headers_mut(),
            source,
            decision,
            spancall_ms,
            joint_margin,
            abstain_reason,
        );
        return Ok(resp);
    }

    let bytes = collect_upstream_body(upstream_resp)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("upstream_read_error: {e}")))?;
    let mut resp = Response::new(Body::from(bytes));
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert(axum::http::header::CONTENT_TYPE, content_type);
    apply_spancall_headers(
        resp.headers_mut(),
        source,
        decision,
        spancall_ms,
        joint_margin,
        abstain_reason,
    );
    Ok(resp)
}

fn build_hybrid_fill_payload(
    original_req: &Value,
    tool_name: &str,
    known: &HashMap<String, Value>,
    missing: &[String],
) -> Value {
    let mut req = original_req.clone();
    if let Some(obj) = req.as_object_mut() {
        obj.remove("tools");
        obj.remove("tool_choice");
        obj.insert("stream".into(), Value::Bool(false));
        obj.insert("temperature".into(), json!(0.0));
        obj.insert("response_format".into(), json!({"type": "json_object"}));
        let known_str = serde_json::to_string(known).unwrap_or_else(|_| "{}".to_string());
        let missing_list = missing.join(", ");
        let prompt = format!(
            "A tool call has already been partially resolved.\n\
             Tool: {tool_name}\n\
             Already resolved (DO NOT change or repeat these values): {known_str}\n\
             Missing parameters to fill: {missing_list}\n\n\
             Return ONLY a valid JSON object containing the missing parameters above."
        );
        if let Some(msgs) = obj.get_mut("messages").and_then(|v| v.as_array_mut()) {
            msgs.push(json!({"role": "user", "content": prompt}));
        }
    }
    req
}

fn parse_resolve_mode(spec: &str) -> Result<String, (StatusCode, String)> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "single_pass" | "single-pass" => Ok("single_pass".to_string()),
        "two_step" | "two-step" => Ok("two_step".to_string()),
        other => Err((
            StatusCode::BAD_REQUEST,
            format!("Unsupported resolve_mode '{other}'; expected single_pass|two_step"),
        )),
    }
}

pub async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, (StatusCode, String)> {
    let extra_sc = body
        .get("extra_body")
        .and_then(|eb| eb.get("spancall"))
        .or_else(|| body.get("spancall"));
    let resolve_mode_raw = header_str(&headers, "x-spancall-resolve-mode")
        .or_else(|| {
            extra_sc
                .and_then(|v| v.get("resolve_mode"))
                .and_then(|v| v.as_str())
        })
        .unwrap_or(&state.policy.resolve_mode);
    let resolve_mode = parse_resolve_mode(resolve_mode_raw)?;

    let mut resp = chat_completions_inner(state, headers, body, &resolve_mode).await?;
    if let (Ok(hn), Ok(hv)) = (
        HeaderName::from_bytes(b"x-spancall-resolve-mode"),
        HeaderValue::from_str(&resolve_mode),
    ) {
        resp.headers_mut().insert(hn, hv);
    }
    Ok(resp)
}

async fn chat_completions_inner(
    state: AppState,
    headers: HeaderMap,
    mut body: Value,
    resolve_mode: &str,
) -> Result<Response, (StatusCode, String)> {
    let t0 = Instant::now();
    state
        .metrics
        .requests_total
        .fetch_add(1, Ordering::Relaxed);

    let stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("spancall")
        .to_string();

    // Parse per-request overrides from headers or extra_body.spancall
    let extra_sc = body
        .get("extra_body")
        .and_then(|eb| eb.get("spancall"))
        .or_else(|| body.get("spancall"))
        .cloned();
    let mode_override = header_str(&headers, "x-spancall-policy")
        .or_else(|| {
            extra_sc
                .as_ref()
                .and_then(|v| v.get("mode").or_else(|| v.get("policy")))
                .and_then(|v| v.as_str())
        });
    let mode = match mode_override {
        Some(m) => PolicyMode::parse(m).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?,
        None => state.policy.mode,
    };
    let now_override = header_str(&headers, "x-spancall-now")
        .map(|s| s.to_string())
        .or_else(|| {
            extra_sc
                .as_ref()
                .and_then(|v| v.get("now"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        });
    let timeout_ms = header_str(&headers, "x-spancall-timeout-ms")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(state.policy.spancall_timeout_ms);

    // Strip non-standard extra_body/spancall before forwarding upstream
    if let Some(obj) = body.as_object_mut() {
        obj.remove("spancall");
        if let Some(eb) = obj.get_mut("extra_body").and_then(|v| v.as_object_mut()) {
            eb.remove("spancall");
            if eb.is_empty() {
                obj.remove("extra_body");
            }
        }
    }

    let messages = body
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let raw_tools = body
        .get("tools")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let tool_choice_none = body.get("tool_choice").and_then(|v| v.as_str()) == Some("none");

    // Bypass conditions
    if mode == PolicyMode::LlmOnly
        || raw_tools.is_empty()
        || tool_choice_none
        || (state.policy.circuit_break_on_tool_error && prior_spancall_exec_error(&messages))
    {
        state
            .metrics
            .llm_fallbacks_total
            .fetch_add(1, Ordering::Relaxed);
        let reason = if mode == PolicyMode::LlmOnly {
            "llm_only"
        } else if raw_tools.is_empty() || tool_choice_none {
            "no_tools"
        } else {
            "prior_spancall_exec_error"
        };
        return proxy_to_upstream(
            &state,
            &headers,
            &body,
            stream,
            "llm",
            "llm_fallback",
            0.0,
            None,
            Some(reason),
        )
        .await;
    }

    // Coerce & cache tool catalog
    let mut coerced = coerce_openai_tools(&raw_tools, &state.policy);
    if let Some(tc_fn_name) = body
        .get("tool_choice")
        .and_then(|v| v.get("function"))
        .and_then(|v| v.get("name"))
        .and_then(|v| v.as_str())
    {
        coerced.retain(|t| t.name == tc_fn_name);
    }
    let catalog = state.schema_cache.get_or_insert_tools(&coerced);
    let cand_tools = pre_h1_filter_tools(&catalog.tools(), &state.policy, mode);

    let utterance = latest_user_utterance(&messages);
    let recent_context = rows_from_messages(&messages);
    let executed = executed_calls_from_messages(&messages);

    if cand_tools.is_empty() || utterance.is_empty() {
        state
            .metrics
            .llm_fallbacks_total
            .fetch_add(1, Ordering::Relaxed);
        return proxy_to_upstream(
            &state,
            &headers,
            &body,
            stream,
            "llm",
            "llm_fallback",
            t0.elapsed().as_secs_f64() * 1000.0,
            None,
            Some("all_tools_filtered"),
        )
        .await;
    }

    let resolve_req = ResolveRequest {
        utterance,
        tools: cand_tools,
        recent_context,
        now: now_override,
        options: ResolveOptions {
            skip_step2_if_complex: mode == PolicyMode::RouterSchema,
            resolve_mode: Some(resolve_mode.to_string()),
            ..Default::default()
        },
    };

    // ---- Shadow Mode: zero added user latency ----
    if mode == PolicyMode::Shadow {
        let state_bg = state.clone();
        let req_bg = resolve_req.clone();
        let mut upstream_resp = send_upstream_request(&state.upstream, &headers, &body)
            .await
            .map_err(|e| (StatusCode::BAD_GATEWAY, format!("upstream_error: {e}")))?;
        let status = upstream_resp.status;
        let ct = upstream_resp.content_type.clone();

        if stream {
            tokio::spawn(async move {
                let _ = state_bg.worker.resolve(req_bg).await;
                state_bg
                    .metrics
                    .shadow_comparisons_total
                    .fetch_add(1, Ordering::Relaxed);
            });
            let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
            tokio::spawn(async move {
                if upstream_resp.is_chunked {
                    while let Ok(Some(b)) = read_chunked_next(&mut upstream_resp.reader).await {
                        if tx.send(Ok(b)).await.is_err() {
                            break;
                        }
                    }
                } else {
                    let mut buf = vec![0u8; 4096];
                    while let Ok(n) = upstream_resp.reader.read(&mut buf).await {
                        if n == 0 || tx.send(Ok(Bytes::copy_from_slice(&buf[..n]))).await.is_err() {
                            break;
                        }
                    }
                }
            });
            let mut resp = Response::new(Body::new(ChannelBody { rx }));
            *resp.status_mut() = status;
            resp.headers_mut().insert(axum::http::header::CONTENT_TYPE, ct);
            apply_spancall_headers(resp.headers_mut(), "llm", "shadow_comparison", 0.0, None, None);
            return Ok(resp);
        }

        let bytes = collect_upstream_body(upstream_resp)
            .await
            .map_err(|e| (StatusCode::BAD_GATEWAY, format!("upstream_read_error: {e}")))?;
        let parsed_llm: Option<Value> = serde_json::from_slice(&bytes).ok();
        tokio::spawn(async move {
            state_bg
                .metrics
                .shadow_comparisons_total
                .fetch_add(1, Ordering::Relaxed);
            if let Ok(sc_res) = state_bg.worker.resolve(req_bg).await {
                let llm_tc = parsed_llm
                    .as_ref()
                    .and_then(|v| v.get("choices"))
                    .and_then(|c| c.get(0))
                    .and_then(|c0| c0.get("message"))
                    .and_then(|m| m.get("tool_calls"))
                    .and_then(|tcs| tcs.get(0))
                    .and_then(|tc0| tc0.get("function"));
                if sc_res.hit && llm_tc.is_none() {
                    state_bg
                        .metrics
                        .shadow_false_hit_prose_total
                        .fetch_add(1, Ordering::Relaxed);
                } else if sc_res.hit {
                    if let Some(fn_obj) = llm_tc {
                        let lname = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let largs_str = fn_obj.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                        let largs = serde_json::from_str::<Value>(largs_str).unwrap_or(Value::Null);
                        let sc_args = Value::Object(
                            sc_res
                                .payload
                                .clone()
                                .unwrap_or_default()
                                .into_iter()
                                .collect(),
                        );
                        if sc_res.tool_name.as_deref() == Some(lname)
                            && canonical_args_string(&sc_args) == canonical_args_string(&largs)
                        {
                            state_bg
                                .metrics
                                .shadow_matches_total
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        });
        let mut resp = Response::new(Body::from(bytes));
        *resp.status_mut() = status;
        resp.headers_mut().insert(axum::http::header::CONTENT_TYPE, ct);
        apply_spancall_headers(resp.headers_mut(), "llm", "shadow_comparison", 0.0, None, None);
        return Ok(resp);
    }

    // ---- Run SpanCall with timeout SLA ----
    let sc_res = match tokio::time::timeout(
        std::time::Duration::from_millis(timeout_ms),
        state.worker.resolve(resolve_req),
    )
    .await
    {
        Ok(Ok(r)) => r,
        Ok(Err(err)) => {
            let reason = err.to_string();
            if state.policy.fail_open && mode != PolicyMode::SpancallOnly {
                state.metrics.llm_fallbacks_total.fetch_add(1, Ordering::Relaxed);
                return proxy_to_upstream(
                    &state,
                    &headers,
                    &body,
                    stream,
                    "llm",
                    "llm_fallback",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    None,
                    Some(&reason),
                )
                .await;
            }
            return Err((StatusCode::SERVICE_UNAVAILABLE, reason));
        }
        Err(_) => {
            if state.policy.fail_open && mode != PolicyMode::SpancallOnly {
                state.metrics.llm_fallbacks_total.fetch_add(1, Ordering::Relaxed);
                return proxy_to_upstream(
                    &state,
                    &headers,
                    &body,
                    stream,
                    "llm",
                    "llm_fallback",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    None,
                    Some("spancall_timeout"),
                )
                .await;
            }
            return Err((StatusCode::GATEWAY_TIMEOUT, "spancall_timeout".to_string()));
        }
    };

    let sc_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let schema_opt: Option<&ToolDefinition> = sc_res
        .tool_name
        .as_deref()
        .and_then(|tn| coerced.iter().find(|t| t.name == tn));

    // Post-H1 gates
    let mut gate_reason: Option<String> = None;
    if sc_res.hit {
        if let Some(schema) = schema_opt {
            if mode.uses_schema_gate() && schema.is_complex_schema() {
                gate_reason = Some("complex_schema".to_string());
            } else if state.policy.prevent_duplicate_calls {
                let args_val = Value::Object(
                    sc_res
                        .payload
                        .clone()
                        .unwrap_or_default()
                        .into_iter()
                        .collect(),
                );
                if executed.contains(&(schema.name.clone(), canonical_args_string(&args_val))) {
                    gate_reason = Some("duplicate_call".to_string());
                }
            }
        }
    }

    // ---- Clean SpanCall hit ----
    if sc_res.hit && gate_reason.is_none() {
        let tname = sc_res.tool_name.clone().unwrap_or_default();
        let args_val = Value::Object(
            sc_res
                .payload
                .clone()
                .unwrap_or_default()
                .into_iter()
                .collect(),
        );
        let call_id = next_call_id();
        state.metrics.spancall_hits_total.fetch_add(1, Ordering::Relaxed);
        state
            .metrics
            .tokens_saved_est_total
            .fetch_add(250, Ordering::Relaxed);

        if stream {
            return Ok(build_synthetic_sse_response(
                &model_name,
                &tname,
                &args_val,
                &call_id,
                "spancall",
                "spancall_hit",
                sc_ms,
                Some(sc_res.joint_margin),
            ));
        }
        let resp_json = build_completion_json(&model_name, &tname, &args_val, &call_id, 0, 0);
        let mut resp = Json(resp_json).into_response();
        apply_spancall_headers(
            resp.headers_mut(),
            "spancall",
            "spancall_hit",
            sc_ms,
            Some(sc_res.joint_margin),
            None,
        );
        return Ok(resp);
    }

    // ---- HybridFill / HybridFillSchema ----
    if mode.uses_hybrid_fill() {
        if let Some(schema) = schema_opt {
            let mut known = sc_res.payload_partial.clone();
            if gate_reason.as_deref() == Some("complex_schema") {
                for p in &schema.parameters {
                    if p.param_type == "array" || p.param_type == "object" {
                        known.remove(&p.name);
                    }
                }
            }
            let mut missing: Vec<String> = sc_res
                .missing_required
                .iter()
                .filter(|m| !known.contains_key(*m))
                .cloned()
                .collect();
            for p in &schema.parameters {
                if p.required && !known.contains_key(&p.name) && !missing.contains(&p.name) {
                    missing.push(p.name.clone());
                }
            }
            if !missing.is_empty() && gate_reason.as_deref() != Some("duplicate_call") {
                let fill_req = build_hybrid_fill_payload(&body, &schema.name, &known, &missing);
                if let Ok(fill_resp) = send_upstream_request(&state.upstream, &headers, &fill_req).await {
                    if fill_resp.status.is_success() {
                        if let Ok(bytes) = collect_upstream_body(fill_resp).await {
                            if let Ok(resp_val) = serde_json::from_slice::<Value>(&bytes) {
                                let p_tok = resp_val
                                    .get("usage")
                                    .and_then(|u| u.get("prompt_tokens"))
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0);
                                let c_tok = resp_val
                                    .get("usage")
                                    .and_then(|u| u.get("completion_tokens"))
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0);
                                let content_str = resp_val
                                    .get("choices")
                                    .and_then(|c| c.get(0))
                                    .and_then(|c0| c0.get("message"))
                                    .and_then(|m| m.get("content"))
                                    .and_then(|s| s.as_str())
                                    .unwrap_or("");
                                if let Ok(Value::Object(filled_map)) =
                                    serde_json::from_str::<Value>(content_str)
                                {
                                    let merged =
                                        merge_filled_arguments(&known, Some(&filled_map), &missing);
                                    let newly_filled = merged.keys().any(|k| !known.contains_key(k));
                                    let (valid, _) = SchemaValidator.validate(&merged, schema);
                                    if valid && newly_filled {
                                        state
                                            .metrics
                                            .hybrid_fill_total
                                            .fetch_add(1, Ordering::Relaxed);
                                        let args_val =
                                            Value::Object(merged.into_iter().collect::<Map<_, _>>());
                                        let call_id = next_call_id();
                                        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                        if stream {
                                            return Ok(build_synthetic_sse_response(
                                                &model_name,
                                                &schema.name,
                                                &args_val,
                                                &call_id,
                                                "spancall+llm_fill",
                                                "hybrid_fill",
                                                total_ms,
                                                Some(sc_res.joint_margin),
                                            ));
                                        }
                                        let resp_json = build_completion_json(
                                            &model_name,
                                            &schema.name,
                                            &args_val,
                                            &call_id,
                                            p_tok,
                                            c_tok,
                                        );
                                        let mut resp = Json(resp_json).into_response();
                                        apply_spancall_headers(
                                            resp.headers_mut(),
                                            "spancall+llm_fill",
                                            "hybrid_fill",
                                            total_ms,
                                            Some(sc_res.joint_margin),
                                            None,
                                        );
                                        return Ok(resp);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- Abstain / Fallthrough ----
    let final_reason = gate_reason
        .or(sc_res.abstain_reason.clone())
        .unwrap_or_else(|| "abstain".to_string());
    state
        .metrics
        .spancall_abstains_total
        .fetch_add(1, Ordering::Relaxed);

    if mode == PolicyMode::SpancallOnly {
        let mut resp = Json(build_abstain_completion_json(&model_name, &final_reason)).into_response();
        apply_spancall_headers(
            resp.headers_mut(),
            "none",
            "spancall_abstain",
            sc_ms,
            Some(sc_res.joint_margin),
            Some(&final_reason),
        );
        return Ok(resp);
    }

    state
        .metrics
        .llm_fallbacks_total
        .fetch_add(1, Ordering::Relaxed);
    proxy_to_upstream(
        &state,
        &headers,
        &body,
        stream,
        "llm",
        "llm_fallback",
        sc_ms,
        Some(sc_res.joint_margin),
        Some(&final_reason),
    )
    .await
}
