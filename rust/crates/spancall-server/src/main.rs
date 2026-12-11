use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::info;

use spancall_model::config::{parse_compute_type, parse_dtype, select_device, ComputeType};
use spancall_model::SpanCallEngine;
use spancall_pipeline::{RustResolver, SchemaCache};

use spancall_server::api::{build_router, AppState};
use spancall_server::batcher::{BatcherConfig, WorkerHandle};
use spancall_server::metrics::GatewayMetrics;
use spancall_server::openai::UpstreamConfig;
use spancall_server::policy::{PolicyConfig, PolicyMode};

#[derive(Parser, Debug)]
#[command(name = "spancall-server", about = "SpanCall Candle inference & OpenAI gateway server")]
struct Args {
    /// Path to exported Candle bundle (model.safetensors, config.json, tokenizer.json, resolve_config.json)
    #[arg(long)]
    model_dir: PathBuf,

    /// Compute device: auto | cpu | cuda | metal
    #[arg(long, default_value = "auto")]
    device: String,

    /// Backbone dtype (legacy alias): auto | fp32 | fp16 | bf16
    #[arg(long, default_value = "auto")]
    dtype: String,

    /// Compute type (overrides --dtype if set): auto | float32 | float16 | bfloat16 | int8_float32 | int8_float16 | int8_bfloat16
    #[arg(long)]
    compute_type: Option<String>,

    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Optional Unix domain socket path (instead of TCP host:port)
    #[arg(long)]
    unix_socket: Option<PathBuf>,

    #[arg(long, default_value_t = 128)]
    queue_capacity: usize,

    #[arg(long, default_value_t = 8)]
    max_batch_size: usize,

    #[arg(long, default_value_t = 3)]
    max_batch_wait_ms: u64,

    #[arg(long, default_value_t = 128)]
    max_queue_depth: usize,

    #[arg(long, default_value_t = 1)]
    replicas: usize,

    /// Upstream OpenAI-compatible base URL for /v1/chat/completions fallback (e.g. http://127.0.0.1:9000/v1)
    #[arg(long)]
    upstream_base_url: Option<String>,

    /// Upstream API key (defaults to OPENAI_API_KEY env var)
    #[arg(long)]
    upstream_api_key: Option<String>,

    /// Default gateway policy: router_schema | hybrid_fill_schema | router | hybrid_fill | spancall_only | llm_only | shadow
    #[arg(long, default_value = "router_schema")]
    policy: String,

    /// Default resolution mode: single_pass | two_step
    #[arg(long, default_value = "single_pass")]
    resolve_mode: String,

    /// Fast-path latency timeout SLA (ms) before failing open to upstream LLM
    #[arg(long, default_value_t = 250)]
    spancall_timeout_ms: u64,

    /// Optional JSON policy config file
    #[arg(long)]
    config: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "spancall_server=info,tower_http=info".into()),
        )
        .init();

    let args = Args::parse();
    let device = select_device(&args.device)?;
    let requested_ct = match args.compute_type {
        Some(ref ct) => Some(parse_compute_type(ct)?),
        None if args.dtype.trim().eq_ignore_ascii_case("auto") => Some(ComputeType::Auto),
        None => None,
    };
    let fallback_dtype = parse_dtype(&args.dtype, &device)?;
    let device_label = format!("{device:?}");

    let mut policy: PolicyConfig = if let Some(ref cfg_path) = args.config {
        let txt = std::fs::read_to_string(cfg_path)?;
        serde_json::from_str(&txt)?
    } else {
        PolicyConfig {
            mode: PolicyMode::parse(&args.policy)?,
            resolve_mode: args.resolve_mode.clone(),
            spancall_timeout_ms: args.spancall_timeout_ms,
            ..Default::default()
        }
    };
    if args.config.is_some() {
        policy.mode = PolicyMode::parse(&args.policy).unwrap_or(policy.mode);
        policy.resolve_mode = args.resolve_mode.clone();
    }

    let n_replicas = args.replicas.max(1);
    let mut resolvers = Vec::with_capacity(n_replicas);
    let mut resolve_config_arc: Option<Arc<spancall_model::ResolveConfig>> = None;
    let mut dtype_label = format!("{fallback_dtype:?}");

    for r in 0..n_replicas {
        let mut engine = match requested_ct {
            Some(ct) => SpanCallEngine::load_with_compute_type(&args.model_dir, device.clone(), ct)?,
            None => SpanCallEngine::load(&args.model_dir, device.clone(), fallback_dtype)?,
        };
        engine.resolve_config.resolve_mode = args.resolve_mode.clone();
        if r == 0 {
            dtype_label = format!("{:?}", engine.backbone_dtype);
            resolve_config_arc = Some(Arc::new(engine.resolve_config.clone()));
            info!(
                model_dir = %args.model_dir.display(),
                device = %device_label,
                dtype = %dtype_label,
                replicas = n_replicas,
                policy = %policy.mode.as_str(),
                "Loading SpanCall Candle bundle"
            );
        }
        resolvers.push(RustResolver::from_engine(&args.model_dir, engine)?);
    }
    let resolve_config = resolve_config_arc.expect("at least one replica");
    let metrics = Arc::new(GatewayMetrics::default());
    let batcher_cfg = BatcherConfig {
        max_batch_size: args.max_batch_size.max(1),
        max_tokens_per_batch: resolve_config.max_tokens_per_batch,
        max_wait_ms: args.max_batch_wait_ms,
        max_queue_depth: args.max_queue_depth.max(1),
        replicas: n_replicas,
        queue_capacity: args.queue_capacity.max(8),
    };
    let worker = WorkerHandle::spawn_with_config(
        resolvers,
        batcher_cfg,
        device_label,
        dtype_label,
        metrics.clone(),
    );

    let upstream = UpstreamConfig {
        base_url: args
            .upstream_base_url
            .or_else(|| std::env::var("BASE_URL").ok()),
        api_key: args
            .upstream_api_key
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .or_else(|| std::env::var("API_KEY").ok()),
    };

    let app = build_router(AppState {
        worker,
        resolve_config,
        metrics,
        schema_cache: Arc::new(SchemaCache::new(256)),
        policy,
        upstream,
    });

    if let Some(sock_path) = args.unix_socket {
        #[cfg(unix)]
        {
            use hyper_util::rt::{TokioExecutor, TokioIo};
            use hyper_util::server::conn::auto::Builder as ServerBuilder;
            use tower::Service;

            if sock_path.exists() {
                let _ = std::fs::remove_file(&sock_path);
            }
            let listener = tokio::net::UnixListener::bind(&sock_path)?;
            info!(path = %sock_path.display(), "Listening on Unix socket");
            loop {
                let (stream, _) = listener.accept().await?;
                let svc = app.clone();
                tokio::spawn(async move {
                    let io = TokioIo::new(stream);
                    let hyper_svc = hyper::service::service_fn(move |req| {
                        let mut s = svc.clone();
                        async move { s.call(req).await }
                    });
                    if let Err(err) = ServerBuilder::new(TokioExecutor::new())
                        .serve_connection(io, hyper_svc)
                        .await
                    {
                        tracing::debug!(error = %err, "Unix socket connection ended");
                    }
                });
            }
        }
        #[cfg(not(unix))]
        {
            let _ = sock_path;
            anyhow::bail!("--unix-socket is only supported on Unix platforms");
        }
    }

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!(addr = %addr, "Listening on TCP");
    axum::serve(listener, app).await?;
    Ok(())
}
