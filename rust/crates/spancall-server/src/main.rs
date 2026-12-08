mod api;
mod batcher;

use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::info;

use spancall_model::config::{parse_dtype, select_device};
use spancall_model::SpanCallEngine;
use spancall_pipeline::RustResolver;

use crate::api::{build_router, AppState};
use crate::batcher::WorkerHandle;

#[derive(Parser, Debug)]
#[command(name = "spancall-server", about = "SpanCall Candle inference & routing server")]
struct Args {
    /// Path to exported Candle bundle (model.safetensors, config.json, tokenizer.json, resolve_config.json)
    #[arg(long)]
    model_dir: PathBuf,

    /// Compute device: auto | cpu | cuda | metal
    #[arg(long, default_value = "auto")]
    device: String,

    /// Backbone dtype: auto | fp32 | fp16 | bf16 (heads always run in fp32)
    #[arg(long, default_value = "auto")]
    dtype: String,

    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Optional Unix domain socket path (instead of TCP host:port)
    #[arg(long)]
    unix_socket: Option<PathBuf>,

    #[arg(long, default_value_t = 128)]
    queue_capacity: usize,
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
    let dtype = parse_dtype(&args.dtype, &device)?;
    let device_label = format!("{device:?}");
    let dtype_label = format!("{dtype:?}");

    info!(
        model_dir = %args.model_dir.display(),
        device = %device_label,
        dtype = %dtype_label,
        "Loading SpanCall Candle bundle"
    );
    let engine = SpanCallEngine::load(&args.model_dir, device, dtype)?;
    let resolve_config = Arc::new(engine.resolve_config.clone());
    let resolver = RustResolver::from_engine(&args.model_dir, engine)?;

    let worker = WorkerHandle::spawn(resolver, args.queue_capacity, device_label, dtype_label);
    let app = build_router(AppState {
        worker,
        resolve_config,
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
