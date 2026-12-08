use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};

use spancall_model::{Step1Output, Step2Output};
use spancall_pipeline::{LeanResolveResult, ResolveRequest, RustResolver};

pub enum WorkerJob {
    Step1 {
        input_ids: Vec<Vec<u32>>,
        attention_mask: Vec<Vec<u32>>,
        tool_positions: Vec<Vec<i64>>,
        cls_position: Option<Vec<i64>>,
        reply: oneshot::Sender<anyhow::Result<Step1Output>>,
    },
    Step2 {
        input_ids: Vec<Vec<u32>>,
        attention_mask: Vec<Vec<u32>>,
        param_positions: Vec<Vec<i64>>,
        cand_starts: Vec<Vec<Vec<i64>>>,
        cand_ends: Vec<Vec<Vec<i64>>>,
        reply: oneshot::Sender<anyhow::Result<Step2Output>>,
    },
    Resolve {
        request: Box<ResolveRequest>,
        reply: oneshot::Sender<LeanResolveResult>,
    },
    ResolveBatch {
        requests: Vec<ResolveRequest>,
        reply: oneshot::Sender<Vec<LeanResolveResult>>,
    },
}

#[derive(Clone)]
pub struct WorkerHandle {
    tx: mpsc::Sender<WorkerJob>,
    pub device_label: Arc<String>,
    pub dtype_label: Arc<String>,
}

impl WorkerHandle {
    /// Spawns a dedicated OS thread owning `RustResolver` + `SpanCallEngine`
    /// so synchronous GPU/Metal/CPU compute never starves `tokio` async tasks.
    pub fn spawn(
        resolver: RustResolver,
        queue_capacity: usize,
        device_label: String,
        dtype_label: String,
    ) -> Self {
        let (tx, mut rx) = mpsc::channel::<WorkerJob>(queue_capacity.max(8));
        std::thread::Builder::new()
            .name("spancall-candle-worker".to_string())
            .spawn(move || {
                while let Some(job) = rx.blocking_recv() {
                    match job {
                        WorkerJob::Step1 {
                            input_ids,
                            attention_mask,
                            tool_positions,
                            cls_position,
                            reply,
                        } => {
                            let res = resolver
                                .engine
                                .forward_step1(
                                    &input_ids,
                                    &attention_mask,
                                    &tool_positions,
                                    cls_position.as_deref(),
                                )
                                .map_err(anyhow::Error::from);
                            let _ = reply.send(res);
                        }
                        WorkerJob::Step2 {
                            input_ids,
                            attention_mask,
                            param_positions,
                            cand_starts,
                            cand_ends,
                            reply,
                        } => {
                            let res = resolver
                                .engine
                                .forward_step2(
                                    &input_ids,
                                    &attention_mask,
                                    &param_positions,
                                    &cand_starts,
                                    &cand_ends,
                                )
                                .map_err(anyhow::Error::from);
                            let _ = reply.send(res);
                        }
                        WorkerJob::Resolve { request, reply } => {
                            let out = resolver.resolve(&request);
                            let _ = reply.send(out);
                        }
                        WorkerJob::ResolveBatch { requests, reply } => {
                            let out = resolver.resolve_batch(&requests);
                            let _ = reply.send(out);
                        }
                    }
                }
            })
            .expect("spawn spancall-candle-worker thread");

        Self {
            tx,
            device_label: Arc::new(device_label),
            dtype_label: Arc::new(dtype_label),
        }
    }

    pub async fn step1(
        &self,
        input_ids: Vec<Vec<u32>>,
        attention_mask: Vec<Vec<u32>>,
        tool_positions: Vec<Vec<i64>>,
        cls_position: Option<Vec<i64>>,
    ) -> anyhow::Result<Step1Output> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerJob::Step1 {
                input_ids,
                attention_mask,
                tool_positions,
                cls_position,
                reply: reply_tx,
            })
            .await
            .map_err(|_| anyhow::anyhow!("worker channel closed"))?;
        reply_rx
            .await
            .map_err(|_| anyhow::anyhow!("worker dropped reply"))?
    }

    pub async fn step2(
        &self,
        input_ids: Vec<Vec<u32>>,
        attention_mask: Vec<Vec<u32>>,
        param_positions: Vec<Vec<i64>>,
        cand_starts: Vec<Vec<Vec<i64>>>,
        cand_ends: Vec<Vec<Vec<i64>>>,
    ) -> anyhow::Result<Step2Output> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerJob::Step2 {
                input_ids,
                attention_mask,
                param_positions,
                cand_starts,
                cand_ends,
                reply: reply_tx,
            })
            .await
            .map_err(|_| anyhow::anyhow!("worker channel closed"))?;
        reply_rx
            .await
            .map_err(|_| anyhow::anyhow!("worker dropped reply"))?
    }

    pub async fn resolve(&self, request: ResolveRequest) -> anyhow::Result<LeanResolveResult> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerJob::Resolve {
                request: Box::new(request),
                reply: reply_tx,
            })
            .await
            .map_err(|_| anyhow::anyhow!("worker channel closed"))?;
        reply_rx
            .await
            .map_err(|_| anyhow::anyhow!("worker dropped reply"))
    }

    pub async fn resolve_batch(
        &self,
        requests: Vec<ResolveRequest>,
    ) -> anyhow::Result<Vec<LeanResolveResult>> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerJob::ResolveBatch {
                requests,
                reply: reply_tx,
            })
            .await
            .map_err(|_| anyhow::anyhow!("worker channel closed"))?;
        reply_rx
            .await
            .map_err(|_| anyhow::anyhow!("worker dropped reply"))
    }
}
