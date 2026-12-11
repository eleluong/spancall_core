use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use tokio::sync::{mpsc, oneshot};

use spancall_model::{
    NoopHook, ProfileReport, Step1Output, Step2Output, SummaryCollector,
};
use spancall_pipeline::{
    LeanResolveResult, PipelineSummaryCollector, PipelineSummaryReport, ResolveRequest,
    RustResolver,
};

use crate::metrics::GatewayMetrics;

#[derive(Debug, Clone)]
pub struct BatcherConfig {
    pub max_batch_size: usize,
    pub max_tokens_per_batch: usize,
    pub max_wait_ms: u64,
    pub max_queue_depth: usize,
    pub replicas: usize,
    pub queue_capacity: usize,
}

impl Default for BatcherConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 8,
            max_tokens_per_batch: 8192,
            max_wait_ms: 3,
            max_queue_depth: 128,
            replicas: 1,
            queue_capacity: 128,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileLevel {
    Pipeline,
    Layers,
    Ops,
}

impl ProfileLevel {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pipeline" => Some(Self::Pipeline),
            "layers" => Some(Self::Layers),
            "ops" | "all" | "full" => Some(Self::Ops),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfilePayload {
    pub pipeline: PipelineSummaryReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<ProfileReport>,
}

#[derive(Debug)]
pub enum WorkerError {
    QueueShed,
    ChannelClosed,
    Execution(String),
}

impl std::fmt::Display for WorkerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::QueueShed => write!(f, "request shed: queue depth exceeded"),
            Self::ChannelClosed => write!(f, "worker channel closed"),
            Self::Execution(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for WorkerError {}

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
    ResolveProfiled {
        request: Box<ResolveRequest>,
        level: ProfileLevel,
        reply: oneshot::Sender<(LeanResolveResult, ProfilePayload)>,
    },
    ResolveBatch {
        requests: Vec<ResolveRequest>,
        reply: oneshot::Sender<Vec<LeanResolveResult>>,
    },
}

struct QueueGuard {
    metrics: Arc<GatewayMetrics>,
}

impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.metrics
            .queue_depth
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

#[derive(Clone)]
pub struct WorkerHandle {
    tx: mpsc::Sender<WorkerJob>,
    pub device_label: Arc<String>,
    pub dtype_label: Arc<String>,
    pub config: BatcherConfig,
    pub metrics: Arc<GatewayMetrics>,
}

impl WorkerHandle {
    /// Spawns a single dedicated OS worker thread (backward-compatible entrypoint).
    pub fn spawn(
        resolver: RustResolver,
        queue_capacity: usize,
        device_label: String,
        dtype_label: String,
    ) -> Self {
        let cfg = BatcherConfig {
            queue_capacity: queue_capacity.max(8),
            max_queue_depth: queue_capacity.max(8),
            ..Default::default()
        };
        Self::spawn_with_config(
            vec![resolver],
            cfg,
            device_label,
            dtype_label,
            Arc::new(GatewayMetrics::default()),
        )
    }

    /// Spawns `resolvers.len()` worker threads sharing a bounded job queue with dynamic
    /// micro-batching and length-bucketing.
    pub fn spawn_with_config(
        resolvers: Vec<RustResolver>,
        config: BatcherConfig,
        device_label: String,
        dtype_label: String,
        metrics: Arc<GatewayMetrics>,
    ) -> Self {
        let cap = config.queue_capacity.max(8);
        let (tx, rx) = mpsc::channel::<WorkerJob>(cap);
        let shared_rx = Arc::new(Mutex::new(rx));
        let device_label = Arc::new(device_label);
        let dtype_label = Arc::new(dtype_label);

        for (replica_id, resolver) in resolvers.into_iter().enumerate() {
            let rx_clone = shared_rx.clone();
            let cfg_clone = config.clone();
            let metrics_clone = metrics.clone();
            std::thread::Builder::new()
                .name(format!("spancall-worker-{replica_id}"))
                .spawn(move || {
                    run_worker_loop(resolver, rx_clone, cfg_clone, metrics_clone);
                })
                .expect("spawn spancall worker thread");
        }

        Self {
            tx,
            device_label,
            dtype_label,
            config,
            metrics,
        }
    }

    fn try_enter_queue(&self) -> Result<QueueGuard, WorkerError> {
        let qd = self
            .metrics
            .queue_depth
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            + 1;
        if qd as usize > self.config.max_queue_depth {
            self.metrics
                .queue_depth
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            self.metrics
                .load_shed_total
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Err(WorkerError::QueueShed);
        }
        Ok(QueueGuard {
            metrics: self.metrics.clone(),
        })
    }

    pub async fn step1(
        &self,
        input_ids: Vec<Vec<u32>>,
        attention_mask: Vec<Vec<u32>>,
        tool_positions: Vec<Vec<i64>>,
        cls_position: Option<Vec<i64>>,
    ) -> anyhow::Result<Step1Output> {
        let _guard = self.try_enter_queue()?;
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
        let _guard = self.try_enter_queue()?;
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

    pub async fn resolve(&self, request: ResolveRequest) -> Result<LeanResolveResult, WorkerError> {
        let _guard = self.try_enter_queue()?;
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerJob::Resolve {
                request: Box::new(request),
                reply: reply_tx,
            })
            .await
            .map_err(|_| WorkerError::ChannelClosed)?;
        reply_rx.await.map_err(|_| WorkerError::ChannelClosed)
    }

    pub async fn resolve_profiled(
        &self,
        request: ResolveRequest,
        level: ProfileLevel,
    ) -> Result<(LeanResolveResult, ProfilePayload), WorkerError> {
        let _guard = self.try_enter_queue()?;
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerJob::ResolveProfiled {
                request: Box::new(request),
                level,
                reply: reply_tx,
            })
            .await
            .map_err(|_| WorkerError::ChannelClosed)?;
        reply_rx.await.map_err(|_| WorkerError::ChannelClosed)
    }

    pub async fn resolve_batch(
        &self,
        requests: Vec<ResolveRequest>,
    ) -> Result<Vec<LeanResolveResult>, WorkerError> {
        let _guard = self.try_enter_queue()?;
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerJob::ResolveBatch {
                requests,
                reply: reply_tx,
            })
            .await
            .map_err(|_| WorkerError::ChannelClosed)?;
        reply_rx.await.map_err(|_| WorkerError::ChannelClosed)
    }
}

fn run_worker_loop(
    resolver: RustResolver,
    shared_rx: Arc<Mutex<mpsc::Receiver<WorkerJob>>>,
    cfg: BatcherConfig,
    metrics: Arc<GatewayMetrics>,
) {
    let mut deferred: VecDeque<WorkerJob> = VecDeque::new();
    let max_batch = cfg.max_batch_size.max(1);
    let wait_dur = Duration::from_millis(cfg.max_wait_ms);

    loop {
        let first_job = if let Some(j) = deferred.pop_front() {
            j
        } else {
            let mut rx_guard = match shared_rx.lock() {
                Ok(g) => g,
                Err(_) => break,
            };
            match rx_guard.blocking_recv() {
                Some(j) => j,
                None => break,
            }
        };

        match first_job {
            WorkerJob::Resolve { request, reply } => {
                let mut reqs = vec![*request];
                let mut replies = vec![reply];

                if max_batch > 1 {
                    let deadline = Instant::now() + wait_dur;
                    while reqs.len() < max_batch {
                        let mut drained_any = false;
                        if let Ok(mut rx_guard) = shared_rx.try_lock() {
                            while reqs.len() < max_batch {
                                match rx_guard.try_recv() {
                                    Ok(WorkerJob::Resolve { request: r, reply: rep }) => {
                                        reqs.push(*r);
                                        replies.push(rep);
                                        drained_any = true;
                                    }
                                    Ok(other) => {
                                        deferred.push_back(other);
                                        drained_any = true;
                                    }
                                    Err(_) => break,
                                }
                            }
                        }
                        if reqs.len() >= max_batch || Instant::now() >= deadline {
                            break;
                        }
                        if !drained_any && wait_dur > Duration::ZERO {
                            std::thread::sleep(Duration::from_micros(500).min(wait_dur));
                        }
                    }
                }

                let results = resolver.resolve_batch(&reqs);
                let mut actual_toks = 0usize;
                let mut max_toks = 0usize;
                for res in &results {
                    let s1_t = res
                        .features
                        .get("seq_len_step1")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(64) as usize;
                    actual_toks += s1_t;
                    max_toks = max_toks.max(s1_t);
                    metrics.record_latency_ms(res.latency_ms);
                    if res.abstain_reason.as_deref() == Some("complex_schema") {
                        metrics
                            .step2_skipped_total
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                metrics.record_batch(reqs.len(), actual_toks, max_toks * reqs.len());

                for (rep, res) in replies.into_iter().zip(results.into_iter()) {
                    let _ = rep.send(res);
                }
            }
            other => execute_single_job(&resolver, other, &metrics),
        }
    }
}

fn execute_single_job(resolver: &RustResolver, job: WorkerJob, metrics: &GatewayMetrics) {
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
        WorkerJob::ResolveProfiled {
            request,
            level,
            reply,
        } => {
            let mut p_col = PipelineSummaryCollector::new();
            let (res, model_rep) = match level {
                ProfileLevel::Pipeline => {
                    let mut m_noop = NoopHook;
                    let r = resolver.resolve_with_hooks(&request, &mut p_col, &mut m_noop);
                    (r, None)
                }
                ProfileLevel::Layers | ProfileLevel::Ops => {
                    let mut m_sum = SummaryCollector::new(false);
                    let r = resolver.resolve_with_hooks(&request, &mut p_col, &mut m_sum);
                    (r, Some(m_sum.report()))
                }
            };
            metrics.record_latency_ms(res.latency_ms);
            let payload = ProfilePayload {
                pipeline: p_col.report(),
                model: model_rep,
            };
            let _ = reply.send((res, payload));
        }
        WorkerJob::ResolveBatch { requests, reply } => {
            let out = resolver.resolve_batch(&requests);
            metrics.record_batch(requests.len(), 0, 0);
            for r in &out {
                metrics.record_latency_ms(r.latency_ms);
            }
            let _ = reply.send(out);
        }
        WorkerJob::Resolve { request, reply } => {
            let res = resolver.resolve(&request);
            metrics.record_latency_ms(res.latency_ms);
            let _ = reply.send(res);
        }
    }
}
