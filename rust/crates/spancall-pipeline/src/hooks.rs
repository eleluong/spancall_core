use std::collections::BTreeMap;

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineStage {
    ContextSelect,
    TemplateRender,
    Tokenize,
    Step1Infer,
    MaskBuild,
    Step2Infer,
    DfsDecode,
    CastValidate,
}

impl PipelineStage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ContextSelect => "context_select",
            Self::TemplateRender => "template_render",
            Self::Tokenize => "tokenize",
            Self::Step1Infer => "step1_infer",
            Self::MaskBuild => "mask_build",
            Self::Step2Infer => "step2_infer",
            Self::DfsDecode => "dfs_decode",
            Self::CastValidate => "cast_validate",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct PipelineCounters {
    pub n_cands: usize,
    pub dfs_nodes_visited: usize,
    pub dfs_budget_hit: bool,
    pub n_context_rows: usize,
    pub seq_len_step1: usize,
    pub seq_len_step2: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct StageEvent {
    pub stage: PipelineStage,
    pub duration_us: u64,
    pub detail_count: usize,
}

pub trait PipelineHook {
    fn is_enabled(&self) -> bool {
        true
    }

    fn on_stage(&mut self, _event: StageEvent) {}

    fn on_counters(&mut self, _counters: &PipelineCounters) {}
}

#[derive(Default, Clone, Copy)]
pub struct NoopPipelineHook;

impl PipelineHook for NoopPipelineHook {
    #[inline(always)]
    fn is_enabled(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PipelineSummaryReport {
    pub total_us: u64,
    pub stages: BTreeMap<String, u64>,
    pub counters: PipelineCounters,
}

#[derive(Default, Clone)]
pub struct PipelineSummaryCollector {
    pub events: Vec<StageEvent>,
    pub counters: PipelineCounters,
}

impl PipelineSummaryCollector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn report(&self) -> PipelineSummaryReport {
        let mut total_us = 0u64;
        let mut stages: BTreeMap<String, u64> = BTreeMap::new();
        for ev in &self.events {
            total_us += ev.duration_us;
            *stages.entry(ev.stage.as_str().to_string()).or_insert(0) += ev.duration_us;
        }
        PipelineSummaryReport {
            total_us,
            stages,
            counters: self.counters.clone(),
        }
    }
}

impl PipelineHook for PipelineSummaryCollector {
    fn on_stage(&mut self, event: StageEvent) {
        self.events.push(event);
    }

    fn on_counters(&mut self, counters: &PipelineCounters) {
        self.counters.n_cands += counters.n_cands;
        self.counters.dfs_nodes_visited += counters.dfs_nodes_visited;
        self.counters.dfs_budget_hit |= counters.dfs_budget_hit;
        self.counters.n_context_rows += counters.n_context_rows;
        if counters.seq_len_step1 > 0 {
            self.counters.seq_len_step1 = counters.seq_len_step1;
        }
        if counters.seq_len_step2 > 0 {
            self.counters.seq_len_step2 = counters.seq_len_step2;
        }
    }
}
