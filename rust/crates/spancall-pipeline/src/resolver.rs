use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use thiserror::Error;

use spancall_model::{ModelHook, NoopHook, SpanCallEngine, Step1Row, Step2Row};

use crate::cast::{unflatten_args, SchemaValidator, StrictTypeCaster};
use crate::context::{residual_context_budget, select_recent_context};
use crate::decode::{is_bracket_lit, softmax, LeanJointDecoder};
use crate::hooks::{NoopPipelineHook, PipelineCounters, PipelineHook, PipelineStage, StageEvent};
use crate::masks::{Candidate, CandidateMaskBuilder};
use crate::schema::{
    LeanCallResult, LeanParameterResolution, LeanResolveResult, ParameterSchema, ResolveOptions,
    ResolveRequest, ToolDefinition,
};
use crate::schema_cache::hash_tool_catalog;
use crate::template::{build_input_multi, build_input_prefix_causal, parse_date, SpanTemplateOutput};
use crate::tokenizer::SpanTokenizer;

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("engine error: {0}")]
    Engine(#[from] anyhow::Error),
}

pub struct RustResolver {
    pub engine: SpanCallEngine,
    pub tokenizer: SpanTokenizer,
    pub caster: StrictTypeCaster,
    pub validator: SchemaValidator,
}

/// Everything about a single-tool Step-2 pass that does not depend on the
/// backbone forward, so several admitted calls can share one batched
/// encoding (mirrors Python's `_prep_step2_item` / `_run_encoded_batches`).
struct PreparedFocused {
    output: crate::template::SpanTemplateOutput,
    params: Vec<ParameterSchema>,
    anchors: Vec<(String, i64)>,
    cand_masks: HashMap<String, Vec<Candidate>>,
    ids: Vec<u32>,
    param_pos: Vec<i64>,
    starts_mat: Vec<Vec<i64>>,
    ends_mat: Vec<Vec<i64>>,
    ctx_feats: HashMap<String, Value>,
    pre_ms: f64,
    mask_ms: f64,
    t0: Instant,
    tool_name: String,
}

impl PreparedFocused {
    fn seq_len(&self) -> usize {
        self.ids.len()
    }
    /// Infra failure while preparing/running Step-2 for this call.
    fn done_result(&self, reason: String) -> LeanResolveResult {
        let mut r = LeanResolveResult::error(reason, elapsed_ms(self.t0));
        r.tool_name = Some(self.tool_name.clone());
        r.features.extend(self.ctx_feats.clone());
        r
    }
}

enum PrepOutcome {
    Ready(PreparedFocused),
    Done(LeanResolveResult),
}

#[inline(always)]
fn trace_stage<PH: PipelineHook, R, F: FnOnce() -> R>(
    hook: &mut PH,
    stage: PipelineStage,
    detail_count: usize,
    f: F,
) -> R {
    if !hook.is_enabled() {
        return f();
    }
    let t0 = Instant::now();
    let out = f();
    hook.on_stage(StageEvent {
        stage,
        duration_us: t0.elapsed().as_micros() as u64,
        detail_count,
    });
    out
}

impl RustResolver {
    pub fn from_engine(model_dir: impl AsRef<Path>, engine: SpanCallEngine) -> anyhow::Result<Self> {
        let tokenizer = SpanTokenizer::from_file(model_dir.as_ref().join("tokenizer.json"))?;
        Ok(Self {
            engine,
            tokenizer,
            caster: StrictTypeCaster,
            validator: SchemaValidator,
        })
    }

    fn effective_resolve_mode(&self, opts: &ResolveOptions) -> (&'static str, bool) {
        let mode = opts
            .resolve_mode
            .as_deref()
            .unwrap_or(&self.engine.resolve_config.resolve_mode);
        if mode.trim().eq_ignore_ascii_case("single_pass") {
            ("single_pass", true)
        } else {
            ("two_step", false)
        }
    }

    pub fn resolve(&self, req: &ResolveRequest) -> LeanResolveResult {
        let mut ph = NoopPipelineHook;
        let mut mh = NoopHook;
        self.resolve_with_hooks(req, &mut ph, &mut mh)
    }

    pub fn resolve_with_hooks<PH: PipelineHook, MH: ModelHook>(
        &self,
        req: &ResolveRequest,
        phook: &mut PH,
        mhook: &mut MH,
    ) -> LeanResolveResult {
        let rc = &self.engine.resolve_config;
        let opts = &req.options;
        let (mode_str, use_single_pass) = self.effective_resolve_mode(opts);

        if req.tools.is_empty() {
            let mut r = LeanResolveResult::abstain("no_candidates", 0.0);
            r.features.insert("n_candidates".into(), json!(0));
            r.features.insert("empty_candidates".into(), json!(true));
            r.features.insert("resolve_mode".into(), json!(mode_str));
            return r;
        }

        // T=1 matches try_resolve_candidates(): skip Step 1 completely.
        if req.tools.len() == 1 {
            let mut res = self.resolve_focused_with_hooks(
                &req.tools[0],
                &req.utterance,
                &req.recent_context,
                req.now.as_deref(),
                opts,
                phook,
                mhook,
            );
            res.features.insert("resolve_mode".into(), json!(mode_str));
            return res;
        }

        // Step 1: score all candidate <|tool|> anchors (never <|none|>).
        let t0 = Instant::now();
        let max_seq_len = rc.max_seq_len;
        let (sel_recent, mut ctx_feats) = trace_stage(
            phook,
            PipelineStage::ContextSelect,
            req.recent_context.len(),
            || {
                let eff_budget = residual_context_budget(
                    &req.tools,
                    &req.utterance,
                    req.now.as_deref(),
                    max_seq_len,
                    rc.context_budget_tokens,
                    Some(&self.tokenizer),
                );
                select_recent_context(
                    &req.recent_context,
                    &req.tools,
                    rc.k_recent,
                    eff_budget,
                    Some(&self.tokenizer),
                    12,
                )
            },
        );

        let (now_date, now_fallback) = parse_date(req.now.as_deref());
        if now_fallback {
            ctx_feats.insert("now_fallback".into(), json!(true));
            tracing::warn!(
                now = ?req.now,
                "failed to parse `now`; relative dates resolved against the fallback epoch"
            );
        }
        let use_prefix_causal = self
            .engine
            .resolve_config
            .template_mode
            .as_deref()
            .map(|m| m.eq_ignore_ascii_case("prefix_causal"))
            .unwrap_or(false);

        let mut pc_prefix_ids: Option<Vec<u32>> = None;
        let mut pc_suffix_ids: Option<Vec<u32>> = None;
        let output1_pc = if use_prefix_causal {
            match trace_stage(
                phook,
                PipelineStage::TemplateRender,
                req.tools.len(),
                || build_input_prefix_causal(&req.tools, &req.utterance, &sel_recent, now_date),
            ) {
                Ok(o) => Some(o),
                Err(e) => {
                    let mut r =
                        LeanResolveResult::abstain(format!("sanitize: {e}"), elapsed_ms(t0));
                    r.features.extend(ctx_feats);
                    return r;
                }
            }
        } else {
            None
        };
        let output1_std = if !use_prefix_causal {
            match trace_stage(
                phook,
                PipelineStage::TemplateRender,
                req.tools.len(),
                || build_input_multi(&req.tools, &req.utterance, &sel_recent, now_date),
            ) {
                Ok(o) => Some(o),
                Err(e) => {
                    let mut r =
                        LeanResolveResult::abstain(format!("sanitize: {e}"), elapsed_ms(t0));
                    r.features.extend(ctx_feats);
                    return r;
                }
            }
        } else {
            None
        };
        let output1: &SpanTemplateOutput = match (&output1_pc, &output1_std) {
            (Some(pc), _) => &pc.full,
            (None, Some(std_o)) => std_o,
            _ => unreachable!(),
        };

        let (ids1, per_tok1, off1) = if let Some(ref pc) = output1_pc {
            match trace_stage(
                phook,
                PipelineStage::Tokenize,
                pc.full.text.len(),
                || self.tokenizer.tokenize_prefix_causal(pc, Some(max_seq_len)),
            ) {
                Ok((p_ids, s_ids, ids, pt, off)) => {
                    pc_prefix_ids = Some(p_ids);
                    pc_suffix_ids = Some(s_ids);
                    (ids, pt, off)
                }
                Err(e) => {
                    let is_ov = e.reason.starts_with("overflow");
                    let reason = if is_ov {
                        format!("context_overflow: {e}")
                    } else {
                        format!("sanitize: {e}")
                    };
                    let mut r = LeanResolveResult::abstain(reason, elapsed_ms(t0));
                    ctx_feats.insert("context_overflow_seq".into(), json!(is_ov));
                    r.features.extend(ctx_feats);
                    return r;
                }
            }
        } else {
            match trace_stage(
                phook,
                PipelineStage::Tokenize,
                output1.text.len(),
                || self.tokenizer.tokenize_legend(output1, Some(max_seq_len)),
            ) {
                Ok(t) => t,
                Err(e) => {
                    let is_ov = e.reason.starts_with("overflow");
                    let reason = if is_ov {
                        format!("context_overflow: {e}")
                    } else {
                        format!("sanitize: {e}")
                    };
                    let mut r = LeanResolveResult::abstain(reason, elapsed_ms(t0));
                    ctx_feats.insert("context_overflow_seq".into(), json!(is_ov));
                    r.features.extend(ctx_feats);
                    return r;
                }
            }
        };
        if phook.is_enabled() {
            phook.on_counters(&PipelineCounters {
                n_context_rows: sel_recent.len(),
                seq_len_step1: ids1.len(),
                ..Default::default()
            });
        }

        let tool_positions: Vec<i64> = per_tok1
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                e.and_then(|ent| {
                    if ent.kind == "bridge_text" && ent.tool.is_some() {
                        Some(i as i64)
                    } else {
                        None
                    }
                })
            })
            .collect();

        if tool_positions.is_empty() {
            let mut r = LeanResolveResult::abstain("no_tool_scores:no_tool_anchors", elapsed_ms(t0));
            ctx_feats.insert("n_tool_anchors".into(), json!(0));
            ctx_feats.insert("no_tool_anchors".into(), json!(true));
            r.features.extend(ctx_feats);
            return r;
        }

        let pre_ms = elapsed_ms(t0);
        let attn1 = vec![1u32; ids1.len()];
        let schema_digest = if use_prefix_causal {
            Some(hash_tool_catalog(&req.tools))
        } else {
            None
        };
        let (step1, hidden_opt) = match trace_stage(
            phook,
            PipelineStage::Step1Infer,
            ids1.len(),
            || {
                if let (Some(digest), Some(p_ids), Some(s_ids)) =
                    (schema_digest, pc_prefix_ids.as_deref(), pc_suffix_ids.as_deref())
                {
                    let (s, h, hit) = self.engine.forward_step1_with_prefix_cache_and_hook(
                        digest,
                        p_ids,
                        s_ids,
                        &[tool_positions],
                        Some(&[0]),
                        mhook,
                    )?;
                    ctx_feats.insert("kv_cache_hit".into(), json!(hit));
                    Ok((s, if use_single_pass { Some(h) } else { None }))
                } else if use_single_pass {
                    self.engine
                        .forward_step1_with_hidden_and_hook(
                            &[ids1.clone()],
                            &[attn1],
                            &[tool_positions],
                            Some(&[0]),
                            mhook,
                        )
                        .map(|(s, h)| (s, Some(h)))
                } else {
                    self.engine
                        .forward_step1_with_hook(
                            &[ids1.clone()],
                            &[attn1],
                            &[tool_positions],
                            Some(&[0]),
                            mhook,
                        )
                        .map(|s| (s, None))
                }
            },
        ) {
            Ok(s) => s,
            Err(e) => {
                return LeanResolveResult::error(format!("step1_error: {e}"), elapsed_ms(t0));
            }
        };

        let temp = opts.temperature.unwrap_or(1.0).max(1e-6);
        let scaled: Vec<f64> = step1.tool_logits[0]
            .iter()
            .map(|&x| (x as f64) / temp)
            .collect();
        let probs = softmax(&scaled);
        let mut tool_scores: Vec<(String, f64)> = req
            .tools
            .iter()
            .zip(probs.into_iter())
            .map(|(t, p)| (t.name.clone(), p))
            .collect();
        tool_scores.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let (winner_name, winner_p) = tool_scores[0].clone();
        let winner = req
            .tools
            .iter()
            .find(|t| t.name == winner_name)
            .unwrap_or(&req.tools[0]);

        let tool_scores_map: serde_json::Map<String, Value> = tool_scores
            .iter()
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();

        // Short-circuit 3 (§6.4): 0-parameter tool needs no Step 2,
        // routed through finalize_empty_cands to preserve `min_joint_margin`.
        if winner.parameters.is_empty() {
            let mut res = self.finalize_empty_cands(
                winner,
                &[],
                ctx_feats,
                pre_ms,
                0.0,
                opts,
            );
            res.latency_ms = pre_ms + step1.enc_ms + step1.heads_ms;
            if let Some(call) = res.calls.first_mut() {
                call.tool_prob = winner_p;
            }
            res.features.insert("resolve_mode".into(), json!(mode_str));
            res.features.insert("tool_scores".into(), Value::Object(tool_scores_map));
            res.features.insert("enc_ms".into(), json!(step1.enc_ms));
            res.features.insert("heads_ms".into(), json!(step1.heads_ms));
            res.features.insert("winner_prob".into(), json!(winner_p));
            return res;
        }

        // Short-circuit 4 (§6.4, opt-in Router+Schema optimization, default false).
        if opts.skip_step2_if_complex && winner.is_complex_schema() {
            let mut res = LeanResolveResult {
                hit: false,
                status: "abstain".to_string(),
                tool_name: Some(winner.name.clone()),
                payload: None,
                payload_partial: HashMap::new(),
                missing_required: winner
                    .parameters
                    .iter()
                    .filter(|p| p.required)
                    .map(|p| p.name.clone())
                    .collect(),
                missing_optional: winner
                    .parameters
                    .iter()
                    .filter(|p| !p.required)
                    .map(|p| p.name.clone())
                    .collect(),
                joint_margin: 0.0,
                accept_score: 0.0,
                confidence: 0.0,
                latency_ms: pre_ms + step1.enc_ms + step1.heads_ms,
                calls: Vec::new(),
                parameters: HashMap::new(),
                abstain_reason: Some("complex_schema".to_string()),
                error_reason: Some("complex_schema".to_string()),
                features: HashMap::new(),
            };
            res.features.extend(ctx_feats);
            res.features.insert("resolve_mode".into(), json!(mode_str));
            res.features.insert("tool_scores".into(), Value::Object(tool_scores_map));
            res.features.insert("pre_ms".into(), json!(pre_ms));
            res.features.insert("enc_ms".into(), json!(step1.enc_ms));
            res.features.insert("heads_ms".into(), json!(step1.heads_ms));
            res.features.insert("winner_prob".into(), json!(winner_p));
            return res;
        }

        // Admit up to max_calls matching R0.4.
        let max_calls = opts.max_calls.max(1);
        let mut admitted: Vec<(String, f64)> = vec![(winner_name, winner_p)];
        for (name, p) in tool_scores.iter().skip(1) {
            if admitted.len() >= max_calls {
                break;
            }
            if *p < opts.call_min_prob || *p < winner_p * opts.call_min_prob_ratio {
                break;
            }
            admitted.push((name.clone(), *p));
        }

        // Step 2 (T=1 focus) for every admitted call. All renders/masks are
        // prepared first, then the encodings share one length-bucketed batched
        // forward instead of paying one backbone pass per call.
        let pairs: Vec<(&ToolDefinition, f64)> = admitted
            .iter()
            .filter_map(|(name, p)| {
                req.tools
                    .iter()
                    .find(|t| &t.name == name)
                    .map(|s| (s, *p))
            })
            .collect();
        let schemas_ref: Vec<&ToolDefinition> = pairs.iter().map(|(s, _)| *s).collect();
        let parts: Vec<LeanResolveResult> = if let Some(ref h) = hidden_opt {
            schemas_ref
                .iter()
                .map(|&schema_i| {
                    match self.prepare_focused_from_rendered_with_hook(
                        schema_i,
                        &output1,
                        ids1.clone(),
                        &per_tok1,
                        &off1,
                        sel_recent.len(),
                        HashMap::new(),
                        0.0,
                        t0,
                        opts,
                        phook,
                    ) {
                        PrepOutcome::Done(r) => r,
                        PrepOutcome::Ready(prep) => {
                            match self.engine.forward_pointer_from_hidden_with_hook(
                                h,
                                &[prep.param_pos.clone()],
                                &[prep.starts_mat.clone()],
                                &[prep.ends_mat.clone()],
                                mhook,
                            ) {
                                Ok((mut logits_rows, heads_ms)) => {
                                    let row_logits = logits_rows.pop().unwrap_or_default();
                                    self.finish_focused_with_hook(
                                        schema_i,
                                        &prep,
                                        &row_logits,
                                        0.0,
                                        heads_ms,
                                        opts,
                                        phook,
                                    )
                                }
                                Err(e) => prep.done_result(format!("step2_error: {e}")),
                            }
                        }
                    }
                })
                .collect()
        } else {
            self.resolve_many_focused_with_hooks(
                &schemas_ref,
                &req.utterance,
                &sel_recent,
                req.now.as_deref(),
                opts,
                phook,
                mhook,
            )
        };

        let mut calls: Vec<LeanCallResult> = Vec::new();
        let mut first_res: Option<LeanResolveResult> = None;
        for (ci, ((_, p), part)) in pairs.iter().zip(parts.into_iter()).enumerate() {
            calls.push(LeanCallResult {
                call_index: ci,
                tool_name: part.tool_name.clone(),
                payload: part.payload.clone().unwrap_or_default(),
                status: part.status.clone(),
                hit: part.hit,
                confidence: part.confidence,
                joint_margin: part.joint_margin,
                tool_prob: *p,
                missing_required: part.missing_required.clone(),
            });
            if first_res.is_none() {
                first_res = Some(part);
            }
        }

        let mut res = first_res.unwrap_or_else(|| {
            self.resolve_focused(winner, &req.utterance, &sel_recent, req.now.as_deref(), opts)
        });
        let step2_pre = res
            .features
            .get("pre_ms")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let step2_enc = res
            .features
            .get("enc_ms")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let step2_heads = res
            .features
            .get("heads_ms")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        res.latency_ms += pre_ms + step1.enc_ms + step1.heads_ms;
        res.features.extend(ctx_feats);
        res.features.insert("resolve_mode".into(), json!(mode_str));
        res.features.insert("step1_pre_ms".into(), json!(pre_ms));
        res.features.insert("step1_enc_ms".into(), json!(step1.enc_ms));
        res.features.insert("step1_heads_ms".into(), json!(step1.heads_ms));
        res.features.insert("step2_pre_ms".into(), json!(step2_pre));
        res.features.insert("step2_enc_ms".into(), json!(step2_enc));
        res.features.insert("step2_heads_ms".into(), json!(step2_heads));
        res.features.insert("pre_ms".into(), json!(pre_ms + step2_pre));
        res.features.insert("enc_ms".into(), json!(step1.enc_ms + step2_enc));
        res.features.insert("heads_ms".into(), json!(step1.heads_ms + step2_heads));
        res.features.insert("stage_sum_ms".into(), json!(res.latency_ms));
        res.features.insert("tool_scores".into(), Value::Object(tool_scores_map));
        res.features.insert("winner_prob".into(), json!(winner_p));
        res.features.insert("n_calls".into(), json!(calls.len()));
        res.calls = calls;
        res
    }

    /// Batched two-step resolution across multiple requests.
    ///
    /// Mirrors Python's `LeanResolver.resolve_candidates_batch`:
    /// - Phase 1: prepares all multi-tool (`tools.len() >= 2`) Step-1 inputs,
    ///   length-sorts and packs them into `max_tokens_per_batch` buckets, and
    ///   runs one `forward_step1_ragged` per bucket.
    /// - Phase 2: prepares all single-tool requests plus all admitted calls from
    ///   Phase 1, length-sorts and packs them into `max_tokens_per_batch`
    ///   buckets, and runs one `forward_step2_ragged` per bucket.
    /// - Phase 3: decodes and merges per-request results in input order.
    pub fn resolve_batch(&self, requests: &[ResolveRequest]) -> Vec<LeanResolveResult> {
        let mut ph = NoopPipelineHook;
        let mut mh = NoopHook;
        self.resolve_batch_with_hooks(requests, &mut ph, &mut mh)
    }

    pub fn resolve_batch_with_hooks<PH: PipelineHook, MH: ModelHook>(
        &self,
        requests: &[ResolveRequest],
        phook: &mut PH,
        mhook: &mut MH,
    ) -> Vec<LeanResolveResult> {
        if requests.is_empty() {
            return Vec::new();
        }
        if requests.len() == 1 {
            return vec![self.resolve_with_hooks(&requests[0], phook, mhook)];
        }

        let rc = &self.engine.resolve_config;
        let max_seq_len = rc.max_seq_len;
        let max_tokens = rc.max_tokens_per_batch.max(1);
        let pad_id = rc.pad_token_id;

        let mut results: Vec<Option<LeanResolveResult>> = (0..requests.len()).map(|_| None).collect();
        let mut single_indices: Vec<usize> = Vec::new();
        let mut multi_indices: Vec<usize> = Vec::new();

        for (idx, req) in requests.iter().enumerate() {
            let (mode_str, use_single_pass) = self.effective_resolve_mode(&req.options);
            if req.tools.is_empty() {
                let mut r = LeanResolveResult::abstain("no_candidates", 0.0);
                r.features.insert("n_candidates".into(), json!(0));
                r.features.insert("empty_candidates".into(), json!(true));
                r.features.insert("resolve_mode".into(), json!(mode_str));
                results[idx] = Some(r);
            } else if req.tools.len() == 1 {
                single_indices.push(idx);
            } else if use_single_pass {
                results[idx] = Some(self.resolve_with_hooks(req, phook, mhook));
            } else {
                multi_indices.push(idx);
            }
        }

        // ---------------- Phase 1: Batched Step 1 (multi-tool requests) ----------------
        struct PreparedStep1 {
            req_idx: usize,
            ids: Vec<u32>,
            tool_positions: Vec<i64>,
            sel_recent: Vec<crate::schema::RecentRow>,
            ctx_feats: HashMap<String, Value>,
            pre_ms: f64,
            t0: Instant,
        }

        struct Step1Meta {
            sel_recent: Vec<crate::schema::RecentRow>,
            ctx_feats: HashMap<String, Value>,
            pre_ms: f64,
            enc_ms: f64,
            heads_ms: f64,
            tool_scores_map: serde_json::Map<String, Value>,
            winner_p: f64,
            admitted: Vec<(String, f64)>,
        }

        let mut s1_preps: Vec<PreparedStep1> = Vec::with_capacity(multi_indices.len());
        for &idx in &multi_indices {
            let req = &requests[idx];
            let t0 = Instant::now();
            let eff_budget = residual_context_budget(
                &req.tools,
                &req.utterance,
                req.now.as_deref(),
                max_seq_len,
                rc.context_budget_tokens,
                Some(&self.tokenizer),
            );
            let (sel_recent, mut ctx_feats) = select_recent_context(
                &req.recent_context,
                &req.tools,
                rc.k_recent,
                eff_budget,
                Some(&self.tokenizer),
                12,
            );
            let (now_date, now_fallback) = parse_date(req.now.as_deref());
            if now_fallback {
                ctx_feats.insert("now_fallback".into(), json!(true));
                tracing::warn!(
                    now = ?req.now,
                    "failed to parse `now`; relative dates resolved against the fallback epoch"
                );
            }
            let output1 = match build_input_multi(&req.tools, &req.utterance, &sel_recent, now_date) {
                Ok(o) => o,
                Err(e) => {
                    let mut r = LeanResolveResult::abstain(format!("sanitize: {e}"), elapsed_ms(t0));
                    r.features.extend(ctx_feats);
                    results[idx] = Some(r);
                    continue;
                }
            };
            let (ids1, per_tok1, _off1) =
                match self.tokenizer.tokenize_legend(&output1, Some(max_seq_len)) {
                    Ok(t) => t,
                    Err(e) => {
                        let is_ov = e.reason.starts_with("overflow");
                        let reason = if is_ov {
                            format!("context_overflow: {e}")
                        } else {
                            format!("sanitize: {e}")
                        };
                        let mut r = LeanResolveResult::abstain(reason, elapsed_ms(t0));
                        ctx_feats.insert("context_overflow_seq".into(), json!(is_ov));
                        r.features.extend(ctx_feats);
                        results[idx] = Some(r);
                        continue;
                    }
                };
            let tool_positions: Vec<i64> = per_tok1
                .iter()
                .enumerate()
                .filter_map(|(i, e)| {
                    e.and_then(|ent| {
                        if ent.kind == "bridge_text" && ent.tool.is_some() {
                            Some(i as i64)
                        } else {
                            None
                        }
                    })
                })
                .collect();
            if tool_positions.is_empty() {
                let mut r =
                    LeanResolveResult::abstain("no_tool_scores:no_tool_anchors", elapsed_ms(t0));
                ctx_feats.insert("n_tool_anchors".into(), json!(0));
                ctx_feats.insert("no_tool_anchors".into(), json!(true));
                r.features.extend(ctx_feats);
                results[idx] = Some(r);
                continue;
            }
            let pre_ms = elapsed_ms(t0);
            s1_preps.push(PreparedStep1 {
                req_idx: idx,
                ids: ids1,
                tool_positions,
                sel_recent,
                ctx_feats,
                pre_ms,
                t0,
            });
        }

        s1_preps.sort_by_key(|p| p.ids.len());

        let mut s1_meta: HashMap<usize, Step1Meta> = HashMap::new();
        let mut s2_jobs: Vec<(usize, usize, usize, f64)> = Vec::new(); // (req_idx, call_idx, tool_idx, prob)

        for &idx in &single_indices {
            s2_jobs.push((idx, 0, 0, 1.0));
        }

        let mut start = 0usize;
        while start < s1_preps.len() {
            let mut end = start;
            let mut bucket_len = 0usize;
            while end < s1_preps.len() {
                let cand_len = bucket_len.max(s1_preps[end].ids.len());
                let rows = end - start + 1;
                if end > start && cand_len * rows > max_tokens {
                    break;
                }
                bucket_len = cand_len;
                end += 1;
            }

            let rows: Vec<Step1Row> = s1_preps[start..end]
                .iter()
                .map(|p| Step1Row {
                    input_ids: p.ids.clone(),
                    tool_positions: p.tool_positions.clone(),
                    cls_position: 0,
                })
                .collect();

            match trace_stage(
                phook,
                PipelineStage::Step1Infer,
                rows.len(),
                || self.engine.forward_step1_ragged_with_hook(&rows, pad_id, mhook),
            ) {
                Ok((logits_rows, enc_ms, heads_ms)) => {
                    for (offset, row_logits) in logits_rows.into_iter().enumerate() {
                        let prep = &s1_preps[start + offset];
                        let req = &requests[prep.req_idx];
                        let opts = &req.options;
                        let temp = opts.temperature.unwrap_or(1.0).max(1e-6);
                        let scaled: Vec<f64> =
                            row_logits.iter().map(|&x| (x as f64) / temp).collect();
                        let probs = softmax(&scaled);
                        let mut tool_scores: Vec<(String, f64)> = req
                            .tools
                            .iter()
                            .zip(probs.into_iter())
                            .map(|(t, p)| (t.name.clone(), p))
                            .collect();
                        tool_scores.sort_by(|a, b| {
                            b.1.partial_cmp(&a.1)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| a.0.cmp(&b.0))
                        });

                        let (winner_name, winner_p) = tool_scores[0].clone();
                        let winner = req
                            .tools
                            .iter()
                            .find(|t| t.name == winner_name)
                            .unwrap_or(&req.tools[0]);
                        let tool_scores_map: serde_json::Map<String, Value> = tool_scores
                            .iter()
                            .map(|(k, v)| (k.clone(), json!(v)))
                            .collect();

                        if winner.parameters.is_empty() {
                            let mut res = self.finalize_empty_cands(
                                winner,
                                &[],
                                prep.ctx_feats.clone(),
                                prep.pre_ms,
                                0.0,
                                opts,
                            );
                            res.latency_ms = prep.pre_ms + enc_ms + heads_ms;
                            if let Some(call) = res.calls.first_mut() {
                                call.tool_prob = winner_p;
                            }
                            res.features.insert("resolve_mode".into(), json!("two_step"));
                            res.features
                                .insert("tool_scores".into(), Value::Object(tool_scores_map));
                            res.features.insert("enc_ms".into(), json!(enc_ms));
                            res.features.insert("heads_ms".into(), json!(heads_ms));
                            res.features.insert("stage_sum_ms".into(), json!(res.latency_ms));
                            res.features.insert("winner_prob".into(), json!(winner_p));
                            results[prep.req_idx] = Some(res);
                            continue;
                        }

                        if opts.skip_step2_if_complex && winner.is_complex_schema() {
                            let mut res = LeanResolveResult {
                                hit: false,
                                status: "abstain".to_string(),
                                tool_name: Some(winner.name.clone()),
                                payload: None,
                                payload_partial: HashMap::new(),
                                missing_required: winner
                                    .parameters
                                    .iter()
                                    .filter(|p| p.required)
                                    .map(|p| p.name.clone())
                                    .collect(),
                                missing_optional: winner
                                    .parameters
                                    .iter()
                                    .filter(|p| !p.required)
                                    .map(|p| p.name.clone())
                                    .collect(),
                                joint_margin: 0.0,
                                accept_score: 0.0,
                                confidence: 0.0,
                                latency_ms: prep.pre_ms + enc_ms + heads_ms,
                                calls: Vec::new(),
                                parameters: HashMap::new(),
                                abstain_reason: Some("complex_schema".to_string()),
                                error_reason: Some("complex_schema".to_string()),
                                features: HashMap::new(),
                            };
                            res.features.extend(prep.ctx_feats.clone());
                            res.features.insert("resolve_mode".into(), json!("two_step"));
                            res.features
                                .insert("tool_scores".into(), Value::Object(tool_scores_map));
                            res.features.insert("pre_ms".into(), json!(prep.pre_ms));
                            res.features.insert("enc_ms".into(), json!(enc_ms));
                            res.features.insert("heads_ms".into(), json!(heads_ms));
                            res.features.insert("stage_sum_ms".into(), json!(res.latency_ms));
                            res.features.insert("winner_prob".into(), json!(winner_p));
                            results[prep.req_idx] = Some(res);
                            continue;
                        }

                        let max_calls = opts.max_calls.max(1);
                        let mut admitted: Vec<(String, f64)> = vec![(winner_name, winner_p)];
                        for (name, p) in tool_scores.iter().skip(1) {
                            if admitted.len() >= max_calls {
                                break;
                            }
                            if *p < opts.call_min_prob
                                || *p < winner_p * opts.call_min_prob_ratio
                            {
                                break;
                            }
                            admitted.push((name.clone(), *p));
                        }

                        for (ci, (name, p)) in admitted.iter().enumerate() {
                            if let Some(ti) = req.tools.iter().position(|t| &t.name == name) {
                                s2_jobs.push((prep.req_idx, ci, ti, *p));
                            }
                        }

                        s1_meta.insert(
                            prep.req_idx,
                            Step1Meta {
                                sel_recent: prep.sel_recent.clone(),
                                ctx_feats: prep.ctx_feats.clone(),
                                pre_ms: prep.pre_ms,
                                enc_ms,
                                heads_ms,
                                tool_scores_map,
                                winner_p,
                                admitted,
                            },
                        );
                    }
                }
                Err(e) => {
                    let reason = format!("step1_error: {e}");
                    for prep in &s1_preps[start..end] {
                        results[prep.req_idx] =
                            Some(LeanResolveResult::error(reason.clone(), elapsed_ms(prep.t0)));
                    }
                }
            }
            start = end;
        }

        // ---------------- Phase 2: Batched Step 2 (single-tool + admitted calls) ----------------
        struct PreparedStep2Job {
            req_idx: usize,
            call_idx: usize,
            tool_idx: usize,
            prep: PreparedFocused,
        }

        let mut s2_results: HashMap<(usize, usize), LeanResolveResult> = HashMap::new();
        let mut s2_preps: Vec<PreparedStep2Job> = Vec::with_capacity(s2_jobs.len());

        for &(req_idx, call_idx, tool_idx, _prob) in &s2_jobs {
            let req = &requests[req_idx];
            let schema = &req.tools[tool_idx];
            let recent_slice = s1_meta
                .get(&req_idx)
                .map(|m| m.sel_recent.as_slice())
                .unwrap_or(req.recent_context.as_slice());
            match self.prepare_focused_with_hook(
                schema,
                &req.utterance,
                recent_slice,
                req.now.as_deref(),
                &req.options,
                phook,
            ) {
                PrepOutcome::Ready(prep) => s2_preps.push(PreparedStep2Job {
                    req_idx,
                    call_idx,
                    tool_idx,
                    prep,
                }),
                PrepOutcome::Done(res) => {
                    s2_results.insert((req_idx, call_idx), res);
                }
            }
        }

        s2_preps.sort_by_key(|j| j.prep.seq_len());

        let mut start = 0usize;
        while start < s2_preps.len() {
            let mut end = start;
            let mut bucket_len = 0usize;
            while end < s2_preps.len() {
                let cand_len = bucket_len.max(s2_preps[end].prep.seq_len());
                let rows = end - start + 1;
                if end > start && cand_len * rows > max_tokens {
                    break;
                }
                bucket_len = cand_len;
                end += 1;
            }

            let rows: Vec<Step2Row> = s2_preps[start..end]
                .iter()
                .map(|j| Step2Row {
                    input_ids: j.prep.ids.clone(),
                    param_positions: j.prep.param_pos.clone(),
                    cand_starts: j.prep.starts_mat.clone(),
                    cand_ends: j.prep.ends_mat.clone(),
                })
                .collect();

            match trace_stage(
                phook,
                PipelineStage::Step2Infer,
                rows.len(),
                || self.engine.forward_step2_ragged_with_hook(&rows, pad_id, mhook),
            ) {
                Ok((logits_rows, enc_ms, heads_ms)) => {
                    for (offset, row_logits) in logits_rows.into_iter().enumerate() {
                        let job = &s2_preps[start + offset];
                        let req = &requests[job.req_idx];
                        let res = self.finish_focused_with_hook(
                            &req.tools[job.tool_idx],
                            &job.prep,
                            &row_logits,
                            enc_ms,
                            heads_ms,
                            &req.options,
                            phook,
                        );
                        s2_results.insert((job.req_idx, job.call_idx), res);
                    }
                }
                Err(e) => {
                    let reason = format!("step2_error: {e}");
                    for job in &s2_preps[start..end] {
                        s2_results.insert(
                            (job.req_idx, job.call_idx),
                            job.prep.done_result(reason.clone()),
                        );
                    }
                }
            }
            start = end;
        }

        // ---------------- Phase 3: Merge per-request results ----------------
        for &idx in &single_indices {
            if let Some(mut res) = s2_results.remove(&(idx, 0)) {
                let (mode_str, _) = self.effective_resolve_mode(&requests[idx].options);
                res.features.insert("resolve_mode".into(), json!(mode_str));
                results[idx] = Some(res);
            }
        }

        for (req_idx, meta) in s1_meta {
            let mut calls: Vec<LeanCallResult> = Vec::new();
            let mut first_res: Option<LeanResolveResult> = None;
            for (ci, (_name, p)) in meta.admitted.iter().enumerate() {
                if let Some(part) = s2_results.remove(&(req_idx, ci)) {
                    calls.push(LeanCallResult {
                        call_index: ci,
                        tool_name: part.tool_name.clone(),
                        payload: part.payload.clone().unwrap_or_default(),
                        status: part.status.clone(),
                        hit: part.hit,
                        confidence: part.confidence,
                        joint_margin: part.joint_margin,
                        tool_prob: *p,
                        missing_required: part.missing_required.clone(),
                    });
                    if first_res.is_none() {
                        first_res = Some(part);
                    }
                }
            }
            if let Some(mut res) = first_res {
                let step2_pre = res
                    .features
                    .get("pre_ms")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let step2_enc = res
                    .features
                    .get("enc_ms")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let step2_heads = res
                    .features
                    .get("heads_ms")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                res.latency_ms += meta.pre_ms + meta.enc_ms + meta.heads_ms;
                res.features.extend(meta.ctx_feats);
                res.features.insert("resolve_mode".into(), json!("two_step"));
                res.features.insert("step1_pre_ms".into(), json!(meta.pre_ms));
                res.features.insert("step1_enc_ms".into(), json!(meta.enc_ms));
                res.features
                    .insert("step1_heads_ms".into(), json!(meta.heads_ms));
                res.features.insert("step2_pre_ms".into(), json!(step2_pre));
                res.features.insert("step2_enc_ms".into(), json!(step2_enc));
                res.features
                    .insert("step2_heads_ms".into(), json!(step2_heads));
                res.features
                    .insert("pre_ms".into(), json!(meta.pre_ms + step2_pre));
                res.features
                    .insert("enc_ms".into(), json!(meta.enc_ms + step2_enc));
                res.features
                    .insert("heads_ms".into(), json!(meta.heads_ms + step2_heads));
                res.features
                    .insert("stage_sum_ms".into(), json!(res.latency_ms));
                res.features
                    .insert("tool_scores".into(), Value::Object(meta.tool_scores_map));
                res.features.insert("winner_prob".into(), json!(meta.winner_p));
                res.features.insert("n_calls".into(), json!(calls.len()));
                res.calls = calls;
                results[req_idx] = Some(res);
            }
        }

        results
            .into_iter()
            .map(|r| r.unwrap_or_else(|| LeanResolveResult::abstain("unprepared_row", 0.0)))
            .collect()
    }

    pub fn resolve_focused(
        &self,
        schema: &ToolDefinition,
        utterance: &str,
        recent_context: &[crate::schema::RecentRow],
        now: Option<&str>,
        opts: &ResolveOptions,
    ) -> LeanResolveResult {
        let mut ph = NoopPipelineHook;
        let mut mh = NoopHook;
        self.resolve_focused_with_hooks(
            schema,
            utterance,
            recent_context,
            now,
            opts,
            &mut ph,
            &mut mh,
        )
    }

    pub fn resolve_focused_with_hooks<PH: PipelineHook, MH: ModelHook>(
        &self,
        schema: &ToolDefinition,
        utterance: &str,
        recent_context: &[crate::schema::RecentRow],
        now: Option<&str>,
        opts: &ResolveOptions,
        phook: &mut PH,
        mhook: &mut MH,
    ) -> LeanResolveResult {
        let prep = match self.prepare_focused_with_hook(
            schema,
            utterance,
            recent_context,
            now,
            opts,
            phook,
        ) {
            PrepOutcome::Ready(p) => p,
            PrepOutcome::Done(r) => return r,
        };
        let attn = vec![1u32; prep.ids.len()];
        let step2 = match trace_stage(
            phook,
            PipelineStage::Step2Infer,
            prep.ids.len(),
            || {
                self.engine.forward_step2_with_hook(
                    std::slice::from_ref(&prep.ids),
                    std::slice::from_ref(&attn),
                    std::slice::from_ref(&prep.param_pos),
                    std::slice::from_ref(&prep.starts_mat),
                    std::slice::from_ref(&prep.ends_mat),
                    mhook,
                )
            },
        ) {
            Ok(s) => s,
            Err(e) => return prep.done_result(format!("step2_error: {e}")),
        };
        self.finish_focused_with_hook(
            schema,
            &prep,
            &step2.span_logits[0],
            step2.enc_ms,
            step2.heads_ms,
            opts,
            phook,
        )
    }

    pub fn resolve_many_focused(
        &self,
        schemas: &[&ToolDefinition],
        utterance: &str,
        recent_context: &[crate::schema::RecentRow],
        now: Option<&str>,
        opts: &ResolveOptions,
    ) -> Vec<LeanResolveResult> {
        let mut ph = NoopPipelineHook;
        let mut mh = NoopHook;
        self.resolve_many_focused_with_hooks(
            schemas,
            utterance,
            recent_context,
            now,
            opts,
            &mut ph,
            &mut mh,
        )
    }

    pub fn resolve_many_focused_with_hooks<PH: PipelineHook, MH: ModelHook>(
        &self,
        schemas: &[&ToolDefinition],
        utterance: &str,
        recent_context: &[crate::schema::RecentRow],
        now: Option<&str>,
        opts: &ResolveOptions,
        phook: &mut PH,
        mhook: &mut MH,
    ) -> Vec<LeanResolveResult> {
        if schemas.is_empty() {
            return Vec::new();
        }
        let rc = &self.engine.resolve_config;
        let mut out: Vec<Option<LeanResolveResult>> = (0..schemas.len()).map(|_| None).collect();

        // Phase 1 — CPU prep for every call (render, tokenize, masks).
        let mut preps: Vec<(usize, PreparedFocused)> = Vec::new();
        for (i, schema) in schemas.iter().enumerate() {
            match self.prepare_focused_with_hook(schema, utterance, recent_context, now, opts, phook)
            {
                PrepOutcome::Ready(p) => preps.push((i, p)),
                PrepOutcome::Done(r) => out[i] = Some(r),
            }
        }
        if preps.is_empty() {
            return out.into_iter().map(|r| r.unwrap_or_else(|| {
                LeanResolveResult::abstain("no_prepared_rows", 0.0)
            })).collect();
        }

        // Phase 2 — length-sort so similar lengths share a bucket (cheaper
        // padding), then run one padded forward per bucket.
        preps.sort_by_key(|(_, p)| p.seq_len());
        let max_tokens = rc.max_tokens_per_batch.max(1);
        let pad_id = rc.pad_token_id;

        let mut start = 0usize;
        while start < preps.len() {
            let mut end = start;
            let mut bucket_len = 0usize;
            while end < preps.len() {
                let candidate_len = bucket_len.max(preps[end].1.seq_len());
                let rows = end - start + 1;
                if end > start && candidate_len * rows > max_tokens {
                    break;
                }
                bucket_len = candidate_len;
                end += 1;
            }

            let rows: Vec<Step2Row> = preps[start..end]
                .iter()
                .map(|(_, p)| Step2Row {
                    input_ids: p.ids.clone(),
                    param_positions: p.param_pos.clone(),
                    cand_starts: p.starts_mat.clone(),
                    cand_ends: p.ends_mat.clone(),
                })
                .collect();

            match trace_stage(
                phook,
                PipelineStage::Step2Infer,
                rows.len(),
                || self.engine.forward_step2_ragged_with_hook(&rows, pad_id, mhook),
            ) {
                Ok((logits_rows, enc_ms, heads_ms)) => {
                    for (offset, row_logits) in logits_rows.into_iter().enumerate() {
                        let (orig, prep) = &preps[start + offset];
                        let res = self.finish_focused_with_hook(
                            schemas[*orig],
                            prep,
                            &row_logits,
                            enc_ms,
                            heads_ms,
                            opts,
                            phook,
                        );
                        out[*orig] = Some(res);
                    }
                }
                Err(e) => {
                    let reason = format!("step2_error: {e}");
                    for (orig, prep) in preps[start..end].iter() {
                        out[*orig] = Some(prep.done_result(reason.clone()));
                    }
                }
            }
            start = end;
        }

        out.into_iter()
            .map(|r| r.unwrap_or_else(|| LeanResolveResult::abstain("unprepared_row", 0.0)))
            .collect()
    }

    /// Renders, tokenizes, builds candidate masks and lays out the Step-2
    /// tensors for one focused call. Any early-exit condition (sanitize error,
    /// no anchors, no candidates) is returned as `PrepOutcome::Done` so callers
    /// can keep a single control flow.
    fn prepare_focused_with_hook<PH: PipelineHook>(
        &self,
        schema: &ToolDefinition,
        utterance: &str,
        recent_context: &[crate::schema::RecentRow],
        now: Option<&str>,
        opts: &ResolveOptions,
        phook: &mut PH,
    ) -> PrepOutcome {
        let rc = &self.engine.resolve_config;
        let t0 = Instant::now();
        let max_seq_len = rc.max_seq_len;
        let (sel_recent, mut ctx_feats) = trace_stage(
            phook,
            PipelineStage::ContextSelect,
            recent_context.len(),
            || {
                let eff_budget = residual_context_budget(
                    std::slice::from_ref(schema),
                    utterance,
                    now,
                    max_seq_len,
                    rc.context_budget_tokens,
                    Some(&self.tokenizer),
                );
                select_recent_context(
                    recent_context,
                    std::slice::from_ref(schema),
                    rc.k_recent,
                    eff_budget,
                    Some(&self.tokenizer),
                    12,
                )
            },
        );

        let (now_date, now_fallback) = parse_date(now);
        if now_fallback {
            ctx_feats.insert("now_fallback".into(), json!(true));
            tracing::warn!(
                now = ?now,
                "failed to parse `now`; relative dates resolved against the fallback epoch"
            );
        }
        let output = match trace_stage(
            phook,
            PipelineStage::TemplateRender,
            1,
            || build_input_multi(std::slice::from_ref(schema), utterance, &sel_recent, now_date),
        ) {
            Ok(o) => o,
            Err(e) => {
                let mut r = LeanResolveResult::abstain(format!("sanitize: {e}"), elapsed_ms(t0));
                r.tool_name = Some(schema.name.clone());
                r.features.extend(ctx_feats);
                return PrepOutcome::Done(r);
            }
        };

        let (ids, per_tok, offsets) = match trace_stage(
            phook,
            PipelineStage::Tokenize,
            output.text.len(),
            || self.tokenizer.tokenize_legend(&output, Some(max_seq_len)),
        ) {
            Ok(t) => t,
            Err(e) => {
                let mut r = LeanResolveResult::abstain(format!("sanitize: {e}"), elapsed_ms(t0));
                r.tool_name = Some(schema.name.clone());
                r.features.extend(ctx_feats);
                return PrepOutcome::Done(r);
            }
        };
        let pre_ms = elapsed_ms(t0);
        self.prepare_focused_from_rendered_with_hook(
            schema,
            &output,
            ids,
            &per_tok,
            &offsets,
            sel_recent.len(),
            ctx_feats,
            pre_ms,
            t0,
            opts,
            phook,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_focused_from_rendered_with_hook<PH: PipelineHook>(
        &self,
        schema: &ToolDefinition,
        output: &crate::template::SpanTemplateOutput,
        ids: Vec<u32>,
        per_tok: &[Option<&crate::template::Entry>],
        offsets: &[(usize, usize)],
        n_context_rows: usize,
        ctx_feats: HashMap<String, Value>,
        pre_ms: f64,
        t0: Instant,
        opts: &ResolveOptions,
        phook: &mut PH,
    ) -> PrepOutcome {
        let rc = &self.engine.resolve_config;
        let max_seq_len = rc.max_seq_len;
        let t_mask = Instant::now();
        let params = schema.parsed_params();
        let mut cand_masks: HashMap<String, Vec<Candidate>> = HashMap::new();
        trace_stage(phook, PipelineStage::MaskBuild, params.len(), || {
            let builder = CandidateMaskBuilder::new(
                Some(max_seq_len),
                rc.max_span_width,
                &opts.candidate_pack_fill,
            );
            for p in &params {
                let cands = builder.build_param_masks(
                    p,
                    &output.entries,
                    offsets,
                    &output.text,
                    &output.char_index,
                    rc.max_cands,
                );
                cand_masks.insert(p.name.clone(), cands);
            }
        });
        let mask_ms = elapsed_ms(t_mask);

        if phook.is_enabled() {
            let total_cands: usize = cand_masks.values().map(|v| v.len()).sum();
            phook.on_counters(&PipelineCounters {
                n_cands: total_cands,
                n_context_rows,
                seq_len_step2: ids.len(),
                ..Default::default()
            });
        }

        // Zero-param tool shortcut: shares empty-candidate gating so `min_joint_margin` matches Python.
        if params.is_empty() {
            return PrepOutcome::Done(self.finalize_empty_cands(
                schema, &params, ctx_feats, pre_ms, mask_ms, opts,
            ));
        }

        let anchors: Vec<(String, i64)> = per_tok
            .iter()
            .enumerate()
            .filter_map(|(i, ent)| {
                let e = (*ent)?;
                if e.kind == "param_anchor"
                    && e.text != "<|none|>"
                    && e.tool.as_deref().map(|t| t == schema.name).unwrap_or(true)
                {
                    Some((e.text.clone(), i as i64))
                } else {
                    None
                }
            })
            .collect();

        if anchors.is_empty() {
            let mut r = LeanResolveResult::abstain("no_param_anchors", pre_ms + mask_ms);
            r.tool_name = Some(schema.name.clone());
            r.features.extend(ctx_feats);
            return PrepOutcome::Done(r);
        }

        let k = anchors.len();
        let param_pos: Vec<i64> = anchors.iter().map(|(_, p)| *p).collect();
        let max_c = anchors
            .iter()
            .map(|(n, _)| cand_masks.get(n).map(|c| c.len()).unwrap_or(0))
            .max()
            .unwrap_or(0);

        if max_c == 0 {
            return PrepOutcome::Done(self.finalize_empty_cands(
                schema, &params, ctx_feats, pre_ms, mask_ms, opts,
            ));
        }

        let mut starts_mat = vec![vec![-1i64; max_c]; k];
        let mut ends_mat = vec![vec![-1i64; max_c]; k];
        for (ki, (name, _)) in anchors.iter().enumerate() {
            if let Some(cands) = cand_masks.get(name) {
                for (ci, c) in cands.iter().enumerate() {
                    starts_mat[ki][ci] = c.tok_start as i64;
                    ends_mat[ki][ci] = c.tok_end as i64;
                }
            }
        }

        PrepOutcome::Ready(PreparedFocused {
            output: output.clone(),
            params,
            anchors,
            cand_masks,
            ids,
            param_pos,
            starts_mat,
            ends_mat,
            ctx_feats,
            pre_ms,
            mask_ms,
            t0,
            tool_name: schema.name.clone(),
        })
    }

    /// Decodes Step-2 span logits for one prepared call into a final result.
    fn finish_focused_with_hook<PH: PipelineHook>(
        &self,
        schema: &ToolDefinition,
        prep: &PreparedFocused,
        span_logits: &[Vec<f32>],
        enc_ms: f64,
        heads_ms: f64,
        opts: &ResolveOptions,
        phook: &mut PH,
    ) -> LeanResolveResult {
        let output = &prep.output;
        let params = &prep.params;
        let anchors = &prep.anchors;
        let cand_masks = &prep.cand_masks;
        let pre_ms = prep.pre_ms;
        let mask_ms = prep.mask_ms;
        let mut ctx_feats = prep.ctx_feats.clone();

        let temp = opts.temperature.unwrap_or(1.0).max(1e-6);
        let mut per_param_scores: HashMap<String, Vec<(Candidate, f64)>> = HashMap::new();
        for (ki, (name, _)) in anchors.iter().enumerate() {
            let Some(cands) = cand_masks.get(name) else {
                continue;
            };
            if cands.is_empty() {
                continue;
            }
            let logits: Vec<f64> = span_logits[ki][..cands.len()]
                .iter()
                .map(|&v| (v as f64) / temp)
                .collect();
            let probs = softmax(&logits);
            let pairs = cands.iter().cloned().zip(probs).collect();
            per_param_scores.insert(name.clone(), pairs);
        }

        let t_dec = Instant::now();
        let mut decoder = LeanJointDecoder::new(
            opts.decoder_top_k,
            !opts.prevent_param_collapse,
            opts.min_confidence,
            opts.min_posterior,
        );
        decoder.max_nodes = opts.joint_search_max_nodes;
        let param_order: Vec<String> = params.iter().map(|p| p.name.clone()).collect();
        let entity_classes: HashMap<String, String> = params
            .iter()
            .filter_map(|p| p.entity_class.as_ref().map(|ec| (p.name.clone(), ec.clone())))
            .collect();
        let (_assign, delta, chosen, n_valid) = trace_stage(
            phook,
            PipelineStage::DfsDecode,
            param_order.len(),
            || decoder.decode_detailed(&param_order, &per_param_scores, &entity_classes),
        );
        let decode_ms = elapsed_ms(t_dec);
        if phook.is_enabled() {
            phook.on_counters(&PipelineCounters {
                dfs_nodes_visited: decoder.last_nodes_visited,
                dfs_budget_hit: decoder.last_budget_exhausted,
                ..Default::default()
            });
        }

        let t_post = Instant::now();
        let t_cast_hook = if phook.is_enabled() { Some(Instant::now()) } else { None };
        let mut margins: HashMap<String, f64> = HashMap::new();
        for name in &param_order {
            let m = per_param_scores
                .get(name)
                .map(|v| {
                    let mut ps: Vec<f64> = v.iter().map(|(_, p)| *p).collect();
                    ps.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                    if ps.len() >= 2 {
                        ps[0] - ps[1]
                    } else if ps.len() == 1 {
                        ps[0]
                    } else {
                        0.0
                    }
                })
                .unwrap_or(0.0);
            margins.insert(name.clone(), m);
        }

        let mut parameters_out: HashMap<String, LeanParameterResolution> = HashMap::new();
        let mut payload: HashMap<String, Value> = HashMap::new();
        let mut payload_partial: HashMap<String, Value> = HashMap::new();
        let mut missing_required: Vec<String> = Vec::new();
        let mut missing_optional: Vec<String> = Vec::new();
        let mut cast_failures: Vec<String> = Vec::new();

        for p in params {
            let choice_opt = chosen.get(&p.name);
            let raw_ptype = p.param_type.to_ascii_lowercase();
            let is_nullable = raw_ptype.contains("null");
            let is_array = raw_ptype.contains("array");

            if choice_opt.is_some() && is_array && opts.list_decode {
                if let Some(raw_entries) = per_param_scores.get(&p.name) {
                    let elem_choices = decoder.select_list_choices(
                        raw_entries,
                        opts.list_decode_max_items,
                        opts.list_decode_rel_threshold,
                        opts.list_decode_step_ratio,
                    );
                    if !elem_choices.is_empty() && elem_choices[0].region != "null" {
                        if elem_choices.len() == 1 && is_bracket_lit(&elem_choices[0].value) {
                            if let Ok(Value::Array(arr)) =
                                self.caster.cast_choice(&elem_choices[0], p, Some(output))
                            {
                                let val = Value::Array(arr);
                                payload.insert(p.name.clone(), val.clone());
                                payload_partial.insert(p.name.clone(), val.clone());
                                parameters_out.insert(
                                    p.name.clone(),
                                    LeanParameterResolution {
                                        name: p.name.clone(),
                                        value: val,
                                        confidence: elem_choices[0].prob,
                                        margin: *margins.get(&p.name).unwrap_or(&0.0),
                                        source_type: elem_choices[0].region.clone(),
                                        char_span: elem_choices[0].span,
                                        p_abstain: 0.0,
                                    },
                                );
                                continue;
                            }
                        }
                        let elem_param = ParameterSchema {
                            name: p.name.clone(),
                            description: p.description.clone(),
                            param_type: p.items_type.clone().unwrap_or_else(|| "string".into()),
                            required: p.required,
                            enum_vals: None,
                            default: None,
                            items_type: None,
                            entity_class: None,
                        };
                        let mut items = Vec::new();
                        let mut spans = Vec::new();
                        let mut regs = Vec::new();
                        let mut confs = Vec::new();
                        let mut ok_all = true;
                        for ec in &elem_choices {
                            match self.caster.cast_choice(ec, &elem_param, Some(output)) {
                                Ok(v) if !v.is_null() => {
                                    items.push(v);
                                    if let Some(sp) = ec.span {
                                        spans.push(sp);
                                    }
                                    regs.push(ec.region.clone());
                                    confs.push(ec.prob);
                                }
                                _ => {
                                    ok_all = false;
                                    break;
                                }
                            }
                        }
                        if ok_all && !items.is_empty() {
                            let val = Value::Array(items);
                            let min_c = confs.into_iter().fold(f64::INFINITY, f64::min);
                            payload.insert(p.name.clone(), val.clone());
                            payload_partial.insert(p.name.clone(), val.clone());
                            parameters_out.insert(
                                p.name.clone(),
                                LeanParameterResolution {
                                    name: p.name.clone(),
                                    value: val,
                                    confidence: min_c,
                                    margin: *margins.get(&p.name).unwrap_or(&0.0),
                                    source_type: regs.into_iter().next().unwrap_or_else(|| "value".into()),
                                    char_span: spans.into_iter().next(),
                                    p_abstain: 0.0,
                                },
                            );
                            continue;
                        }
                    }
                }
            }

            if let Some(choice) = choice_opt {
                match self.caster.cast_choice(choice, p, Some(output)) {
                    Ok(value) => {
                        if value.is_null() {
                            if !p.required {
                                if let Some(ref def) = p.default {
                                    payload.insert(p.name.clone(), def.clone());
                                    payload_partial.insert(p.name.clone(), def.clone());
                                } else {
                                    missing_optional.push(p.name.clone());
                                }
                            } else if is_nullable {
                                payload.insert(p.name.clone(), Value::Null);
                                payload_partial.insert(p.name.clone(), Value::Null);
                            } else {
                                cast_failures.push(format!("{}:null_for_required", p.name));
                                missing_required.push(p.name.clone());
                            }
                        } else {
                            payload.insert(p.name.clone(), value.clone());
                            payload_partial.insert(p.name.clone(), value.clone());
                        }
                        parameters_out.insert(
                            p.name.clone(),
                            LeanParameterResolution {
                                name: p.name.clone(),
                                value,
                                confidence: choice.prob,
                                margin: *margins.get(&p.name).unwrap_or(&0.0),
                                source_type: choice.region.clone(),
                                char_span: choice.span,
                                p_abstain: 0.0,
                            },
                        );
                    }
                    Err(reason) => {
                        cast_failures.push(format!("{}:{reason}", p.name));
                        if p.required {
                            missing_required.push(p.name.clone());
                        } else {
                            missing_optional.push(p.name.clone());
                        }
                        parameters_out.insert(
                            p.name.clone(),
                            LeanParameterResolution {
                                name: p.name.clone(),
                                value: Value::Null,
                                confidence: 0.0,
                                margin: 0.0,
                                source_type: "cast_fail".into(),
                                char_span: None,
                                p_abstain: 0.0,
                            },
                        );
                    }
                }
            } else {
                if p.required {
                    cast_failures.push(format!("missing:{}", p.name));
                    missing_required.push(p.name.clone());
                } else if let Some(ref def) = p.default {
                    payload.insert(p.name.clone(), def.clone());
                    payload_partial.insert(p.name.clone(), def.clone());
                } else {
                    missing_optional.push(p.name.clone());
                }
                let src = if decoder.last_refusals.contains_key(&p.name) {
                    "refused"
                } else {
                    "missing"
                };
                parameters_out.insert(
                    p.name.clone(),
                    LeanParameterResolution {
                        name: p.name.clone(),
                        value: Value::Null,
                        confidence: 0.0,
                        margin: 0.0,
                        source_type: src.into(),
                        char_span: None,
                        p_abstain: 0.0,
                    },
                );
            }
        }

        let (valid, validation_reason) = self.validator.validate(&payload, schema);
        if valid {
            payload = self.validator.apply_defaults(&payload, schema);
        }
        if let Some(obj_paths) = schema.derived_object_paths() {
            payload = unflatten_args(&payload, Some(&obj_paths));
            payload_partial = unflatten_args(&payload_partial, Some(&obj_paths));
        }

        let mut is_hit = valid && missing_required.is_empty() && cast_failures.is_empty();
        let eff_margin = opts.min_joint_margin.or(self.engine.resolve_config.min_joint_margin);
        let mut margin_gated = false;
        if let Some(mjm) = eff_margin {
            if mjm > 0.0 && is_hit && delta < mjm {
                margin_gated = true;
                is_hit = false;
            }
        }

        // Pointer collapse guard (W0.2 / W2.3)
        let mut span_owners: HashMap<(usize, usize), Vec<String>> = HashMap::new();
        for (pname, pr) in &parameters_out {
            if pr.source_type == "utterance" && !pr.value.is_null() {
                if let Some(sp) = pr.char_span {
                    span_owners.entry(sp).or_default().push(pname.clone());
                }
            }
        }
        let collapsed_params: Vec<String> = span_owners
            .into_values()
            .filter(|g| g.len() >= 2)
            .flatten()
            .collect();
        let mut collapse_gated = false;
        if opts.collapse_guard && is_hit && !collapsed_params.is_empty() {
            collapse_gated = true;
            is_hit = false;
        }

        let status = if is_hit {
            "hit".to_string()
        } else if !payload_partial.is_empty() {
            "partial".to_string()
        } else {
            "abstain".to_string()
        };

        let fail_reason = if !valid {
            Some(format!(
                "schema_invalid: {}",
                validation_reason.unwrap_or_default()
            ))
        } else if !cast_failures.is_empty() {
            Some(format!("cast_failed:{}", cast_failures.join(",")))
        } else if margin_gated {
            Some(format!(
                "low_joint_margin:{delta:.4}<{:.4}",
                eff_margin.unwrap_or(0.0)
            ))
        } else if collapse_gated {
            Some(format!("pointer_collapse:{}", collapsed_params.join(",")))
        } else {
            None
        };

        let conf_vals: Vec<f64> = parameters_out
            .values()
            .filter(|pr| !pr.value.is_null())
            .map(|pr| pr.confidence)
            .collect();
        let overall_conf = if !conf_vals.is_empty() {
            conf_vals.iter().sum::<f64>() / conf_vals.len() as f64
        } else if is_hit {
            1.0
        } else {
            0.0
        };

        let post_ms = elapsed_ms(t_post);
        if let Some(t_ch) = t_cast_hook {
            phook.on_stage(StageEvent {
                stage: PipelineStage::CastValidate,
                duration_us: t_ch.elapsed().as_micros() as u64,
                detail_count: params.len(),
            });
        }
        let latency_ms = pre_ms + mask_ms + enc_ms + heads_ms + decode_ms + post_ms;

        ctx_feats.insert("pre_ms".into(), json!(pre_ms));
        ctx_feats.insert("mask_ms".into(), json!(mask_ms));
        ctx_feats.insert("enc_ms".into(), json!(enc_ms));
        ctx_feats.insert("heads_ms".into(), json!(heads_ms));
        ctx_feats.insert("decode_ms".into(), json!(decode_ms));
        ctx_feats.insert("post_ms".into(), json!(post_ms));
        ctx_feats.insert("stage_sum_ms".into(), json!(latency_ms));
        ctx_feats.insert("n_valid".into(), json!(n_valid));
        if decoder.last_budget_exhausted {
            ctx_feats.insert("joint_budget_exhausted".into(), json!(true));
            tracing::warn!(
                n_valid = n_valid,
                max_nodes = decoder.max_nodes,
                "joint search hit max_nodes; joint_margin is only a lower bound"
            );
        }
        ctx_feats.insert("n_params".into(), json!(params.len()));
        ctx_feats.insert("n_resolved".into(), json!(payload_partial.len()));
        ctx_feats.insert("margin_gated".into(), json!(margin_gated));
        ctx_feats.insert("collapse_gated".into(), json!(collapse_gated));

        let final_payload = if valid { Some(payload.clone()) } else { None };
        let call = LeanCallResult {
            call_index: 0,
            tool_name: Some(schema.name.clone()),
            payload: final_payload.clone().unwrap_or_default(),
            status: status.clone(),
            hit: is_hit,
            confidence: overall_conf,
            joint_margin: delta,
            tool_prob: 1.0,
            missing_required: missing_required.clone(),
        };

        LeanResolveResult {
            hit: is_hit,
            status,
            tool_name: Some(schema.name.clone()),
            payload: final_payload,
            payload_partial,
            missing_required,
            missing_optional,
            joint_margin: delta,
            accept_score: overall_conf,
            confidence: overall_conf,
            latency_ms,
            calls: vec![call],
            parameters: parameters_out,
            abstain_reason: fail_reason.clone(),
            error_reason: fail_reason,
            features: ctx_feats,
        }
    }

    fn finalize_empty_cands(
        &self,
        schema: &ToolDefinition,
        params: &[ParameterSchema],
        mut ctx_feats: HashMap<String, Value>,
        pre_ms: f64,
        mask_ms: f64,
        opts: &ResolveOptions,
    ) -> LeanResolveResult {
        let mut payload = HashMap::new();
        let mut payload_partial = HashMap::new();
        let mut missing_required = Vec::new();
        let mut missing_optional = Vec::new();
        for p in params {
            if p.required {
                missing_required.push(p.name.clone());
            } else if let Some(ref def) = p.default {
                payload.insert(p.name.clone(), def.clone());
                payload_partial.insert(p.name.clone(), def.clone());
            } else {
                missing_optional.push(p.name.clone());
            }
        }
        let (valid, validation_reason) = self.validator.validate(&payload, schema);
        if valid {
            payload = self.validator.apply_defaults(&payload, schema);
        }
        if let Some(obj_paths) = schema.derived_object_paths() {
            payload = unflatten_args(&payload, Some(&obj_paths));
            payload_partial = unflatten_args(&payload_partial, Some(&obj_paths));
        }

        let delta = 0.0_f64;
        let mut is_hit = valid && missing_required.is_empty();
        let eff_margin = opts.min_joint_margin.or(self.engine.resolve_config.min_joint_margin);
        let mut margin_gated = false;
        if let Some(mjm) = eff_margin {
            if mjm > 0.0 && is_hit && delta < mjm {
                margin_gated = true;
                is_hit = false;
            }
        }
        let status = if is_hit {
            "hit".to_string()
        } else if !payload_partial.is_empty() {
            "partial".to_string()
        } else {
            "abstain".to_string()
        };
        let fail_reason = if !valid {
            Some(format!(
                "schema_invalid: {}",
                validation_reason.unwrap_or_default()
            ))
        } else if margin_gated {
            Some(format!(
                "low_joint_margin:{delta:.4}<{:.4}",
                eff_margin.unwrap_or(0.0)
            ))
        } else {
            None
        };
        let overall_conf = if is_hit { 1.0 } else { 0.0 };
        ctx_feats.insert("pre_ms".into(), json!(pre_ms));
        ctx_feats.insert("mask_ms".into(), json!(mask_ms));
        ctx_feats.insert("margin_gated".into(), json!(margin_gated));
        let final_payload = if valid { Some(payload.clone()) } else { None };
        LeanResolveResult {
            hit: is_hit,
            status: status.clone(),
            tool_name: Some(schema.name.clone()),
            payload: final_payload.clone(),
            payload_partial,
            missing_required: missing_required.clone(),
            missing_optional,
            joint_margin: delta,
            accept_score: overall_conf,
            confidence: overall_conf,
            latency_ms: pre_ms + mask_ms,
            calls: vec![LeanCallResult {
                call_index: 0,
                tool_name: Some(schema.name.clone()),
                payload: final_payload.unwrap_or_default(),
                status,
                hit: is_hit,
                confidence: overall_conf,
                joint_margin: delta,
                tool_prob: 1.0,
                missing_required,
            }],
            parameters: HashMap::new(),
            abstain_reason: fail_reason.clone(),
            error_reason: fail_reason,
            features: ctx_feats,
        }
    }
}

fn elapsed_ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}
