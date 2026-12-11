use serde_json::Value;
use std::collections::HashMap;

use crate::masks::Candidate;

#[derive(Debug, Clone)]
pub struct LeanValueChoice {
    pub value: Value,
    pub prob: f64,
    pub span: Option<(usize, usize)>,
    pub region: String,
    pub entry_index: isize,
    pub entity: Option<String>,
}

impl LeanValueChoice {
    pub fn log_p(&self) -> f64 {
        self.prob.clamp(1e-12, 1.0).ln()
    }
}

pub fn groupkey(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => format!("bool:{b}"),
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                format!("num:{f:?}")
            } else {
                format!("num:{n}")
            }
        }
        Value::Array(a) => format!("seq:{a:?}"),
        Value::String(s) => format!("any:{s:?}"),
        other => format!("any:{other}"),
    }
}

fn sortkey(value: &Value) -> (String, String) {
    match value {
        Value::Null => ("null".into(), String::new()),
        Value::Bool(b) => ("bool".into(), b.to_string()),
        Value::Number(n) => (
            "num".into(),
            n.as_f64().map(|f| format!("{f:?}")).unwrap_or_else(|| n.to_string()),
        ),
        Value::Array(a) => ("seq".into(), format!("{a:?}")),
        Value::String(s) => ("any".into(), format!("{s:?}")),
        other => ("any".into(), other.to_string()),
    }
}

pub fn softmax(scores: &[f64]) -> Vec<f64> {
    if scores.is_empty() {
        return Vec::new();
    }
    let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
    let total: f64 = exps.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        vec![1.0 / scores.len() as f64; scores.len()]
    } else {
        exps.into_iter().map(|e| e / total).collect()
    }
}

pub struct LeanJointDecoder {
    pub top_k: usize,
    pub overlap_allowed: bool,
    pub free_string_overlap_allowed: bool,
    pub allow_nested: bool,
    pub normalize_scores: bool,
    pub max_nodes: usize,
    pub min_confidence: Option<f64>,
    pub min_posterior: Option<f64>,
    pub last_refusals: HashMap<String, String>,
    /// Set when the joint search hit `max_nodes`; the reported top-k may then be
    /// incomplete, so callers should treat `joint_margin` as a lower bound.
    pub last_budget_exhausted: bool,
    pub last_nodes_visited: usize,
}

impl LeanJointDecoder {
    pub fn new(
        top_k: usize,
        free_string_overlap_allowed: bool,
        min_confidence: Option<f64>,
        min_posterior: Option<f64>,
    ) -> Self {
        Self {
            top_k,
            overlap_allowed: false,
            free_string_overlap_allowed,
            allow_nested: true,
            normalize_scores: false,
            max_nodes: 50_000,
            min_confidence,
            min_posterior,
            last_refusals: HashMap::new(),
            last_budget_exhausted: false,
            last_nodes_visited: 0,
        }
    }

    fn should_refuse(&self, choices: &[LeanValueChoice]) -> Option<&'static str> {
        if choices.is_empty() {
            return None;
        }
        let best = choices[0].prob;
        if let Some(mc) = self.min_confidence {
            if best < mc {
                return Some("below_min_confidence");
            }
        }
        if let Some(mp) = self.min_posterior {
            if choices.len() > 1 && (best - choices[1].prob) < mp {
                return Some("indistinguishable_from_runner_up");
            }
        }
        None
    }

    pub fn collapse(&self, entries: &[(Candidate, f64)], k: usize) -> Vec<LeanValueChoice> {
        if entries.is_empty() {
            return Vec::new();
        }
        let probs: Vec<f64> = if self.normalize_scores {
            let raw: Vec<f64> = entries.iter().map(|(_, s)| *s).collect();
            softmax(&raw)
        } else {
            let raw: Vec<f64> = entries.iter().map(|(_, s)| s.max(0.0)).collect();
            let sum: f64 = raw.iter().sum();
            if sum > 0.0 {
                raw.into_iter().map(|p| p / sum).collect()
            } else {
                vec![1.0 / entries.len() as f64; entries.len()]
            }
        };

        struct Group {
            value: Value,
            prob: f64,
            best_score: f64,
            span: Option<(usize, usize)>,
            region: String,
            entry_index: isize,
        }

        let mut groups: HashMap<String, Group> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        for ((c, score), p) in entries.iter().zip(probs.into_iter()) {
            let gk = groupkey(&c.canon_value);
            if let Some(g) = groups.get_mut(&gk) {
                g.prob += p;
                if *score > g.best_score {
                    g.best_score = *score;
                    g.span = Some((c.char_start, c.char_end));
                    g.region = c.region.clone();
                    g.entry_index = c.entry_index;
                }
            } else {
                order.push(gk.clone());
                groups.insert(
                    gk,
                    Group {
                        value: c.canon_value.clone(),
                        prob: p,
                        best_score: *score,
                        span: Some((c.char_start, c.char_end)),
                        region: c.region.clone(),
                        entry_index: c.entry_index,
                    },
                );
            }
        }

        let mut choices: Vec<LeanValueChoice> = order
            .into_iter()
            .filter_map(|gk| groups.remove(&gk))
            .map(|g| LeanValueChoice {
                value: g.value,
                prob: g.prob,
                span: g.span,
                region: g.region,
                entry_index: g.entry_index,
                entity: None,
            })
            .collect();

        choices.sort_by(|a, b| {
            b.prob
                .partial_cmp(&a.prob)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| sortkey(&a.value).cmp(&sortkey(&b.value)))
        });
        choices.truncate(k);
        choices
    }

    pub fn decode_detailed(
        &mut self,
        param_order: &[String],
        candidate_scores_per_param: &HashMap<String, Vec<(Candidate, f64)>>,
        entity_classes: &HashMap<String, String>,
    ) -> (HashMap<String, Value>, f64, HashMap<String, LeanValueChoice>, usize) {
        self.last_refusals.clear();
        self.last_budget_exhausted = false;
        let mut per_param: HashMap<String, Vec<LeanValueChoice>> = HashMap::new();
        let mut active_names: Vec<String> = Vec::new();

        for name in param_order {
            let entries = candidate_scores_per_param
                .get(name)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            let mut choices = self.collapse(entries, self.top_k);
            let ent = entity_classes.get(name).cloned();
            for ch in &mut choices {
                ch.entity = ent.clone();
            }
            if let Some(reason) = self.should_refuse(&choices) {
                self.last_refusals.insert(name.clone(), reason.to_string());
                choices.clear();
            }
            if !choices.is_empty() {
                active_names.push(name.clone());
            }
            per_param.insert(name.clone(), choices);
        }

        if active_names.is_empty() {
            return (HashMap::new(), 0.0, HashMap::new(), 0);
        }

        // Only the best two assignments are needed (best score + runner-up for
        // `delta`); asking for two keeps the search heap tiny.
        let (ranked, n_found) = self.search(&active_names, &per_param, 2);
        if ranked.is_empty() {
            let mut assignment = HashMap::new();
            let mut chosen = HashMap::new();
            for name in &active_names {
                let top = per_param[name][0].clone();
                assignment.insert(name.clone(), top.value.clone());
                chosen.insert(name.clone(), top);
            }
            return (assignment, 0.0, chosen, 0);
        }

        let best_score = ranked[0].0;
        let second_score = if ranked.len() > 1 { ranked[1].0 } else { best_score };
        let delta = best_score - second_score;
        let mut assignment = HashMap::new();
        let mut chosen = HashMap::new();
        for (name, choice) in active_names.iter().zip(ranked[0].2.iter()) {
            assignment.insert(name.clone(), choice.value.clone());
            chosen.insert(name.clone(), choice.clone());
        }
        (assignment, delta, chosen, n_found)
    }

    /// Best-first k-best joint assignment search.
    ///
    /// Returns `(top_k, total_complete_assignments_found)`. Enumerates complete
    /// assignments in non-increasing score order and stops once `k` results are
    /// held and the frontier cannot produce a tie with the k-th best, instead
    /// of materialising the entire `∏ top_k` space. `last_budget_exhausted` is
    /// set if `max_nodes` cuts the search short.
    #[allow(clippy::type_complexity)]
    fn search(
        &mut self,
        names: &[String],
        per_param: &HashMap<String, Vec<LeanValueChoice>>,
        k: usize,
    ) -> (
        Vec<(f64, Vec<(String, String)>, Vec<LeanValueChoice>)>,
        usize,
    ) {
        // Partial assignments kept in ascending score order so `pop()` yields
        // the current best (frontier is small, so a sorted Vec beats a binary
        // heap that cannot order f64).
        let mut frontier: Vec<(f64, Vec<LeanValueChoice>)> = vec![(0.0, Vec::new())];
        let mut ranked: Vec<(f64, Vec<(String, String)>, Vec<LeanValueChoice>)> = Vec::new();
        let mut nodes = 0usize;
        let mut found = 0usize;
        let mut exhausted = false;

        while let Some((score, current)) = frontier.pop() {
            // Stop once `k` results are held and the best remaining candidate
            // (this popped `score`, since `log_p <= 0`) is strictly worse than
            // the `k`-th best; ties at `k`-th best are still drained so the
            // sortkey tiebreak matches exhaustive DFS.
            if ranked.len() >= k {
                let kth = ranked[k - 1].0;
                if score < kth {
                    break;
                }
            }
            if current.len() == names.len() {
                found += 1;
                let sk = current.iter().map(|v| sortkey(&v.value)).collect();
                ranked.push((score, sk, current));
                continue;
            }
            let name = &names[current.len()];
            let Some(choices) = per_param.get(name) else {
                continue;
            };
            for v in choices {
                nodes += 1;
                if nodes > self.max_nodes {
                    exhausted = true;
                    break;
                }
                if current.iter().any(|prev| self.conflict(v, prev)) {
                    continue;
                }
                let mut next = current.clone();
                next.push(v.clone());
                let next_score = score + v.log_p();
                // Ascending insert; equal scores keep insertion order stable.
                let pos = frontier.partition_point(|(s, _)| *s <= next_score);
                frontier.insert(pos, (next_score, next));
            }
            if exhausted {
                break;
            }
        }

        self.last_nodes_visited = nodes;
        if exhausted {
            self.last_budget_exhausted = true;
        }
        ranked.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        ranked.truncate(k);
        (ranked, found)
    }

    pub fn select_list_choices(
        &self,
        entries: &[(Candidate, f64)],
        max_items: usize,
        rel_threshold: f64,
        step_ratio: f64,
    ) -> Vec<LeanValueChoice> {
        let choices = self.collapse(entries, (2 * max_items).max(self.top_k));
        if choices.is_empty() {
            return Vec::new();
        }
        let top = choices[0].clone();
        if top.region == "null" || is_bracket_lit(&top.value) {
            return vec![top];
        }

        let mut selected = vec![top.clone()];
        let floor = (top.prob * rel_threshold).max(1.0 / (2 * max_items).max(1) as f64);
        let top_gk = groupkey(&top.value);

        for v in choices.into_iter().skip(1) {
            if selected.len() >= max_items {
                break;
            }
            if v.prob < floor {
                break;
            }
            if step_ratio > 0.0 && v.prob < selected.last().unwrap().prob * step_ratio {
                break;
            }
            if v.region == "null" || is_bracket_lit(&v.value) {
                continue;
            }
            let overlapping = selected.iter().any(|s| {
                if let (Some(vs), Some(ss)) = (v.span, s.span) {
                    v.region == s.region && vs.0 < ss.1 && ss.0 < vs.1
                } else {
                    false
                }
            });
            if !overlapping && groupkey(&v.value) != top_gk {
                selected.push(v);
            }
        }

        if selected.len() > 1 {
            selected.sort_by_key(|c| {
                let reg_rank = if c.region == "utterance" || c.region == "recent" {
                    0
                } else {
                    1
                };
                let sp = c.span.unwrap_or((0, 0));
                (reg_rank, sp.0, sp.1)
            });
        }
        selected
    }

    fn conflict(&self, v1: &LeanValueChoice, v2: &LeanValueChoice) -> bool {
        if self.overlap_allowed {
            return false;
        }
        if !matches!(v1.region.as_str(), "utterance" | "recent")
            || !matches!(v2.region.as_str(), "utterance" | "recent")
        {
            return false;
        }
        let (Some((s1, e1)), Some((s2, e2))) = (v1.span, v2.span) else {
            return false;
        };
        if !(s1 < e2 && s2 < e1) {
            return false;
        }
        if !self.free_string_overlap_allowed && (s1, e1) == (s2, e2) {
            return true;
        }
        if v1.entity != v2.entity {
            return false;
        }
        if v1.entity.is_none() {
            return !self.free_string_overlap_allowed;
        }
        if self.allow_nested && ((s1 < s2 && e2 < e1) || (s2 < s1 && e1 < e2)) {
            return false;
        }
        true
    }
}

pub fn is_bracket_lit(v: &Value) -> bool {
    if let Value::String(s) = v {
        let t = s.trim();
        t.len() >= 2 && t.starts_with('[') && t.ends_with(']')
    } else {
        false
    }
}
