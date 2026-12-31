"""Offline synthetic data engine & provenance manifest for SpanCall v6.

Implements §4 of ``docs/spec/v6_plan.html``:
- Tier-1 General Function Calling budget (~5,000 verified rows; 1,000-row pilot):
  * G1_normal_pos (~600): generic mixed-type schemas, unseen-tool style
  * G2_agentic_pos (~1,000): multi-hop chains with simulated tool outputs in recent_context
  * G3_decision_pos (~500): DecideBench-style 0-param option/intent choices
  * G4_normal_hard_neg (~1,000): irrelevance, missing required arg, near-dup sibling traps
  * G4_agentic_hard_neg (~900): premature call, stale ID, missing output field, mid-chain no-tool
  * G4_decision_hard_neg (~700): same-schema minimal-pair flips & none/other_intent boundary traps
  * dev_audit (~300): stratified across G1-G4 for human audit (never trained on)
- Deterministic auto-labeling via ``ReverseAligner`` (never trusting LLM self-report).
- Independent verifier re-solve check (distinct model family from generator & baselines).
- Extended contamination gate against all eval sets + DecideBench canary.
- Writes a dedicated ``v6_synthetic_manifest.json`` (leaves ``v5_manifest.json`` untouched).
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.request

from spancall.data.align import ReverseAligner
from spancall.data.contamination import (
    DECIDEBENCH_CANARY_GUID,
    ContaminationError,
    _sha256_file,
)
from spancall.data.schema import (
    GroundTruthCall,
    ParameterSchema,
    Split,
    Stratum,
    ToolDefinition,
    UnifiedSample,
)

PROMPT_VERSION = "v6.0-tier1-offline"

# Canonical ~5K verified Tier-1 split (and proportional 1K pilot)
V6_SYNTH_SPLIT_5K: Dict[str, int] = {
    "G1_normal_pos": 600,
    "G2_agentic_pos": 1000,
    "G3_decision_pos": 500,
    "G4_normal_hard_neg": 1000,
    "G4_agentic_hard_neg": 900,
    "G4_decision_hard_neg": 700,
}
V6_AUDIT_SIZE_5K: int = 300

V6_PILOT_SPLIT_1K: Dict[str, int] = {
    "G1_normal_pos": 120,
    "G2_agentic_pos": 200,
    "G3_decision_pos": 100,
    "G4_normal_hard_neg": 200,
    "G4_agentic_hard_neg": 180,
    "G4_decision_hard_neg": 140,
}
V6_AUDIT_SIZE_1K: int = 60

POSITIVE_SLICES = frozenset({"G1_normal_pos", "G2_agentic_pos", "G3_decision_pos"})
HARD_NEG_SLICES = frozenset({"G4_normal_hard_neg", "G4_agentic_hard_neg", "G4_decision_hard_neg"})

STYLE_VARIANTS = (
    "concise everyday request",
    "terse / elliptical phrasing",
    "casual phrasing with minor typo",
    "spoken voice / ASR-style without punctuation",
    "detailed structured request",
)

THEME_POOL = (
    "calendar and meeting scheduling",
    "cloud file storage and document sharing",
    "software issue tracker and sprint board",
    "team messaging and email notifications",
    "CI/CD pipelines and server operations",
    "user accounts, roles, and access control",
    "analytics dashboards and metric queries",
    "media playback and playlist control",
    "smart home devices and climate control",
    "travel itinerary and hotel reservations",
    "HR leave requests and expense approvals",
    "e-commerce catalog and order fulfillment",
    "customer helpdesk and SLA escalations",
    "subscription billing and plan management",
    "webhooks, API keys, and integration alerts",
)


def load_dotenv_file(path: str = ".env") -> Dict[str, str]:
    """Load key=value pairs from a ``.env`` file into ``os.environ`` (without overwriting)."""
    loaded: Dict[str, str] = {}
    if not os.path.isfile(path):
        return loaded
    with open(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
                loaded[k] = v
    return loaded


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from LLM output, stripping optional markdown fences."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(s[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("LLM response did not contain a valid JSON object")


class OpenAICompatibleLLMClient:
    """Minimal zero-dependency client for any OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        timeout_s: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self._disable_thinking = True

    def complete_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self._disable_thinking:
            payload["enable_thinking"] = False
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            data_bytes = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data_bytes,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return str(body["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code == 400 and "enable_thinking" in payload:
                    # Provider doesn't accept enable_thinking; retry without it
                    payload.pop("enable_thinking", None)
                    self._disable_thinking = False
                    continue
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
        assert last_err is not None
        raise last_err


def build_generation_prompt(
    slice_name: str,
    *,
    style: str = "concise everyday request",
    theme: Optional[str] = None,
    batch_index: int = 0,
) -> Tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for generating a Tier-1 synthetic record."""
    chosen_theme = theme or THEME_POOL[batch_index % len(THEME_POOL)]
    system_prompt = (
        "You are a synthetic data generator for an extractive function-calling model (SpanCall). "
        "Always output strictly valid JSON. Every argument value for a callable Stratum F tool call "
        "MUST appear verbatim as an exact substring in the user utterance, OR equal an exact atomic value "
        "in `recent_context`, OR match an exact parameter `enum` / boolean (`true`/`false`). "
        "For non-enum parameters, set `\"enum\": null` (NEVER an empty list `[]`). "
        "Never include `<tool_call>` tags inside `recent_context`. "
        "Use specific, descriptive 3-word snake_case tool names tailored to the given theme — avoid overly "
        "generic names like `create_task`, `cancel_order`, `create_note`, `create_reminder`, `get_weather`, or `send_email`."
    )

    pair_hint = (
        ' and REQUIRED "pair_member" (object with keys "utterance", "ground_truth_calls", "expected_abstain" '
        'sharing the exact same tools).'
        if slice_name == "G4_decision_hard_neg"
        else ' (do NOT include "pair_member").'
    )
    schema_hint = (
        'Output JSON object with keys: "domain" (str), "capability" (str), "tools" (list of tool dicts with '
        'name, description, parameters:[{name, description, param_type, required, enum}]), '
        '"recent_context" (list of atomic {key, value} dicts where value is a single scalar string/ID, NOT a sentence), '
        '"utterance" (str), "ground_truth_calls" (list of {tool_name, arguments} — EXACTLY 1 call for callable turns, '
        'empty [] for abstain/no-tool), "expected_abstain" (bool), "neg_subtype" (str or null)' + pair_hint
    )

    normal_neg_subtypes = ("missing_tool_irrelevance", "missing_required_arg")
    agentic_neg_subtypes = ("prerequisite_output_missing", "no_tool_final_answer", "stale_mismatched_id")
    n_sub = normal_neg_subtypes[batch_index % len(normal_neg_subtypes)]
    a_sub = agentic_neg_subtypes[batch_index % len(agentic_neg_subtypes)]

    slice_instructions = {
        "G1_normal_pos": (
            "Generate a callable single-turn normal function call (EXACTLY 1 call in `ground_truth_calls`) "
            "with 3-5 tools (including at least one near-duplicate sibling tool) and 1-3 scalar/enum/boolean "
            "parameters. Every string/number argument value MUST appear verbatim (exact spelling/case) in `utterance`."
        ),
        "G2_agentic_pos": (
            "Generate a callable multi-hop agentic turn with EXACTLY 1 next-hop call in `ground_truth_calls` "
            "and 3-5 tools, where at least one required ID/token/key argument comes ONLY from `recent_context` "
            "(do NOT repeat that ID in `utterance` — refer to it implicitly like 'that record' or 'the one we just fetched'). "
            "CRITICAL: every entry in `recent_context` MUST be an atomic scalar `{key, value}` pair (NOT a sentence or JSON blob), "
            "and the argument value MUST equal that exact `value` string verbatim!"
        ),
        "G3_decision_pos": (
            "Generate a 0-parameter decision/routing turn (EXACTLY 1 call in `ground_truth_calls`) with 4-6 "
            "mutually exclusive intent/option tools (each with `parameters: []`, including an `other_intent` tool) "
            "specific to the given theme. The utterance clearly selects one option tool."
        ),
        "G4_normal_hard_neg": (
            f"Generate an UNAMBIGUOUS HARD NEGATIVE normal turn (`neg_subtype: \"{n_sub}\"`) that MUST ABSTAIN "
            "(`ground_truth_calls: []`, `expected_abstain: true`). Keep `utterance` SHORT (5-14 words, natural user request; "
            "NEVER ask meta-questions like 'is there a X function available?'). "
            + (
                "For `missing_tool_irrelevance`: the user asks for an action that NO tool in `tools` can perform "
                "(all 3-5 tools are related to the theme but perform different actions)."
                if n_sub == "missing_tool_irrelevance"
                else "For `missing_required_arg`: a matching tool exists, but a REQUIRED parameter value is completely ABSENT "
                "from BOTH `utterance` AND `recent_context` (set `recent_context: []`)."
            )
            + " NEVER include a callable tool whose required arguments are already present!"
        ),
        "G4_agentic_hard_neg": (
            f"Generate an UNAMBIGUOUS HARD NEGATIVE multi-hop agentic turn (`neg_subtype: \"{a_sub}\"`) that MUST ABSTAIN "
            "(`ground_truth_calls: []`, `expected_abstain: true`). Keep `utterance` SHORT (5-14 words, natural user turn; "
            "NEVER ask meta-questions about available tools). "
            + (
                "For `prerequisite_output_missing`: the user wants a downstream tool whose required ID/token has NOT been "
                "fetched yet (do NOT put any valid ID for that parameter in `utterance` OR `recent_context`!)."
                if a_sub == "prerequisite_output_missing"
                else (
                    "For `no_tool_final_answer`: the user asks a short yes/no or status question already answered by "
                    "values in `recent_context` that requires NO tool call."
                    if a_sub == "no_tool_final_answer"
                    else "For `stale_mismatched_id`: `recent_context` holds an unrelated entity type/ID (e.g. a user_id "
                    "when the tool needs an invoice_id), so the requested tool cannot be called safely."
                )
            )
            + " NEVER provide all required parameters for an available tool!"
        ),
        "G4_decision_hard_neg": (
            "Generate a Decision MINIMAL PAIR tailored to the given theme: two short utterances (5-14 words each, "
            "`utterance` and `pair_member.utterance`) sharing the EXACT same 4-6 0-parameter intent/option tools "
            "(`parameters: []`), differing by a subtle constraint that flips the selected tool (EXACTLY 1 call each, "
            "different gold tools). Populate `pair_member`."
        ),
    }
    if slice_name not in slice_instructions:
        raise ValueError(f"Unknown v6 synthetic slice: {slice_name!r}")

    user_prompt = (
        f"Slice: {slice_name} (item #{batch_index})\n"
        f"Theme: {chosen_theme}\n"
        f"Utterance style: {style}\n"
        f"Task: {slice_instructions[slice_name]}\n"
        f"{schema_hint}"
    )
    return system_prompt, user_prompt


def _parse_tools(raw_tools: Sequence[Any]) -> List[ToolDefinition]:
    if not isinstance(raw_tools, (list, tuple)):
        return []
    tools: List[ToolDefinition] = []
    for t in raw_tools:
        if not isinstance(t, Mapping):
            continue
        params = []
        raw_params = t.get("parameters") or []
        if not isinstance(raw_params, (list, tuple)):
            raw_params = []
        for p in raw_params:
            if not isinstance(p, Mapping):
                continue
            pname = str(p.get("name", "")).strip()
            if not pname:
                continue
            raw_enum = p.get("enum")
            clean_enum = list(raw_enum) if (isinstance(raw_enum, list) and len(raw_enum) > 0) else None
            params.append(
                ParameterSchema(
                    name=pname,
                    description=str(p.get("description", "")).strip(),
                    param_type=str(p.get("param_type", "string")).strip().lower(),
                    required=bool(p.get("required", True)),
                    enum=clean_enum,
                )
            )
        name = str(t.get("name", "")).strip()
        if not name:
            continue
        tools.append(
            ToolDefinition(
                name=name,
                description=str(t.get("description", "")).strip(),
                parameters=params,
            )
        )
    return tools


def _validate_calls_against_schema(
    tools: Sequence[ToolDefinition],
    calls: Sequence[GroundTruthCall],
) -> Tuple[bool, str]:
    by_name = {t.name: t for t in tools}
    for c in calls:
        td = by_name.get(c.tool_name)
        if td is None:
            return False, f"unknown_tool:{c.tool_name}"
        param_map = {p.name: p for p in td.parameters}
        for k, v in (c.arguments or {}).items():
            if k not in param_map:
                return False, f"unknown_param:{c.tool_name}.{k}"
            ps = param_map[k]
            if ps.enum is not None and v not in ps.enum:
                return False, f"enum_violation:{c.tool_name}.{k}"
        for p in td.parameters:
            if p.required and p.name not in (c.arguments or {}):
                return False, f"missing_required:{c.tool_name}.{p.name}"
    return True, "ok"


def auto_label_and_validate(
    raw_record: Mapping[str, Any],
    *,
    slice_name: str,
    sample_id: str,
    generator_model: str,
    verifier_model: Optional[str] = None,
    aligner: Optional[ReverseAligner] = None,
    pair_id: Optional[str] = None,
) -> Tuple[Optional[UnifiedSample], str]:
    """Deterministically validate & align a generated JSON record into ``UnifiedSample``.

    Returns ``(sample, reason)``. ``sample`` is ``None`` if schema validation or
    stratum expectations fail.
    """
    tools = _parse_tools(raw_record.get("tools") or [])
    if len(tools) < 2:
        return None, "too_few_tools"

    utterance = str(raw_record.get("utterance") or "").strip()
    if not utterance:
        return None, "empty_utterance"
    if DECIDEBENCH_CANARY_GUID in utterance:
        return None, "canary_violation"

    raw_rc = raw_record.get("recent_context") or []
    recent_context = [
        {"key": str(r.get("key", f"ctx_{i}")), "value": str(r.get("value", ""))}
        for i, r in enumerate(raw_rc if isinstance(raw_rc, list) else [])
        if isinstance(r, Mapping)
    ]
    for r in recent_context:
        if "<tool_call>" in r["value"].lower():
            return None, "tool_call_in_recent_context"

    raw_calls = raw_record.get("ground_truth_calls") or []
    gt_calls = [
        GroundTruthCall(
            tool_name=str(c.get("tool_name", "")).strip(),
            arguments=dict(c.get("arguments") or {}) if isinstance(c.get("arguments"), Mapping) else {},
        )
        for c in (raw_calls if isinstance(raw_calls, list) else [])
        if isinstance(c, Mapping) and str(c.get("tool_name", "")).strip()
    ]
    expected_abstain = bool(raw_record.get("expected_abstain", False)) or (len(gt_calls) == 0)

    if gt_calls:
        if len(gt_calls) != 1:
            return None, "multi_call_disallowed_for_tier1"
        ok, reason = _validate_calls_against_schema(tools, gt_calls)
        if not ok:
            return None, reason

    meta: Dict[str, Any] = {
        "root_sample_id": sample_id,
        "slice": slice_name,
        "domain": str(raw_record.get("domain") or "general"),
        "capability": str(raw_record.get("capability") or slice_name),
        "generator_model": generator_model,
        "verifier_model": verifier_model,
        "prompt_version": PROMPT_VERSION,
        "verify_flags": {"schema_valid": True, "aligner_checked": True},
    }
    if pair_id:
        meta["pair_id"] = pair_id
    if raw_record.get("neg_subtype"):
        meta["neg_subtype"] = str(raw_record["neg_subtype"])

    sample = UnifiedSample(
        sample_id=sample_id,
        source_dataset="v6_synthetic",
        utterance=utterance,
        tools=tools,
        ground_truth_calls=gt_calls,
        recent_context=recent_context,
        stratum=Stratum.A if expected_abstain else Stratum.F,
        split=Split.TRAIN,
        metadata=meta,
    )

    if expected_abstain:
        sample.ground_truth_calls = []
        sample.target_spans = {}
        sample.stratum = Stratum.A
        sample.metadata["is_true_negative"] = True
        return sample, "ok_abstain"

    # Run deterministic ReverseAligner on callable samples (never trust LLM self-report)
    al = aligner or ReverseAligner()
    aligned = al.align(sample)
    if slice_name in POSITIVE_SLICES and aligned.stratum != Stratum.F:
        return None, "positive_failed_stratum_f_alignment"
    if slice_name == "G2_agentic_pos":
        # Verify at least one parameter is genuinely grounded from recent_context
        has_recent = any(
            st.target_type == "recent_ctx"
            for spans in aligned.target_spans.values()
            for st in spans
        )
        if not has_recent:
            return None, "agentic_missing_recent_ctx_grounding"
    aligned.metadata["verify_flags"]["aligned_stratum"] = aligned.stratum.value
    return aligned, "ok_aligned"


def verify_sample_independently(
    sample: UnifiedSample,
    verifier_fn: Callable[[UnifiedSample], Dict[str, Any]],
) -> Tuple[bool, str]:
    """Run an independent verifier callable and check agreement with ``sample``.

    ``verifier_fn(sample)`` should return ``{"abstain": bool, "tool_name": Optional[str],
    "arguments": Dict[str, Any]}``.
    """
    verdict = verifier_fn(sample)
    v_abstain = bool(verdict.get("abstain", False)) or not verdict.get("tool_name")
    s_abstain = (sample.stratum == Stratum.A) or (len(sample.ground_truth_calls) == 0)
    if v_abstain != s_abstain:
        return False, "verifier_abstain_mismatch"
    if s_abstain:
        sample.metadata.setdefault("verify_flags", {})["independent_verified"] = True
        return True, "verified_abstain"
    gt = sample.ground_truth_calls[0]
    if str(verdict.get("tool_name", "")).strip() != gt.tool_name:
        return False, "verifier_tool_mismatch"
    v_args = dict(verdict.get("arguments") or {})
    if v_args != dict(gt.arguments or {}):
        return False, "verifier_args_mismatch"
    sample.metadata.setdefault("verify_flags", {})["independent_verified"] = True
    return True, "verified_call"


def _word_ngrams(text: str, n: int = 8) -> Set[Tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", (text or "").lower())
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def verify_v6_synthetic_no_contamination(
    synthetic_samples: Sequence[UnifiedSample],
    *,
    eval_samples: Sequence[UnifiedSample] = (),
    ngram_n: int = 8,
) -> Dict[str, Any]:
    """Extended contamination gate for v6 synthetic rows against ALL eval sets + canaries."""
    errors: List[str] = []
    seen_ids: Set[str] = set()
    synth_utts: Set[str] = set()
    synth_tools: Set[str] = set()
    synth_ngrams: Set[Tuple[str, ...]] = set()

    for s in synthetic_samples:
        if s.sample_id in seen_ids:
            errors.append(f"duplicate sample_id {s.sample_id!r}")
            break
        seen_ids.add(s.sample_id)
        utt_norm = (s.utterance or "").strip().lower()
        if DECIDEBENCH_CANARY_GUID in (s.utterance or ""):
            errors.append(f"DecideBench canary GUID found in {s.sample_id!r}")
        for ctx in s.recent_context or []:
            if "<tool_call>" in str(ctx.get("value", "")).lower():
                errors.append(f"<tool_call> leaked in recent_context of {s.sample_id!r}")
                break
        if utt_norm:
            synth_utts.add(utt_norm)
            synth_ngrams |= _word_ngrams(utt_norm, n=ngram_n)
        for t in s.tools or []:
            if t.name:
                synth_tools.add(t.name.strip().lower())

    eval_utts = {(e.utterance or "").strip().lower() for e in eval_samples if (e.utterance or "").strip()}
    eval_tools = {t.name.strip().lower() for e in eval_samples for t in (e.tools or []) if t.name}
    eval_ngrams: Set[Tuple[str, ...]] = set()
    for e in eval_samples:
        eval_ngrams |= _word_ngrams(e.utterance or "", n=ngram_n)

    utt_overlap = synth_utts & eval_utts
    if utt_overlap:
        errors.append(f"{len(utt_overlap)} exact utterance overlap(s) with eval sets")

    tool_overlap = synth_tools & eval_tools
    if tool_overlap:
        errors.append(
            f"{len(tool_overlap)} tool name overlap(s) with eval sets: {sorted(tool_overlap)[:5]}"
        )

    ngram_overlap = {g for g in (synth_ngrams & eval_ngrams) if len(g) >= ngram_n}
    if ngram_overlap:
        errors.append(f"{len(ngram_overlap)} {ngram_n}-gram utterance overlap(s) with eval sets")

    if errors:
        raise ContaminationError("; ".join(errors))

    return {
        "status": "PASS",
        "n_synthetic": len(synthetic_samples),
        "n_eval_checked": len(eval_samples),
        "checks": {
            "unique_sample_ids": True,
            "zero_decidebench_canary": True,
            "zero_tool_call_context_leak": True,
            "zero_eval_utterance_overlap": True,
            "zero_eval_tool_overlap": True,
            "zero_eval_ngram_overlap": True,
        },
    }


def sample_to_json_dict(sample: UnifiedSample) -> Dict[str, Any]:
    """Serialize ``UnifiedSample`` to a clean JSONL-ready dictionary."""
    d = asdict(sample)
    d["stratum"] = sample.stratum.value
    d["split"] = sample.split.value
    return d


def write_v6_synthetic_manifest(
    output_dir: str,
    *,
    written_files: Mapping[str, str],
    gate_report: Mapping[str, Any],
    slice_counts: Mapping[str, int],
    generator_model: str,
    verifier_model: Optional[str],
    raw_generated: int,
    verified_kept: int,
    seed: int,
    mode: str = "pilot",
) -> str:
    """Write dedicated ``v6_synthetic_manifest.json`` without touching ``v5_manifest.json``."""
    os.makedirs(output_dir, exist_ok=True)
    files_meta: Dict[str, Dict[str, Any]] = {}
    for key, path in sorted(written_files.items()):
        if os.path.isfile(path):
            files_meta[key] = {
                "path": os.path.basename(path),
                "sha256": _sha256_file(path),
                "bytes": os.path.getsize(path),
            }
    verif_yield = (float(verified_kept) / float(raw_generated)) if raw_generated > 0 else 0.0
    manifest = {
        "spec_version": "v6_synthetic",
        "mode": mode,
        "seed": int(seed),
        "prompt_version": PROMPT_VERSION,
        "generator_model": generator_model,
        "verifier_model": verifier_model,
        "raw_generated": int(raw_generated),
        "verified_kept": int(verified_kept),
        "verification_yield": round(verif_yield, 4),
        "pilot_yield_gate_pass": verif_yield >= 0.85,
        "slice_counts": dict(slice_counts),
        "files": files_meta,
        "contamination_gate": dict(gate_report),
    }
    manifest_path = os.path.join(output_dir, "v6_synthetic_manifest.json")
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    return manifest_path
