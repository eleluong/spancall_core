"""Berkeley Function Calling Leaderboard (BFCL v3) loader and AST evaluator.

Loads single-turn BFCL v3 categories from ``gorilla-llm/Berkeley-Function-Calling-Leaderboard``
(Hugging Face Hub or a local mirror directory) into canonical :class:`UnifiedSample`
records, and provides a fair BFCL AST evaluator matching the official multi-candidate
ground-truth semantics (acceptable value lists, optional ``""`` omission, string
standardization, numeric equivalence, and irrelevance/relevance scoring).
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from spancall.data.base import BaseDatasetLoader
from spancall.data.schema import (
    GroundTruthCall,
    ParameterSchema,
    Split,
    Stratum,
    ToolDefinition,
    UnifiedSample,
)

DEFAULT_BFCL_HUB_ID = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"

#: Categories that expect NO tool call (Stratum A / abstention).
BFCL_IRRELEVANCE_CATEGORIES = frozenset({"irrelevance", "live_irrelevance"})

#: Categories that expect ANY valid tool call (no ``possible_answer`` file).
BFCL_RELEVANCE_CATEGORIES = frozenset({"live_relevance"})

#: Default single-turn single-call categories suitable for fair SpanCall vs. LLM eval.
DEFAULT_BFCL_EVAL_CATEGORIES: Tuple[str, ...] = (
    "simple",
    "multiple",
    "irrelevance",
)

#: BFCL type name -> canonical SpanCall JSON Schema parameter type.
_BFCL_TYPE_MAP: Dict[str, str] = {
    "string": "string",
    "str": "string",
    "integer": "integer",
    "int": "integer",
    "long": "integer",
    "number": "number",
    "float": "number",
    "double": "number",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "tuple": "array",
    "list": "array",
    "arraylist": "array",
    "dict": "object",
    "object": "object",
    "hashmap": "object",
    "any": "string",
}

_PUNCT_RE = re.compile(r"[ ,./\-_^*]")


def normalize_bfcl_type(raw_type: Any, fmt: Optional[str] = None) -> str:
    """Map BFCL's Python/Java/JS type strings to canonical JSON Schema types."""
    if isinstance(raw_type, list):
        raw_type = next((x for x in raw_type if str(x).lower() != "null"), "string")
    key = str(raw_type or "string").strip().lower()
    mapped = _BFCL_TYPE_MAP.get(key, "string")
    if mapped == "string" and str(fmt or "").lower() in ("date", "date-time"):
        return "date"
    return mapped


def bfcl_function_to_tool_def(fn: Mapping[str, Any]) -> ToolDefinition:
    """Convert one BFCL function JSON schema dict into a :class:`ToolDefinition`."""
    name = str(fn.get("name") or "")
    description = str(fn.get("description") or "")
    raw_params = fn.get("parameters") or {}
    params: List[ParameterSchema] = []
    if isinstance(raw_params, Mapping):
        required = set(str(r) for r in (raw_params.get("required") or []))
        props = raw_params.get("properties") or {}
        if isinstance(props, Mapping):
            for pname, spec in props.items():
                spec = spec if isinstance(spec, Mapping) else {}
                items = spec.get("items")
                items_type: Optional[str] = None
                if isinstance(items, Mapping) and items.get("type") is not None:
                    items_type = normalize_bfcl_type(items.get("type"), items.get("format"))
                raw_enum = spec.get("enum")
                params.append(
                    ParameterSchema(
                        name=str(pname),
                        description=str(spec.get("description") or ""),
                        param_type=normalize_bfcl_type(spec.get("type"), spec.get("format")),
                        required=str(pname) in required,
                        enum=list(raw_enum) if isinstance(raw_enum, list) else None,
                        default=spec.get("default"),
                        items_type=items_type,
                    )
                )
    return ToolDefinition(name=name, description=description, parameters=params)


def extract_bfcl_utterance(question: Any) -> Tuple[str, Optional[str]]:
    """Extract ``(utterance, system_prompt)`` from BFCL's nested ``question`` field.

    BFCL stores ``question`` as ``List[List[{"role": ..., "content": ...}]]``
    (turns -> messages). For single-turn evaluation we read turn 0; if a system
    message is present it is returned separately AND prepended cleanly so both
    SpanCall and LLMs receive identical text.
    """
    if isinstance(question, str):
        return question.strip(), None
    if not isinstance(question, list) or not question:
        return "", None
    first_turn = question[0]
    if isinstance(first_turn, str):
        return first_turn.strip(), None
    if not isinstance(first_turn, list):
        return str(first_turn).strip(), None

    system_parts: List[str] = []
    user_parts: List[str] = []
    for msg in first_turn:
        if not isinstance(msg, Mapping):
            user_parts.append(str(msg).strip())
            continue
        role = str(msg.get("role") or "user").lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            system_parts.append(content)
        else:
            user_parts.append(content)

    system_prompt = "\n".join(system_parts).strip() or None
    user_text = "\n".join(user_parts).strip()
    if system_prompt and user_text:
        combined = f"{system_prompt}\n\n{user_text}"
    else:
        combined = user_text or (system_prompt or "")
    return combined, system_prompt


def _first_canonical_value(allowed: Any) -> Any:
    """Pick a representative non-empty ground-truth value from a BFCL candidate list."""
    if isinstance(allowed, list):
        if not allowed:
            return None
        for item in allowed:
            if item != "" and item is not None:
                if isinstance(item, dict):
                    return {k: _first_canonical_value(v) for k, v in item.items()}
                if isinstance(item, list):
                    return [
                        {k: _first_canonical_value(v) for k, v in el.items()}
                        if isinstance(el, dict)
                        else el
                        for el in item
                    ]
                return item
        return allowed[0]
    if isinstance(allowed, dict):
        return {k: _first_canonical_value(v) for k, v in allowed.items()}
    return allowed


def _bfcl_gt_to_calls(raw_gt: Any) -> List[GroundTruthCall]:
    """Convert BFCL ``possible_answer`` ground truth list into canonical calls."""
    if not isinstance(raw_gt, list):
        return []
    calls: List[GroundTruthCall] = []
    for entry in raw_gt:
        if not isinstance(entry, Mapping):
            continue
        for func_name, arg_spec in entry.items():
            args: Dict[str, Any] = {}
            if isinstance(arg_spec, Mapping):
                for k, allowed in arg_spec.items():
                    val = _first_canonical_value(allowed)
                    if val != "" and val is not None:
                        args[str(k)] = val
            calls.append(GroundTruthCall(tool_name=str(func_name), arguments=args))
    return calls


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _resolve_bfcl_file(
    data_path_or_hub_id: str,
    rel_path: str,
    token: Optional[str] = None,
) -> Path:
    local = Path(data_path_or_hub_id)
    if local.is_dir():
        target = local / rel_path
        if not target.is_file():
            raise FileNotFoundError(f"BFCL file not found: {target}")
        return target
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=data_path_or_hub_id,
        filename=rel_path,
        repo_type="dataset",
        token=token,
    )
    return Path(downloaded)


class BFCLLoader(BaseDatasetLoader):
    """Load BFCL v3 categories from Hugging Face Hub or a local directory.

    Each yielded :class:`UnifiedSample` carries:
    - ``sample_id``: BFCL ``id`` (e.g. ``simple_0``, ``live_multiple_0-0-0``)
    - ``source_dataset``: ``f"bfcl_v3_{category}"``
    - ``tools``: normalized :class:`ToolDefinition` list
    - ``stratum``: ``Stratum.A`` for ``irrelevance``/``live_irrelevance``, else ``Stratum.F``
    - ``metadata["bfcl_category"]``: category name
    - ``metadata["bfcl_ground_truth"]``: raw BFCL ``possible_answer`` entry (or ``None``)
    - ``metadata["raw_functions"]``: original BFCL function dicts
    """

    def __init__(
        self,
        data_path_or_hub_id: str = DEFAULT_BFCL_HUB_ID,
        category: Optional[str] = "simple",
        *,
        version: str = "v3",
        token: Optional[str] = None,
        max_samples: Optional[int] = None,
        skip_missing_gt: bool = True,
    ) -> None:
        self.data_path_or_hub_id = data_path_or_hub_id
        self.category = category or "simple"
        self.version = version
        self.token = token
        self.max_samples = max_samples
        self.skip_missing_gt = skip_missing_gt

    def load(self, split: Optional[str] = None) -> Iterator[UnifiedSample]:
        category = split or self.category
        q_rel = f"BFCL_{self.version}_{category}.json"
        q_path = _resolve_bfcl_file(self.data_path_or_hub_id, q_rel, token=self.token)
        q_rows = _read_jsonl(q_path)

        gt_by_id: Dict[str, Any] = {}
        has_possible_answer = (
            category not in BFCL_IRRELEVANCE_CATEGORIES
            and category not in BFCL_RELEVANCE_CATEGORIES
            and not category.startswith("exec_")
            and not category.startswith("multi_turn_")
        )
        if has_possible_answer:
            try:
                ans_rel = f"possible_answer/BFCL_{self.version}_{category}.json"
                ans_path = _resolve_bfcl_file(self.data_path_or_hub_id, ans_rel, token=self.token)
                for arow in _read_jsonl(ans_path):
                    gt_by_id[str(arow["id"])] = arow.get("ground_truth")
            except FileNotFoundError:
                pass

        is_irrel = category in BFCL_IRRELEVANCE_CATEGORIES
        limit = self.max_samples if (self.max_samples and self.max_samples > 0) else None
        emitted = 0
        for row in q_rows:
            if limit is not None and emitted >= limit:
                break
            sid = str(row["id"])
            raw_gt = gt_by_id.get(sid)
            if raw_gt is None and "ground_truth" in row:
                raw_gt = row.get("ground_truth")
            if self.skip_missing_gt and has_possible_answer and raw_gt is None:
                continue
            utterance, system_prompt = extract_bfcl_utterance(row.get("question"))
            raw_funcs = list(row.get("function") or [])
            tools = [bfcl_function_to_tool_def(fn) for fn in raw_funcs if isinstance(fn, Mapping)]
            gt_calls = [] if is_irrel else _bfcl_gt_to_calls(raw_gt)
            emitted += 1

            yield UnifiedSample(
                sample_id=sid,
                source_dataset=f"bfcl_{self.version}_{category}",
                utterance=utterance,
                tools=tools,
                ground_truth_calls=gt_calls,
                stratum=Stratum.A if is_irrel else Stratum.F,
                split=Split.TEST_OOD_SCHEMA,
                metadata={
                    "bfcl_category": category,
                    "bfcl_version": self.version,
                    "bfcl_ground_truth": raw_gt,
                    "system_prompt": system_prompt,
                    "n_tools": len(tools),
                },
            )


# --------------------------------------------------------------------------- #
# OpenAI tool-name sanitization (for dotted BFCL names like ChaDri.change_drink)
# --------------------------------------------------------------------------- #
_SAFE_TOOL_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def sanitize_openai_tool_name(name: str) -> str:
    """Convert dotted/special BFCL function names to OpenAI-compatible names."""
    if _SAFE_TOOL_RE.match(name):
        return name
    cleaned = name.replace(".", "__DOT__")
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", cleaned)
    return cleaned[:64]


def build_openai_tool_name_map(tools: Sequence[ToolDefinition]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return ``(orig_to_safe, safe_to_orig)`` bijective maps for a sample's tools."""
    orig_to_safe: Dict[str, str] = {}
    safe_to_orig: Dict[str, str] = {}
    for t in tools:
        safe = sanitize_openai_tool_name(t.name)
        if safe in safe_to_orig and safe_to_orig[safe] != t.name:
            suffix = 2
            while f"{safe[:60]}_{suffix}" in safe_to_orig:
                suffix += 1
            safe = f"{safe[:60]}_{suffix}"
        orig_to_safe[t.name] = safe
        safe_to_orig[safe] = t.name
    return orig_to_safe, safe_to_orig


# --------------------------------------------------------------------------- #
# BFCL Single-Turn AST Evaluator
# --------------------------------------------------------------------------- #
def standardize_bfcl_string(s: str) -> str:
    """Standardize strings following BFCL's official AST string normalization."""
    return _PUNCT_RE.sub("", str(s)).lower().replace("'", '"')


def _values_match_bfcl(pred: Any, expected: Any) -> bool:
    """Check whether ``pred`` matches one expected BFCL ground-truth candidate."""
    # Booleans must not match 0/1 ints
    if isinstance(expected, bool) or isinstance(pred, bool):
        if isinstance(pred, bool) and isinstance(expected, bool):
            return pred is expected
        if isinstance(pred, str) and isinstance(expected, bool):
            return pred.strip().lower() == ("true" if expected else "false")
        return False

    # Numbers (int/float tolerance)
    if isinstance(expected, (int, float)) and isinstance(pred, (int, float)):
        return math.isclose(float(pred), float(expected), rel_tol=1e-5, abs_tol=1e-6)
    if isinstance(expected, (int, float)) and isinstance(pred, str):
        try:
            return math.isclose(float(pred.strip()), float(expected), rel_tol=1e-5, abs_tol=1e-6)
        except ValueError:
            return False

    # Strings
    if isinstance(expected, str) and isinstance(pred, str):
        return standardize_bfcl_string(pred) == standardize_bfcl_string(expected)

    # Lists / Tuples
    if isinstance(expected, (list, tuple)) and isinstance(pred, (list, tuple)):
        if len(pred) != len(expected):
            return False
        return all(_values_match_bfcl(p, e) for p, e in zip(pred, expected))

    # Nested dicts (in BFCL possible_answer, nested dict values are lists of candidates)
    if isinstance(expected, Mapping) and isinstance(pred, Mapping):
        return _args_match_bfcl(dict(pred), dict(expected))[0]

    return pred == expected


def _value_in_candidates(pred: Any, allowed_list: Any) -> bool:
    if not isinstance(allowed_list, list):
        return _values_match_bfcl(pred, allowed_list)
    return any(_values_match_bfcl(pred, cand) for cand in allowed_list)


def _is_optional_allowed(allowed_list: Any) -> bool:
    if isinstance(allowed_list, list):
        return len(allowed_list) == 0 or any(c == "" or c is None for c in allowed_list)
    return allowed_list == "" or allowed_list is None


def _args_match_bfcl(
    pred_args: Mapping[str, Any],
    gt_arg_spec: Mapping[str, Any],
) -> Tuple[bool, str]:
    """Compare predicted argument dict against BFCL's ``{param: [allowed, ...]}``."""
    # Check for unexpected extra keys (ignoring None/empty)
    for k, v in pred_args.items():
        if k not in gt_arg_spec and v is not None and v != "":
            return False, "extra_param"

    # Check every expected key
    for k, allowed in gt_arg_spec.items():
        if k not in pred_args or pred_args[k] is None:
            if _is_optional_allowed(allowed):
                continue
            return False, "missing_required_param"
        if not _value_in_candidates(pred_args[k], allowed):
            return False, "value_mismatch"

    return True, "ok"


def _is_complex_sample(sample: UnifiedSample) -> bool:
    """True if the ground-truth tool (or any tool if irrelevance) declares array/object."""
    gt_names = {c.tool_name for c in (sample.ground_truth_calls or [])}
    target_tools = [t for t in sample.tools if t.name in gt_names] if gt_names else list(sample.tools)
    for t in target_tools:
        for p in t.parameters:
            if str(p.param_type).lower() in ("array", "object"):
                return True
        if t.has_object_paths():
            return True
    return False


def score_bfcl_prediction(
    sample: UnifiedSample,
    pred: Mapping[str, Any],
) -> Dict[str, Any]:
    """Score one prediction dict against a BFCL :class:`UnifiedSample`.

    Accepts the standard SpanCall / LLM prediction row shape:
    ``{"hit": bool, "tool_name": Optional[str], "payload": Optional[dict], ...}``.
    """
    category = str(sample.metadata.get("bfcl_category") or "")
    hit = bool(pred.get("hit"))
    pred_tool = pred.get("tool_name")
    pred_args = pred.get("payload") if isinstance(pred.get("payload"), Mapping) else {}
    is_complex = _is_complex_sample(sample)
    n_tools = len(sample.tools or [])

    base = {
        "sample_id": sample.sample_id,
        "category": category,
        "is_complex": is_complex,
        "n_tools": n_tools,
        "hit": hit,
        "tool_correct": False,
        "passed": False,
        "error_type": "unknown",
    }

    # 1. Irrelevance categories: pass iff abstained (no tool call)
    if category in BFCL_IRRELEVANCE_CATEGORIES:
        if not hit:
            base["passed"] = True
            base["tool_correct"] = True
            base["error_type"] = "ok"
        else:
            base["passed"] = False
            base["error_type"] = "false_hit_on_irrelevance"
        return base

    # 2. Live relevance: pass iff any valid candidate tool was called
    if category in BFCL_RELEVANCE_CATEGORIES:
        valid_names = {t.name for t in sample.tools}
        if hit and pred_tool in valid_names:
            base["passed"] = True
            base["tool_correct"] = True
            base["error_type"] = "ok"
        elif not hit:
            base["error_type"] = "abstain_on_positive"
        else:
            base["error_type"] = "wrong_tool"
        return base

    # 3. Positive AST categories
    raw_gt = sample.metadata.get("bfcl_ground_truth")
    if not isinstance(raw_gt, list) or not raw_gt:
        base["error_type"] = "no_ground_truth"
        return base

    if not hit or not pred_tool:
        base["error_type"] = "abstain_on_positive"
        return base

    # Official BFCL rejects >1 emitted calls on single-call categories (simple/multiple).
    calls = pred.get("calls")
    if isinstance(calls, list) and len(calls) > 1 and "parallel" not in category:
        base["error_type"] = "wrong_count"
        return base

    # Single-call BFCL possible_answer: [{"func_name": {"param": [allowed, ...]}}]
    gt_entry = raw_gt[0]
    if not isinstance(gt_entry, Mapping) or not gt_entry:
        base["error_type"] = "no_ground_truth"
        return base

    # Allow matching any key in gt_entry (usually 1 function).
    # Official BFCL's simple_function_checker validates against func_description["name"]
    # rather than the possible_answer key (handles BFCL simple_363 where schema is
    # "restaurant_search.find_closest" while possible_answer key is "find_closest").
    if pred_tool not in gt_entry:
        # Also handle sanitized dotted names if a prediction wasn't restored
        matched_key = None
        pred_s = str(pred_tool)
        for k in gt_entry.keys():
            if sanitize_openai_tool_name(str(k)) == pred_s:
                matched_key = k
                break
        if matched_key is None and len(sample.tools) == 1 and len(gt_entry) == 1:
            schema_name = sample.tools[0].name
            if pred_s == schema_name or pred_s == sanitize_openai_tool_name(schema_name):
                matched_key = next(iter(gt_entry.keys()))
        if matched_key is None:
            base["error_type"] = "wrong_tool"
            return base
        gt_args = gt_entry[matched_key]
    else:
        gt_args = gt_entry[pred_tool]

    base["tool_correct"] = True
    ok, err = _args_match_bfcl(pred_args, gt_args if isinstance(gt_args, Mapping) else {})
    base["passed"] = ok
    base["error_type"] = err
    return base


def paired_bootstrap_ci(
    a_scores: Sequence[float],
    b_scores: Sequence[float],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI for mean(a) - mean(b)."""
    n = len(a_scores)
    if n == 0 or n != len(b_scores):
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = [float(a) - float(b) for a, b in zip(a_scores, b_scores)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boot: List[float] = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot.append(s / n)
    boot.sort()
    lo = boot[int(0.025 * n_resamples)]
    hi = boot[min(n_resamples - 1, int(0.975 * n_resamples))]
    return {"diff": obs, "ci_low": lo, "ci_high": hi}


def evaluate_bfcl_predictions(
    samples: Sequence[UnifiedSample],
    preds_by_id: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Aggregate BFCL AST accuracy, Normal/Complex slices, latency, and tokens."""
    per_row: List[Dict[str, Any]] = []
    latencies: List[float] = []
    prompt_toks = 0
    completion_toks = 0
    llm_calls = 0

    for s in samples:
        pred = preds_by_id.get(s.sample_id) or {}
        row = score_bfcl_prediction(s, pred)
        per_row.append(row)
        lat = pred.get("latency_ms")
        if lat is not None:
            latencies.append(float(lat))
        feats = pred.get("features") if isinstance(pred.get("features"), Mapping) else {}
        pt = int(feats.get("prompt_tokens") or pred.get("prompt_tokens") or 0)
        ct = int(feats.get("completion_tokens") or pred.get("completion_tokens") or 0)
        prompt_toks += pt
        completion_toks += ct
        routed = str(pred.get("routed_from") or "")
        used_llm = (
            pt > 0
            or ct > 0
            or pred.get("source") in ("llm", "spancall+llm_fill")
            or (bool(routed) and routed != "spancall_hit")
        )
        if used_llm:
            llm_calls += 1

    n = len(per_row)
    passed = sum(1 for r in per_row if r["passed"])
    tool_ok = sum(1 for r in per_row if r["tool_correct"])
    hits = sum(1 for r in per_row if r["hit"])

    normal_rows = [r for r in per_row if not r["is_complex"]]
    complex_rows = [r for r in per_row if r["is_complex"]]

    err_counts: Dict[str, int] = {}
    for r in per_row:
        err_counts[r["error_type"]] = err_counts.get(r["error_type"], 0) + 1

    lat_sorted = sorted(latencies)
    mean_lat = (sum(lat_sorted) / len(lat_sorted)) if lat_sorted else 0.0
    p50_lat = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95_lat = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else 0.0

    return {
        "n": n,
        "accuracy": (passed / n) if n else 0.0,
        "tool_accuracy": (tool_ok / n) if n else 0.0,
        "hit_rate": (hits / n) if n else 0.0,
        "normal_n": len(normal_rows),
        "normal_acc": (sum(1 for r in normal_rows if r["passed"]) / len(normal_rows)) if normal_rows else None,
        "complex_n": len(complex_rows),
        "complex_acc": (sum(1 for r in complex_rows if r["passed"]) / len(complex_rows)) if complex_rows else None,
        "mean_latency_ms": mean_lat,
        "p50_latency_ms": p50_lat,
        "p95_latency_ms": p95_lat,
        "mean_prompt_tokens": (prompt_toks / n) if n else 0.0,
        "mean_completion_tokens": (completion_toks / n) if n else 0.0,
        "mean_total_tokens": ((prompt_toks + completion_toks) / n) if n else 0.0,
        "llm_call_rate": (llm_calls / n) if n else 0.0,
        "error_counts": err_counts,
        "per_row": per_row,
    }
