#!/usr/bin/env python3
"""Offline synthetic data generator CLI for SpanCall v6 (Pilot 1K / Full 5K).

Usage:
  # Dry-run smoke test (no API keys required):
  python scripts/data/generate_v6_synthetic.py --mode pilot --dry-run --output-dir data/v6_synthetic_pilot

  # Live run once env vars are configured:
  #   V6_GEN_MODEL, V6_GEN_BASE_URL, V6_GEN_API_KEY
  #   V6_VERIFY_MODEL, V6_VERIFY_BASE_URL, V6_VERIFY_API_KEY (optional independent verifier)
  python scripts/data/generate_v6_synthetic.py --mode pilot --output-dir data/v6_synthetic_pilot
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from spancall.data.align import ReverseAligner
from spancall.data.schema import Split, UnifiedSample
from spancall.v6.synthetic import (
    STYLE_VARIANTS,
    THEME_POOL,
    V6_AUDIT_SIZE_1K,
    V6_AUDIT_SIZE_5K,
    V6_PILOT_SPLIT_1K,
    V6_SYNTH_SPLIT_5K,
    OpenAICompatibleLLMClient,
    auto_label_and_validate,
    build_generation_prompt,
    extract_json_object,
    load_dotenv_file,
    sample_to_json_dict,
    verify_sample_independently,
    verify_v6_synthetic_no_contamination,
    write_v6_synthetic_manifest,
)


def _mock_generate_record(slice_name: str, idx: int) -> Dict[str, Any]:
    """Deterministic mock generator for ``--dry-run`` end-to-end verification."""
    if slice_name == "G1_normal_pos":
        return {
            "domain": "general_workspace",
            "capability": "normal_call",
            "tools": [
                {
                    "name": f"v6_synth_dispatch_parcel_{idx}",
                    "description": "Dispatch a parcel to a destination city.",
                    "parameters": [
                        {"name": "city", "description": "Destination city", "param_type": "string", "required": True},
                        {"name": "priority", "description": "Shipping tier", "param_type": "string", "required": True, "enum": ["standard", "express"]},
                    ],
                },
                {
                    "name": f"v6_synth_cancel_parcel_{idx}",
                    "description": "Cancel an existing parcel shipment.",
                    "parameters": [
                        {"name": "city", "description": "Destination city", "param_type": "string", "required": True},
                    ],
                },
            ],
            "recent_context": [],
            "utterance": f"Send the box to DaNangCity{idx} using express shipping",
            "ground_truth_calls": [
                {"tool_name": f"v6_synth_dispatch_parcel_{idx}", "arguments": {"city": f"DaNangCity{idx}", "priority": "express"}}
            ],
            "expected_abstain": False,
        }
    if slice_name == "G2_agentic_pos":
        return {
            "domain": "general_agentic",
            "capability": "agentic_chain",
            "tools": [
                {
                    "name": f"v6_synth_fetch_receipt_{idx}",
                    "description": "Fetch receipt details by invoice token.",
                    "parameters": [
                        {"name": "invoice_token", "description": "Invoice ID from prior lookup", "param_type": "string", "required": True},
                    ],
                },
                {
                    "name": f"v6_synth_list_invoices_{idx}",
                    "description": "List recent invoices.",
                    "parameters": [],
                },
            ],
            "recent_context": [{"key": "last_invoice_token", "value": f"INV-{1000 + idx}"}],
            "utterance": f"Grab the receipt for batch {idx} invoice we just pulled",
            "ground_truth_calls": [
                {"tool_name": f"v6_synth_fetch_receipt_{idx}", "arguments": {"invoice_token": f"INV-{1000 + idx}"}}
            ],
            "expected_abstain": False,
        }
    if slice_name == "G3_decision_pos":
        return {
            "domain": "general_decision",
            "capability": "decision_routing",
            "tools": [
                {"name": f"v6_synth_opt_pause_{idx}", "description": "Pause subscription.", "parameters": []},
                {"name": f"v6_synth_opt_upgrade_{idx}", "description": "Upgrade plan tier.", "parameters": []},
                {"name": f"v6_synth_opt_other_{idx}", "description": "Other intent.", "parameters": []},
            ],
            "recent_context": [],
            "utterance": f"Please pause my subscription #{idx} for next month",
            "ground_truth_calls": [{"tool_name": f"v6_synth_opt_pause_{idx}", "arguments": {}}],
            "expected_abstain": False,
        }
    if slice_name == "G4_normal_hard_neg":
        return {
            "domain": "general_workspace",
            "capability": "normal_hard_neg",
            "tools": [
                {"name": f"v6_synth_check_weather_{idx}", "description": "Check weather.", "parameters": [{"name": "city", "description": "City", "param_type": "string", "required": True}]},
                {"name": f"v6_synth_set_alarm_{idx}", "description": "Set an alarm.", "parameters": [{"name": "hour", "description": "Hour", "param_type": "integer", "required": True}]},
            ],
            "recent_context": [],
            "utterance": f"Translate paragraph {idx} into Japanese please",
            "ground_truth_calls": [],
            "expected_abstain": True,
            "neg_subtype": "missing_tool_irrelevance",
        }
    if slice_name == "G4_agentic_hard_neg":
        return {
            "domain": "general_agentic",
            "capability": "agentic_hard_neg",
            "tools": [
                {"name": f"v6_synth_approve_refund_{idx}", "description": "Approve refund by ticket_id.", "parameters": [{"name": "ticket_id", "description": "Ticket ID", "param_type": "string", "required": True}]},
                {"name": f"v6_synth_close_case_{idx}", "description": "Close case.", "parameters": [{"name": "ticket_id", "description": "Ticket ID", "param_type": "string", "required": True}]},
            ],
            "recent_context": [{"key": "status", "value": "no_ticket_created_yet"}],
            "utterance": f"Approve the refund for item {idx} right now",
            "ground_truth_calls": [],
            "expected_abstain": True,
            "neg_subtype": "prerequisite_output_missing",
        }
    # G4_decision_hard_neg (minimal pair)
    return {
        "domain": "general_decision",
        "capability": "decision_minimal_pair",
        "tools": [
            {"name": f"v6_synth_act_archive_{idx}", "description": "Archive message.", "parameters": []},
            {"name": f"v6_synth_act_delete_{idx}", "description": "Permanently delete message.", "parameters": []},
            {"name": f"v6_synth_act_other_{idx}", "description": "Other intent.", "parameters": []},
        ],
        "recent_context": [],
        "utterance": f"Keep thread {idx} out of my inbox but do not delete it",
        "ground_truth_calls": [{"tool_name": f"v6_synth_act_archive_{idx}", "arguments": {}}],
        "expected_abstain": False,
        "neg_subtype": "minimal_pair_flip",
        "pair_member": {
            "utterance": f"Permanently erase thread {idx} so it cannot be recovered",
            "ground_truth_calls": [{"tool_name": f"v6_synth_act_delete_{idx}", "arguments": {}}],
            "expected_abstain": False,
        },
    }


def _load_eval_samples(eval_dir: Optional[str]) -> List[UnifiedSample]:
    if not eval_dir or not os.path.isdir(eval_dir):
        return []
    out: List[UnifiedSample] = []
    for path in sorted(Path(eval_dir).glob("*.jsonl")):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(UnifiedSample.from_dict(json.loads(line)))
                except Exception:
                    continue
    return out


def run_generation(
    *,
    mode: str,
    output_dir: str,
    seed: int = 42,
    dry_run: bool = False,
    max_per_slice: Optional[int] = None,
    eval_dir: Optional[str] = None,
    concurrency: int = 8,
    dotenv_path: str = ".env",
    scale: Optional[float] = None,
) -> Dict[str, Any]:
    load_dotenv_file(dotenv_path)
    rng = random.Random(seed)
    aligner = ReverseAligner()
    split_targets = dict(V6_PILOT_SPLIT_1K if mode == "pilot" else V6_SYNTH_SPLIT_5K)
    audit_target = V6_AUDIT_SIZE_1K if mode == "pilot" else V6_AUDIT_SIZE_5K
    if scale is not None:
        s_val = max(0.01, float(scale))
        split_targets = {k: max(1, int(round(v * s_val))) for k, v in V6_SYNTH_SPLIT_5K.items()}
        audit_target = max(6, int(round(V6_AUDIT_SIZE_5K * s_val)))
    if max_per_slice is not None:
        split_targets = {k: min(v, max_per_slice) for k, v in split_targets.items()}
        audit_target = min(audit_target, max(1, max_per_slice))

    gen_model = (
        "mock-dry-run"
        if dry_run
        else (os.environ.get("V6_GEN_MODEL") or os.environ.get("BASE_LLM_MODEL") or "qwen3.8-flash")
    )
    ver_model = None if dry_run else os.environ.get("V6_VERIFY_MODEL")
    gen_client: Optional[OpenAICompatibleLLMClient] = None
    ver_client: Optional[OpenAICompatibleLLMClient] = None

    if not dry_run:
        gen_url = os.environ.get("V6_GEN_BASE_URL") or os.environ.get("BASE_URL") or ""
        gen_key = os.environ.get("V6_GEN_API_KEY") or os.environ.get("API_KEY") or ""
        if not gen_url or not gen_key:
            raise RuntimeError(
                "Missing V6_GEN_BASE_URL/BASE_URL or V6_GEN_API_KEY/API_KEY env vars. Configure .env or pass --dry-run."
            )
        gen_client = OpenAICompatibleLLMClient(model=gen_model, base_url=gen_url, api_key=gen_key)
        if ver_model and os.environ.get("V6_VERIFY_BASE_URL") and os.environ.get("V6_VERIFY_API_KEY"):
            ver_client = OpenAICompatibleLLMClient(
                model=ver_model,
                base_url=os.environ["V6_VERIFY_BASE_URL"],
                api_key=os.environ["V6_VERIFY_API_KEY"],
            )

    # Pre-load eval sets so we can reject colliding tool names / utterances INLINE
    eval_samples = _load_eval_samples(eval_dir)
    eval_tools_forbidden = {
        t.name.strip().lower() for e in eval_samples for t in (e.tools or []) if t.name
    }
    eval_utts_forbidden = {
        (e.utterance or "").strip().lower() for e in eval_samples if (e.utterance or "").strip()
    }

    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = os.path.join(output_dir, "v6_synth_verified_stream.jsonl")

    verified_samples: List[UnifiedSample] = []
    seen_utts: set[str] = set()
    slice_counts: Dict[str, int] = {k: 0 for k in split_targets}
    reject_reasons: Dict[str, int] = {}
    raw_generated = 0

    # Auto-resume from existing incremental checkpoint stream if present
    if os.path.isfile(ckpt_path):
        with open(ckpt_path) as _ck:
            for line in _ck:
                line = line.strip()
                if not line:
                    continue
                try:
                    s = UnifiedSample.from_dict(json.loads(line))
                    sl = str(s.metadata.get("slice", ""))
                    if sl in slice_counts:
                        verified_samples.append(s)
                        seen_utts.add((s.utterance or "").strip().lower())
                        slice_counts[sl] += 1
                        raw_generated += 1
                except Exception:
                    continue
        if verified_samples:
            print(f"[resume] Loaded {len(verified_samples)} verified rows from {ckpt_path}: {slice_counts}", flush=True)

    def _has_eval_collision(s: UnifiedSample) -> Optional[str]:
        utt_norm = (s.utterance or "").strip().lower()
        if utt_norm in eval_utts_forbidden:
            return "eval_utterance_overlap"
        if utt_norm in seen_utts:
            return "duplicate_utterance"
        for t in s.tools or []:
            if t.name.strip().lower() in eval_tools_forbidden:
                return "eval_tool_overlap"
        return None

    def _generate_one(slice_name: str, attempt: int, style: str, theme: str) -> Tuple[Optional[Dict[str, Any]], str]:
        if dry_run:
            return _mock_generate_record(slice_name, attempt), "ok"
        assert gen_client is not None
        sys_p, usr_p = build_generation_prompt(slice_name, style=style, theme=theme, batch_index=attempt)
        try:
            text = gen_client.complete_json(sys_p, usr_p)
            return extract_json_object(text), "ok"
        except Exception as exc:
            code = getattr(exc, "code", "")
            suffix = f"_{code}" if code else ""
            return None, f"api_or_json_err:{type(exc).__name__}{suffix}"

    def _abstain_sanity_check(sample: UnifiedSample) -> bool:
        """Zero-temp check that a G4 abstain sample is NOT validly callable."""
        if dry_run or gen_client is None:
            return True
        if sample.stratum.value != "A":
            return True
        checker = ver_client or gen_client
        tools_brief = [
            {
                "name": t.name,
                "description": t.description,
                "required_params": [p.name for p in t.parameters if p.required],
            }
            for t in sample.tools
        ]
        prompt = (
            f"Tools: {json.dumps(tools_brief)}\n"
            f"Recent context: {json.dumps(sample.recent_context)}\n"
            f"User utterance: {sample.utterance}\n"
            "Can ONE of the listed tools be called right now with ALL of its required parameters "
            "explicitly grounded in the utterance or recent_context? "
            'Return JSON strictly: {"is_callable": bool, "reason": str}'
        )
        try:
            res = extract_json_object(
                checker.complete_json(
                    "You are a strict tool-call auditor. Output JSON only.",
                    prompt,
                    temperature=0.0,
                )
            )
            return not bool(res.get("is_callable", False))
        except Exception:
            return True

    workers = 1 if dry_run else max(1, int(concurrency))

    for slice_name, target_n in split_targets.items():
        produced = slice_counts[slice_name]
        existing_nums = [
            int(s.sample_id.split("::")[2])
            for s in verified_samples
            if str(s.metadata.get("slice", "")) == slice_name
            and len(s.sample_id.split("::")) >= 3
            and s.sample_id.split("::")[2].isdigit()
        ]
        attempt = max(existing_nums, default=0)
        max_attempts = attempt + max((target_n - produced) * 3, 10)
        if produced >= target_n:
            print(f"[{slice_name}] already complete via resume ({produced}/{target_n})", flush=True)
            continue
        while produced < target_n and attempt < max_attempts:
            needed = target_n - produced
            wave_n = min(max(needed, 1), workers, max_attempts - attempt)
            wave_tasks: List[Tuple[int, str, str]] = []
            for _ in range(wave_n):
                attempt += 1
                raw_generated += 1
                style = STYLE_VARIANTS[(attempt + rng.randint(0, 100)) % len(STYLE_VARIANTS)]
                theme = THEME_POOL[(attempt - 1) % len(THEME_POOL)]
                wave_tasks.append((attempt, style, theme))

            wave_results: List[Tuple[int, Optional[Dict[str, Any]], str]] = []
            if workers == 1:
                for att, st, th in wave_tasks:
                    raw, st_reason = _generate_one(slice_name, att, st, th)
                    wave_results.append((att, raw, st_reason))
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    fut_map = {
                        pool.submit(_generate_one, slice_name, att, st, th): att
                        for att, st, th in wave_tasks
                    }
                    for fut in as_completed(fut_map):
                        att = fut_map[fut]
                        raw, st_reason = fut.result()
                        wave_results.append((att, raw, st_reason))
                wave_results.sort(key=lambda x: x[0])

            # Validate + align candidates first, then run abstain sanity checks in PARALLEL
            validated_wave: List[Tuple[int, Dict[str, Any], UnifiedSample, Optional[str], str]] = []
            for att, raw, st_reason in wave_results:
                if raw is None:
                    reject_reasons[st_reason] = reject_reasons.get(st_reason, 0) + 1
                    continue

                pair_id = f"v6p::{slice_name}::{att}" if isinstance(raw.get("pair_member"), dict) else None
                sid = f"v6s::{slice_name}::{att}"
                try:
                    sample, reason = auto_label_and_validate(
                        raw,
                        slice_name=slice_name,
                        sample_id=sid,
                        generator_model=gen_model,
                        verifier_model=ver_model,
                        aligner=aligner,
                        pair_id=pair_id,
                    )
                except Exception as exc:
                    reject_reasons[f"validate_err:{type(exc).__name__}"] = (
                        reject_reasons.get(f"validate_err:{type(exc).__name__}", 0) + 1
                    )
                    continue
                if sample is None:
                    reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
                    continue

                coll = _has_eval_collision(sample)
                if coll is not None:
                    reject_reasons[coll] = reject_reasons.get(coll, 0) + 1
                    continue

                validated_wave.append((att, raw, sample, pair_id, sid))

            abstain_ok_map: Dict[int, bool] = {}
            if slice_name in ("G4_normal_hard_neg", "G4_agentic_hard_neg") and validated_wave and not dry_run:
                if workers == 1:
                    for att, _, sample, _, _ in validated_wave:
                        abstain_ok_map[att] = _abstain_sanity_check(sample)
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        f_ab = {
                            pool.submit(_abstain_sanity_check, sample): att
                            for att, _, sample, _, _ in validated_wave
                        }
                        for fut in as_completed(f_ab):
                            abstain_ok_map[f_ab[fut]] = fut.result()

            for att, raw, sample, pair_id, sid in validated_wave:
                if produced >= target_n:
                    break
                if slice_name in ("G4_normal_hard_neg", "G4_agentic_hard_neg") and not abstain_ok_map.get(att, True):
                    reject_reasons["abstain_false_negative_caught"] = (
                        reject_reasons.get("abstain_false_negative_caught", 0) + 1
                    )
                    continue

                if ver_client is not None:
                    def _verify(s: UnifiedSample) -> Dict[str, Any]:
                        prompt = (
                            f"Tools: {json.dumps([t.name for t in s.tools])}\n"
                            f"Context: {json.dumps(s.recent_context)}\n"
                            f"Utterance: {s.utterance}\n"
                            'Return JSON: {"abstain": bool, "tool_name": str|null, "arguments": {}}'
                        )
                        return extract_json_object(
                            ver_client.complete_json("Solve the tool call strictly.", prompt, temperature=0.0)
                        )

                    ok_v, v_reason = verify_sample_independently(sample, _verify)
                    if not ok_v:
                        reject_reasons[v_reason] = reject_reasons.get(v_reason, 0) + 1
                        continue

                verified_samples.append(sample)
                seen_utts.add((sample.utterance or "").strip().lower())
                with open(ckpt_path, "a") as _ck:
                    _ck.write(json.dumps(sample_to_json_dict(sample)) + "\n")
                produced += 1
                slice_counts[slice_name] += 1

                if slice_name == "G4_decision_hard_neg" and raw.get("pair_member") and produced < target_n:
                    pm = dict(raw)
                    pm["utterance"] = raw["pair_member"].get("utterance", "")
                    pm["ground_truth_calls"] = raw["pair_member"].get("ground_truth_calls", [])
                    pm["expected_abstain"] = raw["pair_member"].get("expected_abstain", False)
                    pm.pop("pair_member", None)
                    sample_b, reason_b = auto_label_and_validate(
                        pm,
                        slice_name=slice_name,
                        sample_id=f"{sid}::b",
                        generator_model=gen_model,
                        verifier_model=ver_model,
                        aligner=aligner,
                        pair_id=pair_id,
                    )
                    if sample_b is not None and _has_eval_collision(sample_b) is None:
                        verified_samples.append(sample_b)
                        seen_utts.add((sample_b.utterance or "").strip().lower())
                        with open(ckpt_path, "a") as _ck:
                            _ck.write(json.dumps(sample_to_json_dict(sample_b)) + "\n")
                        produced += 1
                        slice_counts[slice_name] += 1
                    else:
                        reject_reasons[reason_b] = reject_reasons.get(reason_b, 0) + 1
        print(f"[{slice_name}] verified={produced}/{target_n} (attempts={attempt})", flush=True)

    # Final blocking contamination gate (eval_samples already pre-loaded)
    gate_report = verify_v6_synthetic_no_contamination(verified_samples, eval_samples=eval_samples)

    by_slice: Dict[str, List[UnifiedSample]] = {}
    for s in verified_samples:
        by_slice.setdefault(str(s.metadata.get("slice", "unknown")), []).append(s)

    audit_samples: List[UnifiedSample] = []
    train_samples: List[UnifiedSample] = []
    per_slice_audit = max(1, audit_target // max(len(by_slice), 1))
    for sl, items in sorted(by_slice.items()):
        rng.shuffle(items)
        # Keep pairs together when carving audit vs train
        taken_audit = 0
        for s in items:
            if taken_audit < per_slice_audit and not s.metadata.get("pair_id"):
                s.split = Split.DEV
                audit_samples.append(s)
                taken_audit += 1
            else:
                s.split = Split.TRAIN
                train_samples.append(s)

    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "v6_synth_train.jsonl")
    audit_path = os.path.join(output_dir, "v6_synth_dev_audit.jsonl")
    for path, rows in ((train_path, train_samples), (audit_path, audit_samples)):
        with open(path, "w") as fh:
            for r in rows:
                fh.write(json.dumps(sample_to_json_dict(r)) + "\n")

    manifest_path = write_v6_synthetic_manifest(
        output_dir,
        written_files={"train": train_path, "dev_audit": audit_path},
        gate_report=gate_report,
        slice_counts=slice_counts,
        generator_model=gen_model,
        verifier_model=ver_model,
        raw_generated=raw_generated,
        verified_kept=len(verified_samples),
        seed=seed,
        mode=mode,
    )
    return {
        "manifest_path": manifest_path,
        "train_count": len(train_samples),
        "audit_count": len(audit_samples),
        "slice_counts": slice_counts,
        "raw_generated": raw_generated,
        "reject_reasons": reject_reasons,
        "gate": gate_report["status"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SpanCall v6 offline synthetic data generator")
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--output-dir", default="data/v6_synthetic")
    parser.add_argument("--eval-dir", default=None, help="Directory of eval JSONL files for decontamination")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Run local deterministic mock generation")
    parser.add_argument("--max-per-slice", type=int, default=None)
    parser.add_argument("--scale", type=float, default=None, help="Fraction of 5K full split (e.g. 0.30 for 30%)")
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()

    summary = run_generation(
        mode=args.mode,
        output_dir=args.output_dir,
        seed=args.seed,
        dry_run=args.dry_run,
        max_per_slice=args.max_per_slice,
        eval_dir=args.eval_dir,
        concurrency=args.concurrency,
        scale=args.scale,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
