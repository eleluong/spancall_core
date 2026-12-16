"""Unit tests for SpanCall v5 zero-contamination gate and split-before-augment flow."""

from __future__ import annotations

import json
import os

import pytest

from spancall.data.augment import DataAugmenter
from spancall.data.contamination import (
    DECIDEBENCH_CANARY_GUID,
    ContaminationError,
    verify_no_contamination,
    write_v5_manifest,
)
from spancall.data.mix import DatasetMixer
from spancall.data.schema import (
    GroundTruthCall,
    ParameterSchema,
    Split,
    Stratum,
    ToolDefinition,
    UnifiedSample,
)


def _make_sample(
    sid: str,
    tool_name: str,
    utterance: str,
    args: dict[str, str],
    *,
    conv_id: str | None = None,
    stratum: Stratum = Stratum.F,
    recent_context: list[dict[str, str]] | None = None,
) -> UnifiedSample:
    params = [
        ParameterSchema(name=k, description=k, param_type="string", required=True)
        for k in args
    ]
    return UnifiedSample(
        sample_id=sid,
        source_dataset="test",
        utterance=utterance,
        tools=[ToolDefinition(name=tool_name, description=tool_name, parameters=params)],
        ground_truth_calls=[GroundTruthCall(tool_name=tool_name, arguments=args)] if args else [],
        recent_context=recent_context or [],
        stratum=stratum,
        metadata={
            "root_sample_id": sid,
            **({"source_conversation_id": conv_id} if conv_id else {}),
        },
    )


def test_v5_finalize_splits_passes_contamination_gate() -> None:
    samples = []
    for t_idx in range(6):
        tool = f"tool_{t_idx}"
        for i in range(6):
            samples.append(
                _make_sample(
                    f"{tool}-{i}",
                    tool,
                    f"Move from paris to london via {tool} #{i}",
                    {"origin": "paris", "dest": "london"},
                    conv_id=f"conv-{t_idx}-{i}",
                )
            )
    mixer = DatasetMixer(
        share_natural_f=0.72,
        share_paraphrase_f=0.0,
        share_swap_distractors=0.10,
        share_abstention_a=0.18,
        seed=42,
    )
    schema_splits = mixer.partition_by_schema(
        samples,
        test_schema_ratio=0.18,
        calib_ratio=0.15,
        dev_ratio=0.15,
        seed=42,
        group_by="gt_tool",
    )
    aug = DataAugmenter(
        enable_shuffling=True,
        enable_swaps=True,
        enable_paraphrase=False,
        enable_distractors=False,
        enable_adversarial_markers=False,
        seed=42,
    )
    final = mixer.finalize_splits(
        schema_splits, train_mix=True, augmenter=aug, seed=42, v5_mode=True
    )
    assert set(final.keys()) == {
        Split.TRAIN,
        Split.DEV,
        Split.CALIB,
        Split.TEST_ID,
        Split.TEST_OOD_SCHEMA,
    }
    report = verify_no_contamination(final, source_name="unit_test")
    assert report["status"] == "PASS"


def test_contamination_gate_catches_leaks() -> None:
    s_train = _make_sample("a1", "t1", "hello", {"x": "hello"}, conv_id="c1")
    s_eval_root_leak = _make_sample("a1::copy", "t1", "different text", {"x": "different"})
    s_eval_root_leak.metadata["root_sample_id"] = "a1"

    with pytest.raises(ContaminationError, match="root_sample_id"):
        verify_no_contamination({Split.TRAIN: [s_train], Split.TEST_ID: [s_eval_root_leak]})

    s_utt_leak = _make_sample("u2", "t2", "  HELLO  ", {"x": "hello"})
    with pytest.raises(ContaminationError, match="utterance"):
        verify_no_contamination({Split.TRAIN: [s_train], Split.TEST_ID: [s_utt_leak]})

    s_ood_tool_leak = _make_sample("b1", "t1", "world", {"x": "world"})
    with pytest.raises(ContaminationError, match="gt_tool"):
        verify_no_contamination({Split.TRAIN: [s_train], Split.TEST_OOD_SCHEMA: [s_ood_tool_leak]})

    s_ctx_leak = _make_sample(
        "c1",
        "t2",
        "next",
        {"x": "next"},
        recent_context=[{"key": "reply_0", "value": "<tool_call>{\"name\":\"t2\"}</tool_call>"}],
    )
    with pytest.raises(ContaminationError, match="<tool_call>"):
        verify_no_contamination({Split.TEST_ID: [s_ctx_leak]})

    s_canary = _make_sample("d1", "t3", f"test {DECIDEBENCH_CANARY_GUID}", {"x": "test"})
    with pytest.raises(ContaminationError, match="canary"):
        verify_no_contamination({Split.TRAIN: [s_canary]})


def test_write_v5_manifest(tmp_path) -> None:
    p = tmp_path / "hermes_train.jsonl"
    p.write_text('{"sample_id": "1"}\n', encoding="utf-8")
    mpath = write_v5_manifest(
        str(tmp_path),
        written_paths_by_source={"hermes": {"train": str(p)}},
        gate_reports={"hermes": {"status": "PASS"}},
        seed=42,
    )
    assert os.path.isfile(mpath)
    data = json.loads(open(mpath, encoding="utf-8").read())
    assert data["spec_version"] == "v5"
    assert "hermes/train" in data["files"]
    assert len(data["files"]["hermes/train"]["sha256"]) == 64
