"""Unit tests for the <=3k SpanCall v4 continual-training dataset builder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.data.build_v4_continual_mix import (
    build_continual_mix,
    build_decidebench_splits,
    decidebench_item_to_sample,
)
from spancall.data.partition import _enum_aware_default, sample_to_dict
from spancall.data.schema import (
    GroundTruthCall,
    ParameterSchema,
    Split,
    Stratum,
    ToolDefinition,
    UnifiedSample,
)


def _make_decide_examples(n_schemas: int = 10, per_schema: int = 4) -> list[dict]:
    cats = ["support_intent", "returns_policy", "rollout_gate", "action_review", "claim_support"]
    out = []
    idx = 0
    for s in range(n_schemas):
        cat = cats[s % len(cats)]
        for j in range(per_schema):
            idx += 1
            out.append(
                {
                    "id": f"ex_{idx}",
                    "template_id": f"tmpl_{s}",
                    "category": cat,
                    "question": f"Policy question for schema {s}?",
                    "state": json.dumps({"message": f"User input {idx}", "run_id": f"r{idx}"}),
                    "options": [
                        {"key": "approve", "description": "Approve the request."},
                        {"key": "reject", "description": "Reject the request."},
                        {"key": "none", "description": "None of the above."},
                    ],
                    "gold": ["approve", "reject", "none"][j % 3],
                }
            )
    return out


def _make_dummy_sample(sample_id: str, source: str, multihop: bool = False) -> UnifiedSample:
    recent = [{"key": "t1_get_order_order_id", "value": "ORD-42"}] if multihop else []
    return UnifiedSample(
        sample_id=sample_id,
        source_dataset=source,
        utterance="Cancel order ORD-42 please",
        tools=[
            ToolDefinition(
                name="cancel_order",
                description="Cancel an order",
                parameters=[
                    ParameterSchema(name="order_id", description="Order ID", param_type="string")
                ],
            )
        ],
        ground_truth_calls=[
            GroundTruthCall(tool_name="cancel_order", arguments={"order_id": "ORD-42"})
        ],
        recent_context=recent,
        stratum=Stratum.F,
        split=Split.TRAIN,
        metadata={"trajectory_id": sample_id.rsplit("_t", 1)[0]},
    )


def test_decidebench_item_maps_none_and_zero_params() -> None:
    item = _make_decide_examples(1, 3)[2]  # gold == "none"
    s = decidebench_item_to_sample(item, option_order=[2, 0, 1], perm_idx=1)
    assert s.stratum == Stratum.F
    assert s.ground_truth_calls[0].tool_name == "other_intent"
    assert s.ground_truth_calls[0].arguments == {}
    assert all(len(t.parameters) == 0 for t in s.tools)
    assert s.metadata["no_distractor_pack"] is True
    assert [t.name for t in s.tools] == ["other_intent", "approve", "reject"]


def test_decidebench_schema_disjoint_and_repeat_cap() -> None:
    examples = _make_decide_examples(n_schemas=10, per_schema=4)
    train, dev, stats = build_decidebench_splits(
        examples, n_train_target=60, dev_schema_ratio=0.2, max_repeats_per_item=4, seed=42
    )
    assert len(train) == 60
    assert len(dev) > 0
    assert stats["max_repeats_observed"] <= 4
    train_tmpls = {s.metadata["template_id"] for s in train}
    dev_tmpls = {s.metadata["template_id"] for s in dev}
    assert train_tmpls.isdisjoint(dev_tmpls)


def test_build_continual_mix_enforces_3k_cap_and_leak_check(tmp_path: Path) -> None:
    examples = _make_decide_examples(n_schemas=10, per_schema=4)
    ex_path = tmp_path / "examples.jsonl"
    ex_path.write_text("\n".join(json.dumps(x) for x in examples) + "\n", encoding="utf-8")

    test_path = tmp_path / "test.jsonl"
    test_item = dict(examples[0])
    test_item["id"] = "test_only_1"
    test_item["state"] = json.dumps({"message": "Strictly held-out test state"})
    test_path.write_text(json.dumps(test_item) + "\n", encoding="utf-8")

    # Local agent traces & v4 replay
    agent_path = tmp_path / "agent.jsonl"
    agent_rows = [
        sample_to_dict(_make_dummy_sample(f"traj{i}_t{t}", "hermes_agent_traces", multihop=(t > 0)))
        for i in range(20)
        for t in range(3)
    ]
    agent_path.write_text(
        "\n".join(json.dumps(r, default=_enum_aware_default) for r in agent_rows) + "\n",
        encoding="utf-8",
    )

    v4_dir = tmp_path / "v4"
    v4_dir.mkdir()
    for src in ("hermes", "xlam"):
        for sp in ("train", "dev"):
            rows = [sample_to_dict(_make_dummy_sample(f"{src}_{sp}_{i}", src)) for i in range(25)]
            (v4_dir / f"{src}_{sp}.jsonl").write_text(
                "\n".join(json.dumps(r, default=_enum_aware_default) for r in rows) + "\n",
                encoding="utf-8",
            )

    # Hard cap check (> 3000 must raise)
    with pytest.raises(ValueError, match="exceeds hard cap"):
        build_continual_mix(
            out_dir=tmp_path / "bad",
            decidebench_examples_path=ex_path,
            local_v4_dir=v4_dir,
            agent_traces_local=agent_path,
            n_decide=1000,
            n_agent=1500,
            n_replay_per_source=500,
        )

    out_dir = tmp_path / "out"
    manifest = build_continual_mix(
        out_dir=out_dir,
        decidebench_examples_path=ex_path,
        decidebench_test_path=test_path,
        local_v4_dir=v4_dir,
        agent_traces_local=agent_path,
        n_decide=30,
        n_agent=20,
        n_replay_per_source=15,
        n_dev_agent=5,
        n_dev_replay_per_source=5,
        seed=42,
    )
    assert manifest["train_total"] == 30 + 20 + 30
    assert manifest["decidebench_test_leak_checked"] is True
    assert (out_dir / "train.jsonl").is_file()
    assert (out_dir / "dev_decide_unseen.jsonl").is_file()
    assert (out_dir / "dev_agent.jsonl").is_file()
    assert (out_dir / "dev_replay.jsonl").is_file()
    assert (out_dir / "manifest.json").is_file()
