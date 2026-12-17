"""Unit tests for the <=3k SpanCall v5 continual-training dataset builder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.data.build_v5_continual_mix import (
    build_agent_trace_splits,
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


def _make_dummy_sample(
    sample_id: str, source: str, multihop: bool = False, n_calls: int = 1
) -> UnifiedSample:
    recent = [{"key": "t1_get_order_order_id", "value": "ORD-42"}] if multihop else []
    calls = (
        [GroundTruthCall(tool_name="cancel_order", arguments={"order_id": "ORD-42"})]
        if n_calls == 1
        else []
    )
    return UnifiedSample(
        sample_id=sample_id,
        source_dataset=source,
        utterance="Cancel order ORD-42 please" if n_calls == 1 else "Just saying hello!",
        tools=[
            ToolDefinition(
                name="cancel_order",
                description="Cancel an order",
                parameters=[
                    ParameterSchema(name="order_id", description="Order ID", param_type="string")
                ],
            )
        ],
        ground_truth_calls=calls,
        recent_context=recent,
        stratum=Stratum.F if n_calls == 1 else Stratum.A,
        split=Split.TRAIN,
        metadata={"trajectory_id": sample_id.rsplit("_t", 1)[0]},
    )


def _dump_samples(path: Path, samples: list[UnifiedSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(sample_to_dict(s), default=_enum_aware_default) + "\n")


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


def test_build_v5_continual_mix_end_to_end_and_cap(tmp_path: Path) -> None:
    db_ex = tmp_path / "examples.jsonl"
    db_te = tmp_path / "test.jsonl"
    examples = _make_decide_examples(n_schemas=10, per_schema=4)
    db_ex.write_text("\n".join(json.dumps(x) for x in examples) + "\n", encoding="utf-8")
    db_te.write_text(
        json.dumps({**examples[0], "id": "test_999", "state": '{"message":"unique test state"}'})
        + "\n",
        encoding="utf-8",
    )

    agent_local = tmp_path / "agent.jsonl"
    agent_rows = [
        _make_dummy_sample(f"traj{i}_t{t}", "hermes_agent_traces", multihop=(t > 0))
        for i in range(15)
        for t in range(3)
    ]
    _dump_samples(agent_local, agent_rows)

    v5_dir = tmp_path / "processed_v5"
    for src in ("hermes", "xlam"):
        _dump_samples(
            v5_dir / f"{src}_train.jsonl",
            [_make_dummy_sample(f"{src}_tr_{i}", src) for i in range(30)],
        )
        _dump_samples(
            v5_dir / f"{src}_dev.jsonl",
            [_make_dummy_sample(f"{src}_dv_{i}", src) for i in range(10)],
        )

    out_dir = tmp_path / "out_mix"
    manifest = build_continual_mix(
        out_dir=out_dir,
        decidebench_examples_path=db_ex,
        decidebench_test_path=db_te,
        local_v5_dir=v5_dir,
        agent_traces_local=agent_local,
        n_decide=40,
        n_agent=20,
        n_replay_per_source=15,
        n_dev_agent=5,
        n_dev_replay_per_source=5,
        seed=42,
    )
    assert manifest["version"] == "v5_continual_3k"
    assert manifest["train_total"] == 90
    assert manifest["decidebench_test_leak_checked"] is True
    assert (out_dir / "train.jsonl").is_file()
    assert (out_dir / "dev_decide_unseen.jsonl").is_file()
    assert (out_dir / "dev_agent.jsonl").is_file()
    assert (out_dir / "dev_replay.jsonl").is_file()


def test_build_v5_continual_mix_rejects_over_3k_and_test_leak(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="hard cap"):
        build_continual_mix(
            out_dir=tmp_path / "bad",
            n_decide=1000,
            n_agent=1500,
            n_replay_per_source=500,
        )

    db_ex = tmp_path / "examples.jsonl"
    db_te = tmp_path / "test.jsonl"
    examples = _make_decide_examples(n_schemas=5, per_schema=2)
    db_ex.write_text("\n".join(json.dumps(x) for x in examples) + "\n", encoding="utf-8")
    db_te.write_text(json.dumps(examples[0]) + "\n", encoding="utf-8")

    agent_local = tmp_path / "agent.jsonl"
    _dump_samples(agent_local, [_make_dummy_sample(f"t{i}_t1", "agent", True) for i in range(6)])
    v5_dir = tmp_path / "processed_v5"
    for src in ("hermes", "xlam"):
        _dump_samples(v5_dir / f"{src}_train.jsonl", [_make_dummy_sample(f"{src}_{i}", src) for i in range(5)])
        _dump_samples(v5_dir / f"{src}_dev.jsonl", [_make_dummy_sample(f"{src}_d_{i}", src) for i in range(2)])

    with pytest.raises(RuntimeError, match="leakage"):
        build_continual_mix(
            out_dir=tmp_path / "leak",
            decidebench_examples_path=db_ex,
            decidebench_test_path=db_te,
            local_v5_dir=v5_dir,
            agent_traces_local=agent_local,
            n_decide=10,
            n_agent=2,
            n_replay_per_source=2,
            n_dev_agent=1,
            n_dev_replay_per_source=1,
        )


def test_agent_trace_splits_stratified_diversity_and_tool_cap(tmp_path: Path) -> None:
    """Dominant tools (e.g. terminal) must be capped so minority categories/tools are represented."""
    rows: list[UnifiedSample] = []

    def _mk(tid: str, tool: str, cat: str, cfg: str, multihop: bool) -> UnifiedSample:
        s = _make_dummy_sample(f"{tid}_t1", "hermes_agent_traces", multihop=multihop)
        s.tools = [
            ToolDefinition(
                name=tool,
                description=f"Run {tool}",
                parameters=[ParameterSchema(name="arg1", description="A1", param_type="string")],
            )
        ]
        s.ground_truth_calls = [GroundTruthCall(tool_name=tool, arguments={"arg1": "val"})]
        s.metadata = {"trajectory_id": tid, "category": cat, "agent_config": cfg}
        return s

    # 80 skewed trajectories calling 'terminal' + 6 minority tools (10 trajs each) across 2 configs
    for i in range(80):
        rows.append(_mk(f"dom_{i}", "terminal", "coding", "kimi" if i % 2 == 0 else "glm-5.1", True))
    minority = [
        ("get_order", "retail"),
        ("modify_booking", "airline"),
        ("search_kb", "support"),
        ("create_ticket", "ops"),
        ("check_policy", "compliance"),
        ("refund_item", "finance"),
    ]
    for tool, cat in minority:
        for i in range(10):
            rows.append(_mk(f"{tool}_{i}", tool, cat, "kimi" if i % 2 == 0 else "glm-5.1", i % 3 != 0))

    local_path = tmp_path / "skewed_agent.jsonl"
    _dump_samples(local_path, rows)

    train, dev, stats = build_agent_trace_splits(
        n_train_target=35,
        n_dev_target=8,
        max_per_tool=6,
        local_jsonl=local_path,
        seed=42,
    )
    assert len(train) == 35
    assert stats["max_tool_count_observed"] <= 6
    assert stats["unique_tools"] == 7
    assert stats["unique_categories"] == 7
    assert stats["top_10_tools"]["terminal"] <= 6
    # Balanced across kimi and glm-5.1
    assert abs(stats["train_by_config"]["kimi"] - stats["train_by_config"]["glm-5.1"]) <= 2
    assert "1_arg" in stats["train_by_arg_count"]


def test_tensorize_jsonl_split_keeps_tool_and_zero_param_decide_rows(tmp_path: Path) -> None:
    """Regression test: tensorize_jsonl_split must pass mask_builder to tensorize_sample_lean."""
    from spancall.workflows.tensorize import tensorize_jsonl_split

    class _WhitespaceTok:
        pad_token_id = 0
        cls_token_id = 1
        sep_token_id = 2

        def __init__(self) -> None:
            self._vocab: dict[str, int] = {"<pad>": 0, "<cls>": 1, "<sep>": 2}

        def _id(self, tok: str) -> int:
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
            return self._vocab[tok]

        def __call__(self, text: str, return_offsets_mapping: bool = False, truncation: bool = True, max_length: int = 8192, add_special_tokens: bool = True):
            ids = [self.cls_token_id] if add_special_tokens else []
            offsets = [(0, 0)] if add_special_tokens else []
            i = 0
            n = len(text)
            while i < n:
                while i < n and text[i].isspace():
                    i += 1
                if i >= n:
                    break
                j = i
                while j < n and not text[j].isspace():
                    j += 1
                ids.append(self._id(text[i:j]))
                offsets.append((i, j))
                i = j
            if add_special_tokens:
                ids.append(self.sep_token_id)
                offsets.append((0, 0))
            out: dict = {"input_ids": ids[:max_length], "attention_mask": [1] * len(ids[:max_length])}
            if return_offsets_mapping:
                out["offset_mapping"] = offsets[:max_length]
            return out

    decide_s = decidebench_item_to_sample(_make_decide_examples(1, 3)[0], perm_idx=0)
    tool_s = _make_dummy_sample("s1_t0", "hermes", multihop=False)
    # Give tool_s an explicit target_span so it has positive pointer supervision
    start = tool_s.utterance.index("ORD-42")
    tool_s.target_spans = {"0:order_id": [{"start": start, "end": start + len("ORD-42"), "source": "utterance"}]}

    pairs = [
        (json.dumps(sample_to_dict(decide_s), default=_enum_aware_default), 0),
        (json.dumps(sample_to_dict(tool_s), default=_enum_aware_default), 0),
    ]
    st = tensorize_jsonl_split(
        "t2",
        pairs,
        out_dir=tmp_path / "tensors",
        tokenizer=_WhitespaceTok(),
        is_train=True,
        max_seq_len=512,
        max_span_width=8,
        num_workers=1,
    )
    assert st["kept"] == 2, f"Expected both DecideBench & tool rows kept, got {st}"
    assert not st["drops"], f"Unexpected drops: {st['drops']}"


