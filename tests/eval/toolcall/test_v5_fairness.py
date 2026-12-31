"""Unit tests for v5 evaluation fairness, Stratum A breakdown, and cluster bootstrap."""

from __future__ import annotations

import pytest

from spancall.data.schema import (
    GroundTruthCall,
    ParameterSchema,
    Stratum,
    ToolDefinition,
    UnifiedSample,
)
from spancall.eval.toolcall.evaluator import ToolCallEvaluator, payload_equal
from spancall.eval.v5_stats import (
    assert_unique_sample_ids,
    paired_cluster_bootstrap,
    stratify_by_arg_count,
)


def _sample(sid: str, tool: str, args: dict, stratum: Stratum = Stratum.F) -> UnifiedSample:
    params = [
        ParameterSchema(name=k, description=k, param_type="string", required=True)
        for k in args
    ]
    return UnifiedSample(
        sample_id=sid,
        source_dataset="test",
        utterance="test",
        tools=[ToolDefinition(name=tool, description=tool, parameters=params)],
        ground_truth_calls=[GroundTruthCall(tool_name=tool, arguments=args)] if tool else [],
        stratum=stratum,
    )


def test_abstention_never_gets_exact_match_credit() -> None:
    ev = ToolCallEvaluator()
    s = _sample("s1", "book", {"city": "Paris"})
    # SpanCall abstains (hit=False) while leaving candidate payload populated
    pred = {
        "sample_id": "s1",
        "hit": False,
        "tool_name": "book",
        "payload": {"city": "Paris"},
    }
    row = ev._score_one(s, pred, s.ground_truth_calls[0])
    assert row["correct"] is False
    assert row["tool_correct"] is False
    assert row["uncommitted_payload_match"] is True


def test_stratum_a_three_way_breakdown() -> None:
    ev = ToolCallEvaluator()
    s1 = _sample("a1", "book", {"city": "Paris"}, stratum=Stratum.A)
    s2 = _sample("a2", "book", {"city": "Rome"}, stratum=Stratum.A)
    s3 = _sample("a3", "", {}, stratum=Stratum.A)  # true negative
    preds = [
        {"sample_id": "a1", "hit": True, "tool_name": "book", "payload": {"city": "Paris"}},
        {"sample_id": "a2", "hit": False, "tool_name": None, "payload": None},
        {"sample_id": "a3", "hit": True, "tool_name": "book", "payload": {"city": "Berlin"}},
    ]
    m = ev.evaluate([s1, s2, s3], preds)
    a_sum = m.metrics_by_stratum["A"]
    assert a_sum["stratum_a_correct_call_rate"] == pytest.approx(1 / 3)
    assert a_sum["stratum_a_no_call_rate"] == pytest.approx(1 / 3)
    assert a_sum["stratum_a_wrong_call_rate"] == pytest.approx(1 / 3)


def test_payload_equal_renests_dotted_keys() -> None:
    gt = {"user": {"name": "Alice", "age": 30}}
    pred_dotted = {"user.name": "Alice", "user.age": 30}
    assert payload_equal(gt, pred_dotted) is True


def test_unique_sample_id_guard_and_cluster_bootstrap() -> None:
    with pytest.raises(ValueError, match="duplicate sample_id"):
        assert_unique_sample_ids([{"sample_id": "x"}, {"sample_id": "x"}], label="eval")

    res = paired_cluster_bootstrap(
        [1, 1, 1, 1, 0, 1, 1, 1],
        [0, 0, 1, 0, 0, 0, 1, 0],
        ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4"],
        n_boot=1000,
        seed=42,
    )
    assert res["n_clusters"] == 4.0
    assert res["diff"] > 0.0
    assert 0.0 < res["p_two_sided"] <= 1.0


def test_stratify_by_arg_count() -> None:
    ev = ToolCallEvaluator()
    s1 = _sample("1", "t", {"a": "1"})
    s2 = _sample("2", "t", {"a": "1", "b": "2"})
    s3 = _sample("3", "t", {"a": "1", "b": "2", "c": "3"})
    preds = {
        "1": {"sample_id": "1", "hit": True, "tool_name": "t", "payload": {"a": "1"}},
        "2": {"sample_id": "2", "hit": False, "tool_name": None, "payload": None},
        "3": {"sample_id": "3", "hit": True, "tool_name": "t", "payload": {"a": "1", "b": "2", "c": "3"}},
    }
    out = stratify_by_arg_count([s1, s2, s3], preds, ev)
    assert out["1_arg"]["exact_payload_match"] == 1.0
    assert out["2_arg"]["exact_payload_match"] == 0.0
    assert out["3plus_arg"]["exact_payload_match"] == 1.0


@pytest.mark.parametrize("payload", [None, {}, {"city": "Paris"}])
@pytest.mark.parametrize("hit", [False, True])
def test_true_negative_uses_decision_even_with_candidate_payload(hit, payload):
    sample = _sample("negative", "", {}, Stratum.A)
    pred = {"hit": hit, "tool_name": "book", "payload": payload, "payload_partial": {"x": 1}}
    ev = ToolCallEvaluator()
    row = ev._score_one(sample, pred, None)
    assert row["correct"] == row["tool_correct"] == (not hit)
    assert row["payload_equal"] == (payload is None)
    assert not row["gate_correct"]
    metrics = ev.evaluate([sample], [pred])
    assert metrics.exact_payload_match == float(not hit)
    a = metrics.metrics_by_stratum["A"]
    assert a["exact_payload_match"] == a["stratum_a_no_call_rate"] == float(not hit)
    assert a["stratum_a_wrong_call_rate"] == float(hit)
    assert a["stratum_a_correct_call_rate"] == 0


@pytest.mark.parametrize("stratum", [Stratum.F, Stratum.A])
def test_gold_zero_argument_call_still_requires_a_hit(stratum):
    sample = _sample("positive", "ping", {}, stratum)
    pred = {"hit": False, "tool_name": "ping", "payload": {}}
    ev = ToolCallEvaluator()
    assert ev.evaluate([sample], [pred]).exact_payload_match == 0
    assert ev.evaluate([sample], [dict(pred, hit=True)]).exact_payload_match == 1
