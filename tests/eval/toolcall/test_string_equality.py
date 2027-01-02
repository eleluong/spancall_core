"""Exact argument matching across scalar, nested, and typed payloads."""

from datetime import date, datetime, timedelta, timezone

import pytest

from spancall.data.schema import UnifiedSample
from spancall.eval.toolcall.evaluator import ToolCallEvaluator, payload_equal


@pytest.mark.parametrize(
    "left,right",
    [
        ("0123456789", "0123456789 other"),
        ("a complete sentence", "a complete sentence."),
        ("https://example.org", "https://example.org/api"),
        ("2026-01-01", "2026-01-01 report"),
        ("2026-02-29", "2026-02-29T00:00:00"),
        ("2026-01-01", "2026-01-01T00:00:01"),
        ("2026-01-01", "2026-01-01T12:00:00"),
        ("2026-01-01T09:00", "2026-01-01T09:00:30"),
        ("2026-01-01T09:00:00", "2026-01-01T09:00:00Z"),
        ("2026-01-01T09:00:00Z", "2026-01-01T09:00:00+01:00"),
        ("2026-01-01T09:00:00.123456", "2026-01-01T09:00:00.1234567"),
        ("2026-01-01T09:00:00+01:60", "2026-01-01T09:00:00+02:00"),
        ("2026-01-01", "2026-01-01X00:00:00"),
        ("2026-01-01", "2026-01-01T00"),
        (date(2026, 1, 1), ""),
        (date(2026, 1, 1), "2026"),
        (date(2026, 1, 1), "2026-01-01x"),
        (datetime(2026, 1, 1, 11), "2026-01-01"),
        (datetime(2026, 1, 1), "2026-01-01T00:00:00.1"),
    ],
)
def test_reject_prefixes_and_distinct_times(left, right):
    assert not payload_equal({"x": left}, {"x": right})
    assert not payload_equal({"x": right}, {"x": left})


@pytest.mark.parametrize(
    "left,right",
    [
        ("  abcdefghij ", "abcdefghij"),
        ("2026-02-31", "2026-02-31"),
        ("2024-02-29", "2024-02-29T00:00:00"),
        ("2024-02-29 00:00", "2024-02-29T00:00:00.000"),
        ("2024-02-29T23:00:00Z", "2024-03-01T00:00:00+01:00"),
        ("2024-02-29T01:02:03.1", "2024-02-29T01:02:03.100000"),
        (date(2024, 2, 29), " 2024-02-29 "),
        (date(2024, 2, 29), datetime(2024, 2, 29)),
        (datetime(2024, 2, 29, 15, 1), "2024-02-29 15:01:00"),
        (datetime(2024, 3, 1, tzinfo=timezone(timedelta(hours=1))), "2024-02-29T23:00:00Z"),
        (15, "15.0"),
        (True, "yes"),
    ],
)
def test_preserve_normalizations(left, right):
    assert payload_equal({"x": left}, {"x": right})
    assert payload_equal({"x": right}, {"x": left})


def test_nested_prefix_mismatch_propagates_to_primary_set_and_param_scores():
    sample = UnifiedSample.from_dict(
        {
            "sample_id": "s",
            "ground_truth_calls": [
                {"tool_name": "send", "arguments": {"lines": [{"text": "abcdefghij!"}]}}
            ],
        }
    )
    pred = {"hit": True, "tool_name": "send", "payload": {"lines": [{"text": "abcdefghij"}]}}
    metrics = ToolCallEvaluator().evaluate([sample], [pred])
    assert metrics.tool_accuracy == 1
    assert metrics.exact_payload_match == metrics.call_exact_set_match == metrics.param_f1 == 0
    assert metrics.error_wrong_value == 1
