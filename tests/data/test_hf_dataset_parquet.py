"""Round-trip tests for transparent Hugging Face Parquet export and loading."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from scripts.data.push_v4_dataset_hf import _stream_jsonl_to_parquet
from spancall.data.schema import (
    GroundTruthCall,
    ParameterSchema,
    SpanTarget,
    Split,
    Stratum,
    ToolDefinition,
    UnifiedSample,
    hf_row_to_sample_dict,
)


def _sample_record(with_recent: bool = True) -> dict:
    return {
        "sample_id": "hermes::ex_1" if with_recent else "xlam::ex_2",
        "source_dataset": "hermes-function-calling-v1" if with_recent else "xlam-60k",
        "utterance": "Book a flight from Hanoi to Da Nang tomorrow.",
        "tools": [
            {
                "name": "book_flight",
                "description": "Book a flight",
                "parameters": [
                    {
                        "name": "origin",
                        "description": "Origin city",
                        "param_type": "string",
                        "required": True,
                        "enum_values": None,
                        "default": None,
                    },
                    {
                        "name": "date",
                        "description": "Travel date",
                        "param_type": "date",
                        "required": True,
                        "enum_values": None,
                        "default": None,
                    },
                ],
            }
        ],
        "ground_truth_calls": [
            {
                "tool_name": "book_flight",
                "arguments": {"origin": "Hanoi", "date": "2026-10-24"},
                "call_id": None,
            }
        ],
        "recent_context": (
            [{"key": "t0_user", "value": "I live in Hanoi", "source": "conversation"}]
            if with_recent
            else []
        ),
        "current_time_iso": "2026-10-23" if with_recent else None,
        "stratum": "F",
        "target_spans": {
            "origin": [
                {
                    "param_name": "origin",
                    "target_type": "utterance_span",
                    "char_start": 19,
                    "char_end": 24,
                    "token_start": None,
                    "token_end": None,
                    "value": "Hanoi",
                    "source": "utterance",
                }
            ]
        },
        "split": "train",
        "metadata": {"config": "func_calling", "h4_reasons": {"origin": "OK"}},
    }


def test_transparent_parquet_round_trip(tmp_path: Path) -> None:
    recs = [_sample_record(with_recent=True), _sample_record(with_recent=False)]
    src_jsonl = tmp_path / "sample.jsonl"
    dst_pq = tmp_path / "sample.parquet"
    src_jsonl.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    n = _stream_jsonl_to_parquet(src_jsonl, dst_pq, batch_size=1)
    assert n == 2

    table = pq.read_table(dst_pq)
    cols = set(table.column_names)
    assert "payload_json" not in cols
    assert {
        "sample_id",
        "source_dataset",
        "split",
        "stratum",
        "n_calls",
        "n_tools",
        "tool_names",
        "gt_tool_names",
        "utterance",
        "current_time_iso",
        "recent_context",
        "tools_json",
        "ground_truth_calls_json",
        "target_spans_json",
        "metadata_json",
    }.issubset(cols)

    rows = table.to_pylist()
    assert rows[0]["n_calls"] == 1
    assert rows[0]["n_tools"] == 1
    assert rows[0]["tool_names"] == ["book_flight"]
    assert rows[0]["gt_tool_names"] == ["book_flight"]
    assert rows[0]["utterance"] == recs[0]["utterance"]
    assert rows[1]["current_time_iso"] is None

    for orig_dict, pq_row in zip(recs, rows):
        expected = UnifiedSample.from_dict(orig_dict)
        reconstructed = UnifiedSample.from_hf_row(pq_row)
        assert reconstructed == expected


def test_legacy_payload_json_fallback() -> None:
    rec = _sample_record(with_recent=True)
    legacy_row = {
        "sample_id": rec["sample_id"],
        "payload_json": json.dumps(rec),
    }
    assert hf_row_to_sample_dict(legacy_row) == rec
    assert UnifiedSample.from_hf_row(legacy_row) == UnifiedSample.from_dict(rec)
