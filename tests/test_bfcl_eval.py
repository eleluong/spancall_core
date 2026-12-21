"""Unit tests for BFCL v3 loader, AST evaluator, and evaluation notebook."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spancall.data.schema import Stratum
from spancall.data.sources.bfcl import (
    BFCLLoader,
    build_openai_tool_name_map,
    evaluate_bfcl_predictions,
    extract_bfcl_utterance,
    normalize_bfcl_type,
    paired_bootstrap_ci,
    sanitize_openai_tool_name,
    score_bfcl_prediction,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_normalize_bfcl_types() -> None:
    assert normalize_bfcl_type("dict") == "object"
    assert normalize_bfcl_type("float") == "number"
    assert normalize_bfcl_type("tuple") == "array"
    assert normalize_bfcl_type("hashmap") == "object"
    assert normalize_bfcl_type("arraylist") == "array"
    assert normalize_bfcl_type("long") == "integer"
    assert normalize_bfcl_type("any") == "string"
    assert normalize_bfcl_type("string", "date") == "date"


def test_extract_bfcl_utterance_with_system() -> None:
    q = [
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Book a flight to Hanoi."},
        ]
    ]
    utt, sys_prompt = extract_bfcl_utterance(q)
    assert sys_prompt == "You are a helpful assistant."
    assert "You are a helpful assistant." in utt
    assert "Book a flight to Hanoi." in utt


def test_openai_tool_name_sanitization_roundtrip(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "BFCL_v3_live_multiple.json",
        [
            {
                "id": "live_multiple_0",
                "question": [[{"role": "user", "content": "Change my latte to large."}]],
                "function": [
                    {
                        "name": "ChaDri.change_drink",
                        "description": "Change drink",
                        "parameters": {
                            "type": "dict",
                            "properties": {
                                "drink_id": {"type": "string"},
                                "prefs": {"type": "dict"},
                            },
                            "required": ["drink_id"],
                        },
                    }
                ],
            }
        ],
    )
    _write_jsonl(
        tmp_path / "possible_answer" / "BFCL_v3_live_multiple.json",
        [
            {
                "id": "live_multiple_0",
                "ground_truth": [
                    {
                        "ChaDri.change_drink": {
                            "drink_id": ["latte"],
                            "prefs": [{"size": ["large"]}, ""],
                        }
                    }
                ],
            }
        ],
    )

    samples = list(BFCLLoader(str(tmp_path), category="live_multiple").load())
    assert len(samples) == 1
    s = samples[0]
    assert s.stratum == Stratum.F
    assert s.tools[0].parameters[1].param_type == "object"

    o2s, s2o = build_openai_tool_name_map(s.tools)
    safe = o2s["ChaDri.change_drink"]
    assert safe == sanitize_openai_tool_name("ChaDri.change_drink")
    assert "." not in safe
    assert s2o[safe] == "ChaDri.change_drink"

    # Optional prefs omitted -> should pass
    v_ok = score_bfcl_prediction(
        s, {"hit": True, "tool_name": "ChaDri.change_drink", "payload": {"drink_id": "Latte"}}
    )
    assert v_ok["passed"] is True

    # Nested dict prefs provided -> should pass
    v_nested = score_bfcl_prediction(
        s,
        {
            "hit": True,
            "tool_name": "ChaDri.change_drink",
            "payload": {"drink_id": "latte", "prefs": {"size": "large"}},
        },
    )
    assert v_nested["passed"] is True

    # Wrong value -> value_mismatch
    v_bad = score_bfcl_prediction(
        s, {"hit": True, "tool_name": "ChaDri.change_drink", "payload": {"drink_id": "mocha"}}
    )
    assert v_bad["passed"] is False
    assert v_bad["error_type"] == "value_mismatch"


def test_bfcl_loader_and_evaluator_simple_and_irrelevance(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "BFCL_v3_simple.json",
        [
            {
                "id": "simple_0",
                "question": [[{"role": "user", "content": "Area of triangle base 10 height 5."}]],
                "function": [
                    {
                        "name": "calculate_triangle_area",
                        "description": "Area",
                        "parameters": {
                            "type": "dict",
                            "properties": {
                                "base": {"type": "integer"},
                                "height": {"type": "float"},
                                "unit": {"type": "string"},
                            },
                            "required": ["base", "height"],
                        },
                    }
                ],
            }
        ],
    )
    _write_jsonl(
        tmp_path / "possible_answer" / "BFCL_v3_simple.json",
        [
            {
                "id": "simple_0",
                "ground_truth": [
                    {
                        "calculate_triangle_area": {
                            "base": [10],
                            "height": [5],
                            "unit": ["units", ""],
                        }
                    }
                ],
            }
        ],
    )
    _write_jsonl(
        tmp_path / "BFCL_v3_irrelevance.json",
        [
            {
                "id": "irrel_0",
                "question": [[{"role": "user", "content": "What is the capital of France?"}]],
                "function": [
                    {
                        "name": "calculate_triangle_area",
                        "description": "Area",
                        "parameters": {
                            "type": "dict",
                            "properties": {"base": {"type": "integer"}},
                            "required": ["base"],
                        },
                    }
                ],
            }
        ],
    )

    simple = list(BFCLLoader(str(tmp_path), category="simple").load())
    irrel = list(BFCLLoader(str(tmp_path), category="irrelevance").load())
    assert irrel[0].stratum == Stratum.A

    # Float 5.0 matches int 5, optional unit omitted
    res_simple = evaluate_bfcl_predictions(
        simple,
        {
            "simple_0": {
                "hit": True,
                "tool_name": "calculate_triangle_area",
                "payload": {"base": 10, "height": 5.0},
                "latency_ms": 12.5,
            }
        },
    )
    assert res_simple["accuracy"] == 1.0
    assert res_simple["normal_n"] == 1
    assert res_simple["complex_n"] == 0

    # Irrelevance abstention passes; false hit fails
    res_irrel_ok = evaluate_bfcl_predictions(
        irrel, {"irrel_0": {"hit": False, "tool_name": None, "payload": None}}
    )
    assert res_irrel_ok["accuracy"] == 1.0
    res_irrel_bad = evaluate_bfcl_predictions(
        irrel,
        {"irrel_0": {"hit": True, "tool_name": "calculate_triangle_area", "payload": {"base": 1}}},
    )
    assert res_irrel_bad["accuracy"] == 0.0
    assert res_irrel_bad["error_counts"]["false_hit_on_irrelevance"] == 1

    ci = paired_bootstrap_ci([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], n_resamples=200, seed=42)
    assert ci["diff"] == pytest.approx(1.0)
    assert ci["ci_low"] == pytest.approx(1.0)


def test_bfcl_notebook_exists_and_valid_json() -> None:
    nb_path = Path("notebooks/eval/spancall_bfcl_eval.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8


def test_bfcl_combination_pipeline_end_to_end(tmp_path: Path) -> None:
    """Verify Router, Router+Schema, and HybridFill+Schema contracts & token accounting."""
    from spancall.eval.hybrid_fill import (
        build_hybrid_fill_request,
        finalize_hybrid_fill_row,
        merge_router_schema,
        plan_hybrid_fill,
    )
    from spancall.eval.llm_parity import LLMResponse, llm_pred_row, merge_with_fallback

    _write_jsonl(
        tmp_path / "BFCL_v3_simple.json",
        [
            {
                "id": "s_scalar",
                "question": [[{"role": "user", "content": "Area of triangle base 10 height 5."}]],
                "function": [
                    {
                        "name": "calc_area",
                        "description": "Area",
                        "parameters": {
                            "type": "dict",
                            "properties": {
                                "base": {"type": "integer"},
                                "height": {"type": "integer"},
                            },
                            "required": ["base", "height"],
                        },
                    }
                ],
            },
            {
                "id": "s_complex",
                "question": [
                    [{"role": "user", "content": "Filter items ['a', 'b'] with limit 2."}]
                ],
                "function": [
                    {
                        "name": "filter_items",
                        "description": "Filter",
                        "parameters": {
                            "type": "dict",
                            "properties": {
                                "items": {"type": "array", "items": {"type": "string"}},
                                "limit": {"type": "integer"},
                            },
                            "required": ["items", "limit"],
                        },
                    }
                ],
            },
        ],
    )
    _write_jsonl(
        tmp_path / "possible_answer" / "BFCL_v3_simple.json",
        [
            {"id": "s_scalar", "ground_truth": [{"calc_area": {"base": [10], "height": [5]}}]},
            {
                "id": "s_complex",
                "ground_truth": [{"filter_items": {"items": [["a", "b"]], "limit": [2]}}],
            },
        ],
    )

    samples = list(BFCLLoader(str(tmp_path), category="simple").load())
    sids = [s.sample_id for s in samples]

    # SpanCall gets scalar right, gets complex tool right with partial scalar `limit=2` but abstains
    lean_by_id = {
        "s_scalar": {
            "sample_id": "s_scalar",
            "hit": True,
            "status": "hit",
            "tool_name": "calc_area",
            "payload": {"base": 10, "height": 5},
            "payload_partial": {"base": 10, "height": 5},
            "latency_ms": 20.0,
            "features": {"prompt_tokens": 0, "completion_tokens": 0},
        },
        "s_complex": {
            "sample_id": "s_complex",
            "hit": False,
            "status": "abstain",
            "tool_name": "filter_items",
            "payload": None,
            "payload_partial": {"limit": 2},
            "missing_required": ["items"],
            "latency_ms": 25.0,
            "features": {"prompt_tokens": 0, "completion_tokens": 0},
        },
    }

    # LLM gets both right at 300 prompt + 50 completion tokens each
    llm_by_id = {
        "s_scalar": llm_pred_row(
            "s_scalar",
            LLMResponse(
                tool_calls=[{"tool_name": "calc_area", "payload": {"base": 10, "height": 5}}],
                prompt_tokens=300,
                completion_tokens=50,
                latency_ms=500.0,
            ),
            model="fake-llm",
        ),
        "s_complex": llm_pred_row(
            "s_complex",
            LLMResponse(
                tool_calls=[
                    {"tool_name": "filter_items", "payload": {"items": ["a", "b"], "limit": 2}}
                ],
                prompt_tokens=320,
                completion_tokens=60,
                latency_ms=600.0,
            ),
            model="fake-llm",
        ),
    }

    # 1. Router
    router_preds, n_fb = merge_with_fallback(lean_by_id, llm_by_id, sids)
    assert n_fb == 1
    ev_router = evaluate_bfcl_predictions(samples, router_preds)
    assert ev_router["accuracy"] == 1.0
    assert ev_router["llm_call_rate"] == pytest.approx(0.5)
    assert ev_router["mean_total_tokens"] == pytest.approx((0 + 380) / 2.0)

    # 2. Router+Schema
    rs_preds = merge_router_schema(samples, lean_by_id, llm_by_id)
    ev_rs = evaluate_bfcl_predictions(samples, rs_preds)
    assert ev_rs["accuracy"] == 1.0
    assert ev_rs["llm_call_rate"] == pytest.approx(0.5)

    # 3. HybridFill+Schema
    hf_preds = {}
    for s in samples:
        plan = plan_hybrid_fill(s, lean_by_id[s.sample_id], mode="hybrid_fill_schema")
        if plan.action == "fill":
            msgs, oai_tools = build_hybrid_fill_request(s, plan)
            assert oai_tools == []
            assert len(msgs) == 2
            fill_resp = LLMResponse(
                text='{"items": ["a", "b"]}',
                prompt_tokens=90,
                completion_tokens=15,
                latency_ms=200.0,
            )
            hf_preds[s.sample_id] = finalize_hybrid_fill_row(
                plan, lean_by_id[s.sample_id], fill_resp, llm_by_id[s.sample_id], model="fake-llm"
            )
        else:
            hf_preds[s.sample_id] = finalize_hybrid_fill_row(
                plan, lean_by_id[s.sample_id], None, llm_by_id[s.sample_id], model="fake-llm"
            )

    ev_hf = evaluate_bfcl_predictions(samples, hf_preds)
    assert ev_hf["accuracy"] == 1.0
    assert ev_hf["llm_call_rate"] == pytest.approx(0.5)
    assert ev_hf["mean_total_tokens"] == pytest.approx((0 + 105) / 2.0)


def test_bfcl_empty_list_optional_and_array_of_dicts(tmp_path: Path) -> None:
    """Regression test for real BFCL live_simple/simple edge cases."""
    _write_jsonl(
        tmp_path / "BFCL_v3_simple.json",
        [
            {
                "id": "simple_arr_dict",
                "question": [[{"role": "user", "content": "Query users age > 25"}]],
                "function": [
                    {
                        "name": "database.query",
                        "description": "Query",
                        "parameters": {
                            "type": "dict",
                            "properties": {
                                "conditions": {"type": "array"},
                                "unused_opt": {"type": "array"},
                            },
                            "required": ["conditions"],
                        },
                    }
                ],
            },
            {
                "id": "simple_missing_gt",
                "question": [[{"role": "user", "content": "Orphan row without possible_answer"}]],
                "function": [],
            },
        ],
    )
    _write_jsonl(
        tmp_path / "possible_answer" / "BFCL_v3_simple.json",
        [
            {
                "id": "simple_arr_dict",
                "ground_truth": [
                    {
                        "database.query": {
                            "conditions": [
                                [{"field": ["age"], "operation": [">"], "value": ["25"]}]
                            ],
                            "unused_opt": [],
                        }
                    }
                ],
            }
        ],
    )

    samples = list(BFCLLoader(str(tmp_path), category="simple").load())
    assert [s.sample_id for s in samples] == ["simple_arr_dict"]
    s = samples[0]
    c = s.ground_truth_calls[0]
    assert c.arguments == {"conditions": [{"field": "age", "operation": ">", "value": "25"}]}
    v = score_bfcl_prediction(s, {"hit": True, "tool_name": c.tool_name, "payload": c.arguments})
    assert v["passed"] is True


def test_strict_type_caster_si_unit_guard() -> None:
    """SI unit suffixes (m, K) on physical params must not multiply by 10^6 / 10^3."""
    from spancall.data.schema import ParameterSchema
    from spancall.infer.cast import StrictTypeCaster

    caster = StrictTypeCaster()

    # Physical SI unit params -> strip unit, do NOT multiply
    assert caster.cast_parameter(
        "5000m", ParameterSchema("sea_level", "Sea level in meters", "integer")
    ) == (True, 5000)
    assert caster.cast_parameter("5m", ParameterSchema("base", "Base of triangle", "integer")) == (
        True,
        5,
    )
    assert caster.cast_parameter(
        "298K", ParameterSchema("temp", "Temperature in Kelvin", "integer")
    ) == (True, 298)
    assert caster.cast_parameter("298.5K", ParameterSchema("temp", "Temperature", "number")) == (
        True,
        298.5,
    )

    # Financial/count params -> k/m/b multipliers still apply
    assert caster.cast_parameter("5k", ParameterSchema("budget", "Budget in USD", "integer")) == (
        True,
        5000,
    )
    assert caster.cast_parameter("2m", ParameterSchema("views", "View count", "integer")) == (
        True,
        2_000_000,
    )
    assert caster.cast_parameter("1.5M", ParameterSchema("revenue", "Revenue", "number")) == (
        True,
        1_500_000.0,
    )


def test_bfcl_official_ast_parity_fixes(tmp_path: Path) -> None:
    """Verify official BFCL AST parity: space-stripping, simple_363 schema name, and wrong_count."""
    from spancall.data.sources.bfcl import standardize_bfcl_string

    # 1. Space-stripping & quote normalization matches official ast_checker.py
    assert standardize_bfcl_string("Jan 28, 2021") == standardize_bfcl_string("Jan 28,2021")
    assert standardize_bfcl_string("3x + 2") == standardize_bfcl_string("3x+2")
    assert standardize_bfcl_string("engine size") == standardize_bfcl_string("engine_size")

    # 2. Schema name fallback (BFCL simple_363 typo: schema has prefix, possible_answer omits it)
    _write_jsonl(
        tmp_path / "BFCL_v3_simple.json",
        [
            {
                "id": "simple_363",
                "question": [[{"role": "user", "content": "Find closest restaurant."}]],
                "function": [
                    {
                        "name": "restaurant_search.find_closest",
                        "description": "Find closest",
                        "parameters": {
                            "type": "dict",
                            "properties": {"cuisine": {"type": "string"}},
                            "required": ["cuisine"],
                        },
                    }
                ],
            }
        ],
    )
    _write_jsonl(
        tmp_path / "possible_answer" / "BFCL_v3_simple.json",
        [
            {
                "id": "simple_363",
                "ground_truth": [{"find_closest": {"cuisine": ["Italian"]}}],
            }
        ],
    )
    samples = list(BFCLLoader(str(tmp_path), category="simple").load())
    s = samples[0]
    ok = score_bfcl_prediction(
        s, {"hit": True, "tool_name": "restaurant_search.find_closest", "payload": {"cuisine": "Italian"}}
    )
    assert ok["passed"] is True

    # 3. Multiple emitted calls on single-call category must fail with wrong_count
    bad_count = score_bfcl_prediction(
        s,
        {
            "hit": True,
            "tool_name": "restaurant_search.find_closest",
            "payload": {"cuisine": "Italian"},
            "calls": [
                {"tool_name": "restaurant_search.find_closest", "payload": {"cuisine": "Italian"}},
                {"tool_name": "restaurant_search.find_closest", "payload": {"cuisine": "Thai"}},
            ],
        },
    )
    assert bad_count["passed"] is False
    assert bad_count["error_type"] == "wrong_count"
