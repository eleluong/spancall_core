"""Tests for isolated v4.1 ModernBERT Prefix-Causal template, masks, and encoder."""

from __future__ import annotations

from datetime import date

import torch
from transformers import ModernBertConfig, ModernBertModel

from span_template.template import Param, RecentRow, Tool
from spancall.v4_1 import (
    ModernBertPrefixCausalEncoder,
    build_input_prefix_causal,
    build_prefix_causal_attention_mask,
    build_prefix_causal_modernbert_masks,
)


def _sample_tools() -> list[Tool]:
    return [
        Tool(
            name="search_flights",
            description="Search flights between cities",
            params=[
                Param(name="origin", description="Departure city"),
                Param(name="destination", description="Arrival city"),
                Param(name="cabin", description="Cabin class", enum=("economy", "business")),
            ],
        ),
        Tool(
            name="get_weather",
            description="Get weather forecast",
            params=[Param(name="city", description="City name")],
        ),
    ]


def test_prefix_causal_template_invariance_and_suffix_anchors() -> None:
    tools = _sample_tools()
    out1 = build_input_prefix_causal(
        tools,
        "Flights from Hanoi to Tokyo tomorrow in business",
        recent_context=[RecentRow(key="home_city", value="Hanoi")],
        now=date(2026, 12, 11),
    )
    out2 = build_input_prefix_causal(
        tools,
        "What is the weather in Paris next Friday?",
        recent_context=[],
        now=date(2027, 1, 5),
    )

    # Prefix must be byte-for-byte invariant across utterances, now, and recent context
    assert out1.prefix_text == out2.prefix_text
    assert out1.prefix_char_end == len(out1.prefix_text)
    assert out1.text == out1.prefix_text + out1.suffix_text

    # Char-offset contract holds for every parsed entry
    for e in out1.entries:
        assert out1.text[e.char_start : e.char_end] == e.text

    # Every tool/param/none readout anchor lives in the suffix (>= prefix_char_end)
    anchors = [e for e in out1.entries if e.segment == "schema"]
    assert len(anchors) > 0
    for a in anchors:
        assert a.char_start >= out1.prefix_char_end, f"anchor {a} leaked into prefix"

    # Enum & meta targets remain in prefix
    prefix_targets = [e for e in out1.prefix_entries() if e.selectable]
    assert any(e.kind == "enum" and e.value == "business" for e in prefix_targets)
    assert any(e.kind == "null" for e in prefix_targets)


def test_prefix_causal_mask_causality_and_encoder_invariance() -> None:
    attn = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]])
    m4 = build_prefix_causal_attention_mask(attn, prefix_lens=[3, 3])
    assert m4.shape == (2, 1, 6, 6)

    # Prefix queries [0..3) cannot attend to suffix keys [3..6)
    assert torch.all(m4[:, 0, :3, 3:] <= -1e3)
    # Prefix queries [0..3) attend cleanly to valid prefix keys [0..3)
    assert torch.all(m4[:, 0, :3, :3] == 0.0)
    # Suffix queries [3..6) attend to all non-pad keys
    assert torch.all(m4[0, 0, 3:, :] == 0.0)
    assert torch.all(m4[1, 0, 3:, 5] <= -1e3)

    # Full ModernBertPrefixCausalEncoder: changing suffix leaves prefix hidden states bitwise identical
    cfg = ModernBertConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        local_attention=16,
        global_attn_every_n_layers=2,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=1,
        sep_token_id=2,
    )
    cfg._attn_implementation = "sdpa"
    backbone = ModernBertModel(cfg).eval()

    class _BaseWrap(torch.nn.Module):
        def __init__(self, bb) -> None:
            super().__init__()
            self.backbone = bb
            self.hidden_dim = 32
            self.tokenizer = None

        def forward(self, input_ids, attention_mask=None):
            return self.backbone(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state

    enc = ModernBertPrefixCausalEncoder(_BaseWrap(backbone)).eval()  # type: ignore[arg-type]
    # Sequence length 34 (> local_attention//2) with P=24
    ids_a = torch.arange(1, 35).unsqueeze(0)
    ids_b = ids_a.clone()
    ids_b[0, 24:] = torch.arange(20, 30)

    with torch.no_grad():
        ha = enc(ids_a, prefix_lens=[24])
        hb = enc(ids_b, prefix_lens=[24])

    prefix_drift = (ha[0, :24] - hb[0, :24]).abs().max().item()
    suffix_diff = (ha[0, 24:] - hb[0, 24:]).abs().max().item()
    assert prefix_drift == 0.0
    assert suffix_diff > 0.1

    mdict = build_prefix_causal_modernbert_masks(torch.ones((1, 34)), [24], local_attention_size=16)
    assert mdict["sliding_attention"][0, 0, 24, 0].item() <= -1e3
    assert mdict["full_attention"][0, 0, 24, 0].item() == 0.0


def test_prefix_causal_tensorize_collate_and_train_step() -> None:
    from spancall.data.schema import (
        GroundTruthCall,
        ParameterSchema,
        SpanTarget,
        Stratum,
        ToolDefinition,
        UnifiedSample,
    )
    from spancall.lean.model import LeanSpanCallModel
    from spancall.v4_1 import collate_prefix_causal, tensorize_prefix_causal_sample
    from spancall.v4_1.train import prefix_causal_forward_and_loss

    # Minimal whitespace/char-level dummy tokenizer supporting HF offsets_mapping contract
    vocab = {"<pad>": 0, "<unk>": 1}

    class _CharTok:
        pad_token_id = 0

        def __call__(
            self, text: str, return_offsets_mapping: bool = True, add_special_tokens: bool = False
        ):
            del return_offsets_mapping, add_special_tokens
            # Split into whitespace-delimited tokens while keeping exact char offsets
            ids = []
            offsets = []
            i = 0
            n = len(text)
            while i < n:
                if text[i].isspace():
                    i += 1
                    continue
                j = i
                while j < n and not text[j].isspace():
                    j += 1
                tok_str = text[i:j]
                if tok_str not in vocab:
                    vocab[tok_str] = len(vocab)
                ids.append(vocab[tok_str])
                offsets.append((i, j))
                i = j
            return {"input_ids": ids, "offset_mapping": offsets}

    sample = UnifiedSample(
        sample_id="v41_test_1",
        source_dataset="hermes",
        stratum=Stratum.F,
        utterance="Check weather in Hanoi tomorrow",
        current_time_iso="2026-12-11",
        tools=[
            ToolDefinition(
                name="get_weather",
                description="Weather lookup",
                parameters=[
                    ParameterSchema(
                        name="city", description="City name", param_type="string", required=True
                    )
                ],
            ),
            ToolDefinition(
                name="book_hotel",
                description="Book hotel",
                parameters=[
                    ParameterSchema(
                        name="city", description="City", param_type="string", required=True
                    )
                ],
            ),
        ],
        ground_truth_calls=[GroundTruthCall(tool_name="get_weather", arguments={"city": "Hanoi"})],
        target_spans={
            "city": [
                SpanTarget(
                    param_name="city",
                    target_type="utterance_span",
                    char_start=0,
                    char_end=0,
                    canonical_value="Hanoi",
                    utt_rel_start=17,
                    utt_rel_end=22,
                )
            ]
        },
    )

    tok = _CharTok()
    row = tensorize_prefix_causal_sample(
        sample, tok, max_seq_len=256, max_span_width=8, max_cands=64
    )
    assert row is not None
    assert int(row["prefix_len"]) > 0
    assert int(row["tool_targets"]) == 0
    assert bool((row["pos_indices"] >= 0).any())

    batch = collate_prefix_causal([row, row], pad_token_id=0)
    assert batch["prefix_lens"].shape == (2,)
    assert batch["input_ids"].shape[0] == 2

    # Ensure every vocab id fits in test ModernBertConfig
    cfg = ModernBertConfig(
        vocab_size=max(128, len(vocab) + 8),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=256,
        local_attention=16,
        global_attn_every_n_layers=2,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=1,
        sep_token_id=2,
    )
    cfg._attn_implementation = "sdpa"
    bb = ModernBertModel(cfg)

    class _BaseWrap(torch.nn.Module):
        def __init__(self, backbone) -> None:
            super().__init__()
            self.backbone = backbone
            self.hidden_dim = 32
            self.tokenizer = tok

        def forward(self, input_ids, attention_mask=None):
            return self.backbone(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state

    base = _BaseWrap(bb)
    kv_enc = ModernBertPrefixCausalEncoder(base)  # type: ignore[arg-type]
    model = LeanSpanCallModel(encoder=base, head_dim=16, max_span_width=8, hidden_dim=32)  # type: ignore[arg-type]

    loss, metrics = prefix_causal_forward_and_loss(model, kv_enc, batch)
    assert loss.requires_grad and float(loss.item()) > 0.0
    assert "tool_loss" in metrics and "pointer_loss" in metrics
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
