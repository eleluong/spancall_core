"""Tests for SpanCall CTranslate2 converter and runtime."""

from __future__ import annotations

import pytest
import torch


ctranslate2 = pytest.importorskip("ctranslate2")


def test_modernbert_ct2_parity_short_and_sliding_window(tmp_path):
    """Verify exact FP32 parity for ModernBERT with global + local sliding-window attention."""
    from transformers import ModernBertConfig, ModernBertModel

    from spancall.infer.ct2_encoder import CTranslate2SpanCallEncoder
    from spancall.infer.ct2_export import build_modernbert_ct2_spec

    torch.manual_seed(42)
    cfg = ModernBertConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        max_position_embeddings=512,
        local_attention=128,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        cls_token_id=2,
        sep_token_id=1,
    )
    cfg.reference_compile = False
    model = ModernBertModel(cfg).eval()

    class _DummyTok:
        unk_token = "<unk>"

        def get_vocab(self):
            return {f"t{i}": i for i in range(256)}

    spec = build_modernbert_ct2_spec(model, _DummyTok())
    spec.validate()
    spec.save(str(tmp_path))

    enc = CTranslate2SpanCallEncoder(tmp_path, hidden_dim=64, device="cpu", compute_type="float32")
    for seq_len in (24, 160):
        ids = torch.randint(3, 250, (2, seq_len), dtype=torch.long)
        mask = torch.ones_like(ids)
        mask[1, seq_len - 5 :] = 0
        with torch.no_grad():
            pt_out = model(input_ids=ids, attention_mask=mask).last_hidden_state
            ct2_out = enc(ids, mask)
        assert (pt_out[0] - ct2_out[0]).abs().max().item() < 1e-4
        assert (pt_out[1, : seq_len - 5] - ct2_out[1, : seq_len - 5]).abs().max().item() < 1e-4
