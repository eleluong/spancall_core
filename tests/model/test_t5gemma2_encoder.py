"""Unit and integration tests for T5Gemma 2 text-encoder-only support."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "T5Gemma2Config"):
    pytest.skip("transformers build does not include T5Gemma2", allow_module_level=True)

from transformers import T5Gemma2Config, T5Gemma2Model  # noqa: E402
from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2TextEncoder  # noqa: E402

from spancall.lean.model import LeanSpanCallModel  # noqa: E402
from spancall.lean.trainer import LeanTrainer  # noqa: E402
from spancall.model.encoder import (  # noqa: E402
    SpanCallTransformerEncoder,
    build_backbone_from_config,
    extract_text_encoder,
)
from spancall.train.config import TrainingConfig  # noqa: E402


def _tiny_t5gemma2_config(vocab_size: int = 256, hidden_size: int = 64) -> T5Gemma2Config:
    return T5Gemma2Config(
        encoder={
            "text_config": {
                "vocab_size": vocab_size,
                "hidden_size": hidden_size,
                "intermediate_size": hidden_size * 2,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": hidden_size // 4,
                "max_position_embeddings": 512,
                "sliding_window": 64,
                "dropout_rate": 0.0,
            },
            "vision_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "image_size": 32,
                "patch_size": 16,
            },
        },
        decoder={
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": hidden_size // 4,
            "max_position_embeddings": 512,
            "sliding_window": 64,
            "dropout_rate": 0.0,
        },
    )


class _StubTokenizer:
    def __init__(self, base_vocab: int = 256) -> None:
        self._vocab = base_vocab
        self._added: List[str] = []
        self.model_max_length = 128

    def add_special_tokens(self, d: dict) -> int:
        toks = [t for t in d.get("additional_special_tokens", []) if t not in self._added]
        self._added.extend(toks)
        return len(toks)

    def __len__(self) -> int:
        return self._vocab + len(self._added)


def test_t5gemma2_extract_text_encoder_drops_decoder_and_vision() -> None:
    cfg = _tiny_t5gemma2_config(vocab_size=256, hidden_size=64)
    full_model = T5Gemma2Model(cfg)
    full_params = sum(p.numel() for p in full_model.parameters())

    text_enc = extract_text_encoder(full_model)
    assert isinstance(text_enc, T5Gemma2TextEncoder)
    text_params = sum(p.numel() for p in text_enc.parameters())
    assert text_params < full_params
    assert not hasattr(text_enc, "decoder")
    assert not hasattr(text_enc, "vision_tower")


def test_t5gemma2_encoder_forward_marker_resize_and_strict_config_roundtrip(tmp_path: Path) -> None:
    cfg = _tiny_t5gemma2_config(vocab_size=256, hidden_size=64)
    tok = _StubTokenizer(base_vocab=256)

    # 1. Wrap full T5Gemma2Model -> extracts text-only encoder automatically
    enc = SpanCallTransformerEncoder(
        model_name_or_path="google/t5gemma-2-1b-1b",
        backbone=T5Gemma2Model(cfg),
        tokenizer=tok,
    )
    assert isinstance(enc.backbone, T5Gemma2TextEncoder)
    assert enc.hidden_dim == 64
    assert tok.model_max_length == 512

    markers = ["<|cls|>", "<|tool|>", "<|param|>", "<|null|>"]
    added = enc.add_marker_tokens(markers)
    assert added == 4
    assert enc.backbone.get_input_embeddings().num_embeddings == 260

    # 2. Forward + backward inside LeanSpanCallModel + LeanTrainer (original v5 loss)
    model = LeanSpanCallModel(encoder=enc, head_dim=16, max_span_width=8, hidden_dim=64)
    train_cfg = TrainingConfig.from_yaml("configs/v5_t5gemma2_1b.yaml")
    train_cfg.output_dir = str(tmp_path / "out")
    train_cfg.data_dir = str(tmp_path / "data")
    train_cfg.optimization.batch_size = 2
    train_cfg.optimization.effective_batch_size = 2
    train_cfg.optimization.num_epochs = 1
    assert train_cfg.v6_contrastive.is_active() is False

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    row = {
        "input_ids": [1, 2, 3, 4, 5, 6, 7, 8],
        "attention_mask": [1] * 8,
        "param_positions": [3],
        "call_param_index": [0],
        "n_calls": 1,
        "utt_starts": [5],
        "utt_ends": [7],
        "cand_starts": [[5, 6]],
        "cand_ends": [[5, 6]],
        "pos_indices": [[0]],
        "tool_positions": [1, 2],
        "tool_targets": 0,
        "call_tool_targets": [0],
        "is_abstain": 0,
    }
    (data_dir / "t2.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")

    trainer = LeanTrainer(model=model, config=train_cfg, device="cpu", use_amp=False)
    summary = trainer.train(stages=("T2",))
    assert summary["T2"]["status"] == "ok"

    ckpt_dir = tmp_path / "out" / "spancall_v5_t5gemma2_1b_seed42" / "T2" / "checkpoints"
    assert (ckpt_dir / "model.pt").is_file()
    assert (ckpt_dir / "resolve_config.json").is_file()

    # 3. Rebuild skeleton from config ONLY via build_backbone_from_config (no decoder/vision)
    #    and verify strict=True state_dict load matches hub.load_resolver contract.
    fresh_backbone = build_backbone_from_config(cfg)
    assert isinstance(fresh_backbone, T5Gemma2TextEncoder)
    fresh_enc = SpanCallTransformerEncoder(
        model_name_or_path="google/t5gemma-2-1b-1b",
        backbone=fresh_backbone,
        tokenizer=tok,
    )
    fresh_enc.add_marker_tokens(markers)
    fresh_model = LeanSpanCallModel(encoder=fresh_enc, head_dim=16, max_span_width=8, hidden_dim=64)
    state = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
    fresh_model.load_state_dict(state, strict=True)
