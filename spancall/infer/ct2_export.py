"""SpanCall-to-CTranslate2 converter and bundle exporter.

Converts a SpanCall checkpoint (ModernBERT-large or UltraBERT-380M backbone +
FP32 ToolHead / LeanPointerHead + tokenizer + resolve_config.json) into a
self-contained CTranslate2 inference bundle:

    <output_dir>/
      model.bin             # CTranslate2 quantized/unquantized encoder weights
      config.json           # CTranslate2 encoder config
      vocabulary.json       # Token vocabulary (including 15 SpanCall markers)
      spancall_heads.pt     # FP32 tool_head + pointer_head state_dict
      resolve_config.json   # SpanCall resolver & CTranslate2 metadata
      tokenizer.json        # Fast HF tokenizer with SpanCall marker tokens

Usage:
    python -m spancall.infer.ct2_export \\
        --source convoicon/spancall-lean-v4-modernbert-8k \\
        --out results/ct2_v4_modernbert_8k \\
        --quantization float32
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import torch

from spancall.infer.export import (
    _save_tokenizer_files,
    expected_head_param_count,
    infer_backbone_type,
)

SUPPORTED_QUANTIZATIONS = (
    "float32",
    "float16",
    "bfloat16",
    "int16",
    "int8",
    "int8_float32",
    "int8_float16",
    "int8_bfloat16",
)


def _to_numpy_f32(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().to(dtype=torch.float32).contiguous().numpy()


def _set_no_bias_layer_norm(spec: Any, module: Any) -> None:
    """Populate a CTranslate2 LayerNormSpec for a bias-free PyTorch LayerNorm.

    CTranslate2 dispatches to RMSNorm when ``beta`` is absent, so a bias-free
    standard LayerNorm (as in ModernBERT) must explicitly store a zero ``beta``.
    """
    w = _to_numpy_f32(module.weight)
    spec.gamma = w
    bias = getattr(module, "bias", None)
    spec.beta = _to_numpy_f32(bias) if bias is not None else np.zeros(w.shape, dtype=np.float32)


def _set_rms_norm(spec: Any, module: Any) -> None:
    """Populate a CTranslate2 RMSNorm LayerNormSpec (gamma only, no beta)."""
    spec.gamma = _to_numpy_f32(module.weight)


def _set_linear(spec: Any, module: Any) -> None:
    spec.weight = _to_numpy_f32(module.weight)
    bias = getattr(module, "bias", None)
    if bias is not None:
        spec.bias = _to_numpy_f32(bias)


def _extract_vocabulary(tokenizer: Any, vocab_size: int) -> List[str]:
    """Build an ordered token list of length ``vocab_size`` matching token IDs."""
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    tokens: List[Optional[str]] = [None] * vocab_size
    for tok, idx in vocab.items():
        if 0 <= int(idx) < vocab_size:
            tokens[int(idx)] = str(tok)
    for i in range(vocab_size):
        if tokens[i] is None:
            tokens[i] = f"<extra_id_{i}>"
    return tokens  # type: ignore[return-value]


def build_modernbert_ct2_spec(
    hf_backbone: Any,
    tokenizer: Any,
) -> Any:
    """Build a ``ctranslate2.specs.TransformerEncoderModelSpec`` for ModernBERT."""
    from ctranslate2.converters.transformers import ModernBertLoader
    from ctranslate2.specs import common_spec, transformer_spec

    config = hf_backbone.config
    global_theta, local_theta = ModernBertLoader._resolve_rope_thetas(config)
    local_attention = int(getattr(config, "local_attention", 128) or 128)

    encoder_spec = transformer_spec.TransformerEncoderSpec(
        int(config.num_hidden_layers),
        int(config.num_attention_heads),
        pre_norm=True,
        activation=common_spec.Activation.GELU,
        layernorm_embedding=True,
        ffn_glu=True,
        rms_norm=False,
        rotary_dim=0,
        rotary_interleave=False,
        rotary_base=global_theta,
    )
    if hasattr(encoder_spec, "position_encodings"):
        del encoder_spec.position_encodings

    spec = transformer_spec.TransformerEncoderModelSpec(
        encoder_spec,
        pooling_layer=False,
    )
    spec.encoder.scale_embeddings = False

    tok_emb = hf_backbone.embeddings.tok_embeddings
    spec.encoder.embeddings[0].weight = _to_numpy_f32(tok_emb.weight)
    _set_no_bias_layer_norm(spec.encoder.layernorm_embedding, hf_backbone.embeddings.norm)
    _set_no_bias_layer_norm(spec.encoder.layer_norm, hf_backbone.final_norm)

    for layer_idx, (layer_spec, layer) in enumerate(zip(spec.encoder.layer, hf_backbone.layers)):
        uses_local = ModernBertLoader._layer_uses_local_attention(config, layer_idx)
        layer_spec.self_attention.rotary_base = np.dtype("float32").type(
            local_theta if uses_local else global_theta
        )
        if uses_local:
            layer_spec.self_attention.sliding_window = np.dtype("int32").type(local_attention)

        attn_norm = getattr(layer, "attn_norm", None)
        if attn_norm is not None and hasattr(attn_norm, "weight"):
            _set_no_bias_layer_norm(layer_spec.self_attention.layer_norm, attn_norm)
        else:
            if hasattr(layer_spec.self_attention, "layer_norm"):
                del layer_spec.self_attention.layer_norm
            layer_spec.self_attention.residual_connection = True

        _set_linear(layer_spec.self_attention.linear[0], layer.attn.Wqkv)
        _set_linear(layer_spec.self_attention.linear[1], layer.attn.Wo)

        _set_no_bias_layer_norm(layer_spec.ffn.layer_norm, layer.mlp_norm)
        wi_w = _to_numpy_f32(layer.mlp.Wi.weight)
        gate_w, val_w = np.split(wi_w, 2, axis=0)
        layer_spec.ffn.linear_0.weight = np.ascontiguousarray(gate_w)
        layer_spec.ffn.linear_0_noact.weight = np.ascontiguousarray(val_w)
        if getattr(layer.mlp.Wi, "bias", None) is not None:
            wi_b = _to_numpy_f32(layer.mlp.Wi.bias)
            gate_b, val_b = np.split(wi_b, 2, axis=0)
            layer_spec.ffn.linear_0.bias = np.ascontiguousarray(gate_b)
            layer_spec.ffn.linear_0_noact.bias = np.ascontiguousarray(val_b)
        _set_linear(layer_spec.ffn.linear_1, layer.mlp.Wo)

    vocab_size = int(tok_emb.weight.shape[0])
    spec.register_vocabulary(_extract_vocabulary(tokenizer, vocab_size))
    if getattr(tokenizer, "unk_token", None) is not None:
        spec.config.unk_token = tokenizer.unk_token
    spec.config.layer_norm_epsilon = float(
        getattr(config, "norm_eps", getattr(config, "layer_norm_eps", 1e-5))
    )
    return spec


def build_ultrabert_ct2_spec(
    hf_backbone: Any,
    tokenizer: Any,
) -> Any:
    """Build a ``ctranslate2.specs.TransformerEncoderModelSpec`` for UltraBERT."""
    from ctranslate2.specs import common_spec, transformer_spec

    config = hf_backbone.config
    num_layers = int(config.num_hidden_layers)
    num_heads = int(config.num_attention_heads)
    num_kv_heads = getattr(config, "num_key_value_heads", None)
    head_dim = getattr(config, "head_dim", None)
    rms_eps = float(getattr(config, "rms_norm_eps", 1e-6))

    raw_rope = getattr(config, "rope_theta", None)
    global_theta = float(getattr(config, "global_rope_theta", 2560000.0) or 2560000.0)
    local_theta = float(getattr(config, "local_rope_theta", 10000.0) or 10000.0)
    every_n = max(1, int(getattr(config, "global_attn_every_n_layers", 3) or 3))
    local_attn = int(getattr(config, "local_attention", 128) or 128)
    attn_windows = getattr(config, "attention_windows", None)

    has_emb_norm = (
        hasattr(hf_backbone, "embeddings")
        and hasattr(hf_backbone.embeddings, "norm")
        and hasattr(hf_backbone.embeddings.norm, "weight")
    )

    encoder_spec = transformer_spec.TransformerEncoderSpec(
        num_layers,
        num_heads,
        pre_norm=True,
        activation=common_spec.Activation.SWISH,
        layernorm_embedding=has_emb_norm,
        ffn_glu=True,
        rms_norm=True,
        num_heads_kv=int(num_kv_heads)
        if num_kv_heads is not None and int(num_kv_heads) != num_heads
        else None,
        head_dim=int(head_dim) if head_dim is not None else None,
        rotary_dim=0,
        rotary_interleave=False,
        rotary_base=global_theta,
    )
    if hasattr(encoder_spec, "position_encodings"):
        del encoder_spec.position_encodings

    spec = transformer_spec.TransformerEncoderModelSpec(
        encoder_spec,
        pooling_layer=False,
    )
    spec.encoder.scale_embeddings = False

    tok_emb = hf_backbone.get_input_embeddings()
    spec.encoder.embeddings[0].weight = _to_numpy_f32(tok_emb.weight)
    if has_emb_norm:
        _set_rms_norm(spec.encoder.layernorm_embedding, hf_backbone.embeddings.norm)

    final_norm = getattr(hf_backbone, "final_norm", None) or getattr(hf_backbone, "norm", None)
    _set_rms_norm(spec.encoder.layer_norm, final_norm)

    layers = getattr(hf_backbone, "layers", None) or getattr(hf_backbone, "encoder").layers
    for layer_idx, (layer_spec, layer) in enumerate(zip(spec.encoder.layer, layers)):
        if isinstance(raw_rope, (list, tuple)) and layer_idx < len(raw_rope):
            theta = float(raw_rope[layer_idx])
        elif isinstance(raw_rope, (int, float)):
            theta = float(raw_rope)
        else:
            theta = global_theta if ((layer_idx + 1) % every_n == 0) else local_theta
        layer_spec.self_attention.rotary_base = np.dtype("float32").type(theta)

        win_radius: Optional[int] = None
        if attn_windows is not None and layer_idx < len(attn_windows):
            win_radius = attn_windows[layer_idx]
        elif (layer_idx + 1) % every_n != 0:
            win_radius = local_attn // 2
        if win_radius is not None and int(win_radius) > 0:
            # CTranslate2 uses full diameter (half_window = sliding_window // 2).
            layer_spec.self_attention.sliding_window = np.dtype("int32").type(int(win_radius) * 2)

        attn_norm = getattr(layer, "attn_norm", None) or getattr(layer, "input_layernorm", None)
        if attn_norm is not None and hasattr(attn_norm, "weight"):
            _set_rms_norm(layer_spec.self_attention.layer_norm, attn_norm)
        else:
            if hasattr(layer_spec.self_attention, "layer_norm"):
                del layer_spec.self_attention.layer_norm
            layer_spec.self_attention.residual_connection = True

        attn = getattr(layer, "attn", None) or getattr(layer, "self_attn")
        if hasattr(attn, "Wqkv"):
            _set_linear(layer_spec.self_attention.linear[0], attn.Wqkv)
            _set_linear(layer_spec.self_attention.linear[1], attn.Wo)
        else:
            q_w = _to_numpy_f32(attn.q_proj.weight)
            k_w = _to_numpy_f32(attn.k_proj.weight)
            v_w = _to_numpy_f32(attn.v_proj.weight)
            layer_spec.self_attention.linear[0].weight = np.concatenate([q_w, k_w, v_w], axis=0)
            if getattr(attn.q_proj, "bias", None) is not None:
                q_b = _to_numpy_f32(attn.q_proj.bias)
                k_b = _to_numpy_f32(attn.k_proj.bias)
                v_b = _to_numpy_f32(attn.v_proj.bias)
                layer_spec.self_attention.linear[0].bias = np.concatenate([q_b, k_b, v_b], axis=0)
            _set_linear(layer_spec.self_attention.linear[1], attn.o_proj)

        mlp_norm = getattr(layer, "mlp_norm", None) or getattr(layer, "post_attention_layernorm")
        _set_rms_norm(layer_spec.ffn.layer_norm, mlp_norm)
        _set_linear(layer_spec.ffn.linear_0, layer.mlp.gate_proj)
        _set_linear(layer_spec.ffn.linear_0_noact, layer.mlp.up_proj)
        _set_linear(layer_spec.ffn.linear_1, layer.mlp.down_proj)

    vocab_size = int(tok_emb.weight.shape[0])
    spec.register_vocabulary(_extract_vocabulary(tokenizer, vocab_size))
    if getattr(tokenizer, "unk_token", None) is not None:
        spec.config.unk_token = tokenizer.unk_token
    spec.config.layer_norm_epsilon = rms_eps
    return spec


def export_ct2_bundle(
    model: Any,
    tokenizer: Any,
    output_dir: str | Path,
    *,
    resolve_config: Optional[Mapping[str, Any]] = None,
    quantization: str = "float32",
    backbone_type: Optional[str] = None,
    force: bool = True,
) -> Dict[str, Any]:
    """Export a ``LeanSpanCallModel`` + tokenizer into a CTranslate2 bundle."""
    from span_template.sanitize import SPECIAL_MARKER_TOKENS
    from span_template.stamp import template_fingerprint

    quant = str(quantization or "float32").strip().lower()
    if quant not in SUPPORTED_QUANTIZATIONS:
        raise ValueError(
            f"Unsupported quantization {quantization!r}; expected one of {SUPPORTED_QUANTIZATIONS}"
        )

    out_dir = Path(output_dir)
    if out_dir.exists() and not force:
        raise FileExistsError(
            f"Output directory already exists: {out_dir} (pass force=True to overwrite)"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(tokenizer, "add_special_tokens"):
        existing = set(getattr(tokenizer, "additional_special_tokens", None) or [])
        missing = [t for t in SPECIAL_MARKER_TOKENS if t not in existing]
        if missing:
            tokenizer.add_special_tokens({"additional_special_tokens": missing})

    encoder_wrapper = getattr(model, "backbone", None)
    hf_backbone = getattr(encoder_wrapper, "backbone", encoder_wrapper)
    if hf_backbone is None or not hasattr(hf_backbone, "config"):
        raise ValueError(
            "Model must expose backbone.config (SpanCallTransformerEncoder -> AutoModel)."
        )

    cfg_dict = (
        hf_backbone.config.to_dict()
        if hasattr(hf_backbone.config, "to_dict")
        else dict(vars(hf_backbone.config))
    )
    rc = dict(resolve_config or {})
    backbone_name = str(
        rc.get("backbone_name")
        or rc.get("backbone")
        or getattr(encoder_wrapper, "model_name_or_path", "")
        or cfg_dict.get("_name_or_path", "")
    )
    eff_bb_type = (
        backbone_type or rc.get("backbone_type") or infer_backbone_type(backbone_name, cfg_dict)
    )

    if eff_bb_type == "modernbert":
        spec = build_modernbert_ct2_spec(hf_backbone, tokenizer)
    elif eff_bb_type == "ultrabert":
        spec = build_ultrabert_ct2_spec(hf_backbone, tokenizer)
    else:
        raise ValueError(
            f"Unsupported SpanCall backbone_type {eff_bb_type!r} for CTranslate2 export; "
            "expected 'modernbert' or 'ultrabert'."
        )

    spec.validate()
    spec.optimize(quantization=quant)
    spec.save(str(out_dir))

    # Save SpanCall FP32 prediction heads (tool_head + pointer_head)
    head_state: Dict[str, torch.Tensor] = {}
    head_param_count = 0
    for k, v in model.state_dict().items():
        if k.startswith(("tool_head.", "pointer_head.")):
            t = v.detach().cpu().to(dtype=torch.float32).contiguous()
            head_state[k] = t
            head_param_count += int(t.numel())

    hidden_dim = int(getattr(model, "hidden_dim", cfg_dict.get("hidden_size", 0)))
    head_dim = int(getattr(model, "head_dim", 256))
    max_span_width = int(getattr(model, "max_span_width", 16))
    expected_heads = expected_head_param_count(hidden_dim, head_dim, max_span_width)
    if head_param_count != expected_heads:
        raise AssertionError(
            f"Head parameter count mismatch: got {head_param_count}, expected {expected_heads}"
        )

    heads_path = out_dir / "spancall_heads.pt"
    torch.save(head_state, str(heads_path))

    # Save tokenizer files
    _save_tokenizer_files(tokenizer, out_dir)

    raw_max_cands = rc.get("max_cands", 2048)
    max_cands = int(raw_max_cands) if raw_max_cands is not None else None
    max_seq_len = int(rc.get("max_seq_len") or cfg_dict.get("max_position_embeddings") or 8192)
    raw_pad_id = rc.get("pad_token_id")
    if raw_pad_id is None:
        tok_pad_id = getattr(tokenizer, "pad_token_id", None)
        pad_token_id = tok_pad_id if isinstance(tok_pad_id, int) else 0
    else:
        pad_token_id = int(raw_pad_id)

    out_resolve_cfg: Dict[str, Any] = {
        "backend": "ctranslate2",
        "quantization": quant,
        "backbone_type": str(eff_bb_type),
        "backbone_name": backbone_name,
        "hidden_dim": hidden_dim,
        "head_dim": head_dim,
        "max_span_width": max_span_width,
        "max_seq_len": max_seq_len,
        "max_cands": max_cands,
        "min_joint_margin": rc.get("min_joint_margin"),
        "resolve_mode": str(rc.get("resolve_mode", "two_step")),
        "collapse_guard": bool(rc.get("collapse_guard", True)),
        "prevent_param_collapse": bool(rc.get("prevent_param_collapse", True)),
        "head_dtype": "fp32",
        "head_param_count": head_param_count,
        "pad_token_id": int(pad_token_id),
        "vocab_size": int(spec.get_vocabulary_size()),
        "template_stamp": template_fingerprint(),
    }
    for extra_key in (
        "max_calls",
        "call_min_prob",
        "call_min_prob_ratio",
        "k_recent",
        "context_budget_tokens",
        "max_tokens_per_batch",
    ):
        if extra_key in rc:
            out_resolve_cfg[extra_key] = rc[extra_key]

    with open(out_dir / "resolve_config.json", "w", encoding="utf-8") as fh:
        json.dump(out_resolve_cfg, fh, indent=2, sort_keys=True)
        fh.write("\n")

    return {
        "output_dir": str(out_dir),
        "model_bin": str(out_dir / "model.bin"),
        "spancall_heads_pt": str(heads_path),
        "resolve_config_json": str(out_dir / "resolve_config.json"),
        "tokenizer_json": str(out_dir / "tokenizer.json"),
        "resolve_config": out_resolve_cfg,
    }


class CTranslate2BundleExporter:
    """Exports a SpanCall checkpoint (local dir or HF Hub) to a CTranslate2 bundle."""

    @classmethod
    def from_hub_or_dir(
        cls,
        path_or_repo: str,
        output_dir: str | Path,
        *,
        quantization: str = "float32",
        token: Optional[str] = None,
        force: bool = True,
    ) -> Dict[str, Any]:
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        from span_template.sanitize import SPECIAL_MARKER_TOKENS
        from spancall.hub import _resolve_file
        from spancall.lean.model import LeanSpanCallModel
        from spancall.model.encoder import SpanCallTransformerEncoder

        with open(
            _resolve_file(path_or_repo, "resolve_config.json", token), encoding="utf-8"
        ) as fh:
            rc = json.load(fh)

        backbone_name = rc.get("backbone_name") or rc.get("backbone")
        if not backbone_name:
            raise KeyError("resolve_config.json has neither 'backbone_name' nor 'backbone'")
        trust_remote_code = bool(rc.get("trust_remote_code", False))

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                path_or_repo, token=token, trust_remote_code=trust_remote_code
            )
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(
                backbone_name, use_fast=True, trust_remote_code=trust_remote_code
            )

        # Instantiate backbone architecture from config only (avoids downloading
        # 1.5GB of base pretrained weights that are immediately overwritten by model.pt).
        bb_cfg = AutoConfig.from_pretrained(backbone_name, trust_remote_code=trust_remote_code)
        if hasattr(bb_cfg, "reference_compile"):
            bb_cfg.reference_compile = False
        hf_backbone = AutoModel.from_config(bb_cfg, trust_remote_code=trust_remote_code)

        encoder = SpanCallTransformerEncoder(
            model_name_or_path=backbone_name,
            tokenizer=tokenizer,
            backbone=hf_backbone,
            trust_remote_code=trust_remote_code,
        )
        encoder.add_marker_tokens(list(SPECIAL_MARKER_TOKENS))
        model = LeanSpanCallModel(
            encoder=encoder,
            head_dim=int(rc["head_dim"]),
            max_span_width=int(rc.get("max_span_width", 16)),
            hidden_dim=encoder.hidden_dim,
        )
        state = torch.load(
            _resolve_file(path_or_repo, "model.pt", token),
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state, strict=True)
        model.eval()

        return export_ct2_bundle(
            model,
            tokenizer,
            output_dir,
            resolve_config=rc,
            quantization=quantization,
            force=force,
        )


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a SpanCall checkpoint to a CTranslate2 inference bundle."
    )
    parser.add_argument(
        "--source", required=True, help="Local checkpoint directory or HuggingFace repo id"
    )
    parser.add_argument("--out", required=True, help="Destination CTranslate2 bundle directory")
    parser.add_argument(
        "--quantization",
        default="float32",
        choices=list(SUPPORTED_QUANTIZATIONS),
        help="CTranslate2 weight quantization (default: float32)",
    )
    parser.add_argument("--token", default=None, help="Optional HF Hub token")
    parser.add_argument(
        "--force", action="store_true", default=True, help="Overwrite existing output dir"
    )
    args = parser.parse_args()
    summary = CTranslate2BundleExporter.from_hub_or_dir(
        args.source,
        args.out,
        quantization=args.quantization,
        token=args.token,
        force=args.force,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
