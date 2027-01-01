"""Model export and quantization interface (Safetensors, Candle, ONNX, INT8).

Ref: docs/mechanism.md §10, docs/deployment_candle.md §3.
"""

from __future__ import annotations

import argparse
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

_BACKBONE_DTYPE_NAMES = {"fp32", "float32", "fp16", "float16", "bf16", "bfloat16", "int8"}
_LAYER_RE = re.compile(r"^backbone\.layers\.(\d+)\.")


def expected_head_param_count(hidden_dim: int, head_dim: int, max_span_width: int) -> int:
    """Exact parameter count of ``ToolHead`` + ``LeanPointerHead``."""
    d = int(hidden_dim)
    dh = int(head_dim)
    w = int(max_span_width)
    tool_head_params = 2 * d * d + 2 * d + 1
    pointer_head_params = 3 * d * dh + 3 * dh + 2 * d + (w + 1)
    return tool_head_params + pointer_head_params


def _quantize_per_row_int8(tensor: Any) -> Tuple[Any, Any]:
    """Symmetric per-row INT8 quantization (Wu et al. 2016): ``scale = 127 / max(|W[i,:]|)``."""
    import torch

    t_f32 = tensor.to(dtype=torch.float32)
    max_abs = t_f32.abs().amax(dim=1).clamp_min(1e-8)
    scale = (127.0 / max_abs).to(dtype=torch.float32).contiguous()
    q = (
        torch.round(t_f32 * scale.unsqueeze(1))
        .clamp(-127.0, 127.0)
        .to(dtype=torch.int8)
        .contiguous()
    )
    return q, scale


def normalize_candle_state_dict(
    state_dict: Mapping[str, Any],
    *,
    backbone_dtype: str = "fp32",
    fp16_layers: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Normalize ``LeanSpanCallModel`` state dict keys and dtypes for Candle.

    Rules (docs/deployment_candle.md §3):
    1. Strip wrapper nesting so ``backbone.backbone.*`` becomes ``backbone.*``.
    2. Cast ``backbone.*`` tensors to ``backbone_dtype`` (``fp32``/``fp16``/``bf16``/``int8``).
       When ``backbone_dtype == "int8"``, 2D Linear & Embedding weights (not in ``fp16_layers``)
       are stored as ``torch.int8`` + ``<key>_scale`` in ``torch.float32``.
    3. Always keep ``tool_head.*`` and ``pointer_head.*`` in ``torch.float32``
       and contiguous on CPU to preserve the ``min_joint_margin = 0.02`` gate.
    """
    import torch

    dtype_key = str(backbone_dtype or "fp32").strip().lower()
    if dtype_key not in _BACKBONE_DTYPE_NAMES:
        raise ValueError(
            f"Unsupported backbone_dtype {backbone_dtype!r}; expected one of {sorted(_BACKBONE_DTYPE_NAMES)}"
        )
    fp16_set = {int(i) for i in (fp16_layers or ())}
    is_int8 = dtype_key == "int8"
    target_bb_dtype = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "int8": torch.float32,
    }[dtype_key]

    normalized: Dict[str, torch.Tensor] = {}
    head_param_count = 0
    backbone_param_count = 0
    quantized_tensor_count = 0
    for raw_key, tensor in state_dict.items():
        if raw_key.startswith("backbone.backbone."):
            key = "backbone." + raw_key[len("backbone.backbone.") :]
        else:
            key = raw_key

        t = tensor.detach().cpu()
        if key.startswith(("tool_head.", "pointer_head.")):
            t = t.to(dtype=torch.float32).contiguous()
            head_param_count += int(t.numel())
        elif key.startswith("backbone."):
            backbone_param_count += int(t.numel())
            m_layer = _LAYER_RE.match(key)
            layer_idx = int(m_layer.group(1)) if m_layer else None
            is_quantizable_weight = (
                is_int8
                and t.is_floating_point()
                and t.ndim == 2
                and key.endswith(".weight")
                and (layer_idx is None or layer_idx not in fp16_set)
                and (
                    ".attn." in key
                    or ".self_attn." in key
                    or ".mlp." in key
                    or "tok_embeddings" in key
                    or "embed_tokens" in key
                )
            )
            if is_quantizable_weight:
                q, scale = _quantize_per_row_int8(t)
                if key in normalized or f"{key}_scale" in normalized:
                    raise ValueError(f"Duplicate normalized tensor key: {key!r} (from {raw_key!r})")
                normalized[key] = q
                normalized[f"{key}_scale"] = scale
                quantized_tensor_count += 1
                continue
            if (
                is_int8
                and layer_idx is not None
                and layer_idx in fp16_set
                and t.is_floating_point()
            ):
                t = t.to(dtype=torch.float16).contiguous()
            else:
                if t.is_floating_point():
                    t = t.to(dtype=target_bb_dtype)
                t = t.contiguous()
        else:
            t = t.contiguous()

        if key in normalized:
            raise ValueError(f"Duplicate normalized tensor key: {key!r} (from {raw_key!r})")
        normalized[key] = t

    stats = {
        "backbone_dtype": dtype_key,
        "backbone_param_count": backbone_param_count,
        "head_param_count": head_param_count,
        "tensor_count": len(normalized),
        "quantized_tensor_count": quantized_tensor_count,
        "fp16_layers": sorted(fp16_set),
    }
    return normalized, stats


def infer_backbone_type(
    backbone_name: str, backbone_config: Optional[Mapping[str, Any]] = None
) -> str:
    """Infer Candle backbone kind (``modernbert``, ``ultrabert``, or ``t5gemma2``)."""
    cfg_type = str((backbone_config or {}).get("model_type") or "").strip().lower()
    name_low = str(backbone_name or "").strip().lower()
    if "t5gemma2" in cfg_type or "t5gemma2" in name_low or "t5gemma-2" in name_low:
        return "t5gemma2"
    if "ultrabert" in cfg_type or "ultrabert" in name_low:
        return "ultrabert"
    if "modernbert" in cfg_type or "modernbert" in name_low:
        return "modernbert"
    return cfg_type or "modernbert"


def _save_tokenizer_files(tokenizer: Any, out_dir: Path) -> None:
    """Persist ``tokenizer.json`` (and HF tokenizer metadata) into ``out_dir``."""
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(out_dir))
    tok_json = out_dir / "tokenizer.json"
    if not tok_json.is_file():
        backend = getattr(tokenizer, "backend_tokenizer", None) or getattr(
            tokenizer, "_tokenizer", None
        )
        if backend is not None and hasattr(backend, "save"):
            backend.save(str(tok_json))
        elif hasattr(tokenizer, "save"):
            tokenizer.save(str(tok_json))
    if not tok_json.is_file():
        raise RuntimeError(
            f"Tokenizer at {out_dir} did not produce tokenizer.json; a fast HF tokenizer is required for Candle."
        )


def export_candle_bundle(
    model: Any,
    tokenizer: Any,
    output_dir: str | Path,
    *,
    resolve_config: Optional[Mapping[str, Any]] = None,
    backbone_dtype: str = "fp32",
    backbone_type: Optional[str] = None,
    fp16_layers: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Export a ``LeanSpanCallModel`` + tokenizer into a self-contained Candle bundle.

    Writes:
    - ``model.safetensors`` (normalized ``backbone.*`` prefix, FP32 heads)
    - ``config.json`` (backbone config with ``vocab_size`` synced to ``len(tokenizer)``)
    - ``tokenizer.json`` (fast tokenizer with ``SPECIAL_MARKER_TOKENS`` baked in)
    - ``resolve_config.json`` (explicit ``head_dim``, ``max_cands``, ``template_stamp``, etc.)
    """
    from safetensors.torch import save_file

    from span_template.sanitize import SPECIAL_MARKER_TOKENS
    from span_template.stamp import template_fingerprint

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure all 15 marker tokens exist on tokenizer & embedding matrix is synced.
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

    tok_len = (
        len(tokenizer) if hasattr(tokenizer, "__len__") else int(hf_backbone.config.vocab_size)
    )
    emb_module = (
        hf_backbone.get_input_embeddings() if hasattr(hf_backbone, "get_input_embeddings") else None
    )
    if emb_module is not None and hasattr(emb_module, "weight"):
        emb_rows = int(emb_module.weight.shape[0])
        if emb_rows != tok_len:
            raise ValueError(
                f"Embedding vocab mismatch: model embedding rows={emb_rows} != len(tokenizer)={tok_len}. "
                "Call encoder.add_marker_tokens(list(SPECIAL_MARKER_TOKENS)) before exporting."
            )

    cfg_dict = (
        hf_backbone.config.to_dict()
        if hasattr(hf_backbone.config, "to_dict")
        else dict(vars(hf_backbone.config))
    )
    cfg_dict["vocab_size"] = int(tok_len)
    with open(out_dir / "config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg_dict, fh, indent=2, sort_keys=True)
        fh.write("\n")

    _save_tokenizer_files(tokenizer, out_dir)

    state_dict = model.state_dict()
    normalized_sd, sd_stats = normalize_candle_state_dict(
        state_dict, backbone_dtype=backbone_dtype, fp16_layers=fp16_layers
    )

    hidden_dim = int(getattr(model, "hidden_dim", cfg_dict.get("hidden_size", 0)))
    head_dim = int(getattr(model, "head_dim", 256))
    max_span_width = int(getattr(model, "max_span_width", 16))
    expected_heads = expected_head_param_count(hidden_dim, head_dim, max_span_width)
    if sd_stats["head_param_count"] != expected_heads:
        raise AssertionError(
            f"Head parameter count mismatch: got {sd_stats['head_param_count']}, "
            f"expected {expected_heads} (hidden_dim={hidden_dim}, head_dim={head_dim}, max_span_width={max_span_width})"
        )

    save_file(normalized_sd, str(out_dir / "model.safetensors"))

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

    # Read max_cands verbatim when configured; default to LeanResolver's 2048 (never hardcode 1024).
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
        "backbone_dtype": sd_stats["backbone_dtype"],
        "head_dtype": "fp32",
        "quantization": "int8" if sd_stats["backbone_dtype"] == "int8" else None,
        "fp16_layers": sd_stats["fp16_layers"],
        "head_param_count": sd_stats["head_param_count"],
        "backbone_param_count": sd_stats["backbone_param_count"],
        "pad_token_id": int(pad_token_id),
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
        "model_safetensors": str(out_dir / "model.safetensors"),
        "config_json": str(out_dir / "config.json"),
        "tokenizer_json": str(out_dir / "tokenizer.json"),
        "resolve_config_json": str(out_dir / "resolve_config.json"),
        "resolve_config": out_resolve_cfg,
        "tensor_keys": sorted(normalized_sd.keys()),
        **sd_stats,
    }


class BaseExporter(ABC):
    """Abstract model exporter for latency optimization and deployment."""

    @abstractmethod
    def export_onnx(
        self,
        output_path: str,
        opset_version: int = 17,
        quantize_int8: bool = False,
    ) -> str:
        """Export model to ONNX runtime format."""
        raise NotImplementedError


class CandleBundleExporter(BaseExporter):
    """Exports a SpanCall checkpoint or model into a Candle Safetensors bundle."""

    def __init__(
        self,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        resolve_config: Optional[Mapping[str, Any]] = None,
        backbone_dtype: str = "fp32",
        backbone_type: Optional[str] = None,
        fp16_layers: Optional[Sequence[int]] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.resolve_config = dict(resolve_config or {})
        self.backbone_dtype = backbone_dtype
        self.backbone_type = backbone_type
        self.fp16_layers = list(fp16_layers or ())

    def export_bundle(self, output_dir: str | Path) -> Dict[str, Any]:
        """Export the bound model/tokenizer to ``output_dir``."""
        if self.model is None or self.tokenizer is None:
            raise ValueError("CandleBundleExporter requires `model` and `tokenizer` to export.")
        return export_candle_bundle(
            self.model,
            self.tokenizer,
            output_dir,
            resolve_config=self.resolve_config,
            backbone_dtype=self.backbone_dtype,
            backbone_type=self.backbone_type,
            fp16_layers=self.fp16_layers,
        )

    @classmethod
    def from_hub_or_dir(
        cls,
        path_or_repo: str,
        output_dir: str | Path,
        *,
        backbone_dtype: str = "fp32",
        fp16_layers: Optional[Sequence[int]] = None,
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Load a SpanCall checkpoint via ``spancall.hub.load_resolver`` and export a Candle bundle."""
        from spancall.hub import _resolve_file, load_resolver

        with open(
            _resolve_file(path_or_repo, "resolve_config.json", token), encoding="utf-8"
        ) as fh:
            rc = json.load(fh)
        resolver = load_resolver(path_or_repo, device="cpu", token=token, torch_dtype="fp32")
        return export_candle_bundle(
            resolver.model,
            resolver.tokenizer,
            output_dir,
            resolve_config=rc,
            backbone_dtype=backbone_dtype,
            fp16_layers=fp16_layers,
        )

    def export_onnx(
        self,
        output_path: str,
        opset_version: int = 17,
        quantize_int8: bool = False,
    ) -> str:
        raise NotImplementedError("Use export_bundle() for Candle Safetensors deployment.")


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Export a SpanCall checkpoint to a Candle Safetensors bundle."
    )
    parser.add_argument(
        "--source", required=True, help="Local checkpoint directory or HuggingFace repo id"
    )
    parser.add_argument("--out", required=True, help="Destination bundle directory")
    parser.add_argument(
        "--backbone-dtype", default="fp32", choices=["fp32", "fp16", "bf16", "int8"]
    )
    parser.add_argument(
        "--fp16-layers",
        default="",
        help="Comma-separated 0-based layer indices kept in FP16 when --backbone-dtype int8",
    )
    parser.add_argument("--token", default=None, help="Optional HF Hub token")
    args = parser.parse_args()
    fp16_layers = [int(x.strip()) for x in args.fp16_layers.split(",") if x.strip()]
    summary = CandleBundleExporter.from_hub_or_dir(
        args.source,
        args.out,
        backbone_dtype=args.backbone_dtype,
        fp16_layers=fp16_layers,
        token=args.token,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "tensor_keys"}, indent=2))


if __name__ == "__main__":
    _cli()
