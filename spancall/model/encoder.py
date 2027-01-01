"""Encoder architectures for SpanCall.

Ref: docs/mechanism.md §4, docs/heads.md §2.
Wraps bidirectional encoder (ModernBERT, DeBERTa-v3) with structural marker tokens.

Implementation notes (plan §3.2.1):
- ``SpanCallTransformerEncoder`` subclasses both ``torch.nn.Module`` and the
  existing ``BaseEncoder`` ABC contract.
- ``backbone`` is an ``AutoModel`` transformer (default
  ``answerdotai/ModernBERT-base``, d = 768).
- ``add_marker_tokens(tokens)`` registers the given markers on the tokenizer,
  resizes the input embedding matrix, and initializes the *new* rows with the
  mean + std of the pre-existing embeddings (so marker embeddings start on
  distribution instead of at the default init).
- ``forward`` returns ``last_hidden_state`` H in R^{B x L x d} with
  ``hidden_dropout_prob`` dropout (dropout is a no-op in eval mode).
"""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Union

import torch
import torch.nn as nn
from transformers import AutoModel

_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _flash_attn_available() -> bool:
    """Return True if ``flash_attn`` is importable in the current environment."""
    try:
        return importlib.util.find_spec("flash_attn") is not None
    except Exception:
        return False


def _cuda_supports_flash_attn(device: Optional[str] = None) -> bool:
    """Return True if target device is Ampere+ CUDA (SM >= 8.0) and flash_attn is installed."""
    if device is not None and not str(device).startswith("cuda"):
        return False
    if not torch.cuda.is_available():
        return False
    if not _flash_attn_available():
        return False
    try:
        major, _minor = torch.cuda.get_device_capability()
        return int(major) >= 8
    except Exception:
        return False


def resolve_attn_implementation(
    attn_implementation: Optional[str] = "auto",
    *,
    device: Optional[str] = None,
) -> Optional[str]:
    """Resolve ``attn_implementation`` config value to a transformers kernel name.

    - ``"auto"``: ``"flash_attention_2"`` on Ampere+ CUDA with ``flash_attn``
      installed, else ``"sdpa"``.
    - ``"flash_attention_2"`` | ``"sdpa"`` | ``"eager"``: passed through verbatim.
    - ``None`` / ``""``: returns ``None`` (let transformers choose its default).
    """
    if attn_implementation is None or str(attn_implementation).strip() == "":
        return None
    val = str(attn_implementation).strip().lower()
    if val == "auto":
        return "flash_attention_2" if _cuda_supports_flash_attn(device=device) else "sdpa"
    if val in ("flash_attention_2", "sdpa", "eager"):
        return val
    raise ValueError(
        f"Unsupported attn_implementation {attn_implementation!r}; "
        "expected one of 'auto', 'flash_attention_2', 'sdpa', 'eager'."
    )


def resolve_torch_dtype(
    torch_dtype: Optional[Union[str, torch.dtype]] = None,
    *,
    attn_implementation: Optional[str] = None,
    device: Optional[str] = None,
) -> Optional[torch.dtype]:
    """Resolve a dtype config string (``bf16``/``fp16``/``fp32``/``auto``) to ``torch.dtype``."""
    if isinstance(torch_dtype, torch.dtype):
        return torch_dtype
    if torch_dtype is None or str(torch_dtype).strip() == "":
        # FlashAttention-2 requires fp16 or bf16; pick bf16 on Ampere+ CUDA.
        if attn_implementation == "flash_attention_2":
            if (
                torch.cuda.is_available()
                and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            ):
                return torch.bfloat16
            return torch.float16
        return None
    val = str(torch_dtype).strip().lower()
    if val == "auto":
        use_cuda = torch.cuda.is_available() and (device is None or str(device).startswith("cuda"))
        if attn_implementation == "flash_attention_2" or use_cuda:
            if (
                torch.cuda.is_available()
                and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            ):
                return torch.bfloat16
            if use_cuda:
                return torch.float16
        return None
    if val in _DTYPE_MAP:
        return _DTYPE_MAP[val]
    raise ValueError(
        f"Unsupported torch_dtype {torch_dtype!r}; expected one of 'auto', 'bf16', 'fp16', 'fp32'."
    )


class BaseEncoder(ABC):
    """Abstract encoder backbone converting tokenized sequence into contextual representations."""

    @abstractmethod
    def forward(
        self,
        input_ids: Any,
        attention_mask: Any,
        token_type_ids: Optional[Any] = None,
    ) -> Any:
        """Computes contextual token representations H in R^{B x L x d}."""
        raise NotImplementedError

    @abstractmethod
    def add_marker_tokens(self, tokens: List[str]) -> int:
        """Register custom marker tokens (<|param|>, <|ctx_time|>, etc.) and resize embeddings."""
        raise NotImplementedError


def extract_text_encoder(backbone: nn.Module) -> nn.Module:
    """Return the text-only encoder when given an encoder-decoder or multimodal model.

    For ``T5Gemma2Model`` (Gemma 3 encoder-decoder + SigLIP vision tower),
    ``backbone.encoder.text_model`` is the pure bidirectional ``T5Gemma2TextEncoder``
    — dropping both the autoregressive decoder and the vision tower keeps VRAM,
    checkpoint size, and inference latency lean. For standard encoder-only
    backbones (ModernBERT, UltraBERT, DeBERTa) this is an identity no-op.
    """
    cfg = getattr(backbone, "config", None)
    is_enc_dec = bool(getattr(cfg, "is_encoder_decoder", False))
    if is_enc_dec:
        enc = getattr(backbone, "encoder", None)
        if enc is None and hasattr(backbone, "get_encoder"):
            enc = backbone.get_encoder()
        if enc is not None:
            text_enc = getattr(enc, "text_model", None)
            return text_enc if isinstance(text_enc, nn.Module) else enc
    # Also unwrap if someone passed a multimodal T5Gemma2Encoder directly
    if getattr(cfg, "model_type", None) == "t5gemma2_encoder" and hasattr(backbone, "text_model"):
        text_enc = getattr(backbone, "text_model", None)
        if isinstance(text_enc, nn.Module):
            return text_enc
    return backbone


def build_backbone_from_config(backbone_cfg: Any, **from_cfg_kwargs: Any) -> nn.Module:
    """Build a text-only backbone skeleton from a HF config without downloading weights.

    For ``T5Gemma2Config`` (``model_type == "t5gemma2"``), instantiates
    ``T5Gemma2TextEncoder`` directly from ``backbone_cfg.encoder.text_config``
    so neither the decoder nor the SigLIP vision tower is allocated in memory.
    """
    if getattr(backbone_cfg, "model_type", None) == "t5gemma2":
        enc_cfg = getattr(backbone_cfg, "encoder", None)
        text_cfg = getattr(enc_cfg, "text_config", None)
        if text_cfg is not None:
            try:
                from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2TextEncoder

                attn = from_cfg_kwargs.get("attn_implementation")
                if attn is not None:
                    try:
                        text_cfg._attn_implementation = attn
                    except Exception:
                        pass
                eoi = getattr(backbone_cfg, "eoi_token_index", None)
                if eoi is None:
                    eoi = 256000
                return T5Gemma2TextEncoder._from_config(text_cfg, eoi_token_index=eoi)
            except Exception:
                pass
    from transformers import AutoModel

    try:
        mod = AutoModel.from_config(backbone_cfg, **from_cfg_kwargs)
    except TypeError:
        kwargs_no_attn = dict(from_cfg_kwargs)
        kwargs_no_attn.pop("attn_implementation", None)
        mod = AutoModel.from_config(backbone_cfg, **kwargs_no_attn)
    return extract_text_encoder(mod)


class SpanCallTransformerEncoder(BaseEncoder, nn.Module):
    """Transformer encoder wrapper supporting ModernBERT / DeBERTa / Qwen backbones.

    Parameters
    ----------
    model_name_or_path:
        HuggingFace model id or local path for ``AutoModel.from_pretrained``.
        Defaults to ``answerdotai/ModernBERT-large`` (395M, hidden d = 1024,
        native 8,192-token window).
    hidden_dropout_prob:
        Dropout applied to the contextual representation H in ``forward``.
    tokenizer:
        Optional tokenizer used by ``add_marker_tokens``. If ``None``,
        ``add_marker_tokens`` raises until a tokenizer is attached (set
        ``self.tokenizer`` afterwards).
    backbone:
        Optional pre-built ``nn.Module`` to inject instead of running
        ``AutoModel.from_pretrained`` (used by tests / fine-grained control).
    bidirectional:
        Force bidirectional attention on decoder-derived backbones (default
        True). Decoder models (Qwen3-0.6B-Base and friends) mask causally by
        default; SpanCall resolves via <|cls|>/<|param|> anchor tokens that must
        read the *whole* sequence, so ``forward`` sweeps every attention module
        clearing ``is_causal`` (Phase 2b unmasked bidirectional attention).
        The ``Qwen3-Embedding`` backbone ships already-bidirectional; the sweep
        is a no-op there and idempotent everywhere.
    from_pretrained_kwargs:
        Extra kwargs forwarded to ``AutoModel.from_pretrained`` (e.g.
        ``torch_dtype``, ``attn_implementation``, ``local_files_only``).
    """

    def __init__(
        self,
        model_name_or_path: str = "answerdotai/ModernBERT-large",
        hidden_dropout_prob: float = 0.1,
        tokenizer: Any = None,
        backbone: Optional[nn.Module] = None,
        bidirectional: bool = True,
        attn_implementation: Optional[str] = None,
        torch_dtype: Optional[Union[str, torch.dtype]] = None,
        trust_remote_code: bool = False,
        **from_pretrained_kwargs: Any,
    ) -> None:
        # BaseEncoder is a pure ABC (no __init__); nn.Module.__init__ is next in MRO.
        super().__init__()
        self.model_name_or_path = model_name_or_path
        self.hidden_dropout_prob = hidden_dropout_prob
        self.tokenizer: Any = tokenizer
        self.bidirectional = bidirectional
        self.trust_remote_code = bool(trust_remote_code)

        resolved_attn = resolve_attn_implementation(attn_implementation)
        resolved_dtype = resolve_torch_dtype(torch_dtype, attn_implementation=resolved_attn)
        self.attn_implementation: Optional[str] = resolved_attn
        self.resolved_torch_dtype: Optional[torch.dtype] = resolved_dtype

        if backbone is not None:
            self.backbone: nn.Module = extract_text_encoder(backbone)
        else:
            load_kwargs = dict(from_pretrained_kwargs)
            if self.trust_remote_code and "trust_remote_code" not in load_kwargs:
                load_kwargs["trust_remote_code"] = True
            if resolved_attn is not None and "attn_implementation" not in load_kwargs:
                load_kwargs["attn_implementation"] = resolved_attn
            if (
                resolved_dtype is not None
                and "torch_dtype" not in load_kwargs
                and "dtype" not in load_kwargs
            ):
                load_kwargs["torch_dtype"] = resolved_dtype
            loaded = AutoModel.from_pretrained(model_name_or_path, **load_kwargs)
            self.backbone = extract_text_encoder(loaded)
            if self.attn_implementation is None:
                self.attn_implementation = getattr(
                    getattr(self.backbone, "config", None), "_attn_implementation", None
                )

        # Disable ModernBERT's automatic torch.compile (reference_compile) when
        # present so variable-length batches and resized embeddings do not
        # trigger dynamo recompilation stalls during training/eval.
        if hasattr(getattr(self.backbone, "config", None), "reference_compile"):
            self.backbone.config.reference_compile = False

        if bidirectional:
            self._force_bidirectional()

        self.hidden_dim: int = int(self.backbone.config.hidden_size)
        self.dropout = nn.Dropout(p=hidden_dropout_prob)

        # Long-context guard: the tokenizer window must match the backbone window
        # (HF tokenizers often ship a sentinel ~1e30 or a smaller legacy cap).
        self._sync_tokenizer_max_length()

    def _sync_tokenizer_max_length(self) -> None:
        """Set ``tokenizer.model_max_length`` to the backbone window and assert it."""
        mpe = getattr(getattr(self.backbone, "config", None), "max_position_embeddings", None)
        if self.tokenizer is None or not mpe:
            return
        try:
            self.tokenizer.model_max_length = int(mpe)
        except Exception:  # pragma: no cover - read-only tokenizer stubs
            return
        assert int(self.tokenizer.model_max_length) == int(mpe), (
            f"tokenizer.model_max_length {self.tokenizer.model_max_length} != backbone window {mpe}"
        )

    # ------------------------------------------------------------------ #
    # Bidirectional attention (Phase 2b)
    # ------------------------------------------------------------------ #
    def _force_bidirectional(self) -> None:
        """Clear causal masking on every attention module (idempotent).

        Qwen3-0.6B-Base / Qwen3 decoder backbones ship ``is_causal=True``;
        SpanCall's <|cls|> / <|param|> / <|tool|> anchors must attend to the
        whole 32k sequence, so we sweep ``self.backbone`` and set ``is_causal =
        False`` on every module that exposes it. ``Qwen3-Embedding`` variants
        are already bidirectional — the sweep is a no-op. Calling twice is
        harmless (identity write).
        """
        for module in self.backbone.modules():
            if hasattr(module, "is_causal"):
                try:
                    module.is_causal = False
                except (AttributeError, TypeError):
                    pass
        if hasattr(self.backbone, "config") and hasattr(self.backbone.config, "is_decoder"):
            self.backbone.config.is_decoder = False

    # ------------------------------------------------------------------ #
    # Encoder API
    # ------------------------------------------------------------------ #
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return contextual token representations H in R^{B x L x d}.

        ``token_type_ids`` is forwarded only when provided (some backbones,
        e.g. ModernBERT, do not use segment embeddings and reject non-None
        segment ids; passing ``None`` matches the backbone defaults exactly).
        """
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.backbone(**kwargs)
        H = outputs.last_hidden_state
        return self.dropout(H)

    # ------------------------------------------------------------------ #
    # Marker-token registration
    # ------------------------------------------------------------------ #
    def add_marker_tokens(self, tokens: List[str]) -> int:
        """Register marker tokens and reconcile the embedding matrix with them.

        Steps (plan §3.2.1):
        1. ``tokenizer.add_special_tokens`` (deduplicated by the tokenizer).
        2. Resize the embeddings so ``num_embeddings == len(tokenizer)``.
        3. Initialize only the newly inserted rows with
           ``randn * std(existing) + mean(existing)`` so marker embeddings do
           not start at the (uninformative) default init.

        The resize is driven by a **size comparison**, not by the tokenizer's
        "how many did I add" count. Those differ for an inference rebuild: a
        checkpoint ships a ``tokenizer.json`` that already lists the markers, so
        ``add_special_tokens`` reports ``added == 0``, while the backbone was
        just built from the *base* model, whose vocabulary is 15 rows shorter
        (ModernBERT: 50368 vs 50383). Gating on ``added > 0`` therefore leaves
        the embedding matrix the wrong size and ``load_state_dict`` fails with::

            size mismatch for backbone.backbone.embeddings.tok_embeddings.weight:
            copying a param with shape torch.Size([50383, 1024]) from checkpoint,
            the shape in current model is torch.Size([50368, 1024]).

        Matching on size is also what makes the call safe to re-enter: a second
        call finds the sizes already equal and does no work.

        Returns the number of *new tokens* the tokenizer actually registered
        (0 when the markers were already in the vocabulary) — which is the
        answer callers want to log, even though a resize may still have
        happened here.
        """
        if self.tokenizer is None:
            raise ValueError(
                "SpanCallTransformerEncoder.add_marker_tokens requires a tokenizer; "
                "pass `tokenizer=` to the constructor or set `self.tokenizer`."
            )

        added = self.tokenizer.add_special_tokens({"additional_special_tokens": list(tokens)})

        emb = self.backbone.get_input_embeddings()
        old_num = int(emb.num_embeddings)
        want = len(self.tokenizer)
        if want == old_num:
            return added

        # resize_token_embeddings return value varies across transformers
        # versions; pass mean_resizing=False because we perform our own fast
        # mean/std initialization below (avoiding expensive covariance estimation
        # on large vocabularies such as Gemma 3's 262K tokens).
        try:
            self.backbone.resize_token_embeddings(want, mean_resizing=False)
        except TypeError:
            self.backbone.resize_token_embeddings(want)
        emb = self.backbone.get_input_embeddings()
        new_num = int(emb.num_embeddings)
        if new_num > old_num:
            with torch.no_grad():
                mean = emb.weight[:old_num].mean(dim=0)
                std = emb.weight[:old_num].std(dim=0)
                noise = torch.randn(
                    new_num - old_num,
                    emb.weight.size(1),
                    device=emb.weight.device,
                    dtype=emb.weight.dtype,
                )
                emb.weight[old_num:new_num] = noise * std + mean
        return added
