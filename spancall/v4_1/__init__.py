"""Isolated v4.1 ModernBERT Prefix-Causal KV-Cache modules.

Kept separate from v4 (`span_template/`, `spancall/model/encoder.py`,
`spancall/lean/`) so v4 remains completely unchanged and v4.1 can be tested
or cleaned up independently.
"""

from spancall.v4_1.mask import (
    build_prefix_causal_attention_mask,
    build_prefix_causal_modernbert_masks,
)
from spancall.v4_1.template_prefix_causal import (
    PrefixCausalTemplateOutput,
    build_input_prefix_causal,
    parse_prefix_causal,
)

__all__ = [
    "PrefixCausalTemplateOutput",
    "build_input_prefix_causal",
    "parse_prefix_causal",
    "build_prefix_causal_attention_mask",
    "build_prefix_causal_modernbert_masks",
    "ModernBertPrefixCausalEncoder",
    "tensorize_prefix_causal_sample",
    "collate_prefix_causal",
    "PrefixCausalDataset",
    "load_v4_for_prefix_causal_finetune",
    "train_v4_1_prefix_causal",
]


def __getattr__(name: str):
    if name == "ModernBertPrefixCausalEncoder":
        from spancall.v4_1.encoder import ModernBertPrefixCausalEncoder

        return ModernBertPrefixCausalEncoder
    if name in ("tensorize_prefix_causal_sample", "collate_prefix_causal", "PrefixCausalDataset"):
        import spancall.v4_1.tensorize as _t

        return getattr(_t, name)
    if name in ("load_v4_for_prefix_causal_finetune", "train_v4_1_prefix_causal"):
        import spancall.v4_1.train as _tr

        return getattr(_tr, name)
    raise AttributeError(f"module 'spancall.v4_1' has no attribute {name!r}")
