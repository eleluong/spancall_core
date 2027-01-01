"""Training and calibration configuration dataclasses.

Design rule 4: an experiment = YAML + seed. ``TrainingConfig.from_yaml`` loads
the YAML sections (``model``, ``data``, ``optimization``, ``training``,
``experiment``, ``calibration``) into the dataclasses below; unknown
keys anywhere are tolerated so configs stay forward-compatible. See
docs/architecture.md for the section mapping.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Type, TypeVar, Union

_T = TypeVar("_T")


def _known_kwargs(cls: Type[_T], d: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep only dict keys that name a dataclass field (unknown keys ignored)."""
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in dict(d).items() if k in names}


@dataclass
class ModelConfig:
    # ModernBERT-large (395M, d=1024, native 8,192 window; v3.3 default 4,096).
    backbone_name: str = "answerdotai/ModernBERT-large"
    head_dim: int = 256
    max_seq_len: int = 4096
    max_span_width: int = 16
    dropout: float = 0.1
    # Attention kernel: "auto" (flash_attention_2 on Ampere+ CUDA if flash_attn
    # installed, else sdpa), "flash_attention_2", "sdpa", or "eager".
    attn_implementation: str = "auto"
    # Optional backbone load dtype: None | "auto" | "bf16" | "fp16" | "fp32".
    torch_dtype: Optional[str] = None
    # Required for custom HF backbones shipping remote code (e.g. dmis-lab/UltraBERT-380M).
    trust_remote_code: bool = False

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ModelConfig":
        """Build from the YAML ``model`` section; missing keys keep defaults."""
        return cls(**_known_kwargs(cls, d))


@dataclass
class OptimizationConfig:
    learning_rate_encoder: float = 3e-5
    learning_rate_head: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    layerwise_decay: float = 1.0
    max_grad_norm: float = 1.0
    batch_size: int = 64
    num_epochs: int = 4
    mixed_precision: str = "bf16"
    max_pos: int = 3  # T3: positive slots per param (1 = top-1 only)

    # ---- Optimizer / schedule / batching (measured on the 0.2-fraction runs) --
    #
    # Motivates these defaults: dev metrics peaked at epoch 2 of 5 and decayed
    # monotonically afterwards while train loss fell 17x, i.e. the recipe was
    # overfitting well before the cosine tail. Two levers matter:
    #
    # 1. More rows per optimizer step. The old recipe used bs=8 with accum=4 ->
    #    an EFFECTIVE batch of 32 on ~3919 rows, which is ~122 optimizer steps per
    #    epoch. Such small steps + a 3e-5 head LR let the pointer memorise
    #    candidate spans. `effective_batch_size` is the single source of truth:
    #    `batch_size` is the micro-batch and `gradient_accumulation_steps` is
    #    derived as effective//micro, so raising the effective batch does not
    #    require editing two knobs consistently.
    # 2. Explicit regularisation: decoupled (AdamW) weight decay, an LR floor so
    #    the cosine schedule does not spend the last epochs at ~0, and a slightly
    #    shorter schedule.
    #
    # `optimizer`/`scheduler` are strings so a new choice fails loudly rather
    # than being silently ignored.
    optimizer: str = "adamw"  # adamw | adamw_8bit (needs bitsandbytes)
    scheduler: str = "cosine_warmup"  # cosine_warmup | constant | linear
    effective_batch_size: int = 128  # rows per OPTIMIZER step (micro x accum)
    max_tokens_per_batch: int = 4096  # length-bucketed token cap for a micro-batch
    min_lr_ratio: float = 0.10  # cosine floor as a fraction of the peak LR
    label_smoothing: float = 0.0  # 0 disables; >0 smooths the tool CE
    dropout: Optional[float] = None  # head dropout override (None => model.dropout)
    # Early stopping on the first eval split. `patience=0` disables it (old
    # behaviour: always run every epoch). `restore_best_on_exit` puts the best
    # epoch's weights back so the stage checkpoint is NOT the overfit final epoch.
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 1e-4
    # "first" = legacy per-split check; "macro_mean" = unweighted mean of
    # exact_call across all eval_splits (v3.3 balanced Hermes/xLAM dev).
    early_stopping_agg: str = "first"
    restore_best_on_exit: bool = True
    # v3.1: favor H3 pointer training over already-saturated H1 tool selection
    lambda_pointer: float = 2.0
    lambda_tool: float = 0.2
    pointer_focal_gamma: float = 1.0
    multi_pos_slot_weight: float = 1.5

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "OptimizationConfig":
        """Build from the YAML ``optimization`` section; missing keys keep defaults."""
        return cls(**_known_kwargs(cls, d))


@dataclass
class CalibrationConfig:
    target_precision: float = 0.95
    confidence_level: float = 0.95  # Clopper-Pearson confidence bound
    temperature_scaling: bool = True
    param_margin_min: float = 0.0
    joint_margin_min: float = 0.0

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CalibrationConfig":
        """Build from the YAML ``calibration`` section; missing keys keep defaults."""
        return cls(**_known_kwargs(cls, d))


@dataclass
class RecentConfig:
    k_recent: int = 32
    context_budget_tokens: int = 16384

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RecentConfig":
        return cls(**_known_kwargs(cls, d))


@dataclass
class DataConfig:
    """Data-pipeline knobs.

    ``pack_tools`` is the FLOOR on the number of candidate tools rendered into
    one input (``build_input_multi``, T anchor blocks). The Lean pipeline always
    uses the multi-tool grammar (Phase A / R6, R10): there is no single-tool
    ``build_input`` path left to fall back to. Every native tool of the sample is
    always rendered (Phase B / R0.1) and ``ToolPool`` only tops up to the floor
    with distractors, so the realised tool count is
    ``max(row_floor, 1 + #extra_native_tools)`` and can exceed ``pack_tools``.

    ``jitter_pack_tools`` (Phase G / R1c) randomises that per-row floor. The draw
    is uniform over ``[jitter_min_tools, pack_tools]`` **inclusive** — i.e.
    ``pack_tools`` is the *ceiling of the draw*, not its floor, and
    ``jitter_min_tools`` (default 1) is the lower bound. With the defaults this
    makes ``T=1`` (which the oracle-tool eval renders) reachable for every row,
    so that layout stays in-distribution during training. The interval is drawn
    per row and is deterministic in ``(experiment.seed, sample_id)``; only an
    *interval* is supported — there is no set-valued sampler.

    Unknown keys in the YAML ``data`` section are tolerated (forward compat).

    ``fraction`` (default 1.0): the fraction of each tensorized split used by
    the trainer. Applied deterministically (seeded by ``experiment.seed``) in
    :meth:`spancall.lean.trainer.LeanTrainer.load_rows`, so it scales
    **training and dev/calib evaluation together** — set ``data.fraction: 0.2``
    to smoke-test the whole pipeline end-to-end on 20% of the data.

    ``max_calls`` / ``call_min_prob`` / ``call_min_prob_ratio`` (Phase J5 /
    R0.4) are forwarded to :class:`spancall.lean.resolver.LeanResolver`. They
    control how many calls the resolver may emit: a resolver built with the
    default ``max_calls=1`` can NEVER report more than one predicted call, so
    any multi-call metric computed against it (``call_exact_set_match``,
    ``pred_n_calls_hist``) is capped at the single-call share by construction,
    not by model quality. Set these from the YAML so a run log records the
    configuration it actually ran under.
    """

    pack_tools: int = 1
    fraction: float = 1.0
    # R1c: per-row floor drawn uniformly from [jitter_min_tools, pack_tools]
    # inclusive; pack_tools is the CEILING of that draw (see class docstring).
    jitter_pack_tools: bool = True
    max_tools: Optional[int] = None  # R0.1: hard ceiling on rendered tools
    max_calls: int = 4  # R0.4: resolver call budget (1 = single call)
    call_min_prob: float = 0.25  # R0.4: H1 prob floor for an extra call
    call_min_prob_ratio: float = 0.5  # R0.4: extra-call prob / top tool prob
    recent: RecentConfig = field(default_factory=RecentConfig)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DataConfig":
        """Build from the YAML ``data`` section; missing keys keep defaults."""
        known = _known_kwargs(cls, d)
        recent = known.pop("recent", None)
        cfg = cls(**known) if known else cls()
        if isinstance(recent, dict):
            cfg.recent = RecentConfig.from_dict(recent)
        return cfg


@dataclass
class AgentConfig:
    """Agent runtime configuration."""

    mode: str = "router"
    integration: str = "s_skip"
    # Hugging Face Inference Providers router (OpenAI-compatible, keyed by
    # HF_TOKEN / HUGGING_FACE_TOKEN); override for any other endpoint.
    llm_base_url: str = "https://router.huggingface.co/v1"
    llm_model: str = "google/gemma-4-26B-A4B-it"
    max_turns: int = 15
    max_context_tokens: int = 32768
    keep_last_tool_turns: int = 8

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "AgentConfig":
        return cls(**_known_kwargs(cls, d))


@dataclass
class V6ContrastiveConfig:
    """SpanCall v6 contrastive loss, paired sampling, and EMA knobs.

    All loss weights and toggles default to OFF (``0.0`` / ``False``) so every
    v4/v5 config remains bit-identical unless ``v6_contrastive:`` is explicitly
    configured in the YAML.
    """

    lambda_gate_margin: float = 0.0
    gate_margin: float = 1.5
    lambda_min_pair: float = 0.0
    min_pair_margin: float = 1.5
    lambda_cls_repel: float = 0.1
    cls_repel_rho: float = 0.5
    lambda_sym_slot: float = 0.0
    sym_slot_temp: float = 1.0
    lambda_shuffle_kl: float = 0.0
    lambda_swap_equiv: float = 0.0
    ramp_fraction: float = 0.2
    use_paired_sampler: bool = False
    use_ema: bool = False
    ema_decay: float = 0.999
    replay_share: float = 0.45
    mask_synthetic_pointer: bool = False

    def is_active(self) -> bool:
        """Return True if any v6 contrastive loss term is enabled."""
        return bool(
            self.lambda_gate_margin > 0.0
            or self.lambda_min_pair > 0.0
            or self.lambda_sym_slot > 0.0
            or self.lambda_shuffle_kl > 0.0
            or self.lambda_swap_equiv > 0.0
        )

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "V6ContrastiveConfig":
        """Build from the YAML ``v6_contrastive`` section; missing keys keep defaults."""
        return cls(**_known_kwargs(cls, d))


@dataclass
class TrainingConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    v6_contrastive: V6ContrastiveConfig = field(default_factory=V6ContrastiveConfig)
    gradient_accumulation_steps: int = 1
    seed: int = 42
    output_dir: str = "results"
    experiment_name: str = "span_call"
    data_dir: str = "data/processed"
    # ---- VRAM levers (notebook-friendly; all default OFF so existing
    # ---- configs/behavior are unchanged unless explicitly enabled) ----------
    gradient_checkpointing: bool = False  # backbone.gradient_checkpointing_enable
    freeze_encoder_stages: List[str] = field(default_factory=list)  # e.g. ["T0", "T1"]
    eval_splits: List[str] = field(default_factory=list)  # A6: per-epoch held-out evaluation splits
    eval_limit: int = 500  # row cap per eval split to keep epoch wall-time bounded
    # ---- Lean v3: mid-training probe eval (T13) -----------------------------
    # Per-epoch scoring gives 3 points for a 3-epoch run, so the overfit knee
    # between two of them is invisible. A SMALL probe split (disjoint from the
    # large evaluation set, which is scored once at the end) sampled every
    # `probe_every_steps` optimiser steps turns that into a curve.
    probe_split: str = ""  # tensorized split to score (e.g. "probe"); "" disables
    probe_every_steps: int = 0  # cadence in OPTIMISER steps; 0 => use probe_percent
    probe_percent: float = 0.0  # fallback cadence: fraction of total optimiser steps
    probe_limit: int = 300  # row cap per probe pass (must stay small)
    # ---- Lean v3: W&B logging (T13) ----------------------------------------
    # Empty project => wandb is never imported, so the trainer stays
    # bit-identical and key-free for every existing caller.
    wandb_project: str = ""
    wandb_run_name: str = ""
    wandb_mode: str = "online"  # "online" | "offline" | "disabled"
    # ---- LoRA ablation (T10; default OFF so nothing changes unless asked) -----
    # Motivation (investigation §10.3): at the 0.2 data fraction only the two
    # heads were effectively being trained and the frozen encoder could never
    # re-align its representation to the pointer vocabulary. LoRA adapters give
    # the backbone a small, cheap, low-rank way to move. Requires ``peft``; when
    # it is missing, enabling this must FAIL LOUDLY rather than silently
    # train a full model (that is the `freeze_encoder_stages` bug all over again).
    use_lora: bool = False
    lora_r: int = 16  # rank of the low-rank update
    lora_alpha: int = 32  # LoRA scaling numerator (alpha / r)
    lora_dropout: float = 0.05
    # Adapters usually want a much higher LR than a full fine-tune of the same
    # block, so this gets its OWN optimizer group rather than sharing lr_encoder.
    lora_lr: float = 1e-3
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "TrainingConfig":
        """Load a full training config from YAML (design rule 4:  experiment = YAML + seed).

        Section mapping:
          - ``model``        -> ModelConfig
          - ``data``         -> DataConfig (pack_tools via ``data.pack_tools``)
          - ``agent``        -> AgentConfig
          - ``optimization`` -> OptimizationConfig
          - ``training``     -> gradient_accumulation_steps / VRAM + LoRA + eval knobs
          - ``experiment``   -> seed / output_dir
          - ``calibration``  -> CalibrationConfig

        Unknown keys anywhere are ignored; missing keys keep the dataclass
        defaults. Uses ``dataclasses.replace`` over a default instance so a
        missing section degrades to the documented defaults, not an error.
        """
        import yaml

        with open(path, "r") as fh:
            data = yaml.safe_load(fh) or {}

        training = data.get("training") or {}
        experiment = data.get("experiment") or {}
        cfg = cls()
        return replace(
            cfg,
            model=ModelConfig.from_dict(data.get("model") or {}),
            data=DataConfig.from_dict(data.get("data") or {}),
            agent=AgentConfig.from_dict(data.get("agent") or {}),
            optimization=OptimizationConfig.from_dict(data.get("optimization") or {}),
            calibration=CalibrationConfig.from_dict(data.get("calibration") or {}),
            v6_contrastive=V6ContrastiveConfig.from_dict(data.get("v6_contrastive") or {}),
            gradient_accumulation_steps=training.get(
                "gradient_accumulation_steps", cfg.gradient_accumulation_steps
            ),
            gradient_checkpointing=bool(
                training.get("gradient_checkpointing", cfg.gradient_checkpointing)
            ),
            freeze_encoder_stages=list(
                training.get("freeze_encoder_stages", cfg.freeze_encoder_stages) or []
            ),
            eval_splits=list(
                training.get("eval_splits")
                or data.get("eval_splits")
                or experiment.get("eval_splits")
                or cfg.eval_splits
            ),
            eval_limit=int(training.get("eval_limit", cfg.eval_limit)),
            probe_split=str(training.get("probe_split", cfg.probe_split) or ""),
            probe_every_steps=int(training.get("probe_every_steps", cfg.probe_every_steps)),
            probe_percent=float(training.get("probe_percent", cfg.probe_percent)),
            probe_limit=int(training.get("probe_limit", cfg.probe_limit)),
            wandb_project=str(
                training.get("wandb_project")
                or (data.get("wandb") or {}).get("project")
                or cfg.wandb_project
                or ""
            ),
            wandb_run_name=str(training.get("wandb_run_name", cfg.wandb_run_name) or ""),
            wandb_mode=str(training.get("wandb_mode", cfg.wandb_mode) or "online"),
            use_lora=bool(training.get("use_lora", cfg.use_lora)),
            lora_r=int(training.get("lora_r", cfg.lora_r)),
            lora_alpha=int(training.get("lora_alpha", cfg.lora_alpha)),
            lora_dropout=float(training.get("lora_dropout", cfg.lora_dropout)),
            lora_lr=float(training.get("lora_lr", cfg.lora_lr)),
            lora_target_modules=list(
                training.get("lora_target_modules", cfg.lora_target_modules) or []
            ),
            seed=experiment.get("seed", cfg.seed),
            output_dir=experiment.get("output_dir", cfg.output_dir),
            experiment_name=experiment.get("name", cfg.experiment_name),
            data_dir=experiment.get("data_dir", cfg.data_dir) or cfg.data_dir,
        )
