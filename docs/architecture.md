# Codebase Architecture & Research Plan

Describes the repository structure, module contracts, data flow, multi-runtime serving stack, and experiment workflows for **SpanCall v4** (`UltraBERT-380M` 32K + `ModernBERT-large` 8K) and **v4.1** (experimental prefix-causal KV-cache continual finetuning). It complements the companion docs:

| Doc | Scope |
| --- | --- |
| [README.md](../README.md) | Project overview, headline v4 results, quickstart & reproduction |
| [MODEL_CARD.md](../MODEL_CARD.md) | Model card for the SpanCall v4 model family (`UltraBERT-32K`, `ModernBERT-8K`, v4.1 KV, legacy v3.3) |
| [WALKTHROUGH.md](../WALKTHROUGH.md) | Developer onboarding guide, quickstarts, codebase map, and request trace |
| [PROJECT_STATE.md](../PROJECT_STATE.md) | Current v4 / v4.1 snapshot, invariants, component status, and roadmap |
| [heads.md](heads.md) | Active prediction heads ($H_1$ Tool + $H_3$ Lean Pointer) |
| [agentic_interface_design.md](agentic_interface_design.md) | Layered production SDK (`Layer 0–3`), safety policies, telemetry, and framework integrations |
| [deployment_candle.md](deployment_candle.md) | Rust/Candle engine, HTTP/Unix-socket API, OpenAI gateway, and quantization spec |
| [ctranslate2_comparison.md](ctranslate2_comparison.md) | CTranslate2 converter, Tesla T4 parity & throughput benchmarks, and Apple Silicon numbers |
| [kv_cache_and_prefix_reuse_design.md](kv_cache_and_prefix_reuse_design.md) | Prefix KV-cache architecture, attention masks, and `single_pass` fusion |
| [v4_1_kv_cache_training.md](v4_1_kv_cache_training.md) | SpanCall v4.1 prefix-causal continual finetuning and Rust `PrefixKvPool` benchmarks |
| [rust_python_parity_walkthrough.md](rust_python_parity_walkthrough.md) | Step-by-step Rust vs. Python parity verification and `spancall-bench` usage |
| [experiments.md](experiments.md) | Experiment ledger covering v2, v3.3, completed v4 benchmarks, and v4.1 pilot |
| [param_extraction_eval_coverage.md](param_extraction_eval_coverage.md) | Retrieval-first contract & honest Part-1/Part-3 metrics |
| [proposal.md](proposal.md), [mechanism.md](mechanism.md), [pipeline_io.md](pipeline_io.md) | Original pre-implementation design & template specs (historical reference) |
| **this doc** | Codebase layout, shareable boilerplate contracts, runtimes, and v4 workflows |

> [!NOTE]
> **Architecture Principle — Lean Core + Pluggable Boilerplate:**
> `span_template/`, `spancall/data/`, `spancall/model/{encoder,masks,heads}.py`, `spancall/infer/{base,cast,clock,export}.py`, `spancall/train/{base,config}.py`, `spancall/eval/`, and `spancall/agent/` provide **version-agnostic ABCs and shared utilities**. Concrete model/training/decoding/resolution versions (`spancall/lean/`) and alternative runtimes (`ct2_encoder.py`, `remote.py`, `rust/`) implement `BaseResolver` so new backbones and engines drop into `SpanCallEngine`, `SpanCallRouter`, and evaluators with zero friction.

---

## 1. Research Framing (v4)

**Claim:** A non-autoregressive bidirectional pointer architecture (`dmis-lab/UltraBERT-380M` at 16K–32K and `answerdotai/ModernBERT-large` at 8K) with an anchor-conditioned tool head ($H_1$), a type-filtered boundary-factorized pointer head ($H_3$), and exclusivity-constrained decoding resolves groundable tool calls (**Stratum F**, especially **Normal** all-scalar calls) in parallel without generation tokens. For **Complex** (`array`/`object`) schemas or ungroundable/abstained turns (**Stratum A**), zero-training collaboration policies (**Router**, **Router+Schema**, **HybridFill+Schema**, **PrefetchRouter**) hand off cleanly to any off-the-shelf LLM.

**Evaluations covered in v4:**

| Suite | Scope |
| --- | --- |
| **Tier 1 Fair Eval (`data/eval_v4/`)** | 1:1 matched Hermes V1 & xLAM-60k ($n=1{,}735$ per corpus) vs. 6 open-weight LLM configurations (`gemma-4-26b`, `gpt-oss-120b`, `qwen4-35b-a3b`, with/without reasoning) |
| **Tier 2 Full Splits (`data/eval_v4/`)** | ID eval, zero-shot OOD-Schema, OOD-Paraphrase, and Adversarial splits |
| **Zero-Shot BFCL v3** | 840 rows (`simple`, `multiple`, `irrelevance`) + confidence-gate Pareto sweep (`results/bfcl_eval/bfcl_report.md`) |
| **Live $\tau^2$-Bench Pilot** | 20 `retail` + 20 `airline` multi-turn tasks behind an OpenAI-compatible proxy (`results/tau2_bench_eval/tau2_summary.csv`) |
| **Runtime Parity & Speedups** | CTranslate2 (`4.9.2`) on Tesla T4; Rust/Candle (`spancall-server`, `spancall-bench`) on Apple Metal FP16 + ModernBERT `PrefixKvPool` |

---

## 2. Repository Layout

```text
multi_span_tool_calling/
├── README.md                          # v4 overview, headline results, quickstarts & reproduction
├── MODEL_CARD.md                      # Hugging Face model card for SpanCall v4 family
├── WALKTHROUGH.md                     # Developer onboarding guide & request trace
├── PROJECT_STATE.md                   # Current v4 / v4.1 snapshot, invariants & roadmap
├── pyproject.toml
├── configs/
│   ├── default.yaml                   # Base Lean training/model/agent config
│   ├── v4_ultrabert_32k.yaml          # UltraBERT-380M (16K-32K) v4 training config
│   ├── v4_modernbert_8k.yaml          # ModernBERT-large (8K) v4 training config
│   └── llm_eval_v3_3.yaml             # Multi-model LLM evaluation registry
├── data/
│   └── eval_v4/                       # Frozen v4 Tier 1 Fair Eval & Tier 2 Full Splits + manifest.json (SHA256)
├── docs/                              # Architecture, heads, Candle, CT2, SDK, KV cache, experiments
├── patches/
│   └── ctranslate2_spancall.patch     # CTranslate2 4.9.2 bidirectional sliding-window & layer-0 residual patch
├── rust/
│   ├── Cargo.toml                     # Workspace: spancall-model, spancall-pipeline, spancall-server, spancall-bench
│   └── crates/
│       ├── spancall-model/            # Candle ModernBERT & UltraBERT, F32 heads, INT8 quant, PrefixKvPool, hooks
│       ├── spancall-pipeline/         # Pure Rust pre/post pipeline (<1.8 ms), SchemaCache, RustResolver
│       ├── spancall-server/           # Axum HTTP/UDS OpenAI gateway (/v1/chat/completions, /v1/resolve, /metrics)
│       └── spancall-bench/            # Engine profiler, Chrome trace emitter, parity & KV microbenchmarker
├── span_template/                     # Shared grammar: render, parse, sanitize (R7), SHA256 stamp
│   ├── template.py                    #   build_input_multi / resolve_utterance_span / gate_tool_call
│   ├── parser.py                      #   marker grammar → extraction legend
│   ├── sanitize.py                    #   P0/P1 normalization + R7 marker rejection
│   ├── stamp.py                       #   Cryptographic template-hash verification (f44eb59a... in v4)
│   └── template_multi.jinja           #   Unified multi-tool marker template
├── spancall/
│   ├── __init__.py                    # Lazy public exports (torch-free on import)
│   ├── runtime.py, policy.py, telemetry.py  # Layer 0-1 SDK: SpanCallEngine, PolicyConfig/ToolRule, EventSinks
│   ├── sdk/                           # Layer 2-3 SDK: wrap_openai, SpanCallRouter, PrefetchMiddleware
│   ├── integrations/                  # MCP (MCPToolAdapter, SpanCallMCPProxy), LangGraph, OpenAI Agents SDK
│   ├── combine.py, hub.py             # One-call SpanCallLLM API and safe Hub/local loader (weights_only=True)
│   ├── data/                          # §4 Ingestion (Hermes, xLAM, BFCL, tau-bench), align, flatten, splits
│   ├── model/                         # §5.1 Shared encoder, candidate masks, BaseHead, ToolHead
│   ├── train/                         # §5.2 Shared TrainingConfig, BaseTrainer, CosineWarmupSchedule
│   ├── infer/                         # §6.1 BaseResolver, StrictTypeCaster, Candle export, CT2 export/encoder, RemoteResolver
│   ├── lean/                          # §5.3 & §6.2 LeanSpanCallModel, loss, tensorize, trainer, tpu_trainer, decode, resolver
│   ├── v4_1/                          # Experimental ModernBERT prefix-causal KV-cache template, masks, continual training
│   ├── agent/                         # §7 Benchmark ToolCallRouter, ReActAgentLoop, fill.py, LLM backends, mock tools
│   └── eval/                          # §8 ToolCallEvaluator, llm_parity.py, hybrid_fill.py, BFCL/tau-bench/bootstrap evals
├── scripts/                           # Thin CLIs, notebook builders, parity & KV comparison scripts
├── notebooks/                         # Colab/GPU training, eval, BFCL, tau2-bench, CT2, Rust parity & v4.1 notebooks
└── tests/                             # Unit & integration tests across template, data, lean, infer, sdk, v4.1
```

Design rules:
1. **One code path for train and serve** for render -> parse -> tokenize (`span_template` `build_input_multi` is the single source of truth, mirrored byte-identically in Rust `spancall-pipeline` and guarded by `span_template/stamp.py`).
2. **Scripts hold no logic**: they parse args and call library code.
3. **Interfaces first**: each stage exposes a lightweight ABC (`BaseResolver`, `BaseTrainer`, `BaseJointDecoder`, `BaseHead`, `BaseEncoder`, `BaseDatasetLoader`, `BaseLLMBackend`) so PyTorch, CTranslate2, and Rust/Candle plug into `SpanCallEngine` and evaluators seamlessly.
4. **Config-driven**: every experiment is reproducible from YAML + seed + template stamp.

---

## 3. End-to-End Data Flow

```mermaid
flowchart LR
  subgraph Offline["Offline Data & Training"]
    R[Raw datasets / HF convoicon/spancall] --> L[Loaders]
    L --> U[UnifiedSample]
    U --> AL[ReverseAligner<br/>build_input_multi + utt_rel_*]
    AL --> ST[Template Stamp<br/>f44eb59a...]
    ST --> TZ[tensorize_sample_lean<br/>ToolPool + CandidateMaskBuilder]
    TZ --> TR[LeanTrainer / TPU]
    TR --> CK[Checkpoint<br/>PyTorch · Candle · CT2]
  end
  subgraph Online["Online Resolution & Agent SDK / Gateway"]
    Q[Messages + Tools] --> SDK[SpanCallRouter / Gateway<br/>Context + Policy + Prefetch]
    CK --> ENG[SpanCallEngine<br/>PyTorch · CT2 · Rust Remote]
    SDK --> ENG
    ENG -- "hit (scalar)" --> EM[Return Tool Call<br/>0 LLM tokens]
    ENG -- "abstain / complex" --> LLM[Fallback LLM<br/>Router+Schema / HybridFill]
  end
  EM --> EV[Evaluators<br/>Fair Eval · BFCL · tau2-bench]
  LLM --> EV
```

---

## 4. Data Processing (`spancall/data/`)

### 4.1 Unified Record ([schema.py](../spancall/data/schema.py))

| Type | Purpose |
| --- | --- |
| `UnifiedSample` | Canonical record: utterance, tools, GT calls, recent context, clock, stratum, target spans, split |
| `ToolDefinition` | Tool spec: `name`, `description`, `parameters`, `risk_tier` (per tool) |
| `ParameterSchema` | Per-param spec: `param_type`, `enum`, `default`, `required`, `entity_class` (exclusivity group) |
| `GroundTruthCall` | Reference call (tool + arguments) |
| `SpanTarget` | Per-param target: utterance span (`char_start`/`char_end` + render-invariant `utt_rel_start`/`utt_rel_end`), recent ctx, time/enum/bool ctx, or unresolved |
| `Stratum` | `F` (fully groundable) / `A` (abstention negative) |
| `Split` | `train, dev, calib, test_id, test_ood_schema, test_ood_para, test_adversarial` |

### 4.2 Components

| Module | Contract |
| --- | --- |
| [base.py](../spancall/data/base.py) | `BaseDatasetLoader.load()`, `BaseAligner.align()`, `BaseAugmenter.augment()` |
| [sources/](../spancall/data/sources) | Loaders for `hermes`, `xlam`, `bfcl`, `tau_bench`, `glaive`, `toolbench`, `hermes_agent_traces` |
| [align.py](../spancall/data/align.py) | `ReverseAligner`: renders with `build_input_multi`, aligns GT args to utterance (`utt_rel_*`) + CTX entries, idempotent `target_spans` emission |
| [flatten.py](../spancall/data/flatten.py) | Flattens nested `object` schemas up to depth 3 into dotted leaves (`filters.color`) and reconstructs nested JSON |
| [augment.py](../spancall/data/augment.py) | `DataAugmenter`: shuffles, clock randomization, entity swaps, distractors, adversarial markers |
| [mix.py](../spancall/data/mix.py) & [partition.py](../spancall/data/partition.py) | Stratified corpus mixing, `partition_schema_disjoint` (zero-shot OOD-schema split), `write_splits_jsonl` |

---

## 5. Model and Training (`spancall/model/`, `spancall/train/`, `spancall/lean/`, `spancall/v4_1/`)

### 5.1 Shared Model Primitives (`spancall/model/`)

| Module | Contract | Spec |
| --- | --- | --- |
| [encoder.py](../spancall/model/encoder.py) | `BaseEncoder`, `SpanCallTransformerEncoder`; registers 15 `SPECIAL_MARKER_TOKENS` | mechanism §3.2, §4 |
| [heads.py](../spancall/model/heads.py) | `BaseHead` (ABC), `ToolHead` (canonical H1 softmax CE over `<|tool|>` anchors) | heads.md §3 |
| [masks.py](../spancall/model/masks.py) | `CandidateMaskBuilder`: P4 type pre-filter, R8 entry snapping, R9 enum masks, stratified candidate packing | mechanism §3.4, pipeline_io P4 |

### 5.2 Shared Training Config & Boilerplate (`spancall/train/`)

| Module | Contract |
| --- | --- |
| [config.py](../spancall/train/config.py) | `TrainingConfig`, `ModelConfig`, `OptimizationConfig`, `DataConfig`, `AgentConfig` |
| [base.py](../spancall/train/base.py) | `BaseTrainer` (`train`, `evaluate`, `save_checkpoint`, `load_checkpoint`), `BaseCalibrator`, `CosineWarmupSchedule` |

### 5.3 Lean Model & Training Stack (`spancall/lean/`)

| Module | Contract |
| --- | --- |
| [model.py](../spancall/lean/model.py) | `LeanPointerHead` (0-indexed candidate span scorer over `(B, K, C)`, no abstain logit collapse), `LeanSpanCallModel` (`encoder` + `tool_head` + `pointer_head`) |
| [loss.py](../spancall/lean/loss.py) | `LeanLossContainer`: multi-positive pointer cross-entropy (`PAD_INDEX = -1` ignored) + multi-call/single-call softmax CE tool loss |
| [tensorize.py](../spancall/lean/tensorize.py) | `tensorize_sample_lean`, `ToolPool` (`jitter_pack_tools`), `LeanBatchCollate` |
| [trainer.py](../spancall/lean/trainer.py) & [tpu_trainer.py](../spancall/lean/tpu_trainer.py) | `LeanTrainer(BaseTrainer)` & TPU trainer: length-bucketed micro-batching, slot-weighted `_MicroLossAccumulator`, differential LR, early stopping |

### 5.4 Experimental v4.1 Prefix-Causal KV-Cache Stack (`spancall/v4_1/`)

Isolated continual finetuning stack for `ModernBERT-large` prefix KV reuse (see [v4_1_kv_cache_training.md](v4_1_kv_cache_training.md)):
- `template_prefix_causal.py`: byte-invariant schema prefix + suffix-side `<|tool|>`/`<|param|>`/`<|none|>` readout anchors (`template_mode="prefix_causal"`).
- `mask.py` & `encoder.py`: dual 4D `{"full_attention", "sliding_attention"}` masks matching Rust's `PrefixKvPool` masks (`0.0` prefix drift).
- `tensorize.py` & `train.py`: continual finetuning from `convoicon/spancall-lean-v4-modernbert-8k`.

---

## 6. Multi-Runtime Inference (`spancall/infer/`, `spancall/lean/`, `rust/`)

### 6.1 Shared Inference Boilerplate & Multi-Backend Exporters (`spancall/infer/`)

| Module | Contract |
| --- | --- |
| [base.py](../spancall/infer/base.py) | `BaseResolver` (ABC: `try_resolve`, `try_resolve_candidates`, `from_checkpoint`), `BaseResolveResult`, `BaseJointDecoder` |
| [cast.py](../spancall/infer/cast.py) | `BaseTypeCaster`, `StrictTypeCaster` (strict typed cast from char offsets), `SchemaValidator` |
| [clock.py](../spancall/infer/clock.py) | `local_today`, `tz_offset_minutes` |
| [export.py](../spancall/infer/export.py) | `export_candle_bundle`, `CandleBundleExporter` (`fp32`/`fp16`/`bf16`/`int8` + `--fp16-layers`, `backbone.*` prefix normalization) |
| [ct2_export.py](../spancall/infer/ct2_export.py) & [ct2_encoder.py](../spancall/infer/ct2_encoder.py) | Patched CTranslate2 `4.9.2` bundle converter & `load_ct2_resolver` (FP32 `spancall_heads.pt` preserved) |
| [remote.py](../spancall/infer/remote.py) | Zero-PyTorch `RemoteModelClient` and `RemoteResolver(BaseResolver)` for `spancall-server` (HTTP / Unix socket) |

### 6.2 Lean Inference & Rust/Candle Engine (`spancall/lean/`, `rust/`)

| Component | Contract |
| --- | --- |
| [decode.py](../spancall/lean/decode.py) & [resolver.py](../spancall/lean/resolver.py) | `LeanJointDecoder` (R4 equal-value aggregation + conflict DFS) and `LeanResolver` (`two_step` / `single_pass`, `min_joint_margin = 0.02`) |
| `rust/crates/spancall-model` | Candle `ModernBertEncoder` & `UltraBertEncoder`, F32 heads, INT8 quant (`quant.rs`, `cuda_int8.rs`), `PrefixKvPool` (`kv_cache.rs`), hooks (`hooks.rs`) |
| `rust/crates/spancall-pipeline` | Pure Rust `RustResolver` (`<1.8 ms` pre/post overhead), `SchemaCache`, `masks.rs`, `decode.rs`, `cast.rs` |
| `rust/crates/spancall-server` | Axum server + dynamic micro-batcher: `/v1/chat/completions` OpenAI gateway, `/v1/resolve`, `/v1/resolve/batch`, `/v1/forward/step{1,2}`, `/metrics` |
| `rust/crates/spancall-bench` | Standalone profiler, `--parity-check` tap verifier, Chrome trace emitter, and KV-cache microbenchmarker |

---

## 7. Production Agentic SDK, Gateway & Benchmark Loop (`spancall/sdk/`, `spancall/integrations/`, `spancall/agent/`)

- **Layer 0 (`spancall/runtime.py`):** `SpanCallEngine` unifies `pytorch`, `ct2`, and `remote` backends (`from_pretrained`, `from_remote`, `resolve`, `aresolve`, `resolve_batch`).
- **Layer 1 (`spancall/policy.py`, `spancall/telemetry.py`):** `PolicyConfig`, `ToolRule` (glob risk tiers, prefetch permissions, mode overrides), `SpanCallEvent`, `CallbackSink`, `JsonlEventSink`, `ShadowAggregator`.
- **Layer 2 (`spancall/sdk/router.py`, `spancall/sdk/prefetch.py`):** Message-native `SpanCallRouter` (derives utterance, `recent_context`, duplicate-call guard, and error circuit breakers from `messages`) and `PrefetchMiddleware` (read-only speculative pre-execution).
- **Layer 3 (`spancall/sdk/openai_wrapper.py`, `spancall/integrations/`):** `wrap_openai` (sync/async OpenAI client proxy), `MCPToolAdapter` / `SpanCallMCPProxy` (`mcp.py`), `make_prefetch_node` / `SpanCallChatModel` (`langgraph.py`), `create_spancall_openai_client` (`openai_agents.py`).
- **Benchmark Harness (`spancall/agent/`):** `ToolCallRouter`, `ReActAgentLoop`, `fill.py`, LLM adapters, and mock environments (`TauBenchAgentAdapter`) depending strictly on `BaseResolver`.

---

## 8. Evaluation (`spancall/eval/`)

1. **Part 1 — Lean retrieval & tool metrics ([eval_p1.py](../spancall/lean/eval_p1.py) + [diagnostics.py](../spancall/lean/diagnostics.py)):** Separates model quality on offered candidates from serve-time candidate parity.
2. **Part 3 & Fair Eval ([toolcall/evaluator.py](../spancall/eval/toolcall/evaluator.py), [llm_parity.py](../spancall/eval/llm_parity.py), [hybrid_fill.py](../spancall/eval/hybrid_fill.py)):** Stratified metrics (`F`, `A`, `Normal` vs `Complex`, tool-count buckets), 7-bucket error taxonomy, paired bootstrap CIs, `Router` / `Router+Schema`, and `HybridFill` / `HybridFill+Schema`.
3. **Agentic Eval ([agentic/evaluator.py](../spancall/eval/agentic/evaluator.py), [compare.py](../spancall/eval/compare.py), [cost.py](../spancall/eval/cost.py)):** `MultiSeedAgentEvaluator`, `ComparativeEvaluator`, `CostModel`.

---

## 9. CLI Entrypoints (`scripts/`)

| Script | Purpose | Backing modules |
| --- | --- | --- |
| `scripts/build_fair_eval_v4.py` | Build frozen v4 Tier 1 & Tier 2 splits from `convoicon/spancall` with SHA256 `manifest.json` | `spancall/data/*`, `spancall/eval/llm_parity.py` |
| `scripts/build_v4_{modernbert_8k,ultrabert}_train_notebook.py` | Generate Colab/TPU v4 training notebooks | `notebooks/` |
| `scripts/build_v4_eval_notebook.py`, `scripts/export_v4_results.py` | Run v4 evals, audit manifest/coverage parity, 10k bootstrap CIs, export reports | `spancall/eval/llm_parity.py` |
| `scripts/build_bfcl_eval_notebook.py`, `scripts/build_tau2_bench_eval_notebook.py` | Generate BFCL v3 and live $\tau^2$-bench evaluation notebooks | `spancall/data/sources/bfcl.py`, `spancall/agent/*` |
| `scripts/compare_rust_python.py`, `scripts/export_parity_fixtures.py` | Export golden fixtures & run Stage 0–2 + Fair Eval Rust vs. Python parity | `spancall/infer/export.py`, `spancall/infer/remote.py` |
| `scripts/run_ct2_spancall.py`, `scripts/build_ct2_*.py` | Run CTranslate2 inference & generate T4 GPU/parity notebooks | `spancall/infer/ct2_export.py`, `ct2_encoder.py` |
| `scripts/build_v4_1_modernbert_kv_train_notebook.py`, `scripts/compare_v4_vs_v4_1_rust.py` | Generate v4.1 KV-cache training notebook & benchmark Rust `PrefixKvPool` speedups | `spancall/v4_1/*`, `rust/crates/spancall-bench` |
| `scripts/train_lean.py`, `scripts/eval_toolcall.py`, `scripts/eval_agent.py` | Local CLI training and evaluation entrypoints | `spancall/lean/*`, `spancall/eval/*` |
