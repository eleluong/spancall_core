---
language:
- en
base_model:
- dmis-lab/UltraBERT-380M
- answerdotai/ModernBERT-large
datasets:
- convoicon/spancall
- NousResearch/hermes-function-calling-v1
- Salesforce/xlam-function-calling-60k
tags:
- function-calling
- tool-calling
- span-extraction
- pointer-network
- ultrabert
- modernbert
- spancall
- non-autoregressive
library_name: spancall
---

# SpanCall v4 Model Family (`convoicon/spancall-lean-v4-*`)

**SpanCall** is a non-autoregressive extractive function-calling model family built on [`dmis-lab/UltraBERT-380M`](https://huggingface.co/dmis-lab/UltraBERT-380M) (380M params, 32K native context) and [`answerdotai/ModernBERT-large`](https://huggingface.co/answerdotai/ModernBERT-large) (395M params, 8K context).

Instead of autoregressively generating JSON tokens, SpanCall jointly encodes candidate tool/parameter schema anchors, the sanitized user utterance, and a canonical literal context pool ($\Omega$), then emits schema-valid JSON in parallel using a tool selection head ($H_1$), a type-filtered boundary-factorized span pointer ($H_3$), and exclusivity-constrained decoding.

---

## Model Checkpoints & Specifications

| Model ID | Backbone | Params | Layers / $d$ | Trained Context | Context Budget | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`convoicon/spancall-lean-v4-ultrabert`** | `dmis-lab/UltraBERT-380M` (`trust_remote_code=true`, RoPE/SwiGLU/RMSNorm) | 380M | 24 / 1024 | `16,384` *(32K native)* | `12,288` tok | **Primary (Best Macro & Long-Context)** |
| **`convoicon/spancall-lean-v4-modernbert-8k`** | `answerdotai/ModernBERT-large` (RoPE/GeGLU/LayerNorm) | 395M | 28 / 1024 | `8,192` | `5,120` tok | **Primary (Fastest & Best Scalar xLAM)** |
| `convoicon/spancall-lean-v4-1-modernbert-kv` | `ModernBERT-large` (`template_mode="prefix_causal"`) | 395M | 28 / 1024 | `8,192` | `4,096` tok | Experimental (`exp/v4_1_modernbert_kv_cache` KV-cache pilot) |
| `convoicon/spancall-lean-v3-3` | `ModernBERT-large` | 395M | 28 / 1024 | `4,096` | — | Legacy v3.3 baseline |

### Shared Architecture & Decoding Specs

| Property | Value |
| :--- | :--- |
| **Heads** | Tool scorer (`H1`): 2-layer GELU MLP (`[h_tool; h_cls]`) · Span pointer (`H3`): boundary-factorized pointer (`head_dim = 256`, learned span-width bias, ~2.89–3.1M total head params, always executed in `fp32`) |
| **Span & Candidate Budget** | Max span width `16` tokens, up to `1,024` type-filtered candidate spans per parameter |
| **Context Serialization** | `<|ctx_meta|>` (booleans/null), `<|ctx_time|>` (resolved calendar offsets), `<|ctx_enum|>` (deduplicated schema enums), `<|ctx_recent|>` (recent tool outputs); nested `object` parameters flattened to dotted paths up to depth 3 |
| **Inference Modes** | `two_step` (eval default: selects top tool $\hat{t}$ first, then re-encodes a compact $T=1$ focus sequence) and `single_pass` (low-latency serving fast-path in `SpanCallEngine` / `spancall-server`) |
| **Decoding & Gating** | Value probability aggregation across repeated mentions → exclusivity-constrained joint DFS (`min_joint_margin = 0.02`) → strict type casting, unflattening, collapse guard, and JSON Schema validation |
| **Export Formats** | PyTorch (`model.pt`, load with `weights_only=True`), Candle (`model.safetensors` `fp32`/`fp16`/`bf16`/`int8` + `resolve_config.json`), CTranslate2 (`model.bin` `float32`/`float16`/`int8_float16` + `spancall_heads.pt`) |

---

## Intended Use & Collaboration Policies

SpanCall is designed for **Stratum F** tool calls—turns where all arguments are directly groundable in the user request, recent dialogue, or schema literals—and excels on **all-scalar (`Normal`)** schemas (`string`, `integer`, `number`, `boolean`, `date`, `enum`).

For production traffic containing complex schemas (`array`, `object`), mutating tools, or ungroundable/compositional turns (**Stratum A**), pair SpanCall with any off-the-shelf LLM using `PolicyConfig`:

| Policy (`PolicyConfig.mode`) | LLM Trigger | What SpanCall Keeps | LLM Mode | Recommended When |
| :--- | :--- | :--- | :--- | :--- |
| **`router_schema`** *(default)* | Selected tool has `array`/`object` params, or abstain | All-scalar (`Normal`) hits | Full multi-tool FC | Highest accuracy (**0.807–0.816** macro EM) & 100% complex recovery (~60% token savings) |
| **`router`** | SpanCall abstains | Committed scalar hits | Full multi-tool FC | Maximum latency/token savings (~80% fewer tokens) on mostly scalar traffic |
| **`hybrid_fill_schema`** | Selected tool has `array`/`object` params, or abstain | Selected tool + grounded scalars | Plain JSON (`tools=[]`) | Concise-reasoning LLMs when prompt-token cost dominates |
| **`hybrid_fill`** | SpanCall abstains | Selected tool + grounded scalars | Plain JSON (`tools=[]`) | Scalar-heavy calls needing partial argument backfill |
| **`prefetch_router`** | Speculatively resolves & executes read-only tools pre-LLM | Executed read-only tool outputs (`s_inject`) | Full multi-tool FC | Multi-step agents collapsing read-only lookup hops |
| **`shadow`** | Always uses LLM; runs SpanCall silently in background | Telemetry only (`ShadowAggregator`) | Full multi-tool FC | Zero-risk live rollout evaluation & calibration |
| **`spancall_only`** | Never | All committed hits | None (0 tokens) | Deterministic/edge pipelines with explicit abstention handling |
| **`llm_only`** | Always | None | Full multi-tool FC | Pure-LLM baseline / circuit-breaker fallback |

### Out-of-Scope Uses
- Standalone deployment without an LLM fallback on open-ended prose generation, non-extractive/computed arguments (e.g., implicit unit conversions or arithmetic seen in BFCL audits), or unanswerable/adversarial traffic (see **Limitations** below).
- Zero-shot `v4` weights under prefix-causal KV masking without continual finetuning (`v4.1`): running unmodified bidirectional `v4` weights with a prefix-causal mask preserves latency speedups but degrades accuracy until finetuned (`spancall/v4_1/`).

---

## How to Load & Run Inference

Install `spancall` from the [repository](README.md):

```bash
pip install -e ".[model,data,agent]" huggingface_hub openai
```

### 1. Drop-In Agentic SDK (`SpanCallEngine` + `wrap_openai`)

```python
from openai import OpenAI
from spancall import PolicyConfig, SpanCallEngine, wrap_openai

engine = SpanCallEngine.from_pretrained(
    "convoicon/spancall-lean-v4-ultrabert",   # or "convoicon/spancall-lean-v4-modernbert-8k"
    backend="auto",                           # "auto" | "ct2" | "pytorch" | "remote"
)
client = wrap_openai(
    OpenAI(),
    engine=engine,
    policy=PolicyConfig(mode="router_schema"),
)
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Flights from Hanoi to Da Nang tomorrow, direct only"}],
    tools=[...],  # OpenAI or MCP tool definitions
)
```

### 2. One-Call API (`SpanCallLLM`) & Standalone Resolver (`load_resolver`)

```python
from spancall import SpanCallLLM, load_resolver

caller = SpanCallLLM.from_pretrained(
    "convoicon/spancall-lean-v4-modernbert-8k",
    policy="router_schema",
    base_url="https://api.openai.com/v1",
    api_key="sk-...",
    model="gpt-4o-mini",
)
out = caller("Flights from Hanoi to Da Nang tomorrow, direct only", tools=[...], now="2026-10-23")
print(out.hit, out.tool_name, out.arguments, out.source)

# Standalone (no LLM):
resolver = load_resolver("convoicon/spancall-lean-v4-modernbert-8k")
res = resolver.try_resolve_candidates(candidate_schemas=[...], utterance=..., now="2026-10-23")
```

### 3. Production Runtimes: Rust/Candle & CTranslate2

```bash
# Export to Candle Safetensors (fp16, bf16, fp32, or int8) and launch spancall-server
python -m spancall.infer.export \
  --source convoicon/spancall-lean-v4-modernbert-8k \
  --out results/candle_v4_modernbert_8k_fp16 \
  --backbone-dtype fp16

./rust/target/release/spancall-server \
  --model-dir results/candle_v4_modernbert_8k_fp16 \
  --device auto --compute-type float16 --policy router_schema --port 8080

# Or export to CTranslate2 (requires patched ctranslate2 4.9.2)
python -m spancall.infer.ct2_export \
  --source convoicon/spancall-lean-v4-modernbert-8k \
  --out results/ct2_v4_modernbert_8k_fp16 \
  --quantization float16
```

Connect Python agents to `spancall-server` with zero `torch` dependency via `SpanCallEngine.from_remote("http://127.0.0.1:8080")`.

---

## Training Details

- **Dataset (`convoicon/spancall`, `config="v4"`):** Pre-aligned single-call turns from **NousResearch Hermes Function-Calling V1** and **Salesforce xLAM-60k**, locked by template stamp `f44eb59afd767a0b4ae9fee134113bcd1e0be6ad83cf6f7d7f602114581429d8`.
- **1:1 Corpus Balancing:** Hermes (~19K 1-call rows) upsampled 1:1 with xLAM (~69K 1-call rows) using distinct distractor-packing seeds (`pack_tools=6`).
- **Optimization:** `bf16`, AdamW (`lr_encoder=3e-5`, `lr_head=1e-4`, `weight_decay=0.01`, `warmup_ratio=0.06`, cosine decay with 10% floor), effective batch size `128`, `lambda_pointer=2.0`, `lambda_tool=0.2`, `pointer_focal_gamma=1.0`, `multi_pos_slot_weight=1.5`, `num_epochs=3`, seed `42` (early stopping patience 1, restoring best macro dev checkpoint; `ModernBERT-8K` restored best at epoch 2 with `macro_exact_call = 0.848`).
- **v4.1 Prefix-Causal Pilot (`exp/v4_1_modernbert_kv_cache`):** Continually finetunes `convoicon/spancall-lean-v4-modernbert-8k` under dual 4D prefix-causal attention masks (`spancall/v4_1/`, `BACKBONE_LR=2e-5`, `HEAD_LR=1e-4`, `EPOCHS=2`, 20% data pilot) so prefix K/V states over static tool schemas remain strictly invariant (`0.0` drift) across user turns.

---

## Evaluation Results (Historical v4 — Superseded by SpanCall v5)

> **v5 Audit Notice:** The v4 benchmark tables below were affected by data-loader, swap-augmentation, and evaluator bugs identified in the v4 audit (Hermes multi-turn first-call leakage, swap `g is gt` bug, abstention credit in `exact_payload_match`, pre-split augmentation, and Stratum A false-hit aggregation). All active benchmarks and upcoming v5 checkpoints follow the clean zero-contamination standard in [`docs/spec/v5_spec.md`](docs/spec/v5_spec.md) (`convoicon/spancall` configs `v5_train` and `v5_eval`).

### 1. Tier 1 Matched Fair Eval (`data/eval_v4/`, $n=1{,}735$ per corpus: $n_F=1{,}277$, $n_A=458$)

| System | Hermes `exact_F` | xLAM `exact_F` | **Macro `exact_F`** | Macro `param_F1` | `hit_F` | `P@hit` | `false_hit_A` ↓ | Mean Lat. (ms) | Tokens / Row |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SpanCall v4 UltraBERT-32K** | **68.6%** | 76.6% | **72.6%** | **79.8%** | 88.8% | 77.4% | **65.9%** | 78.3 | **0** |
| **SpanCall v4 ModernBERT-8K** | 60.1% | **79.1%** | 69.6% | 77.1% | 87.9% | 74.7% | 66.8% | **35.8** | **0** |
| `gemma-4-26b-a4b-it` (no reas.) | 41.7% | 79.7% | 60.7% | 71.8% | 88.6% | 66.9% | 93.9% | 778.2 | 475.3 |
| Router (UB + Gemma-4 no reas.) | 71.7% | 81.9% | 76.8% | 83.9% | 99.5% | 77.1% | 98.7% | 231.2 | 96.3 |
| **R+Schema (UB + Gemma-4 no reas.)** | **74.4%** | 88.7% | **81.6%** | **87.2%** | 99.0% | **82.3%** | 98.3% | 378.3 | 189.9 |
| **R+Schema (MB + Gemma-4 no reas.)** | 69.5% | **90.9%** | 80.2% | 86.3% | 98.8% | 81.1% | 98.1% | 339.9 | 192.0 |
| `gpt-oss-120b` (reas.) | 42.7% | 76.0% | 59.3% | 70.9% | 88.8% | 65.6% | 90.3% | 1166.9 | 517.4 |
| **R+Schema (UB + gpt-oss-120b reas.)** | **74.7%** | 87.3% | **81.0%** | **86.9%** | 99.1% | 81.7% | 94.4% | 563.2 | 208.4 |
| `qwen4-35b-a3b` (reas.) | 41.5% | 79.6% | 60.5% | 71.7% | 86.9% | 68.0% | 93.7% | 949.2 | 663.5 |
| **R+Schema (UB + Qwen4-35B reas.)** | **74.0%** | 89.3% | **81.6%** | **87.2%** | 98.4% | **82.9%** | 98.1% | 454.1 | 256.0 |
| **R+Schema (MB + Qwen4-35B reas.)** | 68.9% | **91.5%** | 80.2% | 86.1% | 98.2% | 81.5% | 98.3% | 412.9 | 258.2 |

- **Normal (`n_F=1,108`) vs. Complex (`n_F=169`):** On all-scalar calls, `UltraBERT-32K` reaches **73.7%** on Hermes (vs `36.7%–40.2%` LLMs) and `ModernBERT-8K` reaches **86.6%** on xLAM (vs `72.9%–78.6%` LLMs). On complex `array`/`object` calls, SpanCall drops to `27.8%–34.9%` vs `47.3%–59.8%` (Hermes) and `84.6%–88.2%` (xLAM) for LLMs—motivating `Router+Schema`.
- **Swap Elimination & Zero Collapse:** Standalone SpanCall incurs **0** duplicate-span collapses across all splits and **0** entity swaps on Hermes (vs `47–66` for LLMs) and `10–12` on xLAM (vs `120–125`).

### 2. Tier 2 Full Splits: Zero-Shot OOD & Adversarial Generalization

| Split | $n$ | $n_F$ | MB-8K `exact_F` | UB-32K `exact_F` | MB-8K `param_F1` | UB-32K `param_F1` | MB-8K / UB-32K `false_hit_A` ↓ |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| Hermes ID eval | 1,829 | 1,367 | 57.9% | **65.7%** | 70.4% | **76.9%** | 64.7% / 65.2% |
| xLAM ID eval | 6,811 | 4,571 | **77.5%** | 75.9% | **80.5%** | 79.4% | 66.3% / 64.9% |
| Hermes OOD-Schema | 1,599 | 1,204 | 63.3% | **67.8%** | 72.3% | **77.2%** | 68.6% / 64.8% |
| xLAM OOD-Schema | 7,227 | 5,010 | 81.0% | **81.9%** | 76.1% | **77.5%** | 71.8% / 71.8% |
| Hermes OOD-Para | 1,342 | 1,341 | 63.2% | **71.7%** | 72.1% | **80.1%** | 100.0% / 100.0% |
| xLAM OOD-Para | 6,876 | 6,868 | **80.5%** | 80.2% | 78.9% | **79.0%** | 87.5% / 87.5% |
| Hermes Adversarial | 4,285 | 0 | — | — | — | — | 81.4% / 82.1% |
| xLAM Adversarial | 10,130 | 0 | — | — | — | — | 80.0% / 79.8% |

### 3. Zero-Shot BFCL v3, Live $\tau^2$-Bench, and Production Runtime Speedups

- **Zero-Shot BFCL v3 (840 rows):** `H1` tool selection hits **99.3%–99.7%** (`20–22 ms`). With `Router+Schema` (`MB-8K + gemma-4-26b`), an offline confidence gate sweeps smoothly from **0.744** Pos Macro (`conf >= 0`, `+62.2%` token savings) to **0.847** (`conf >= 0.90`, `+29.2%` savings) to **0.895** (`conf >= 0.995`, `+10.6%` savings, `0.721` irrelevance).
- **Live $\tau^2$-Bench Pilot (20 tasks/domain, `gemma-4-26b-a4b-it`):** `router_schema` lifts `pass^1` from `30.0%` → **45.0%** (`retail`, `MB-8K`) and `35.0%` → **45.0%** (`airline`, `UB-32K`).
- **CTranslate2 (`float16`, Tesla T4):** `+0.00 pp` `exact_F` delta vs PyTorch FP32 (`100.0%` xLAM / `97.4%` Hermes agreement) at **2.99×–3.72×** speedup (`131 ms` Hermes / `52 ms` xLAM) and **753 MB** (`float16`) / **378 MB** (`int8_float16`) on disk.
- **Rust/Candle (`spancall-bench`, Metal FP16, `ModernBERT-8K`):** `268.3 ms` mean (`two_step`, `100.0%` agreement vs CT2 CPU FP32); ModernBERT `PrefixKvPool` (`S=128`) achieves **2.80×** (`P=512`), **3.84×** (`P=1024`), and **5.11×** (`P=2048`, `1187.7 -> 232.5 ms`) suffix speedup.

---

## Limitations & Safety

1. **Abstention on ungroundable turns (Stratum A):** Standalone semantic abstention remains weak (`false_hit_A` `65.9%–66.8%` on Tier 1; `79.8%–82.1%` on adversarial splits). Explicit Stratum A negative supervision and calibrated confidence thresholds (or `Router`/`Router+Schema`) are required for unanswerable traffic.
2. **Complex argument structures & non-extractive values:** Linear span extraction cannot reliably construct arbitrary `array`/`object` payloads (`27.8%–34.9%` on Tier 1 Complex) or unstated numeric/implicit conversions (52.4% of BFCL gaps). Use `Router+Schema` or `HybridFill+Schema` to delegate these to an LLM.
3. **Single training seed & single-call training:** Checkpoints were trained with seed `42` on single-call Hermes/xLAM turns (significance on Tier 1 is assessed via 10,000-resample paired bootstrap CIs).
4. **KV-cache accuracy requires `v4.1` finetuning:** Unmodified `v4` checkpoints execute `PrefixKvPool` at full speedup in Rust, but prefix-causal attention degrades accuracy until continually finetuned (`spancall/v4_1/`).
