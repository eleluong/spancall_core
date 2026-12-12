# SpanCall: Not Every Tool Call Needs Generation

[![Paper](https://img.shields.io/badge/Paper-ACL%20Preprint-b31b1b.svg)](research_paper/main.tex)
[![Models](https://img.shields.io/badge/HuggingFace-SpanCall%20v4%20Models-FFD21E.svg)](MODEL_CARD.md)
[![Dataset](https://img.shields.io/badge/Dataset-convoicon%2Fspancall-blue.svg)](https://huggingface.co/datasets/convoicon/spancall)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Rust Candle](https://img.shields.io/badge/Rust-Candle%20%2B%20Metal%2FCUDA-orange.svg)](docs/deployment_candle.md)

Official repository for **"Not Every Tool Call Needs Generation: Function Calling as Span Extraction."**

Most function-calling pipelines invoke a large autoregressive LLM to generate JSON token by token even when every argument already appears in the user request, recent dialogue, or tool schema (**Stratum F**). **SpanCall** is a non-autoregressive extractive *fast track* built on **`dmis-lab/UltraBERT-380M`** (32K native context) and **`answerdotai/ModernBERT-large`** (8K context) that emits schema-valid JSON in parallel with **zero generation tokens**—and routes complex (`array`/`object`) or uncertain turns cleanly to any off-the-shelf LLM via zero-training policies (`Router`, `Router+Schema`, `HybridFill+Schema`, `PrefetchRouter`).

---

## Key Highlights

- **Dual Long-Context Extractive Encoders (v4):**
  - **`convoicon/spancall-lean-v4-ultrabert`** (`UltraBERT-380M`, 24 layers, $d=1024$, RoPE/SwiGLU/RMSNorm, 16K–32K context): **0.726** macro `exact_F` (**0.686** Hermes / **0.766** xLAM) at **78.3 ms**, leading by **+26–30 pp** on multi-turn Hermes conversations.
  - **`convoicon/spancall-lean-v4-modernbert-8k`** (`ModernBERT-large`, 28 layers, $d=1024$, RoPE/GeGLU/LayerNorm, 8K context): **0.696** macro `exact_F` (**0.601** Hermes / **0.791** xLAM) at **35.8 ms** (**22×–96×** faster than hosted LLMs), leading scalar xLAM extraction (**0.866**).
- **Two-Head Encoder + Non-Overlapping Decoding:** Jointly encodes `<|tool|>` / `<|param|>` schema anchors (including flattened dotted leaves for nested `object` schemas up to depth 3), the R7-sanitized utterance, and a canonical literal pool $\Omega$ (`<|ctx_meta|>`, `<|ctx_time|>`, `<|ctx_enum|>`, `<|ctx_recent|>`). Pairs a tool head ($H_1$) with a type-filtered boundary-factorized pointer ($H_3$, $d_h=256$, $W_{\max}=16$, $C \le 1024$) and exclusivity-constrained DFS ($\Delta_{\text{joint}} \ge 0.02$), eliminating duplicate-span collapse (`0` everywhere) and cutting entity swaps (`0` on Hermes; `10–12` vs `120–125` on xLAM).
- **Zero-Training Extractive–Generative Collaboration:**
  - **`Router`:** Calls the LLM only when SpanCall abstains (~17% of turns), cutting API tokens by **~80%**.
  - **`Router+Schema`** *(default)*: Inspects only the $H_1$-selected tool $\hat{t}$ (zero ground-truth labels) and delegates `array`/`object` tools and abstentions to any LLM, reaching **0.807–0.816** macro `exact_F` (up to **0.915** on xLAM) while cutting API tokens by **~60%**.
  - **`HybridFill+Schema` & `PrefetchRouter`:** Keeps tool selection and grounded scalars on SpanCall (`tools=[]` plain-JSON fill), or speculatively pre-executes grounded read-only lookups before the first LLM call.
- **Production Inference Runtimes & Agentic SDK:**
  - **CTranslate2 (`4.9.2` + `patches/ctranslate2_spancall.patch`):** **+0.00 pp** `exact_F` delta vs PyTorch FP32 on Tesla T4 at **3.0×–3.7×** lower latency (`52–131 ms`), **11×–20×** faster startup (`2.0–3.8 s`), and **2×–4×** smaller disk footprint.
  - **Rust/Candle Server (`rust/crates/spancall-server`):** Standalone binary for CUDA (FP16/BF16/INT8), Apple Metal (FP16, `268 ms` two-step), and CPU, exposing `/v1/chat/completions` (OpenAI-compatible gateway), `/v1/resolve`, `/v1/resolve/batch`, `/metrics`, and a **2 GiB ModernBERT Prefix KV Pool** (`2.80×–5.11×` speedup at `P=512..2048` on Metal FP16; v4.1 continual finetuning in `spancall/v4_1/`).
  - **Drop-In Python SDK (`spancall`):** `SpanCallEngine`, `wrap_openai`, `SpanCallRouter`, `PrefetchMiddleware`, `SpanCallLLM`, plus adapters for **MCP**, **LangGraph**, and **OpenAI Agents SDK / PydanticAI**.

```mermaid
flowchart LR
  A["OpenAI Messages + Tools<br/>(SDK / HTTP Gateway / Direct)"] --> T["span_template<br/>Render + R7 Sanitize + Ω Pool"]
  T --> E["Encoder Backbone<br/>UltraBERT-32K or ModernBERT-8K<br/>(PyTorch · CTranslate2 · Rust/Candle)"]
  E --> H1["H1 Tool Head<br/>MLP([h_tool; h_cls])"]
  E --> H3["H3 Pointer Network<br/>Type-Filtered Boundary Scorer"]
  H1 -- "single_pass or two_step focus" --> H3
  H3 --> DFS["Exclusivity-Constrained<br/>Joint DFS (Δ_joint ≥ 0.02)"]
  DFS --> GATE["Type Cast, Unflatten,<br/>Schema & Margin Gate"]
  GATE -- "Committed Scalar Hit" --> OUT["Schema-Valid Tool Call<br/>(0 LLM tokens)"]
  GATE -- "Abstain or Post-H1 Complex" --> LLM["Router+Schema / HybridFill+Schema<br/>/ PrefetchRouter (Any LLM)"]
```

---

## Main Results (v4 Frozen Benchmarks)

All headline single-turn comparisons use the frozen **v4 Tier 1 Matched Fair Eval** (`data/eval_v4/`, $n=1{,}735$ turns per corpus: $n_F=1{,}277$ [1,108 Normal + 169 Complex], $n_A=458$; 10,000-resample paired bootstrap 95% CIs; audited in [`results/v4_eval/export/final_report.md`](results/v4_eval/export/final_report.md)). Baseline LLMs run via Hugging Face Inference across six configurations (`google-gemma-4-26b-a4b-it`, `openai-gpt-oss-120b`, `qwen4-35b-a3b`, with and without reasoning).

### 1. Tier 1 Fair Eval: Standalone & Zero-Training LLM Routing

| System | Hermes `exact_F` | xLAM `exact_F` | **Macro `exact_F`** | Macro `param_F1` | Mean Lat. (ms) | Mean API Tokens | Token Savings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SpanCall v4 UltraBERT-32K** | **`.686`** | `.766` | **`.726`** | **`.798`** | 78.3 | **0** | **100.0%** |
| **SpanCall v4 ModernBERT-8K** | `.601` | **`.791`** | `.696` | `.771` | **35.8** | **0** | **100.0%** |
| *`google-gemma-4-26b-a4b-it` (no reas.)* | | | | | | | |
| LLM-only | `.417` | `.797` | `.607` | `.718` | 778.2 | 475.3 | 0.0% |
| Router (UltraBERT-32K) | `.717` | `.819` | `.768` | `.839` | 231.2 | 96.3 | **79.7%** |
| Router (ModernBERT-8K) | `.659` | `.841` | `.750` | `.824` | **193.7** | **96.0** | **79.8%** |
| **Router+Schema (UltraBERT-32K)** | **`.744`** | `.887` | **`.816`** | **`.872`** | 378.3 | 189.9 | 60.1% |
| **Router+Schema (ModernBERT-8K)** | `.695` | **`.909`** | `.802` | `.863` | 339.9 | 192.0 | 59.6% |
| *`openai-gpt-oss-120b` (reasoning)* | | | | | | | |
| LLM-only | `.427` | `.760` | `.593` | `.709` | 1166.9 | 517.4 | 0.0% |
| Router (UltraBERT-32K) | `.721` | `.807` | `.764` | `.838` | 339.4 | 106.2 | **79.5%** |
| Router (ModernBERT-8K) | `.660` | `.829` | `.745` | `.820` | **295.6** | **104.4** | **79.8%** |
| **Router+Schema (UltraBERT-32K)** | **`.747`** | `.873` | **`.810`** | **`.869`** | 563.2 | 208.4 | 59.7% |
| **Router+Schema (ModernBERT-8K)** | `.695` | **`.896`** | `.796` | `.858` | 522.8 | 209.8 | 59.5% |
| *`qwen4-35b-a3b` (reasoning)* | | | | | | | |
| LLM-only | `.415` | `.796` | `.605` | `.717` | 949.2 | 663.5 | 0.0% |
| Router (UltraBERT-32K) | `.719` | `.825` | `.772` | `.842` | 284.7 | 130.5 | **80.3%** |
| Router (ModernBERT-8K) | `.659` | `.845` | `.752` | `.824` | **240.9** | **129.8** | **80.4%** |
| **Router+Schema (UltraBERT-32K)** | **`.740`** | `.893` | **`.816`** | **`.872`** | 454.1 | 256.0 | 61.4% |
| **Router+Schema (ModernBERT-8K)** | `.689` | **`.915`** | `.802` | `.861` | 412.9 | 258.2 | 61.1% |

- Standalone **SpanCall v4** outperforms every LLM on macro `exact_F` at **9.9×–96.2×** lower latency and **0** generation tokens, with **0** duplicate-span collapse and **0** entity swaps on Hermes (`10–12` vs `120–125` on xLAM).
- **Router** trims API tokens by **79%–80%** while beating every standalone LLM; **Router+Schema** lifts macro exact match to **0.807–0.816** (up to **0.915** on xLAM) while cutting tokens by **~60%**.

### 2. Extractive Boundary: Normal (All-Scalar) vs. Complex (`array`/`object`)

| Corpus | Schema Type | $n_F$ | **UltraBERT-32K** | **ModernBERT-8K** | `gemma-4-26b` (no reas.) | `gpt-oss-120b` (reas.) | `qwen4-35b` (reas.) |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| Hermes | Normal (all-scalar) | 1,108 | **`.737`** | `.650` | `.390` | `.402` | `.396` |
| Hermes | Complex (`array`/`object`) | 169 | `.349` | `.278` | **`.592`** | **`.592`** | `.538` |
| xLAM | Normal (all-scalar) | 1,108 | `.839` | **`.866`** | `.784` | `.745` | `.782` |
| xLAM | Complex (`array`/`object`) | 169 | `.284` | `.296` | **`.882`** | `.858` | **`.882`** |

### 3. Tier 2 Full Splits: Zero-Shot OOD & Adversarial Generalization

| Split (Tier 2 Full) | $n$ | $n_F$ | MB-8K `exact_F` | UB-32K `exact_F` | MB-8K `false_hit_A` ↓ | UB-32K `false_hit_A` ↓ | MB-8K / UB-32K Lat. (ms) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| Hermes ID eval | 1,829 | 1,367 | `.579` | **`.657`** | `.647` | `.652` | 50.0 / 106.7 |
| xLAM ID eval | 6,811 | 4,571 | **`.775`** | `.759` | `.663` | `.649` | 21.5 / 53.2 |
| Hermes OOD-Schema | 1,599 | 1,204 | `.633` | **`.678`** | `.686` | `.648` | 34.4 / 81.9 |
| xLAM OOD-Schema | 7,227 | 5,010 | `.810` | **`.819`** | `.718` | `.718` | 19.9 / 53.4 |
| Hermes OOD-Para | 1,342 | 1,341 | `.632` | **`.717`** | `1.000` | `1.000` | 37.5 / 76.2 |
| xLAM OOD-Para | 6,876 | 6,868 | **`.805`** | `.802` | `.875` | `.875` | 17.4 / 47.3 |
| Hermes Adversarial | 4,285 | 0 | — | — | `.814` | `.821` | 59.6 / 132.8 |
| xLAM Adversarial | 10,130 | 0 | — | — | `.800` | `.798` | 23.7 / 57.6 |

### 4. External Benchmarks & Production Inference Runtimes

- **Zero-Shot BFCL v3 (840 rows: `simple`, `multiple`, `irrelevance`; [`results/bfcl_eval/bfcl_report.md`](results/bfcl_eval/bfcl_report.md)):**
  - $H_1$ tool selection reaches **99.3%–99.7%** zero-shot accuracy (`20–22 ms`).
  - Confidence-gated `Router+Schema` (`ModernBERT-8K + gemma-4-26b`) provides a training-free accuracy–cost dial from **0.744** Pos Macro (`conf >= 0`, **+62.2%** token savings, `478 ms`) → **0.847** Balanced (`conf >= 0.90`, **+29.2%** savings) → **0.895** Near-Parity (`conf >= 0.995`, within 0.9 pp of LLM-only `0.904` while still saving **10.6%** tokens).
- **Live Multi-Turn $\tau^2$-Bench Pilot (20 `retail` + 20 `airline` tasks, `gemma-4-26b-a4b-it`; [`results/tau2_bench_eval/tau2_summary.csv`](results/tau2_bench_eval/tau2_summary.csv)):**
  - `retail`: `router_schema` (ModernBERT-8K) lifts `pass^1` from `30.0%` (`llm_only`) to **`45.0%`** (+15.0 pp; `hybrid_fill_schema` cuts episode latency from `17.3 s` to `13.8 s`, **1.26×** speedup).
  - `airline`: `router_schema` (UltraBERT-32K), `prefetch_router` (ModernBERT-8K), and `hybrid_fill_schema` (ModernBERT-8K) each reach **`45.0%`** `pass^1` vs `35.0%` `llm_only` (+10.0 pp).
- **CTranslate2 GPU Parity & Throughput (Tesla T4, 1,000 `convoicon/spancall` v4 turns; [`docs/ctranslate2_comparison.md`](docs/ctranslate2_comparison.md)):**
  - `ct2_float16` matches PyTorch FP32 `exact_F` with **`+0.00 pp`** delta (`100.00%` agreement on xLAM, `97.40%` on Hermes) at **2.99×–3.72×** speedup (`131 ms` Hermes / `52 ms` xLAM), **11×–20×** faster model load (`2.0–3.8 s` vs `40 s`), and **753 MB** (`fp16`) / **378 MB** (`int8_float16`) disk size.
- **Rust/Candle & Prefix KV-Cache (Apple Metal FP16; [`docs/v4_1_kv_cache_training.md`](docs/v4_1_kv_cache_training.md)):**
  - `spancall-server` achieves **100.0%** `exact_F` agreement (`71.4%`) vs CT2 CPU FP32 at **268.3 ms** mean (`two_step`), with **<1.8 ms** total CPU pre/post pipeline overhead.
  - ModernBERT `PrefixKvPool` (`S=128`) delivers **2.80×** (`P=512`: `294.2 -> 105.1 ms`), **3.84×** (`P=1024`: `563.7 -> 146.7 ms`), and **5.11×** (`P=2048`: `1187.7 -> 232.5 ms`) suffix speedup.

---

## Installation

### Python Package & SDK

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[model,data,agent,dev]" huggingface_hub openai
```

Verify the Python test suite:

```bash
pytest -q
```

### Rust Inference Server & Benchmarker (Optional)

Requires Rust 1.75+ (`cargo`):

```bash
# CPU (or Apple Accelerate on macOS):
cargo build --release --manifest-path rust/Cargo.toml -p spancall-server -p spancall-bench

# Apple Silicon GPU (Metal):
cargo build --release --manifest-path rust/Cargo.toml -p spancall-server -p spancall-bench --features metal

# NVIDIA Ampere+ GPU (CUDA + FlashAttention-2):
cargo build --release --manifest-path rust/Cargo.toml -p spancall-server -p spancall-bench --features cuda,flash-attn
```

---

## Quickstart

### 1. Drop-In OpenAI SDK Wrapper (`wrap_openai`)

```python
from openai import OpenAI
from spancall import PolicyConfig, SpanCallEngine, wrap_openai

engine = SpanCallEngine.from_pretrained(
    "convoicon/spancall-lean-v4-modernbert-8k",  # or "convoicon/spancall-lean-v4-ultrabert"
    backend="auto",                                # "auto" | "ct2" | "pytorch" | "remote"
)
client = wrap_openai(
    OpenAI(),
    engine=engine,
    policy=PolicyConfig(mode="router_schema"),     # router_schema | hybrid_fill_schema | prefetch_router | shadow | ...
)

resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Flights from Hanoi to Da Nang tomorrow, direct only"}],
    tools=[{
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Search available flights",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string", "format": "date"},
                    "nonstop": {"type": "boolean"},
                },
                "required": ["origin", "destination", "date"],
            },
        },
    }],
)
print(resp.choices[0].message.tool_calls)
print(resp.spancall)  # SpanCallMeta(source='spancall', spancall_ms=..., estimated_tokens_saved=...)
```

### 2. One-Call API (`SpanCallLLM`) or Standalone Resolver (`load_resolver`)

```python
from spancall import SpanCallLLM

caller = SpanCallLLM.from_pretrained(
    "convoicon/spancall-lean-v4-modernbert-8k",
    policy="router_schema",
    base_url="https://api.openai.com/v1",
    api_key="sk-...",
    model="gpt-4o-mini",
)
out = caller("Flights from Hanoi to Da Nang tomorrow, direct only", tools, now="2026-10-23")
print(out.hit, out.tool_name, out.arguments, out.source)
```

For SpanCall alone (no LLM), use `from spancall import load_resolver; resolver = load_resolver("convoicon/spancall-lean-v4-modernbert-8k")`.

### 3. Rust OpenAI Gateway (`spancall-server`) & CTranslate2 Serving

Export a checkpoint to Candle (`model.safetensors`) or CTranslate2 (`model.bin`):

```bash
# Export to Candle FP16 (use --backbone-dtype int8 for quantized CPU/CUDA) and start OpenAI gateway
python -m spancall.infer.export \
  --source convoicon/spancall-lean-v4-modernbert-8k \
  --out results/candle_v4_modernbert_8k_fp16 \
  --backbone-dtype fp16

./rust/target/release/spancall-server \
  --model-dir results/candle_v4_modernbert_8k_fp16 \
  --device auto --compute-type float16 \
  --policy router_schema \
  --upstream-base-url https://api.openai.com/v1 \
  --port 8080
```

Point any Python process (zero PyTorch required) at the gateway via `SpanCallEngine.from_remote("http://127.0.0.1:8080")` or hit `POST http://127.0.0.1:8080/v1/chat/completions` directly. For CTranslate2 GPU serving, see [`docs/ctranslate2_comparison.md`](docs/ctranslate2_comparison.md).

### Collaboration Policies (`PolicyConfig.mode`)

| Policy | Behavior |
| :--- | :--- |
| `llm_only` | LLM answers every turn (baseline; SpanCall skipped). |
| `spancall_only` | SpanCall only; abstentions return empty/no tool call. |
| `router` | SpanCall first; full LLM call only when SpanCall abstains. |
| `router_schema` *(default)* | Like `router`, but tools declaring an `array`/`object` parameter go to the LLM (decided post-$H_1$; zero labels). |
| `hybrid_fill` | On abstention keep $H_1$'s tool and grounded scalars; LLM fills only unresolved parameters via plain JSON (`tools=[]`). |
| `hybrid_fill_schema` | Same as `hybrid_fill`, also triggered for complex `array`/`object` tools. |
| `prefetch_router` | Speculatively resolves & executes grounded read-only lookups (`PrefetchMiddleware`) before the LLM call. |
| `shadow` | Runs SpanCall silently alongside the upstream LLM and logs telemetry (`ShadowAggregator`). |

---

## Reproducing v4 & v4.1 Experiments

1. **Build the frozen v4 Tier 1 & Tier 2 evaluation suite (`data/eval_v4/`):**
   ```bash
   python scripts/build_fair_eval_v4.py --out-dir data/eval_v4
   ```
2. **Train SpanCall v4 (Colab / TPU notebooks):**
   - `ModernBERT-8K`: [`notebooks/spancall_v4_modernbert_8k_train.ipynb`](notebooks/spancall_v4_modernbert_8k_train.ipynb) (generated by [`scripts/build_v4_modernbert_8k_train_notebook.py`](scripts/build_v4_modernbert_8k_train_notebook.py)).
   - `UltraBERT-32K`: [`notebooks/spancall_v4_ultrabert_32k_train.ipynb`](notebooks/spancall_v4_ultrabert_32k_train.ipynb) (generated by [`scripts/build_v4_ultrabert_train_notebook.py`](scripts/build_v4_ultrabert_train_notebook.py)).
   - Both train natively from HF `convoicon/spancall` (`config="v4"`) with 1:1 Hermes/xLAM balancing, `bf16`, effective batch 128, 3 epochs, seed `42`.
3. **Evaluate v4 Standalone, Hosted LLMs & Export Reports (`results/v4_eval/`):**
   - Notebook: [`notebooks/spancall_v4_eval.ipynb`](notebooks/spancall_v4_eval.ipynb) (generated by [`scripts/build_v4_eval_notebook.py`](scripts/build_v4_eval_notebook.py)).
   - Export audited tables:
     ```bash
     python scripts/export_v4_results.py --eval-dir data/eval_v4 --results-dir results/v4_eval --out-dir results/v4_eval/export --bootstrap-n 10000
     ```
4. **External Agentic Benchmarks (BFCL v3 & $\tau^2$-bench):**
   - [`notebooks/spancall_bfcl_eval.ipynb`](notebooks/spancall_bfcl_eval.ipynb) and [`notebooks/spancall_tau2_bench_eval.ipynb`](notebooks/spancall_tau2_bench_eval.ipynb).
5. **CTranslate2 & Rust/Python Parity Benchmarks:**
   - CT2 GPU & parity notebooks: [`notebooks/spancall_ctranslate2_gpu.ipynb`](notebooks/spancall_ctranslate2_gpu.ipynb), [`notebooks/spancall_ctranslate2_benchmark_parity.ipynb`](notebooks/spancall_ctranslate2_benchmark_parity.ipynb).
   - Rust vs. Python parity CLI & notebook: `python scripts/compare_rust_python.py --synthetic --strict` and [`notebooks/spancall_rust_python_parity.ipynb`](notebooks/spancall_rust_python_parity.ipynb).
6. **v4.1 Prefix-Causal KV-Cache Continual Finetuning (`exp/v4_1_modernbert_kv_cache`):**
   - Notebook: [`notebooks/spancall_v4_1_modernbert_kv_train.ipynb`](notebooks/spancall_v4_1_modernbert_kv_train.ipynb); local Rust KV comparison: `python scripts/compare_v4_vs_v4_1_rust.py`.

*(Legacy v3.3 notebooks and reports remain under `notebooks/spancall_lean_v3_3_train_eval.ipynb` and `results/v3_3/export/final_report.md`.)*

---

## Repository Layout & Documentation Index

| Path | Description |
| :--- | :--- |
| [`MODEL_CARD.md`](MODEL_CARD.md) | Model card for the SpanCall v4 model family (`UltraBERT-32K`, `ModernBERT-8K`, v4.1 KV, legacy v3.3) |
| [`WALKTHROUGH.md`](WALKTHROUGH.md) | Developer onboarding guide: mental model, quickstarts, codebase map, request trace, and invariants |
| [`PROJECT_STATE.md`](PROJECT_STATE.md) | Current v4 / v4.1 project snapshot, invariants, component status, and roadmap |
| [`docs/architecture.md`](docs/architecture.md) | Codebase layout, module contracts, data flow, and CLI reference |
| [`docs/heads.md`](docs/heads.md) | Specification of active $H_1$ tool head and $H_3$ boundary-factorized pointer head |
| [`docs/agentic_interface_design.md`](docs/agentic_interface_design.md) | Layered production SDK (`Layer 0–3`), safety policies, telemetry, and framework integrations |
| [`docs/deployment_candle.md`](docs/deployment_candle.md) | Rust/Candle engine, HTTP/Unix-socket API, OpenAI gateway, and quantization spec |
| [`docs/ctranslate2_comparison.md`](docs/ctranslate2_comparison.md) | CTranslate2 converter, Tesla T4 parity & throughput benchmarks, and Apple Silicon numbers |
| [`docs/kv_cache_and_prefix_reuse_design.md`](docs/kv_cache_and_prefix_reuse_design.md) | Prefix KV-cache architecture, attention masks, and `single_pass` fusion |
| [`docs/v4_1_kv_cache_training.md`](docs/v4_1_kv_cache_training.md) | SpanCall v4.1 prefix-causal continual finetuning and Rust `PrefixKvPool` benchmarks |
| [`docs/rust_python_parity_walkthrough.md`](docs/rust_python_parity_walkthrough.md) | Step-by-step Rust vs. Python parity verification and `spancall-bench` usage |
| [`docs/experiments.md`](docs/experiments.md) | Experiment ledger covering v2, v3.3, completed v4 benchmarks, and v4.1 pilot |
| [`span_template/`](span_template/) | Unified marker grammar (`template_multi.jinja`), parser, R7 sanitizer, cryptographic template stamp |
| [`spancall/`](spancall/) | Core package: `combine.py`, `hub.py`, `runtime.py`, `policy.py`, `telemetry.py`, `data/`, `model/`, `lean/`, `infer/`, `sdk/`, `integrations/`, `agent/`, `eval/`, `v4_1/` |
| [`rust/`](rust/) | Cargo workspace: `spancall-model`, `spancall-pipeline`, `spancall-server`, `spancall-bench` |
| [`patches/`](patches/) | CTranslate2 4.9.2 encoder extensions (`ctranslate2_spancall.patch`) |
| [`configs/`](configs/) | YAML configs (`v4_ultrabert_32k.yaml`, `v4_modernbert_8k.yaml`, `default.yaml`, `llm_eval_v3_3.yaml`) |
| [`results/v4_eval/export/`](results/v4_eval/export/final_report.md) | Audited v4 benchmark report, BFCL (`results/bfcl_eval/bfcl_report.md`), and $\tau^2$-bench (`results/tau2_bench_eval/`) |

---

## Citation

```bibtex
@misc{spancall2026,
  title  = {Not Every Tool Call Needs Generation: Function Calling as Span Extraction},
  author = {Anonymous Submission},
  year   = {2026},
  note   = {Preprint}
}
```
