# SpanCall: Not Every Tool Call Needs Generation

[![Spec](https://img.shields.io/badge/Spec-SpanCall%20v5-0b7285.svg)](docs/spec/v5_spec.md)
[![Paper](https://img.shields.io/badge/Paper-Preprint-b31b1b.svg)](research_paper/main.tex)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Rust Candle](https://img.shields.io/badge/Rust-Candle%20%2B%20Metal%2FCUDA-orange.svg)](docs/runtime/deployment_candle.md)

Official repository for **"Not Every Tool Call Needs Generation: Function Calling as Span Extraction."**

Most function-calling pipelines invoke a large autoregressive LLM to generate JSON token by token even when every argument already appears in the user request, recent dialogue, or tool schema (**Stratum F**). **SpanCall** is a non-autoregressive extractive *fast track* built on **`dmis-lab/UltraBERT-380M`** (380M, 32K native context) and **`answerdotai/ModernBERT-large`** (395M, 8K native context) that emits schema-valid JSON in parallel with **zero generation tokens**—and routes complex (`array`/`object`) or uncertain turns cleanly to any off-the-shelf LLM via zero-training policies (`Router`, `Router+Schema`, `HybridFill+Schema`, `PrefetchRouter`).

> **v5 Clean Benchmark Notice:** Following an independent audit of the v4 data loader, augmentation, and evaluation scripts, **SpanCall v5** ([`docs/spec/v5_spec.md`](docs/spec/v5_spec.md)) enforces strict split-before-augment zero-contamination guarantees, per-turn leak-free Hermes ingestion, `hit`-gated exact match, 3-way Stratum A reporting, cluster-resampled paired bootstrap CIs + p-values, and DecideBench v2 OOD tool-selection evaluation. v5 code, unit tests (`667` Python + `28` Rust pipeline tests), and contamination gates are complete; full v5 retrain and matched LLM re-evaluation runs are next.

---

## Architecture & Key Capabilities

```mermaid
flowchart LR
  A["OpenAI Messages + Tools<br/>(SDK / HTTP Gateway / Direct)"] --> T["span_template<br/>Render + Sanitize + Ω Pool"]
  T --> E["Encoder Backbone<br/>UltraBERT-32K or ModernBERT-8K<br/>(PyTorch · CTranslate2 · Rust/Candle)"]
  E --> H1["H1 Tool Head<br/>MLP([h_tool; h_cls])"]
  E --> H3["H3 Pointer Network<br/>Type-Filtered Boundary Scorer"]
  H1 -- "single_pass or two_step focus" --> H3
  H3 --> DFS["Exclusivity-Constrained<br/>Joint DFS"]
  DFS --> GATE["Type Cast, Unflatten,<br/>Schema Default Cast & Margin Gate"]
  GATE -- "Committed Scalar Hit" --> OUT["Schema-Valid Tool Call<br/>(0 LLM tokens)"]
  GATE -- "Abstain or Post-H1 Complex" --> LLM["Router+Schema / HybridFill+Schema<br/>/ PrefetchRouter (Any LLM)"]
```

- **Two-Head Non-Autoregressive Encoder:** Jointly encodes `<|tool|>` / `<|param|>` schema anchors (including flattened dotted leaves for nested `object` schemas up to depth 3), the sanitized utterance, and a canonical literal pool $\Omega$ (`<|ctx_meta|>`, `<|ctx_time|>`, `<|ctx_enum|>`, `<|ctx_recent|>`). Pairs a tool head ($H_1$) with a type-filtered boundary-factorized pointer ($H_3$, $d_h=256$, $W_{\max}=16$, $C \le 1024$) and exclusivity-constrained joint DFS.
- **Zero-Training Extractive–Generative Collaboration:**
  - **`router`:** Calls the LLM only when SpanCall abstains.
  - **`router_schema`** *(default)*: Inspects only the $H_1$-selected tool $\hat{t}$ (zero ground-truth labels) and delegates `array`/`object` tools and abstentions to any LLM.
  - **`hybrid_fill_schema` & `prefetch_router`:** Keeps tool selection and grounded scalars on SpanCall (`tools=[]` plain-JSON fill), or speculatively pre-executes grounded read-only lookups before the first LLM call.
- **v5 Clean Data & Fair Evaluation Standard ([`docs/spec/v5_spec.md`](docs/spec/v5_spec.md)):**
  - **5 canonical splits** (`train`, `dev`, `calib`, `test_id`, `test_ood_schema`) with split-before-augment, train-only `shuffle_f` + fixed `swap_f`, and a blocking contamination gate (`v5_manifest.json` with SHA-256 checksums).
  - **Fair scoring (`ToolCallEvaluator` + `export_v5_results.py`):** `hit`-gated exact match, 3-way Stratum A breakdown (`correct_call`, `wrong_call`, `no_call`), symmetric dotted-key re-nesting, arg-count stratification on `test_ood_schema`, and cluster-resampled paired bootstrap 95% CIs + two-sided p-values.
- **Production Inference Runtimes & Agentic SDK:**
  - **Rust/Candle Server (`rust/crates/spancall-server`):** Standalone binary for CUDA (FP16/BF16/INT8), Apple Metal (FP16/INT8 with custom fused MSL shaders), and CPU, exposing `/v1/chat/completions` (OpenAI-compatible gateway), `/v1/resolve`, `/v1/resolve/batch`, `/metrics`, and a **Prefix KV Pool**.
  - **CTranslate2 (`4.9.2` + `patches/ctranslate2_spancall.patch`):** Bidirectional sliding-window mask cache for `ModernBERT` and `UltraBERT`.
  - **Drop-In Python SDK (`spancall`):** `SpanCallEngine`, `wrap_openai` (sync + `AsyncOpenAI`), `SpanCallRouter`, `PrefetchMiddleware`, `SpanCallLLM`, plus adapters for **MCP**, **LangGraph**, and **OpenAI Agents SDK / PydanticAI**.

---

## Verified Benchmarks & Status (v5)

### 1. Core Function Calling (Hermes & xLAM — `v5`)

| Split / Suite | Evaluation Protocol | Status |
| :--- | :--- | :--- |
| **Hermes & xLAM (`test_id`, `test_ood_schema`)** | 5 clean splits, per-turn leak-free Hermes, `hit`-gated EM, 3-way Stratum A, 10k cluster-bootstrap CIs + p-values (`scripts/eval/export_v5_results.py`) | Pipeline & tests ready; pending v5 GPU retrain & matched LLM re-eval |
| **BFCL v3 & $\tau^2$-bench** | Multi-tool accuracy without abstention credit (BFCL v3); locked pre-eval guardrails with multi-run variance ($\tau^2$-bench) | Pending v5 checkpoint re-eval |

### 2. External Zero-Shot OOD Tool Selection: DecideBench v2 (`choyiny/decidebench`)

Evaluated with **zero DecideBench training** (canary-verified, `450` test items / `225` contrastive pairs across 9 domains; levers tuned strictly on `examples.jsonl`, `n=382`, LOO PMI; full report in [`docs/benchmarks/decidebench_full_report.md`](docs/benchmarks/decidebench_full_report.md)).

| Backbone (v4 frozen weights) | Setup | Passes | Test Acc | Pair Acc | SamePred ↓ | Measured Metal p50 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `UltraBERT-32K` (`fp16`) | `D_split + TTA4 + ex_pmi α=1.0` *(dev-selected frozen headline)* | 4 | **43.33%** | **11.11%** | 79.11% | 1,336.4 ms |
| `UltraBERT-32K` (`fp16`) | `D_split + ex_pmi α=1.0` *(post-hoc 1-pass)* | 1 | 45.11% | 13.33% | 74.67% | 278.6 ms |
| `UltraBERT-32K` (`int8`, 376 MB) | `D_split + ex_pmi α=1.0` *(1-pass)* | 1 | 44.44% | 12.89% | 74.22% | 269.0 ms |
| `UltraBERT-32K` (`fp16`) | `D_split` raw (`α=0.0`, pure zero-shot, no examples) | 1 | 34.22% | 4.00% | 87.56% | 278.6 ms |
| `ModernBERT-8K` (`fp16`) | `D_split` raw (`α=0.0`, pure zero-shot, no examples) | 1 | 40.67% | 5.33% | 84.44% | 317.0 ms |
| `ModernBERT-8K` (`fp16`) | `D_split + TTA4 + ex_pmi α=1.0` *(dev-selected frozen)* | 4 | 40.67% | 8.89% | 75.56% | — |

### 3. Production Runtime Parity & Measured Latency

- **Rust/Candle Metal Fused Shaders (`spancall-bench`, Apple M3, `B=1, L=512`, `fp16`):**
  - `UltraBERT-32K`: `143.6 ms/pass` (`3,565 tok/s`, **1.21×** vs unfused Metal, `max_logit_diff=0.0033` vs PyTorch FP32, `20/20` parity).
  - `ModernBERT-8K`: `155.7 ms/pass` (`3,288 tok/s`, **1.49×** vs unfused Metal, `max_logit_diff=0.0384` vs PyTorch FP32, `20/20` parity).
  - `ModernBERT-8K` `PrefixKvPool` (`S=128`, Metal FP16): **2.80×** (`P=512`: `294.2 → 105.1 ms`), **3.84×** (`P=1024`: `563.7 → 146.7 ms`), and **5.11×** (`P=2048`: `1,187.7 → 232.5 ms`) suffix speedup ([`docs/runtime/v4_1_kv_cache_training.md`](docs/runtime/v4_1_kv_cache_training.md)).
- **CTranslate2 (`4.9.2`, Tesla T4, `ct2_float16`; [`docs/runtime/ctranslate2_comparison.md`](docs/runtime/ctranslate2_comparison.md)):**
  - `+0.00 pp` `exact_F` delta vs PyTorch FP32 at **2.99×–3.72×** faster encoder inference (`52–131 ms`), **11×–20×** faster model load (`2.0–3.8 s`), and `753 MB` (`fp16`) / `378 MB` (`int8_float16`) disk size.

---

## Installation

### Python Package & SDK

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[model,data,agent,dev]" huggingface_hub openai
```

Verify the full Python test suite (including `tests/data/`):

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

# Verify Rust pipeline unit & parity tests:
cargo test --manifest-path rust/Cargo.toml -p spancall-pipeline
```

---

## Quickstart

### 1. Drop-In OpenAI SDK Wrapper (`wrap_openai`)

```python
from openai import OpenAI
from spancall import PolicyConfig, SpanCallEngine, wrap_openai

engine = SpanCallEngine.from_pretrained(
    "convoicon/spancall-lean-v4-modernbert-8k",  # or v5 checkpoint once released
    backend="auto",                              # "auto" | "ct2" | "pytorch" | "remote"
)
client = wrap_openai(
    OpenAI(),                                    # also supports AsyncOpenAI
    engine=engine,
    policy=PolicyConfig(mode="router_schema"),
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
print(resp.spancall)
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
out = caller("Flights from Hanoi to Da Nang tomorrow, direct only", tools)
print(out.hit, out.tool_name, out.arguments, out.source)
```

### 3. Rust OpenAI Gateway (`spancall-server`)

```bash
python -m spancall.infer.export \
  --source convoicon/spancall-lean-v4-modernbert-8k \
  --out results/candle_modernbert_8k_fp16 \
  --backbone-dtype fp16

./rust/target/release/spancall-server \
  --model-dir results/candle_modernbert_8k_fp16 \
  --device auto --compute-type float16 \
  --policy router_schema \
  --upstream-base-url https://api.openai.com/v1 \
  --port 8080
```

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

## Reproducing the SpanCall v5 Pipeline

1. **Build zero-contamination v5 splits & `v5_manifest.json`:**
   ```bash
   python scripts/data/prepare_data.py \
     --config configs/default.yaml \
     --sources hermes xlam \
     --output_dir data/processed_v5 \
     --seed 42
   ```
2. **Train v5 encoders (seeded, writes `train_log.jsonl`):**
   ```bash
   python scripts/train/train_lean.py \
     --config configs/v4_modernbert_8k.yaml \
     --experiment_name spancall_v5_modernbert_8k \
     --data_dir data/processed_v5 \
     --seed 42
   ```
3. **Export fair v5 evaluation tables (unique-ID check, Stratum A 3-way split, arg-count breakdown, cluster bootstrap CIs + p-values):**
   ```bash
   python scripts/eval/export_v5_results.py \
     --gold data/processed_v5/xlam_eval.jsonl \
     --pred spancall=results/v5_eval/xlam_spancall.jsonl \
     --pred llm=results/v5_eval/xlam_llm.jsonl \
     --baseline llm \
     --out results/v5_eval/xlam_summary.json
   ```
4. **Verify manifest integrity & claim backing (CI gate):**
   ```bash
   python scripts/eval/verify_paper_claims.py \
     --manifest data/processed_v5/v5_manifest.json \
     --results results/v5_eval/xlam_summary.json
   ```
5. **External DecideBench v2 evaluation:**
   ```bash
   python scripts/decidebench/squeeze_decidebench.py --help
   ```

---

## Repository Layout & Documentation Index

| Path | Description |
| :--- | :--- |
| [`docs/README.md`](docs/README.md) | Organized documentation index (`spec/`, `runtime/`, `benchmarks/`, `templates/`) |
| [`docs/spec/v5_spec.md`](docs/spec/v5_spec.md) | **Canonical SpanCall v5 specification** (splits, contamination gate, fair scoring, DecideBench v2, runtime & reproducibility) |
| [`PROJECT_STATE.md`](PROJECT_STATE.md) | Current v5 project snapshot, invariants, component status, and roadmap |
| [`WALKTHROUGH.md`](WALKTHROUGH.md) | Developer onboarding guide: mental model, quickstarts, codebase map, request trace, and invariants |
| [`MODEL_CARD.md`](MODEL_CARD.md) | Model card for SpanCall encoders (`UltraBERT-32K`, `ModernBERT-8K`) |
| [`docs/spec/architecture.md`](docs/spec/architecture.md) | Codebase layout, module contracts, data flow, and CLI reference |
| [`docs/spec/heads.md`](docs/spec/heads.md) | Specification of active $H_1$ tool head and $H_3$ boundary-factorized pointer head |
| [`docs/benchmarks/decidebench_full_report.md`](docs/benchmarks/decidebench_full_report.md) | Zero-training DecideBench v2 benchmark report & Rust Metal fused kernel benchmarks |
| [`docs/benchmarks/experiments.md`](docs/benchmarks/experiments.md) | Experiment ledger covering v2, v3.3, v4, and the **v5 reporting contract** |
| [`docs/runtime/agentic_interface_design.md`](docs/runtime/agentic_interface_design.md) | Layered production SDK (`Layer 0–3`), safety policies, telemetry, and framework integrations |
| [`docs/runtime/deployment_candle.md`](docs/runtime/deployment_candle.md) | Rust/Candle engine, HTTP/Unix-socket API, OpenAI gateway, and quantization spec |
| [`docs/runtime/ctranslate2_comparison.md`](docs/runtime/ctranslate2_comparison.md) | CTranslate2 converter, Tesla T4 parity & throughput benchmarks |
| [`docs/runtime/kv_cache_and_prefix_reuse_design.md`](docs/runtime/kv_cache_and_prefix_reuse_design.md) | Prefix KV-cache architecture, attention masks, and `single_pass` fusion |
| [`docs/runtime/v4_1_kv_cache_training.md`](docs/runtime/v4_1_kv_cache_training.md) | Prefix-causal continual finetuning and Rust `PrefixKvPool` benchmarks |
| [`docs/runtime/rust_python_parity_walkthrough.md`](docs/runtime/rust_python_parity_walkthrough.md) | Step-by-step Rust vs. Python parity verification and `spancall-bench` usage |
| [`span_template/`](span_template/) | Unified marker grammar (`template_multi.jinja`), parser, sanitizer, cryptographic template stamp |
| [`spancall/`](spancall/) | Core package: `data/` (including `contamination.py`), `model/`, `lean/`, `infer/`, `sdk/`, `integrations/`, `agent/`, `eval/` (including `v5_stats.py`) |
| [`rust/`](rust/) | Cargo workspace: `spancall-model`, `spancall-pipeline`, `spancall-server`, `spancall-bench` |
| [`scripts/`](scripts/) | Organized CLIs: `scripts/data/`, `scripts/train/`, `scripts/eval/`, `scripts/decidebench/`, `scripts/notebooks/` |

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
