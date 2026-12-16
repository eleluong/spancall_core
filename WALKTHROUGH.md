# Developer Onboarding Walkthrough

Welcome to **SpanCall** (`spancall`). This guide walks you through how the system works, where the Python, Rust, and CTranslate2 components live, how a single request flows end-to-end, and the main invariants to keep in mind when making changes.

---

## 1. Mental Model (30 Seconds)

Standard function-calling LLMs generate JSON token by token, even when every argument already sits in the user's message, recent conversation, or tool schema.

**SpanCall** treats those groundable tool calls (**Stratum F**) as **parallel span extraction** instead of generation:
1. It packs candidate tool schemas, the sanitized user utterance, and a canonical literal pool $\Omega$ (booleans, resolved dates, schema enums, recent tool outputs) into one encoder sequence (`UltraBERT-380M` up to 32K or `ModernBERT-large` up to 8K).
2. A **tool head (`H1`)** picks the tool, and a **pointer head (`H3`)** scores the exact start/end span for every parameter in parallel.
3. A **joint decoder** prevents duplicate/overlapping assignments (`min_joint_margin = 0.02`), casts strings to strict JSON types, unflattens dotted object paths, and validates against the tool's schema.
4. Inference runs on any of three interchangeable backends—**PyTorch**, **CTranslate2 (`4.9.2`)**, or **Rust/Candle (`spancall-server`)**—either in `two_step` mode (eval default, $T=1$ re-encode for peak recall) or `single_pass` mode (low-latency serving fast-path).
5. If SpanCall abstains—or if the selected tool requires complex `array`/`object` arguments—a zero-training **collaboration policy** (`router_schema`, `hybrid_fill_schema`, `prefetch_router`, or `shadow`) handles fallback or telemetry cleanly via the **Layer 0–3 Agentic SDK** or the **Rust OpenAI HTTP Gateway**.

```mermaid
flowchart LR
  U["Messages / Utterance + Tools"] --> SDK["Layer 1–2 SDK / Gateway<br/>(SpanCallRouter · PrefetchMiddleware)"]
  SDK --> T["span_template<br/>Render + R7 Sanitize"]
  T --> E["UltraBERT-32K or ModernBERT-8K<br/>(PyTorch · CTranslate2 · Rust/Candle)"]
  E --> H1["H1: Tool Selector"]
  E --> H3["H3: Span Pointer"]
  H1 -- "single_pass or two_step focus" --> H3
  H3 --> D["Joint Decoder + Type Cast<br/>+ Schema Validation"]
  D -- "Confident scalar hit" --> OUT["Return JSON Tool Call<br/>(0 LLM tokens)"]
  D -- "Abstain or complex schema" --> LLM["Fallback LLM<br/>(router_schema / hybrid_fill_schema)"]
```

---

## 2. Local Setup & Verification

### Python Environment (3.10+)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[model,data,agent,dev]" huggingface_hub openai
```

Run the Python test suite (or fast targeted subsets):

```bash
pytest -q
pytest -q tests/test_openai_wrapper.py tests/test_sdk_runtime_and_policy.py tests/test_prefetch_and_integrations.py tests/test_v4_1_prefix_causal.py
```

### Rust Workspace (Optional — Required for `spancall-server` & `spancall-bench`)

```bash
# Run Rust unit tests (offline)
cargo test --manifest-path rust/Cargo.toml --offline --workspace

# Build release binaries (pick --features metal on macOS, or cuda,flash-attn on Ampere+ GPUs)
cargo build --release --manifest-path rust/Cargo.toml -p spancall-server -p spancall-bench --features metal
```

---

## 3. Quickstart Options

### Option A: Drop-In OpenAI SDK Wrapper (`wrap_openai` + `SpanCallEngine`)

Zero-rewrite integration for existing Python apps and agents (`Layer 0–3 SDK`):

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
print(resp.choices[0].message.tool_calls, resp.spancall)
```

Available policies (`PolicyConfig.mode`): `router_schema` *(default)*, `router`, `hybrid_fill_schema`, `hybrid_fill`, `prefetch_router`, `shadow`, `spancall_only`, `llm_only`.

### Option B: One-Call API (`SpanCallLLM`) & Standalone Resolver (`load_resolver`)

```python
from spancall import SpanCallLLM, load_resolver

caller = SpanCallLLM.from_pretrained(
    "convoicon/spancall-lean-v4-modernbert-8k",
    policy="router_schema",
    base_url="https://api.openai.com/v1",
    api_key="sk-...",
    model="gpt-4o-mini",
)
out = caller("Flights from Hanoi to Da Nang tomorrow, direct only", tools, now="2026-10-23")
print(out.hit, out.tool_name, out.arguments, out.source)

# Standalone (no LLM):
resolver = load_resolver("convoicon/spancall-lean-v4-modernbert-8k")
res = resolver.try_resolve_candidates(candidate_schemas=[...], utterance=..., now="2026-10-23")
```

### Option C: Rust OpenAI Gateway (`spancall-server`) + Zero-PyTorch `RemoteResolver`

```bash
# 1. Export checkpoint to Candle Safetensors (fp16, bf16, fp32, or int8)
python -m spancall.infer.export \
  --source convoicon/spancall-lean-v4-modernbert-8k \
  --out results/candle_v4_modernbert_8k_fp16 \
  --backbone-dtype fp16

# 2. Launch OpenAI-compatible Rust gateway
./rust/target/release/spancall-server \
  --model-dir results/candle_v4_modernbert_8k_fp16 \
  --device auto --compute-type float16 \
  --policy router_schema \
  --upstream-base-url https://api.openai.com/v1 \
  --port 8080
```

From Python (zero `torch` needed), connect via `SpanCallEngine.from_remote("http://127.0.0.1:8080")` or `RemoteResolver("http://127.0.0.1:8080")`, or point any OpenAI client directly at `http://127.0.0.1:8080/v1`.

### Option D: Speculative Prefetch & Framework Integrations

- **Speculative Read-Only Prefetch:** `PrefetchMiddleware` (`spancall/sdk/prefetch.py`) resolves grounded read-only calls before the main LLM turn and injects `tool` messages.
- **MCP:** `MCPToolAdapter` and `SpanCallMCPProxy` (`spancall/integrations/mcp.py`) map MCP `ToolAnnotations` (`readOnlyHint`, `destructiveHint`) to `ToolRule` safety policies automatically.
- **LangGraph / OpenAI Agents SDK:** `make_prefetch_node`, `SpanCallChatModel` (`spancall/integrations/langgraph.py`), and `create_spancall_openai_client` (`spancall/integrations/openai_agents.py`).

---

## 4. Codebase Map

| Path | Responsibility | Key Files to Start With |
| :--- | :--- | :--- |
| `span_template/` | Single source of truth for prompt/sequence formatting, marker parsing, R7 sanitization, template hashing | `template.py`, `parser.py`, `sanitize.py`, `stamp.py` |
| `spancall/runtime.py`, `policy.py`, `telemetry.py` | Layer 0–1 runtime (`SpanCallEngine`), safety/routing policy (`PolicyConfig`, `ToolRule`), telemetry sinks | `runtime.py`, `policy.py`, `telemetry.py` |
| `spancall/sdk/`, `spancall/integrations/` | Layer 2–3 SDK: `wrap_openai`, `SpanCallRouter`, `PrefetchMiddleware`, MCP/LangGraph/Agents adapters | `openai_wrapper.py`, `router.py`, `prefetch.py`, `mcp.py` |
| `spancall/combine.py`, `spancall/hub.py` | Public one-call API (`SpanCallLLM`) and safe PyTorch checkpoint loader (`load_resolver`, `weights_only=True`) | `combine.py`, `hub.py` |
| `spancall/data/` | Unified schema (`UnifiedSample`), loaders (Hermes, xLAM, BFCL, $\tau$-bench), alignment, object flattening, splits | `schema.py`, `align.py`, `flatten.py`, `sources/` |
| `spancall/model/` | Shared encoder wrapper, tool heads (`H1`), and type-filtered candidate span mask builder | `encoder.py`, `heads.py`, `masks.py` |
| `spancall/lean/` | Active v4 model (`LeanSpanCallModel`), pointer head (`H3`), loss, tensorizer, trainers, joint decoder, resolver | `model.py`, `resolver.py`, `decode.py`, `tensorize.py`, `trainer.py` |
| `spancall/infer/` | Version-agnostic ABCs, strict type casting, JSON schema validation, Candle & CT2 exporters, remote client | `base.py`, `cast.py`, `export.py`, `ct2_export.py`, `ct2_encoder.py`, `remote.py` |
| `spancall/v4_1/` | Experimental `ModernBERT-large` prefix-causal KV-cache template, dual 4D masks, tensorizer, continual trainer | `template_prefix_causal.py`, `mask.py`, `train.py` |
| `spancall/agent/`, `spancall/eval/` | ReAct agent loop, benchmark LLM backends, `ToolCallEvaluator`, `llm_parity.py`, `hybrid_fill.py`, bootstrap CIs | `agent/router.py`, `eval/hybrid_fill.py`, `eval/toolcall/evaluator.py` |
| `rust/crates/spancall-model/` | Pure Candle neural engine: `ModernBertEncoder`, `UltraBertEncoder`, `ToolHead`, `LeanPointerHead`, INT8 quant, `PrefixKvPool`, profiling/parity hooks | `engine.rs`, `modernbert.rs`, `ultrabert.rs`, `kv_cache.rs`, `quant.rs`, `hooks.rs` |
| `rust/crates/spancall-pipeline/` | Pure Rust pre/post pipeline (`<1.8 ms`): `RustResolver`, `SchemaCache`, `masks.rs`, `decode.rs`, `cast.rs` | `resolver.rs`, `schema_cache.rs`, `masks.rs`, `decode.rs` |
| `rust/crates/spancall-server/` | Axum + Tokio HTTP/UDS server: `/v1/chat/completions`, `/v1/resolve`, `/v1/forward/step{1,2}`, `/metrics`, dynamic batcher | `main.rs`, `api.rs`, `openai.rs`, `batcher.rs`, `policy.rs` |
| `rust/crates/spancall-bench/` | Rust profiler, parity tap checker (`--parity-check`), Chrome trace emitter, and KV-cache microbenchmarker | `main.rs` |
| `patches/` | CTranslate2 `4.9.2` encoder patch (bidirectional sliding-window mask cache + layer-0 residual flag) | `ctranslate2_spancall.patch` |
| `configs/` | YAML configs for v4 training and evaluation | `v4_ultrabert_32k.yaml`, `v4_modernbert_8k.yaml`, `default.yaml` |
| `scripts/` & `tests/` | Thin CLIs, notebook builders, parity comparators, and comprehensive Python/Rust unit tests | `compare_rust_python.py`, `export_v4_results.py`, `compare_v4_vs_v4_1_rust.py` |

---

## 5. Tracing One Request End-to-End

When `client.chat.completions.create(messages=..., tools=...)` (or `spancall-server` `POST /v1/chat/completions`) receives a turn:

1. **Context & Safety Preflight (`spancall/sdk/router.py`, `spancall/policy.py`):**
   - `classify_tools()` parses OpenAI/MCP tool specs into `ToolDefinition` and flags complex (`array`/`object`) parameters and `risk_tier` rules.
   - `latest_user_utterance()` and `rows_from_messages()` extract the active user request and structured recent context, while `extract_executed_calls()` and `has_prior_spancall_error()` enforce duplicate-call and execution-error circuit breakers.
2. **Render & Sanitize (`span_template/template.py` or `rust/.../template.rs`):**
   - `build_input_multi()` sanitizes the user utterance (rejecting spoofed markers via R7), builds $\Omega$ (`<|ctx_meta|>`, `<|ctx_time|>`, `<|ctx_enum|>`, `<|ctx_recent|>`), and renders `template_multi.jinja`.
   - `parser.py` extracts character offsets for every `<|tool|>`, `<|param|>`, and context anchor.
3. **Encode & Resolve (`spancall/lean/resolver.py` or `rust/.../resolver.rs`):**
   - **`two_step` (eval default):** Runs $H_1$ (`ToolHead`) over all $T$ candidate tools to pick $\hat{t}$, then re-encodes a compact $T=1$ focus sequence so all $C \le 1024$ candidate slots serve $\hat{t}$.
   - **`single_pass` (serving fast-path):** Runs one encoder pass for $H_1$ and $H_3$ together when the packed prompt fits comfortably, halving encoder compute.
   - **KV-Cache (`ModernBertEncoder` `PrefixKvPool`):** Caches post-RoPE prefix K/V tensors across turns when `template_mode="prefix_causal"` (v4.1).
4. **Candidate Masking & Pointer Scoring (`masks.py` / `masks.rs`, `model.py` / `heads.rs`):**
   - Enumerates valid spans up to width 16, pre-filters by parameter type (enums → `<|ctx_enum|>`, dates → `<|ctx_time|>` + regexes, booleans → `<|ctx_meta|>`, numbers → regexes), and scores every `(param, span)` pair in parallel in **FP32**.
5. **Joint Decoding & Gating (`decode.py` / `decode.rs`, `cast.py` / `cast.rs`):**
   - Aggregates probability mass across identical canonical values, runs exclusivity-constrained joint DFS (`min_joint_margin = 0.02`), casts values to strict JSON types, unflattens dotted object paths, and validates against the JSON Schema.
6. **Policy Decision & Fallback:**
   - **Committed scalar hit:** Returns an OpenAI `ChatCompletion` immediately (`source="spancall"`, 0 LLM tokens).
   - **Complex schema or abstention:** Delegates to the configured LLM (`router_schema`), passes grounded scalars into plain JSON backfill (`hybrid_fill_schema`), or fails open cleanly if SpanCall hits `spancall_timeout_ms`.

---

## 6. Common Developer Workflows

### Export & Run Rust/Candle Parity Verification
```bash
# 1. Synthetic offline smoke test (no downloads)
.venv/bin/python scripts/compare_rust_python.py --synthetic --batch-size 2 --strict

# 2. Full eval parity against a real checkpoint
.venv/bin/python scripts/compare_rust_python.py \
  --checkpoint convoicon/spancall-lean-v4-modernbert-8k \
  --data data/eval_v4/fair_eval_combined.jsonl \
  --out results/v4_parity_check \
  --strict
```
See [`docs/runtime/rust_python_parity_walkthrough.md`](docs/runtime/rust_python_parity_walkthrough.md) for Metal/CUDA server commands and tolerance gates.

### Profile & Benchmark the Rust Engine (`spancall-bench`)
```bash
./rust/target/release/spancall-bench \
  --model-dir results/candle_v4_modernbert_8k_fp16 \
  --device metal --compute-type fp16 \
  --batch-sizes 1,4 --seq-lens 128,512 \
  --profile-ops --parity-check
```
For v4.1 ModernBERT prefix KV-cache benchmarks, run `.venv/bin/python scripts/compare_v4_vs_v4_1_rust.py --prefix-lens 256,512,1024,2048 --suffix-len 128 --compare-v4-server`.

### Export & Run CTranslate2
```bash
python -m spancall.infer.ct2_export --source convoicon/spancall-lean-v4-modernbert-8k --out results/ct2_v4_fp16 --quantization float16
PYTHONPATH=. python scripts/run_ct2_spancall.py --bundle results/ct2_v4_fp16 --device cuda --compute-type float16
```

### Add a New Model Version, Resolver, or Dataset Source
- **Resolver:** Subclass `BaseResolver` (`spancall/infer/base.py`); `SpanCallEngine`, `SpanCallRouter`, `ToolCallRouter`, and `ToolCallEvaluator` work without modification.
- **Dataset Source:** Subclass `BaseDatasetLoader` (`spancall/data/base.py`) under `spancall/data/sources/` to emit `UnifiedSample` records (`spancall/data/schema.py`).

---

## 7. Key Invariants & Gotchas

- **One render path for train and serve:** Both offline alignment (`spancall/data/align.py`), online Python inference (`spancall/lean/resolver.py`), and Rust (`spancall-pipeline/src/template.rs`) render identically, guarded by `span_template/stamp.py` (`f44eb59a...` for v4).
- **Atomic special markers:** All 15 `<|...|>` markers are registered via `encoder.add_marker_tokens(...)`, `config.json["vocab_size"]` is synced to `len(tokenizer)`, and `tokenizer.json` is saved *after* registration so Rust `tokenizers` matches Python token IDs and offsets (`byte_to_char` mapping for UTF-8).
- **Keep prediction heads in `fp32`:** Backbones may run in `bf16`, `fp16`, or `int8`, but `tool_head` and `pointer_head` **must stay in `fp32`** across PyTorch, CTranslate2 (`spancall_heads.pt`), and Rust/Candle so `min_joint_margin = 0.02` stays calibrated.
- **Normalized `backbone.*` prefix & Metal `.contiguous()`:** `spancall/infer/export.py` normalizes keys to `backbone.*` for Candle; on Apple Metal, always call `.contiguous()` after slicing/gathering anchors before `Linear::forward` / `matmul` (candle#3138).
- **Strict `v4` vs `v4.1` isolation:** Standard `v4` bidirectional training/serving (`span_template/`, `spancall/lean/`) is never modified by `spancall/v4_1/` prefix-causal KV-cache experiments.
- **Lightweight top-level import:** `spancall/__init__.py` uses lazy `__getattr__` exports so `import spancall` never imports `torch` until needed (safe for zero-PyTorch `RemoteResolver` services).

---

## 8. Suggested Reading Order

1. [`spancall/data/schema.py`](spancall/data/schema.py) — core data types (`UnifiedSample`, `ToolDefinition`, `ParameterSchema`, `SpanTarget`)
2. [`span_template/template.py`](span_template/template.py) — how tools, utterance, and $\Omega$ context are serialized
3. [`spancall/lean/model.py`](spancall/lean/model.py) & [`spancall/lean/resolver.py`](spancall/lean/resolver.py) — `LeanSpanCallModel`, `LeanPointerHead`, and `two_step`/`single_pass` resolution
4. [`spancall/runtime.py`](spancall/runtime.py), [`spancall/policy.py`](spancall/policy.py), & [`spancall/sdk/router.py`](spancall/sdk/router.py) — `SpanCallEngine`, `PolicyConfig`, and message-native `SpanCallRouter`
5. [`rust/crates/spancall-model/src/engine.rs`](rust/crates/spancall-model/src/engine.rs) & [`rust/crates/spancall-server/src/openai.rs`](rust/crates/spancall-server/src/openai.rs) — Candle engine, KV pool, and OpenAI gateway

For deeper design details, see [`docs/spec/v5_spec.md`](docs/spec/v5_spec.md), [`docs/spec/architecture.md`](docs/spec/architecture.md), [`docs/runtime/agentic_interface_design.md`](docs/runtime/agentic_interface_design.md), and [`docs/runtime/deployment_candle.md`](docs/runtime/deployment_candle.md).
