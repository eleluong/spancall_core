# SpanCall Deployment Architecture — Rust + Candle Engine & HTTP API

*Status: Implemented & Active (v4 / v4.1) · Scope: `ModernBERT-large` (v3.3 / v4-8k / v4.1-kv) & `UltraBERT-380M` (v4-32k) · Integration: OpenAI Gateway + `SpanCallEngine` / `RemoteResolver`*

---

## 1. Motivation & Design Goals

SpanCall is a non-autoregressive extractive function-calling model (1–2 bidirectional encoder forward passes + two lightweight FP32 heads, ~3.1M head parameters total at $d=1024, d_h=256$). Deploying it with [`huggingface/candle`](https://github.com/huggingface/candle) as a standalone Rust inference server called by Python agents solves three production bottlenecks:

1. **Zero PyTorch / GPU dependency in the agent process:** Python agents (`SpanCallEngine.from_remote`, `wrap_openai`, `SpanCallRouter`, `ReActAgentLoop`, `SpanCallLLM`) talk to a local or remote `spancall-server` over HTTP/Unix socket via `RemoteResolver(BaseResolver)`, or polyglot apps hit `spancall-server`'s OpenAI-compatible `POST /v1/chat/completions` gateway directly.
2. **Sub-millisecond non-neural pipeline:** In Python, `span_template` rendering, `CandidateMaskBuilder` (regexes + `TokenIndex` snapping + stratified packing), `LeanJointDecoder` (R4 collapse + conflict DFS), and `StrictTypeCaster` add 5–20 ms of CPU overhead on long contexts. In Rust (`tokenizers` + `regex` + native DFS + `SchemaCache`), `pre_ms + mask_ms + decode_ms + post_ms` drops to **<1.8 ms** total.
3. **Single-binary portability & INT8 quantization:** Compiles for **CUDA + FlashAttention-2** (with DP4A INT8 kernels), **Apple Metal** (`f16` default, `PrefixKvPool` prefix caching for ModernBERT), and **CPU + Accelerate/MKL** (`int8_float32` per-channel INT8 + F32 heads).

---

## 2. System Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│  Python Agent Process (no torch, no transformers, no GPU)            │
│                                                                      │
│  ReActAgentLoop / SpanCallLLM / ToolCallEvaluator                    │
│        └─ ToolCallRouter (ROUTER_SCHEMA | HYBRID_FILL_SCHEMA | ...)  │
│              ├─ Fast path ──► RemoteResolver(BaseResolver)           │
│              └─ Fallback  ──► OpenAI / vLLM / Anthropic API          │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ HTTP/JSON (localhost / Unix socket / internal VPC)
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│  spancall-server (Rust binary: axum + tokio + Candle)                │
│                                                                      │
│  HTTP Layer (axum):                                                  │
│    GET  /health                  (readiness, device, template_stamp) │
│    GET  /metrics                 (Prometheus counters & latency)     │
│    GET  /v1/info                 (backbone, dtype, max_seq_len)      │
│    POST /v1/chat/completions     (OpenAI-compatible gateway + SSE)   │
│    POST /v1/forward/step1        [Stage 1] raw tensors -> H1 logits  │
│    POST /v1/forward/step2        [Stage 1] raw tensors -> H3 logits  │
│    POST /v1/resolve              [Stage 2] single_pass / two_step    │
│    POST /v1/resolve/batch        [Stage 2] batched resolve / eval    │
│                                                                      │
│  Pipeline & Gateway Layer (spancall-pipeline + openai.rs/policy.rs): │
│    SchemaCache -> span_template -> tokenizers -> CandidateMasks      │
│    -> LeanJointDecoder (R4 + DFS + list) -> StrictTypeCaster         │
│    -> Policy routing (router_schema, hybrid_fill_schema, shadow...)  │
│                                                                      │
│  Execution Layer (spancall-model + Worker Queue):                    │
│    • Bounded tokio::sync::mpsc worker queue + dynamic micro-batcher  │
│      (max_batch_size, max_batch_wait_ms) & configurable --replicas   │
│    • single_pass & two_step execution; PrefixKvPool (ModernBERT)     │
│    • mmap model.safetensors (fp32 / fp16 / bf16 / INT8 + F32 heads)  │
└──────────────────────────────────────────────────────────────────────┘
```

### Why `RemoteResolver` Needs Zero Agent Refactoring

In [`spancall/agent/router.py`](../spancall/agent/router.py) and [`spancall/combine.py`](../spancall/combine.py), both `ToolCallRouter` and `SpanCallLLM` only depend on `BaseResolver.try_resolve_candidates(tools, utterance, recent_context=...) -> LeanResolveResult`. Implementing `RemoteResolver(BaseResolver)` immediately works with:

- `ToolCallRouter` (all modes: `ROUTER`, `ROUTER_SCHEMA`, `HYBRID_FILL`, `HYBRID_FILL_SCHEMA`, `PREFETCH_ROUTER`, `SHADOW`)
- `ReActAgentLoop` and `TauBenchAgentAdapter`
- `SpanCallLLM` public one-call API
- `ToolCallEvaluator` (allows running the frozen `data/eval_v3_3/` benchmark directly against the Rust API)

---

## 3. Checkpoint Bundle & Export Contract

Current checkpoints ([`spancall/hub.py`](../spancall/hub.py)) ship a pickled `model.pt` (`torch.save(state_dict)`). Candle loads weights via zero-copy memory mapping (`VarBuilder::from_mmaped_safetensors`), so we standardize a self-contained **Candle Export Bundle** produced by [`spancall/infer/export.py`](../spancall/infer/export.py):

```text
export_dir/
├── model.safetensors       # Unified FP32/FP16/BF16 or per-channel INT8 tensors (backbone + F32 heads)
│                           # (--backbone-dtype int8 supports --fp16-layers for mixed INT8/FP16 layers)
├── config.json             # Backbone HF config with UPDATED vocab_size (incl. markers)
├── tokenizer.json          # Fast tokenizer with SPECIAL_MARKER_TOKENS baked in
└── resolve_config.json     # head_dim, max_span_width, max_cands, min_joint_margin,
                            # backbone_type ("modernbert" | "ultrabert"), template_stamp,
                            # template_mode (optional "prefix_causal"), pad_token_id,
                            # max_tokens_per_batch, backbone_dtype, fp16_layers
```

`resolve_config.json` fields the Rust engine reads directly (all `serde`-defaulted so older bundles keep loading):

| Field | Default | Meaning |
| --- | --- | --- |
| `pad_token_id` | `0` | Right-pad id used when batching several calls through one backbone forward; padding gets `attention_mask = 0`. |
| `max_tokens_per_batch` | `16384` | Cap on `rows × padded_len` for a single batched Step-2 forward; multi-call resolutions are bucketed under this bound. |

### Tensor Key Layout (`model.safetensors`)

The exporter **must** normalize the backbone prefix to `backbone.*` (stripping wrapper nesting such as `backbone.backbone.*` inside `SpanCallTransformerEncoder`) and assert the exact key set, head parameter count (~3.1M at $d=1024, d_h=256$), and `max_cands` value in `export_parity_fixtures.py`:

| Prefix / Key | Shape | Export Dtype | Runtime Dtype |
| --- | --- | --- | --- |
| `backbone.*` | per backbone (normalized) | `bf16` / `fp16` / `fp32` | `bf16` / `fp16` (GPU/Metal) or `Q8_0` (CPU) |
| `tool_head.mlp.0.weight` | `[d, 2d]` | **`fp32`** | **`fp32`** |
| `tool_head.mlp.0.bias` | `[d]` | **`fp32`** | **`fp32`** |
| `tool_head.mlp.2.weight` | `[1, d]` | **`fp32`** | **`fp32`** |
| `tool_head.mlp.2.bias` | `[1]` | **`fp32`** | **`fp32`** |
| `pointer_head.query_norm.{weight,bias}` | `[d]` | **`fp32`** | **`fp32`** |
| `pointer_head.query_proj.{weight,bias}` | `[d_h, d]` / `[d_h]` | **`fp32`** | **`fp32`** |
| `pointer_head.start_proj.{weight,bias}` | `[d_h, d]` / `[d_h]` | **`fp32`** | **`fp32`** |
| `pointer_head.end_proj.{weight,bias}` | `[d_h, d]` / `[d_h]` | **`fp32`** | **`fp32`** |
| `pointer_head.width_bias.weight` | `[W_max + 1, 1]` | **`fp32`** | **`fp32`** |

> **Mixed-Precision Invariant (from [`spancall/hub.py`](../spancall/hub.py)):**
> `tool_head` and `pointer_head` **must always execute in `F32`** to preserve the calibrated `min_joint_margin = 0.02` gate. In Candle, cast encoder hidden states `H.to_dtype(DType::F32)?` (or cast only the gathered anchor vectors + sequence embeddings) before invoking the heads.

### Marker Token Vocabulary Sync

SpanCall adds all **15** `SPECIAL_MARKER_TOKENS` defined in [`span_template/sanitize.py`](../span_template/sanitize.py) (`<|cls|>`, `<|sep|>`, `<|eos|>`, `<|tool|>`, `<|param|>`, `<|none|>`, `<|null|>`, `<|unresolved|>`, `<|bar|>`, `<|eq|>`, `<|q|>`, `<|ctx_meta|>`, `<|ctx_time|>`, `<|ctx_enum|>`, `<|ctx_recent|>`) and resizes the encoder embedding matrix. The exporter **must**:
1. Set `config.json["vocab_size"] = len(tokenizer)` to match the resized embedding table's row count.
2. Save `tokenizer.json` *after* `add_special_tokens`, so Rust's `tokenizers::Tokenizer::from_file` produces identical token IDs without re-registering tokens at startup.
3. In Rust (`spancall-pipeline`), always call `tokenizer.encode(text, false)` (`add_special_tokens=false`, matching [`tokenize_legend`](../span_template/template.py)) and convert `encoding.get_offsets()` from **UTF-8 byte offsets** to **Unicode character indices** (via a `byte_to_char` table) so non-ASCII utterances (Vietnamese, accented chars, `€`/`£`, emoji) match Python's `offset_mapping`, `Entry.char_start/char_end`, and `norm2orig` identically.

---

## 4. Backbone Implementation in Candle

Both backbones implement a shared Rust trait in `spancall-model`:

```rust
pub trait SpanCallEncoder: Send + Sync {
    fn hidden_size(&self) -> usize;
    fn max_position_embeddings(&self) -> usize;
    /// Returns contextual token embeddings H of shape [B, L, d].
    fn forward(&self, input_ids: &Tensor, attention_mask: &Tensor) -> candle_core::Result<Tensor>;
}
```

### 4.1 `ModernBERT-large` (v3.3 / v4-8k, 395M, $d=1024$, 28 layers, $L_{\max}=8192$)

- **Baseline implementation:** `candle_transformers::models::modernbert` already supports RoPE, GeGLU, pre-norm LayerNorm, and alternating local/global attention.
- **Optimization for 4K–8K batches:** Default `candle-transformers` ModernBERT uses padded dense attention. For GPU serving (`--features flash-attn`), adopt Hugging Face `text-embeddings-inference`'s unpadded varlen FlashAttention-2 path (`backends/candle/src/models/modernbert.rs`) so padding tokens consume zero compute.
- **Weight prefix remapping:** Load via `vb.pp("backbone")` (mandatory normalized prefix written by `export_candle_bundle`).

### 4.2 `UltraBERT-380M` (v4-32k, 380M, $d=1024$, 24 layers, $L_{\max}=32768$)

- **Status:** Requires `trust_remote_code=True` in HF `transformers`; not yet in `candle-transformers`.
- **Implementation (~250–350 LOC in `crates/spancall-model/src/ultrabert.rs`):**
  - First inspect the live `dmis-lab/UltraBERT-380M` `config.json` and remote modeling code to lock exact hyperparameters (layer count, RoPE $\theta$, RMSNorm $\epsilon$, SwiGLU bias/gating, and local/global attention window schedule) before writing Rust structs.
  - **Discard the decoupled 5%/50% MLM heads** completely—SpanCall only consumes `last_hidden_state`.
  - **32K memory constraint:** Global attention layers *must* use `candle-flash-attn` on CUDA Ampere+ (or tiled Metal/CPU SDPA) rather than materializing an `[B, H, 32768, 32768]` score matrix. Local attention layers use sliding-window attention ($O(L \cdot w)$).

### 4.3 Hardware Backend Matrix & Known Gotchas

| Target | Cargo Features | Recommended Dtype | Notes |
| --- | --- | --- | --- |
| **NVIDIA Ampere+ (A100/L4/H100)** | `--features cuda,flash-attn` | `bf16` or `int8_bfloat16` + `F32` heads | Best throughput; unpadded FA2 & CUDA INT8 DP4A kernels. |
| **NVIDIA Turing/Volta (T4/V100)** | `--features cuda` | `fp16` or `int8_float16` + `F32` heads | Uses standard CUDA matmul/SDPA + INT8 DP4A kernels. |
| **Apple Silicon (M1–M4)** | `--features metal` | `fp16` (default `auto`) or `fp32` + `F32` heads | Supports ModernBERT `PrefixKvPool`. **Gotcha (candle#3138):** Always call `.contiguous()` after slicing/gathering anchors before `Linear::forward` / `matmul`. |
| **x86_64 / ARM64 CPU** | `--features mkl` or `accelerate` | `int8_float32` (default `auto`) or `fp32` + `F32` heads | Per-channel INT8 weights + F32 heads (`--backbone-dtype int8`). |

---

## 5. Rust Workspace Layout

```text
rust/
├── Cargo.toml                        # Workspace manifest + shared Candle versions
├── crates/
│   ├── spancall-model/               # Pure Candle neural engine
│   │   ├── src/
│   │   │   ├── lib.rs
│   │   │   ├── config.rs             # ResolveConfig, ComputeType & BackboneConfig deserialization
│   │   │   ├── quant.rs              # Per-channel INT8 quantization & QuantBundleContext
│   │   │   ├── cuda_int8.rs          # CUDA DP4A INT8 GEMV/GEMM kernels (feature = "cuda")
│   │   │   ├── hooks.rs              # ModelHook, SummaryCollector, ChromeTraceCollector, ParityTapCollector
│   │   │   ├── kv_cache.rs           # LayerKv, PrefixKvCache, PrefixKvPool (2 GiB LRU), prefix-causal masks
│   │   │   ├── modernbert.rs         # ModernBERT encoder (+ single_pass & PrefixKvPool paths)
│   │   │   ├── ultrabert.rs          # UltraBERT-380M encoder
│   │   │   ├── heads.rs              # ToolHead (H1) & LeanPointerHead (H3) in F32
│   │   │   └── engine.rs             # SpanCallEngine: Step-1/Step-2, single_pass, & KV-cached dispatch
│   │   └── tests/                    # Numerical parity tests against Python golden fixtures
│   │
│   ├── spancall-pipeline/            # Pure Rust pre/post pipeline (<1.8 ms)
│   │   ├── src/
│   │   │   ├── lib.rs
│   │   │   ├── context.rs            # select_recent_context + _residual_context_budget (R6/R7)
│   │   │   ├── sanitize.rs           # R7 sanitization + norm2orig char mapping
│   │   │   ├── template.rs           # Deterministic build_input_multi + SHA256 stamp
│   │   │   ├── tokenizer.rs          # HF `tokenizers` (add_special_tokens=false + UTF-8->char offsets)
│   │   │   ├── schema_cache.rs       # CachedToolCatalog & catalog hashing
│   │   │   ├── hooks.rs              # PipelineHook, PipelineSummaryCollector, stage counters
│   │   │   ├── masks.rs              # TokenIndex, EntryIndex, regexes, R8/R9, stratified pack
│   │   │   ├── decode.rs             # LeanJointDecoder (R4 collapse, conflict DFS, list decode)
│   │   │   ├── cast.rs               # StrictTypeCaster, unflatten_args, SchemaValidator
│   │   │   └── resolver.rs           # End-to-end RustResolver (single_pass & two_step)
│   │   └── tests/                    # Golden fixture parity & unit tests
│   │
│   ├── spancall-server/              # Production HTTP/Unix-socket API & OpenAI gateway
│   │   ├── src/
│   │   │   ├── main.rs               # CLI (--model-dir, --device, --compute-type, --resolve-mode, --policy, --upstream-base-url, --replicas...)
│   │   │   ├── api.rs                # axum routes, JSON DTOs, /metrics, X-SpanCall-Profile
│   │   │   ├── batcher.rs            # Bounded mpsc worker queue, dynamic micro-batching & replica pool
│   │   │   ├── policy.rs             # Gateway PolicyConfig, ToolRule, MCP/x-spancall tool classification
│   │   │   ├── openai.rs             # POST /v1/chat/completions proxy, SSE streaming, X-SpanCall-* headers
│   │   │   └── metrics.rs            # Prometheus counters & latency histograms
│   │   └── tests/gateway_tests.rs    # Gateway routing, SSE & policy integration tests
│   │
│   └── spancall-bench/               # Standalone profiler, parity tap checker, & KV microbenchmarker
│       └── src/main.rs               # --parity-check, --profile-ops, --chrome-trace, --kv-prefix-len
```

---

## 6. HTTP API Specification

### 6.1 Health & Metadata

- **`GET /health`** → `200 OK`
  ```json
  { "status": "ok", "model_loaded": true, "device": "metal", "dtype": "f16" }
  ```
- **`GET /metrics`** → `200 OK` (`text/plain; version=0.0.4`) Prometheus metrics (request/decision counters, latency histograms, `SchemaCache` stats).
- **`GET /v1/info`** → `200 OK`
  ```json
  {
    "backbone_type": "modernbert",
    "backbone_name": "answerdotai/ModernBERT-large",
    "hidden_dim": 1024,
    "head_dim": 256,
    "max_seq_len": 8192,
    "max_span_width": 16,
    "max_cands": 1024,
    "min_joint_margin": 0.02,
    "template_stamp": "1e62a355a351..."
  }
  ```
  *(Note: `max_cands` is loaded verbatim from `resolve_config.json`, defaulting to `LeanResolver`'s `2048` if absent—never hardcoded to `1024`.)*

### 6.2 Stage 1 — Low-Level Neural Forward API (Fast-Track Parity)

Allows Python `LeanResolver` to keep its exact `span_template`, `CandidateMaskBuilder`, `LeanJointDecoder`, and `StrictTypeCaster` while offloading 100% of neural execution to the Rust/Candle server.

- **`POST /v1/forward/step1`** (Tool Selection — $H_1$)
  - **Request:**
    ```json
    {
      "input_ids": [[1, 50280, ...]],
      "attention_mask": [[1, 1, ...]],
      "tool_positions": [[1, 14, 29, 42]],
      "cls_position": [0]
    }
    ```
  - **Response:**
    ```json
    {
      "tool_logits": [[4.12, -1.08, -2.31, -3.45]],
      "enc_ms": 6.2,
      "heads_ms": 0.14
    }
    ```

- **`POST /v1/forward/step2`** (Focused $T=1$ Span Pointer — $H_3$)
  - **Request:**
    ```json
    {
      "input_ids": [[1, 50280, ...]],
      "attention_mask": [[1, 1, ...]],
      "param_positions": [[5, 11, 19]],
      "cand_starts": [[[40, 41, -1], [40, 45, 52], ...]],
      "cand_ends":   [[[40, 43, -1], [42, 46, 52], ...]]
    }
    ```
  - **Response:**
    ```json
    {
      "span_logits": [[[2.14, 8.91, -10000.0], ...]],
      "enc_ms": 4.8,
      "heads_ms": 0.21
    }
    ```
  - **Validation → `400 Bad Request`:** both forward endpoints reject malformed
    batches before touching the model. `validate_shapes` returns `400` for empty
    batches, ragged `input_ids`/`attention_mask`, misaligned anchor batches, or
    out-of-range positions; `/v1/forward/step1` additionally checks
    `cls_position` batch size and index range; `/v1/forward/step2` checks that
    `cand_starts`/`cand_ends` are rectangular per param, that the candidate
    param-count matches `param_positions`, and that every candidate `start`/`end`
    is within `[−1, seq_len)`. A batch longer than `max_seq_len` is also `400`.
    Genuine engine/backend failures return `500` (as opposed to `200`+abstain).

### 6.3 Stage 2 — High-Level Resolve API (Zero-PyTorch Agent Integration)

Mirrors `LeanResolver.try_resolve_candidates` 1-to-1.

- **`POST /v1/resolve`**
  - **Request:**
    ```json
    {
      "utterance": "Book a flight from Hanoi to Da Nang tomorrow",
      "tools": [
        {
          "name": "search_flights",
          "description": "Search available flights",
          "risk_tier": "low",
          "parameters": [
            {"name": "origin", "param_type": "string", "required": true},
            {"name": "destination", "param_type": "string", "required": true},
            {"name": "date", "param_type": "date", "required": true}
          ]
        }
      ],
      "recent_context": [{"key": "user_city", "value": "Hanoi", "source": "recent"}],
      "now": "2026-10-23",
      "options": {
        "max_calls": 1,
        "min_joint_margin": 0.02,
        "collapse_guard": true,
        "prevent_param_collapse": true,
        "skip_step2_if_complex": false,
        "verbose": false,
        "decoder_top_k": 5,
        "list_decode_max_items": 32,
        "list_decode_rel_threshold": 0.25,
        "list_decode_step_ratio": 0.35,
        "joint_search_max_nodes": 50000
      }
    }
    ```
  - **Response** (full `LeanResolveResult` projection; `parameters` and `features` are always included; `verbose` is accepted as a reserved flag):
    ```json
    {
      "hit": true,
      "status": "hit",
      "tool_name": "search_flights",
      "payload": {"origin": "Hanoi", "destination": "Da Nang", "date": "2026-10-24"},
      "payload_partial": {},
      "missing_required": [],
      "missing_optional": [],
      "joint_margin": 0.87,
      "accept_score": 1.0,
      "confidence": 0.96,
      "latency_ms": 10.38,
      "parameters": {
        "origin": {"name": "origin", "value": "Hanoi", "confidence": 0.98, "margin": 0.91, "source_type": "utterance", "char_span": [19, 24], "p_abstain": 0.0}
      },
      "calls": [
        {
          "call_index": 0,
          "tool_name": "search_flights",
          "payload": {"origin": "Hanoi", "destination": "Da Nang", "date": "2026-10-24"},
          "status": "hit",
          "hit": true,
          "confidence": 0.96,
          "joint_margin": 0.87,
          "tool_prob": 0.994,
          "missing_required": []
        }
      ],
      "abstain_reason": null,
      "error_reason": null,
      "features": {
        "resolve_mode": "two_step",
        "tool_scores": {"search_flights": 0.994},
        "pre_ms": 0.11,
        "mask_ms": 0.19,
        "enc_ms": 9.80,
        "heads_ms": 0.18,
        "decode_ms": 0.06,
        "post_ms": 0.04
      }
    }
    ```

  - **Status codes.** Normal model outcomes (`status: "hit"`, `"partial"`, or
    `"abstain"`) return HTTP `200` (note that `error_reason` may also mirror
    `abstain_reason` on `"abstain"`/`"partial"` responses, so clients should
    check `status` or the HTTP status code). Only an infrastructure/engine
    failure (`status: "error"`, or any call entry in `calls` having
    `status: "error"`) is mapped to `503 Service Unavailable`, so clients can
    distinguish "no tool matched" from "the resolver broke".
    `/v1/resolve/batch` returns `503` if **any** result in the batch is an
    error, `400` if `requests` is empty.
  - **Extra telemetry features** (present only when the condition fires):
    `now_fallback: true` when a `now` hint was **supplied** and could not be
    parsed, falling back to `FALLBACK_DATE` (an absent `now` uses
    `FALLBACK_DATE` without setting `now_fallback`); `joint_budget_exhausted: true`
    (also logged as a warning) when the best-first joint search hit
    `joint_search_max_nodes` before proving the k-th best assignment, meaning
    `joint_margin` is a **lower bound** (and collapses to `0.0` when fewer than
    2 complete assignments were found, which triggers `min_joint_margin` gating
    when configured).
- **`POST /v1/resolve/batch`** — accepts `{"requests": [...]}` and returns `{"results": [...]}` for high-throughput evaluation (`ToolCallEvaluator`) and multi-agent fan-out.

### 6.4 OpenAI-Compatible Gateway (`POST /v1/chat/completions`)

When launched with `--upstream-base-url` (or `--policy spancall_only`), `spancall-server` acts as a drop-in OpenAI proxy implementing the shared Layer 1–2 routing policies (`router_schema`, `hybrid_fill_schema`, `router`, `hybrid_fill`, `spancall_only`, `llm_only`, `shadow`), supporting SSE streaming and fail-open timeouts (`--spancall-timeout-ms`, default `250`).

- **Per-request override headers:** `x-spancall-policy`, `x-spancall-resolve-mode` (`single_pass` | `two_step`), `x-spancall-now`, `x-spancall-timeout-ms`, `x-spancall-profile` (returns stage timing breakdown).
- **Response provenance headers:** `x-spancall-source`, `x-spancall-decision`, `x-spancall-latency-ms`, `x-spancall-joint-margin`, `x-spancall-abstain-reason`.

### 6.5 Server-Side Execution & Short-Circuit Rules

To preserve 100% behavioral parity with [`spancall/lean/resolver.py`](../spancall/lean/resolver.py):

1. **H1 scores `<|tool|>` anchors only (never `<|none|>`):** Matches `_tool_scores()`, which gathers only `bridge_text` entries with `e.tool != None`. Abstention happens via `min_joint_margin`, `min_confidence`/`min_posterior`, `missing_required`, or virtual routing tools (`reply_to_user`, `delegate_to_llm`).
2. **$T = 1$ input (`len(tools) == 1`):** Matches `try_resolve_candidates()` lines 698–708—skip Step 1 entirely and run the single `try_resolve()` pass directly. When `len(tools) > 1`, **always** re-render Step 2 with `context_schemas=[winner]` and re-encode (never reuse Step-1 `H`, which would diverge from the Python two-step render).
3. **0-parameter tool (e.g. virtual routing tools `reply_to_user`, `delegate_to_llm`):** Return `hit: true, payload: {}` directly after Step 1.
4. **Opt-in `skip_step2_if_complex: true` (non-parity router optimization, default `false`):** Intended only for `Router+Schema` deployments where complex (`array`/`object`) tools are always delegated to the LLM. Must remain `false` in parity/eval mode because Python `LeanResolver` resolves `array`/`object` params via `list_decode` + `unflatten_args`.
5. **Batched Step-2 for multi-call (`max_calls > 1`):** all admitted calls are prepared up front (`prepare_focused`), length-sorted, and packed into length buckets whose `rows × padded_len` stays under `max_tokens_per_batch`. Each bucket runs exactly **one** backbone forward, right-padded with `pad_token_id` (`mask = 0`, row-local positions), then per-row pointer heads run on the ragged `[K, C]` candidate matrices. This mirrors Python's `_prep_step2_item` + `_run_encoded_batches` while amortising `enc_ms`/`heads_ms` across the batch (`enc_ms = forward_ms / B`) — the per-call timing in `features` is therefore a *share*, not a wall-clock cost.

---

## 7. Python SDK & Agent Integration (`spancall/runtime.py`, `spancall/infer/remote.py`)

### Layer 0 SDK (`SpanCallEngine.from_remote`) & `wrap_openai`
Recommended zero-PyTorch integration using [`SpanCallEngine`](../spancall/runtime.py) and [`wrap_openai`](../spancall/sdk/openai_wrapper.py):

```python
from openai import OpenAI
from spancall import PolicyConfig, SpanCallEngine, wrap_openai

engine = SpanCallEngine.from_remote("http://127.0.0.1:8080", resolve_mode="single_pass")
client = wrap_openai(OpenAI(), engine=engine, policy=PolicyConfig(mode="router_schema"))
```

### Stage 1 Client (`RemoteModelClient`)
Wraps `/v1/forward/step1` and `/v1/forward/step2` behind a minimal interface consumed by `LeanResolver` so you can benchmark Candle neural forwards while keeping Python pre/post logic.

### Stage 2 Client (`RemoteResolver(BaseResolver)`)
A pure-Python, zero-PyTorch drop-in replacement for `LeanResolver`. Implements `try_resolve`, `try_resolve_candidates`, and `resolve_candidates_batch` (calling `/v1/resolve` and `/v1/resolve/batch`), and exposes `supports_context_schemas = True` / `supports_candidate_parity = True` so `ToolCallEvaluator` works unchanged:

```python
from spancall.infer.remote import RemoteResolver
from spancall.agent.router import ToolCallRouter, RouterMode
from spancall.agent.backends.openai_api import OpenAIAPIBackend
from spancall.agent.loop import ReActAgentLoop

resolver = RemoteResolver(
    base_url="http://127.0.0.1:8080",   # or unix_socket="/tmp/spancall.sock"
    timeout_s=5.0,
)
router = ToolCallRouter(
    resolver=resolver,
    llm_backend=OpenAIAPIBackend(model="gpt-4o-mini"),
    mode=RouterMode.ROUTER_SCHEMA,
)
agent = ReActAgentLoop(router=router, tools=my_tools)
```

Works identically with `SpanCallLLM`:
```python
from spancall import SpanCallLLM
from spancall.infer.remote import RemoteResolver

caller = SpanCallLLM(
    resolver=RemoteResolver("http://127.0.0.1:8080"),
    policy="hybrid_fill_schema",
    model="gpt-4o-mini",
)
```

---

## 8. Parity Verification & Benchmarking Plan

Because SpanCall's accuracy is sensitive to R8 character→token snapping, template stamp integrity, and the `min_joint_margin = 0.02` gate, every stage is gated by automated parity tests. See [rust_python_parity_walkthrough.md](./rust_python_parity_walkthrough.md) for the step-by-step verification guide, [`scripts/compare_rust_python.py`](../scripts/compare_rust_python.py) for the live Python-vs-Rust comparison CLI, and [`notebooks/spancall_rust_python_parity.ipynb`](../notebooks/spancall_rust_python_parity.ipynb) for the interactive notebook.

### 8.1 Golden Fixture Suite (`scripts/export_parity_fixtures.py`)
Sample 200 diverse rows from `data/eval_v3_3/fair_eval_combined.jsonl` (covering Normal, Complex, `A_clean`, `A_adv`, enums, dates, recent context, flattened nested objects, and multi-call) and record:
- Raw request JSON (`utterance`, `tools`, `recent_context`, `now`)
- Rendered text + SHA256 `template_stamp`
- `input_ids`, `attention_mask`, `offset_mapping`
- Candidate spans (`starts`, `ends`, `region`, `canon_value`)
- PyTorch `H1` `tool_logits` and `H3` `span_logits`
- Final `LeanResolveResult` (`hit`, `tool_name`, `payload`, `joint_margin`, `confidence`)

### 8.2 Acceptance Gates

| Check | Stage | Gate |
| --- | --- | --- |
| Template render & SHA256 stamp | Stage 2 | **100% byte-identical** to Python `build_input_multi` |
| Token IDs & `offset_mapping` | Stage 2 | **100% exact match** (`tokenizers` crate == `AutoTokenizer`) |
| Candidate spans (`masks.rs`) | Stage 2 | **100% exact set match** on all 200 golden fixtures |
| Neural logits (`H1` & `H3`) | Stage 1 | `max_abs_diff < 1e-3` (F32) / `< 1e-2` (BF16/F16) |
| Tier 1 Fair Eval (`n = 3,470`) | Stage 1 & 2 | `exact_F` & `param_F1` within **±0.1 pp** of PyTorch reference |
| End-to-end agent (`eval_tau_bench.py`) | Stage 2 | Identical task pass rate via `RemoteResolver` |

### 8.3 Benchmark Matrix
Measure single-request (p50/p95) and batched throughput across sequence lengths `1K / 4K / 8K / 16K / 32K`:
- PyTorch eager/SDPA/FA2 baseline (A100, M-series MPS, CPU)
- Candle `ModernBERT-large` (CUDA+FA2 `bf16`, Metal `f16`, CPU `Q8_0`)
- Candle `UltraBERT-380M` (CUDA+FA2 `bf16`, Metal `f16`, CPU `Q8_0`)

---

## 9. Phased Implementation Roadmap

### Phase 1A — Export & ModernBERT Candle Engine (Stage 1)
- [x] Implement `export_candle_bundle(...)` in [`spancall/infer/export.py`](../spancall/infer/export.py) (`model.safetensors` with mandatory normalized `backbone.*` prefix, synced `config.json`, `tokenizer.json`, `resolve_config.json` reading actual `max_cands`).
- [x] Add `scripts/export_parity_fixtures.py` to generate golden PyTorch test fixtures and assert exact `state_dict` key set, `max_cands`, and head parameter count (~3.1M at $d=1024, d_h=256$).
- [x] Scaffold `rust/` Cargo workspace + `crates/spancall-model` with `ModernBertEncoder`, `ToolHead`, and `LeanPointerHead` (F32 heads + Metal `.contiguous()` guard).
- [x] Pass numerical parity tests (`max_abs_diff < 1e-3` in F32) against real checkpoint fixtures (`SPANCALL_PARITY_DIR`).

### Phase 1B — UltraBERT-380M Candle Encoder
- [x] Inspect live `dmis-lab/UltraBERT-380M` `config.json` & remote modeling code to lock exact hyperparameters (RoPE $\theta$, RMSNorm $\epsilon$, SwiGLU bias/gating, local/global attention window schedule).
- [x] Implement `crates/spancall-model/src/ultrabert.rs` (tiled/windowed SDPA implemented; `candle-flash-attn` optional feature supported).
- [x] Pass numerical parity tests across ModernBERT and UltraBERT bundles.

### Phase 1C — `spancall-server` (Stage 1 API) + Python Client
- [x] Build `crates/spancall-server` (`axum` + dedicated Candle worker thread + `/health`, `/v1/info`, `/v1/forward/step1`, `/v1/forward/step2`).
- [x] Add `spancall/infer/remote.py` with `RemoteModelClient` and verify `LeanResolver` + `ToolCallRouter` end-to-end.

### Phase 2 — Pure Rust Pipeline (`spancall-pipeline`) & `/v1/resolve`
- [x] Port `span_template/` (`sanitize.rs`, `template.rs`) + `tokenizers` wrapper.
- [x] Port `CandidateMaskBuilder` (`masks.rs`), `LeanJointDecoder` (`decode.rs`), and `StrictTypeCaster` + `SchemaValidator` (`cast.rs`).
- [x] Add `POST /v1/resolve` and `POST /v1/resolve/batch` with Step-2 short-circuits, `single_pass` mode, `SchemaCache`, and length-bucketed Step-2 batching.
- [x] Add `RemoteResolver(BaseResolver)` in `spancall/infer/remote.py` and `SpanCallEngine.from_remote` in `spancall/runtime.py`.
- [x] Run full `eval_v4` + `compare_rust_python.py` parity verification against a live `spancall-server` (`100.0%` agreement on Metal FP16 vs CT2 CPU FP32).

### Phase 3 — Quantization, OpenAI Gateway & Production Hardening
- [x] Add per-channel INT8 quantization (`quant.rs`, `cuda_int8.rs`, `spancall/infer/export.py --backbone-dtype int8 --fp16-layers`, keeping F32 heads).
- [x] Add Prometheus `/metrics`, dynamic micro-batching (`batcher.rs`), multi-replica worker pool, `POST /v1/chat/completions` OpenAI gateway (`openai.rs`, `policy.rs`), and `spancall-bench` profiler (`--parity-check`, `--profile-ops`, `--chrome-trace`, `--kv-prefix-len`).
- [x] Add ModernBERT `PrefixKvPool` (`kv_cache.rs`) achieving `2.80×–5.11×` suffix speedup on Apple Metal FP16.
- [ ] Add GGUF `Q8_0` / `Q4_K_M` export, `UltraBERT-380M` `PrefixKvPool` support, and CUDA/CPU Dockerfiles.

---

## 10. Audit Findings (2026-12-03)

Findings from a code-level audit of this spec against the implementation
(`spancall/model/heads.py`, `spancall/lean/model.py`, `spancall/lean/resolver.py`,
`spancall/hub.py`, `span_template/`).

### Verified correct

1. **Tensor key table (§3)** — every entry matches the real modules: `mlp.0/2`
   (Sequential indices 0/2 in `ToolHead`), `query_norm` LayerNorm `[d]`,
   `query/start/end_proj` `[d_h, d]`, and `width_bias` as
   `nn.Embedding(W_max + 1, 1)` → `[W_max + 1, 1]`.
2. **F32 heads invariant** — `hub.py` keeps heads in fp32 and casts `H` before
   scoring; the Metal `.contiguous()` + cast guidance matches `_encode()`.
3. **Padded-candidate semantics** — `-1` padding with invalid logits set to
   `-1e4` exactly matches `LeanPointerHead.score_candidates()`.
4. **`RemoteResolver` drop-in claim** — `router.py` only calls
   `try_resolve_candidates(cand_tools, utterance, recent_context=...)`, so a
   `BaseResolver` subclass works unchanged.
5. **Marker tokens & vocab sync** — the 15-token `SPECIAL_MARKER_TOKENS` list and
   `config.json["vocab_size"]` sync match `SPECIAL_MARKER_TOKENS` and
   `add_marker_tokens`.
6. **Phase ordering and parity gates** — export-bundle-first ordering is right
   (`spancall/infer/export.py` was an ABC stub at initial audit time and is now
   implemented).

### Issues to resolve before implementation

| # | Severity | Issue |
| --- | --- | --- |
| 1 | **High** | `<|none|>` is never scored by H1 in this codebase: `_tool_scores()` only gathers `bridge_text` entries with `e.tool != None`, while `<|none|>` parses as a `param_anchor` with `tool=None` and is excluded. Short-circuit §6.4 #1 ("`<|none|>` wins Step 1") implements a path that does not exist in the Python reference. Resolve the discrepancy (doc or code) before Phase 1C. |
| 2 | **High** | Short-circuit §6.4 #4 breaks two-step parity: Python `two_step` re-renders with `context_schemas=[schema_i]` and re-encodes, so the step-2 render differs from step-1 even at T=1. Reusing step-1 hidden states produces a different `H` than the reference and would fail parity gate §8.2. Only safe when `len(candidate_schemas) == 1`, which Python skips step-1 for entirely. |
| 3 | **Medium** | `skip_step2_if_complex` is a router-mode behavior, not a resolver behavior. Python `LeanResolver` handles `array`/`object` params via `list_decode` + `unflatten_args`; short-circuiting changes results vs the reference. Must be an opt-in flag documented as behavior-changing, excluded from parity mode. |
| 4 | **Medium** | "<2M head parameters" is wrong: ToolHead alone is `2d² + 2d + 1 ≈ 2.1M` at d=1024; PointerHead adds `3·(1024·256) + LN + width_bias ≈ 0.8M`. Total ≈ **3.1M**. |
| 5 | **Low** | `max_cands` default mismatch: §6.1 says 1024, but `LeanResolver.__init__` defaults to **2048** (hub.py reads 1024 only if set in `resolve_config.json`). Export must read the actual value, not assume 1024. |
| 6 | **Low** | `backbone.backbone.*` prefix unverified — depends on HF wrapper attribute names inside `SpanCallTransformerEncoder`. §4.1's "prefer stripping to `backbone.*`" should be made mandatory, with the exact prefix asserted in `export_parity_fixtures.py`. |
| 7 | **Low** | Stage-2 response DTO omits fields the eval depends on: `tool_scores`, `parameters`, `features` (T1 parity telemetry, `abstain_reason` vs `error_reason`), `payload_partial`, `missing_optional`. `ToolCallEvaluator` parity (±0.1 pp gate) requires these; add them or a `verbose` mode. |

### Required revisions to this spec (Resolved 2026-12-03)

1. **Phase 1A:** added mandatory `backbone.*` prefix normalization + fixture assertions for exact `state_dict` key set, `max_cands`, and ~3.1M head parameter count (§1, §3, §4.1, §6.1, §9 — fixes #4, #5, #6).
1a. **Engine hardening pass (all resolved, tested):** bounded FIFO-evicted local mask cache (`MAX_LOCAL_MASK_CACHE_ENTRIES = 16`) keyed by `seq_len` in `ModernBertEncoder`; batched Step-2 across admitted calls via `forward_step2_ragged` bounded by `max_tokens_per_batch` (§3, §6.2, §6.4); request-shape validation (including uniform candidate width `C`) returning `400` at the HTTP boundary and `503` for engine errors (including multi-call Step-2 errors) (§6.2, §6.3); best-first k-best joint search with `log_p` clamped to `<= 0` and exact `k`-th-best tie draining, plus a `joint_budget_exhausted` signal (`joint_search_max_nodes` in `ResolveOptions`); binary-search legend alignment (`align_legend_offsets`) preserving original indices across zero-length tokens in `tokenize_legend`; `now_fallback` signal when a supplied `now` fails to parse; `checked_mul` for integer magnitude multipliers (overflow → abstain, not wrap); prefix-sum + `Vec::split_off` context truncation; cached `norm_char_index` on `SpanTemplateOutput` + arithmetic byte-cursor anchoring in `ctx_meta` parsing; decoder/search constants hoisted into `ResolveOptions` (`decoder_top_k`, `list_decode_max_items`, `list_decode_rel_threshold`, `list_decode_step_ratio`, `joint_search_max_nodes`) and batch/pad constants into `ResolveConfig` (`pad_token_id`, `max_tokens_per_batch`) with serde defaults and synced to `export.py` / `remote.py`; unit-test coverage for template/cast/decode/tokenizer/schema/context plus a `[skipped]` notice when parity fixtures are absent (visible with `cargo test -- --nocapture`).
2. **Phase 1C/Phase 2:** removed the non-existent `<|none|>` short-circuit, aligned $T=1$ behavior with `try_resolve_candidates()` (skip Step 1 at $T=1$; always re-render & re-encode Step 2 when $T>1$), and marked `skip_step2_if_complex` as opt-in / excluded from parity mode (§6.4 — fixes #1, #2, #3).
3. **Phase 2:** extended `/v1/resolve` response DTO with full `LeanResolveResult` fields (`abstain_reason`, `tool_scores`, `parameters`, `missing_optional`, `features`, plus `verbose` flag) for `ToolCallEvaluator` parity (§6.3 — fixes #7).
4. **Phase 1B:** updated §4.2 and §9 to require verifying UltraBERT hyperparameters directly from `dmis-lab/UltraBERT-380M`'s live `config.json` and modeling code before coding.

Overall: the architecture (bundle format, crate layout, parity-first gating,
hardware matrix) is sound and consistent with the codebase; all defects are
localized to the server-side short-circuit and DTO details, which the ±0.1 pp
parity gate would otherwise catch late.
