# KV Caching & Prefix Reuse Design for SpanCall

> Status: Implemented for ModernBERT (Rust Runtime + v4.1 Prefix-Causal Finetuning)  
> Scope: `spancall-model` (`ModernBertEncoder`, `PrefixKvCache`, `PrefixKvPool`), `spancall-pipeline` (`SchemaCache`, `RustResolver`), and `spancall/v4_1/` continual training  
> Related docs: [v4_1_kv_cache_training.md](./v4_1_kv_cache_training.md), [agentic_interface_design.md](./agentic_interface_design.md), [architecture.md](./architecture.md), [deployment_candle.md](./deployment_candle.md)

> [!NOTE]
> **Implementation Update (2026-12-11):**
> - **Option A (`single_pass`):** Implemented in `RustResolver` (`spancall-pipeline`), `SpanCallEngine` (`spancall/runtime.py`), and `spancall-server` (`--resolve-mode single_pass`).
> - **Option B (`PrefixKvCache` / `PrefixKvPool` + `v4.1`):** Implemented for `ModernBERT-large` in [`rust/crates/spancall-model/src/kv_cache.rs`](../rust/crates/spancall-model/src/kv_cache.rs), [`modernbert.rs`](../rust/crates/spancall-model/src/modernbert.rs), [`engine.rs`](../rust/crates/spancall-model/src/engine.rs) (2 GiB LRU pool), and [`spancall/v4_1/`](../spancall/v4_1/) (`template_mode="prefix_causal"`). Measured Apple Metal FP16 speedups (`S=128`): **2.80×** (`P=512`), **3.84×** (`P=1024`), and **5.11×** (`P=2048`, `1187.7 -> 232.5 ms`). See [v4_1_kv_cache_training.md](./v4_1_kv_cache_training.md) for full details and Colab pilot workflow. `UltraBERT-380M` KV caching remains future work.

---

## 1. Motivation & Baseline Latency

On Apple Silicon (`rust_metal_fp16`, ModernBERT-large 28 layers, `hidden_size = 1024`, 16 heads) evaluated over 20 deterministic samples from `data/eval_v4/` (`seed = 42`), end-to-end latency is:

| Backend | `exact_F` | Agr vs CT2 CPU FP32 | Mean (ms) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ct2_cpu_fp32` | 71.4% | 100.0% | 476.6 | 513.9 | 826.3 |
| `ct2_mps_fp16` | 71.4% | 100.0% | 305.4 | 316.3 | 535.7 |
| **`rust_metal_fp16` (default on macOS)** | **71.4%** | **100.0%** | **268.3** | **297.1** | **373.4** |

Profiling `sample 0` (`X-SpanCall-Profile: ops`) shows where that `~268–343 ms` goes:

- **Step 1 (`seq_len = 382`):** `176.3 ms`
- **Step 2 (`seq_len = 334`):** `164.5 ms`
- **CPU pipeline overhead** (`template_render`, `tokenize`, `mask_build`, `dfs_decode`, `cast_validate`): **`< 1.8 ms`** total (`< 0.6%`)

Over **99% of inference latency** sits inside two sequential 28-layer backbone passes over largely identical schema tokens. Adding prefix reuse / KV caching targets two concrete regimes:

1. **Zero-retrain latency reduction:** cutting two backbone passes to one (`~268 ms -> ~135–150 ms`) when schemas fit in one sequence.
2. **Large-catalog & multi-turn prefix caching:** avoiding re-encoding 1k–4k static tool-schema and conversation-history tokens on every request (`~5–10x` reduction in active token FLOPs).

---

## 2. Why Standard Causal KV Caching Does Not Work Directly

Unlike decoder-only LLMs, `ModernBertEncoder` and `UltraBertEncoder` cannot reuse K/V prefix tensors verbatim without changing the attention pattern or template:

```
Standard SpanCall Sequence (Bidirectional):
  [CLS] [TOOLS & PARAMS: [TOOL]_1 ... [PARAM]_k]  [RECENT_CTX]  [UTTERANCE]  [SEP]
    ^       |              |                                         |
    |       +--- reads --->+ <------------ bidirectional ------------+
    +--- ToolHead / PointerHead read out from [TOOL]_i and [PARAM]_j inside the prefix
```

1. **Bidirectional Layer Coupling (`layers 0..27`):**
   - `ModernBertEncoder` runs global bidirectional attention every `global_attn_every_n_layers` (default `3`) and `±64` sliding-window bidirectional attention (`local_attention = 128`) on the remaining layers ([modernbert.rs](../rust/crates/spancall-model/src/modernbert.rs)).
   - Because prefix tokens attend to suffix tokens starting at layer 0, changing a single word in `UTTERANCE` changes the hidden states (and therefore the K and V projections) of every schema token in layers `1..27`.
2. **Readout Markers Live Inside the Schema Prefix:**
   - `ToolHead` pools hidden states at `tool_positions` (`[TOOL]` markers), and `PointerHead` pools hidden states at `param_positions` (`[PARAM]` markers).
   - If schema prefix tokens are frozen with a one-way mask (so prefix never attends to utterance), `[TOOL]` and `[PARAM]` markers inside the prefix would never see the user utterance, breaking both tool selection and span extraction.
3. **Layer-0-Only Exact Caching Is Negligible:**
   - Only Layer 0's `K` and `V` projections over prefix tokens are strictly invariant to the suffix (`1 / 28` layers' projection cost ≈ `~1.5%` of total compute), which does not justify the memory or copy overhead.

---

## 3. Three Practical Paths to KV-Cache-Style Speedups

### Option A: Single-Pass Step 1 + Step 2 Fusion (Zero Retrain, Immediate ~2x)

In `two_step` resolution (`resolve_config.resolve_mode`), Step 1 encodes all candidate tools to pick a winner, and Step 2 re-encodes the winning tool with `[PARAM]` markers and runs `PointerHead`. When a request has a modest toolset (e.g. `<= 8–10` tools or total packed length `<= max_seq_len / 2`), packing `[TOOL]` and `[PARAM]` markers together lets one backbone forward serve both heads.

| Aspect | Current `two_step` | Single-Pass (`single_pass`) |
| --- | --- | --- |
| Backbone forwards per call | 2 (28 layers x 2) | 1 (28 layers x 1) |
| Model retraining required | No | No (assuming joint Step-1/Step-2 markers match training) / minor calibration |
| Expected Metal FP16 latency | `268 ms` mean | **`~135–150 ms` mean** |
| Max toolset before truncation | High (Step 1 omits param specs if needed) | Bounded by packed token budget (`max_seq_len`) |

This complements prefix KV caching and captures the first `~2x` speedup immediately for small-to-medium schemas.

---

### Option B: Prefix-Causal KV Cache (Finetuned Template + Attention Mask)

To achieve true **O(N_suffix)** inference over large static tool catalogs (e.g., 20–100 tools, `1k–4k` schema tokens) or persistent multi-turn agent sessions:

#### B.1 Template Reordering (Suffix-Side Readout Markers)

Separate invariant context from per-turn query and readout markers:

```text
Block 0 (Static, Cached per toolset):   [TOOLS_DESC_0] ... [TOOLS_DESC_M]  (definitions, param schemas, enums)
Block 1 (Session, Append-Only KV):     [RECENT_CTX_TURN_0] ... [RECENT_CTX_TURN_t]
Block 2 (Active Suffix, Uncached):     [UTTERANCE] [READOUT_TOOL_0 ... READOUT_TOOL_M] [READOUT_PARAM_0 ... READOUT_PARAM_K]
```

Moving `[TOOL]` and `[PARAM]` readout markers into **Block 2** ensures every readout marker still attends bidirectionally to both `UTTERANCE` and the cached `TOOLS_DESC` / `RECENT_CTX` blocks.

#### B.2 Prefix-Causal Attention Mask & Sliding-Window Rule

```
                  Key / Value Blocks
                  Block 0 (Tools)   Block 1 (Context)   Block 2 (Utt + Readouts)
Query  Block 0  [  Bidirectional  |      Masked       |         Masked           ]
Blocks Block 1  [     Visible     |   Bidirectional   |         Masked           ]
       Block 2  [     Visible     |      Visible      |      Bidirectional       ]
```

**Critical ModernBERT detail (Global vs. Local Layers):**
- On **global layers** (`layer_id % global_attn_every_n_layers == 0`), Block 2 queries attend to **all** keys in Block 0, Block 1, and Block 2 (`(seq_suffix, seq_total)` mask).
- On **local sliding-window layers** (`local_attention = 128`, radius `64`), a naive `±64` positional band mask would cut off Block 2 readout markers from Block 0 tool schemas once `seq_prefix > 64`.
- Two clean ways to preserve long-range schema-to-marker flow:
  1. **Rely on global layers for cross-block attention** (layers `0, 3, 6, ..., 27` — 10 of 28 layers already see the full prefix; local layers attend within `±64` inside each block) — easiest to keep identical FLOPs on local layers.
  2. **Cross-block prefix visibility on selected top local layers** (e.g., upper half `layers >= 14` attend globally to Block 0 `[TOOL]` / `[PARAM]` anchor tokens while keeping `±64` within Block 2).
- Start with **(1)** for training simplicity and escalate to **(2)** only if eval shows accuracy loss on large schemas.

#### B.3 RoPE Position Offsets & Non-Contiguous Contiguity Guards

- `ModernBertEncoder` uses two `RotaryEmbedding` instances (global `theta` and local `theta`, cached up to `max_position_embeddings`).
- For a cached prefix of length `P` and suffix of length `S`:
  - **Prefix prefill:** slice `(cos[0..P], sin[0..P])`, cache **post-RoPE** `K_prefix` (`(1, n_heads, P, head_dim)`) and `V_prefix` (`(1, n_heads, P, head_dim)`) per layer.
  - **Suffix forward:** slice `(cos[P..P+S], sin[P..P+S])`, project `Q_suffix, K_suffix, V_suffix`, apply RoPE only to `(Q_suffix, K_suffix)`, then concatenate along sequence dim (`dim = 2`):
    `K_total = Tensor::cat(&[&k_prefix, &k_suffix], 2)` and `V_total = Tensor::cat(&[&v_prefix, &v_suffix], 2)`.
  - Ensure contiguous layout via `ensure_contiguous` before Metal `sdpa` / `matmul` (preserving the existing Metal `candle#3138` contiguity safety invariant).
- **Important nuance with dynamic context:** If `Block 1` (`recent_context`) changes between requests while `Block 0` (`tools`) stays fixed, Block 0's post-RoPE K/V remains valid **as long as `Block 0` always sits at positions `0..P_tools`** and `Block 1 + Block 2` start at `P_tools`. Changing tools invalidates the cache entry by `schema_digest`.

#### B.4 Memory Footprint (ModernBERT-large)

For `ModernBERT-large` (`28` layers, `hidden_size = 1024`, `16` heads × `64` head_dim = `1024` KV elements/token/tensor):

- **Per token per layer (`K + V`):** `2 × 1024 × sizeof(dtype)`
  - FP16 / BF16: `2 × 1024 × 2 B = 4 KiB / token / layer`
  - FP32: `8 KiB / token / layer`
- **All 28 layers combined:**
  - **FP16 (macOS Metal default):** `28 × 4 KiB = 112 KiB / token` → **`~112 MB` per `1,000` prefix tokens** (`~448 MB` for `4,000` tokens).
  - **FP32:** `224 KiB / token` → **`~224 MB` per `1,000` prefix tokens**.

Because `SchemaCache` typically holds a handful of active agent/tool catalogs (e.g., 4–16 active workflows), storing `PrefixKvCache` inside an **explicit byte-budgeted LRU** (e.g., `2 GB` default cap on Apple Silicon unified memory, ~18,000 cached prefix tokens) is compact and safe.

#### B.5 Rust Engine Architecture

```mermaid
flowchart LR
    Req["Resolve Request (tools, ctx, utt)"] --> SC["SchemaCache (schema_digest, dtype)"]
    SC -->|"KV Hit (prefix P)"| S2["ModernBertEncoder::forward_with_prefix_kv(suffix, kv)"]
    SC -->|"KV Miss"| S1["ModernBertEncoder::forward_prefix(prefix) -> PrefixKvCache"]
    S1 --> SC
    S1 --> S2
    S2 --> Heads["ToolHead + LeanPointerHead"]
```

Planned additions across existing crates:

1. **`spancall-model` (`kv_cache.rs` + `modernbert.rs` / `engine.rs`):**
   - `pub struct LayerKv { pub k: Tensor, pub v: Tensor }` (post-RoPE `(1, n_heads, prefix_len, head_dim)`).
   - `pub struct PrefixKvCache { pub prefix_len: usize, pub dtype: DType, pub device_id: String, pub layers: Vec<LayerKv>, pub bytes: usize }`.
   - `ModernBertEncoder::forward_prefix_with_hook(...) -> Result<(Tensor, PrefixKvCache)>`
   - `ModernBertEncoder::forward_suffix_with_kv_hook(..., prefix_kv: &PrefixKvCache, hook: &mut H) -> Result<Tensor>`
   - Dispatch through `BackboneEncoder` ([engine.rs](../rust/crates/spancall-model/src/engine.rs)) and add `OpKind` / `PipelineHook` counters (`kv_cache_hit`, `prefix_len`, `suffix_len`, `kv_bytes_reused`).
2. **`spancall-pipeline` (`schema_cache.rs` + `resolver.rs`):**
   - Extend `CachedToolCatalog` in [schema_cache.rs](../rust/crates/spancall-pipeline/src/schema_cache.rs) (keyed by `(hash_tool_catalog(tools), dtype, model_stamp)`) with an optional `Arc<PrefixKvCache>` and byte-budget eviction alongside entry count capacity.
   - Support two-tier reuse:
     - **Tier 1 (Tool Catalog Prefix):** `Block 0` KV cached in `SchemaCache`.
     - **Tier 2 (Session Context KV, optional):** keyed by `(schema_digest, recent_context_prefix_hash)` for multi-turn ReAct loops where `recent_context` is append-only.
3. **`spancall-server` (`/metrics` & `X-SpanCall-Profile`):**
   - Expose `spancall_kv_cache_hits_total`, `spancall_kv_cache_misses_total`, `spancall_kv_cache_bytes`, and report `kv_hit` + `prefix_tokens` / `suffix_tokens` in profiled responses.

#### B.6 Finetuning & Parity Acceptance Gates

Because Prefix-Causal changes attention visibility relative to full bidirectional pretraining/v4 training:

1. Build `build_input_prefix_causal` in Python (`span_template`) putting readout markers in `Block 2` and exporting the exact same block layout stamp in `resolve_config.json` (e.g. `template_mode: "prefix_causal"`).
2. Train ModernBERT-large 8k on the v4 train split with the block-causal 4D attention mask (`Block 0` self-only, `Block 1` sees `0..1`, `Block 2` sees `0..2`).
3. **Acceptance gates before enabling by default:**
   - Full `eval_v4` (`fair_hermes_eval` + `fair_xlam_eval`) `exact_F` within `<= 0.5%` of bidirectional v4 baseline and `false_hit_A` non-degrading.
   - Numerical parity test: `forward_suffix_with_kv(prefix_kv)` vs uncached full forward with the identical block-causal mask must match within FP16 tolerance (`cos >= 0.9999`, `max_abs <= 1e-3` on logits).

---

### Option C: Dual-Encoder Shortlisting for Large Catalogs (50–500 Tools)

When an agent exposes dozens or hundreds of tools:

1. Pre-compute normalized tool embeddings offline (or lazily in `SchemaCache` on first load).
2. Encode only the short `UTTERANCE` (`~15–40` tokens, `< 10 ms`) or lightweight bi-encoder projection, rank top `K = 3–5` candidate tools in `< 1 ms`, and run full SpanCall resolution on only those `K` tools.
3. Orthogonal to Options A & B — combining **Option C (top-K shortlist)** + **Option A (single-pass)** eliminates the need to pass 2k+ schema tokens altogether for many agent workflows.

---

## 4. Phased Implementation Roadmap

1. **Phase 1 — Single-Pass Fast Path (No Retrain):** ✅ Implemented in `RustResolver` (`--resolve-mode single_pass`), `SpanCallEngine`, and `spancall-server`.
2. **Phase 2 — Prefix-Causal Mask Finetuning Study (`spancall/v4_1/`):** ✅ Implemented (`build_input_prefix_causal`, dual 4D masks with `0.0` prefix drift, Colab pilot notebook `notebooks/spancall_v4_1_modernbert_kv_train.ipynb`); 20% data pilot training & eval in progress.
3. **Phase 3 — `PrefixKvCache` in `spancall-model`:** ✅ `LayerKv`, `PrefixKvCache`, `PrefixKvPool` (2 GiB LRU), `forward_prefix_with_hook`, `forward_suffix_with_kv_hook`, and `spancall-bench --kv-prefix-len` implemented and benchmarked (`2.80×–5.11×` on Metal FP16). Remaining: `SchemaCache` end-to-end wiring in `spancall-server` and `UltraBERT-380M` KV support.
