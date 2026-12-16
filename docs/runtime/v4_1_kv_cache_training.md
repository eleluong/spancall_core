# SpanCall v4.1: KV-Cache-Aware Continual Finetuning (`ModernBERT-large`)

> Status: Implementation & Training Guide  
> Branch Isolation: `exp/v4_1_modernbert_kv_cache` (`main` / `v4` bidirectional path unchanged)  
> Scope: `ModernBERT-large` (28 layers, `hidden_size = 1024`, 16 heads)  
> Related docs: [kv_cache_and_prefix_reuse_design.md](./kv_cache_and_prefix_reuse_design.md), [architecture.md](./architecture.md), [deployment_candle.md](./deployment_candle.md)

---

## 1. Why Split v4 KV Cache (Runtime) from v4.1 (Training)

`v4` (`convoicon/spancall-lean-v4-modernbert-8k`) and `v4.1` share the exact same `ModernBERT-large` weight shapes and head layout (`ToolHead` + `LeanPointerHead`). That separates KV caching into two distinct pieces:

1. **Immediate Runtime Latency Win on `v4` (`PrefixKvCache` + `PrefixKvPool`):**
   - `spancall-model` implements post-RoPE prefix K/V caching (`ModernBertEncoder::forward_prefix_with_hook`, `forward_suffix_with_kv_hook`) and an explicit 2 GiB LRU pool (`SpanCallEngine.kv_pool`, `SpanCallEngine::encode_with_prefix_cache_modernbert`) without modifying the standard bidirectional `forward_with_hook` path.
   - Measured Apple Silicon Metal FP16 speedups (`spancall-bench` on `results/candle_v4_modernbert_8k_fp16`, `S = 128`):
     - `P = 512` (`56.0 MB` KV): `294.23 ms` uncached -> `105.11 ms` cached suffix (**2.80x**, prefill `236.14 ms`; `298.82 -> 114.60 ms` / **2.61x** via `compare_v4_vs_v4_1_rust.py`)
     - `P = 1024` (`112.0 MB` KV): `563.71 ms` uncached -> `146.74 ms` cached suffix (**3.84x**, prefill `484.51 ms`; `578.76 -> 145.50 ms` / **3.98x** via `compare_v4_vs_v4_1_rust.py`)
     - `P = 2048` (`224.0 MB` KV): `1187.70 ms` uncached -> `232.46 ms` cached suffix (**5.11x**, prefill `1082.72 ms`)

2. **Why `v4.1` KV-Cache-Aware Finetuning Is Required for Accuracy:**
   - Standard `v4` weights were trained under **full bidirectional attention** with `<|tool|>` and `<|param|>` readout anchors embedded directly inside the schema prefix.
   - Prefix KV caching freezes the tool-schema prefix from attending to the user utterance (`prefix-causal` mask) and places `<|tool|>` / `<|param|>` readout anchors in the **suffix** (`template_mode = "prefix_causal"`).
   - Running unmodified `v4` weights zero-shot under prefix-causal masking captures the full Rust latency speedup immediately, **but degrades H1 tool / H3 span accuracy** until continual finetuning adapts attention projections to one-way prefix visibility and suffix readout anchors.

---

## 2. Implementation Architecture & Isolation Map

All `v4` training and inference code (`span_template/`, `spancall/model/encoder.py`, `spancall/lean/`) remains untouched. `v4.1` additions live solely in dedicated modules:

### Rust Engine (`rust/crates/spancall-model`, `spancall-bench`)
- [`rust/crates/spancall-model/src/kv_cache.rs`](../rust/crates/spancall-model/src/kv_cache.rs):
  - `LayerKv`, `PrefixKvCache` (stores per-layer post-RoPE `k`/`v` plus `h_prefix`), `PrefixKvPool` (LRU keyed by `(schema_digest, DType)`), and rectangular/block-causal attention mask helpers (`build_rectangular_local_mask`, `build_block_causal_global_mask`, `build_block_causal_local_mask`).
- [`rust/crates/spancall-model/src/modernbert.rs`](../rust/crates/spancall-model/src/modernbert.rs):
  - Opt-in `ModernBertEncoder::{forward_prefix_with_hook, forward_suffix_with_kv_hook, forward_block_causal_with_hook}` alongside unmodified `forward_with_hook`.
- [`rust/crates/spancall-model/src/engine.rs`](../rust/crates/spancall-model/src/engine.rs):
  - `SpanCallEngine.kv_pool` (`DEFAULT_KV_POOL_BYTES = 2 GiB`) and `SpanCallEngine::{encode_prefix_modernbert, encode_suffix_with_kv_modernbert, encode_block_causal_modernbert, encode_with_prefix_cache_modernbert}`.
- [`rust/crates/spancall-model/src/config.rs`](../rust/crates/spancall-model/src/config.rs):
  - `ResolveConfig.template_mode: Option<String>` (`"prefix_causal"` for v4.1 bundles).
- [`rust/crates/spancall-bench/src/main.rs`](../rust/crates/spancall-bench/src/main.rs):
  - `--kv-prefix-len` and `--kv-suffix-len` microbenchmark flags.

### Python Training Package (`spancall/v4_1/`)
- [`spancall/v4_1/template_prefix_causal.py`](../spancall/v4_1/template_prefix_causal.py):
  - `build_input_prefix_causal` / `parse_prefix_causal` (`PrefixCausalTemplateOutput`):
    - **Prefix (byte-invariant across turns/dates):** `<|cls|>` + tool/parameter descriptions + `<|ctx_meta|>` + `<|ctx_enum|>`.
    - **Suffix (per turn):** `<|ctx_time|>` + sanitized utterance + `<|ctx_recent|>` + `<|tool|>` / `<|param|>` / `<|none|>` readout anchors + `<|eos|>`.
- [`spancall/v4_1/mask.py`](../spancall/v4_1/mask.py):
  - `build_prefix_causal_attention_mask` and `build_prefix_causal_modernbert_masks` emitting dual `{"full_attention": ..., "sliding_attention": ...}` 4D additive masks matching Rust's global + rectangular local masks (`prefix_drift == 0.0`).
- [`spancall/v4_1/encoder.py`](../spancall/v4_1/encoder.py):
  - `ModernBertPrefixCausalEncoder` wrapper passing dual 4D masks to Hugging Face `ModernBertModel`.
- [`spancall/v4_1/tensorize.py`](../spancall/v4_1/tensorize.py):
  - `tensorize_prefix_causal_sample`, `collate_prefix_causal`, `PrefixCausalDataset`.
- [`spancall/v4_1/train.py`](../spancall/v4_1/train.py):
  - `load_v4_for_prefix_causal_finetune`, `prefix_causal_forward_and_loss`, `evaluate_prefix_causal_dev`, `train_v4_1_prefix_causal`.
- [`tests/test_v4_1_prefix_causal.py`](../tests/test_v4_1_prefix_causal.py):
  - Unit tests verifying template invariance, mask causality, suffix-mutation prefix invariance (`0.0` drift), and end-to-end continual-finetuning backward pass.

---

## 3. 20% Data Pilot Training & Post-Training Comparison (Colab)

The Colab notebook is generated from [`scripts/build_v4_1_modernbert_kv_train_notebook.py`](../scripts/build_v4_1_modernbert_kv_train_notebook.py) into [`notebooks/spancall_v4_1_modernbert_kv_train.ipynb`](../notebooks/spancall_v4_1_modernbert_kv_train.ipynb).

### Default Pilot Hyperparameters
- **Init checkpoint:** `convoicon/spancall-lean-v4-modernbert-8k` (`v4`)
- **Dataset:** `convoicon/spancall` (`config="v4"`), `DATA_SOURCES = ["hermes", "xlam"]`
- **Data fraction:** `DATA_FRACTION = 0.20` (`SEED = 42`)
- **Sequence & span config:** `MAX_SEQ_LEN = 8192`, `MAX_SPAN_WIDTH = 16`, `MAX_CANDS = 1024`, `PACK_TOOLS = 4`, `CONTEXT_BUDGET = 4096`
- **Optimization:** `EPOCHS = 2`, `BATCH_SIZE = 4`, `GRAD_ACCUM = 4`, `BACKBONE_LR = 2e-5`, `HEAD_LR = 1e-4`, `USE_BF16 = True`
- **Dev monitoring:** `MAX_DEV_ROWS = 500`, `EVAL_EVERY_STEPS = 100`

### Notebook Sections
1. **Sections 1–4 (Setup, Data, Tensorize, Train):** Clones `exp/v4_1_modernbert_kv_cache`, tensorizes the 20% pilot split with `tensorize_prefix_causal_sample`, and runs `train_v4_1_prefix_causal` into `results/v4_1_modernbert_kv`.
2. **Section 5 (3-Way Post-Training Comparison & Prefix-Invariance Check):**
   - Evaluates identical held-out `hermes_eval` and `xlam_eval` samples (`n_calls == 1`, up to `MAX_DEV_ROWS = 500`) across three modes:
     1. `v4_bidir` — `INIT_CHECKPOINT` under bidirectional attention (`tensorize_sample_lean` + `LeanBatchCollate`)
     2. `v4_zeroshot_kv` — `INIT_CHECKPOINT` under prefix-causal masks (shows pre-training KV drop)
     3. `v4_1_trained_kv` — `OUTPUT_DIR` after finetuning (shows accuracy recovery under KV masks)
   - Prints per-split and overall `H1 tool_acc`, `H3 param_top1`, delta vs `v4_bidir`, and delta vs `v4_zeroshot_kv`.
   - Verifies 3-sample prefix invariance (`max_abs_diff == 0.0` over `[0:P]` when suffix tokens change) and saves `results/v4_1_modernbert_kv/post_train_comparison.json`.
3. **Section 6 (Candle FP16 Export & Archive):** Exports `results/candle_v4_1_modernbert_kv_fp16` with `template_mode = "prefix_causal"` and `resolve_mode = "single_pass"`, then writes `results/candle_v4_1_modernbert_kv_fp16.tar.gz`.
4. **Section 7 (Optional Colab Rust Bench):** Controlled by `RUN_RUST_BENCH_IN_COLAB = False`.

---

## 4. Local Verification & Comparison Workflow

### Run Unit & Compile Checks
```bash
cargo test --manifest-path rust/Cargo.toml --offline -p spancall-model
cargo check --manifest-path rust/Cargo.toml --offline --workspace
.venv/bin/pytest -q tests/test_v4_1_prefix_causal.py
```

### Benchmark v4 KV Cache Speedup Now (Metal FP16)
```bash
.venv/bin/python scripts/compare_v4_vs_v4_1_rust.py \
  --prefix-lens 256,512,1024,2048 \
  --suffix-len 128 \
  --compare-v4-server
```

### Compare After Downloading `candle_v4_1_modernbert_kv_fp16.tar.gz` from Colab
```bash
tar -xzf candle_v4_1_modernbert_kv_fp16.tar.gz -C results && \
.venv/bin/python scripts/compare_v4_vs_v4_1_rust.py \
  --v4-1-dir results/candle_v4_1_modernbert_kv_fp16 \
  --compare-v4-server
```

Optionally pass `--v4-1-checkpoint <local_or_hf_checkpoint>` to score deterministic `data/eval_v4/` samples in Python alongside the Rust server baseline.
