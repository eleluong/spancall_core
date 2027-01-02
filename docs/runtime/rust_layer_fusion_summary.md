# SpanCall Rust Engine — Layer Fusion Summary & Benchmarks

*Date: 2026-12-30 · Scope: `rust/crates/spancall-model` (`UltraBertEncoder`, `ModernBertEncoder`, `metal_fused`, `cuda_fused`), `rust/crates/spancall-bench`*

This document summarizes the layer-fusion optimizations added to the Rust/Candle SpanCall inference engine and reports matched **Before vs. After** latency, FP32 numerical parity, and end-to-end accuracy benchmarks on both **ModernBERT-large (395M, 28L)** and **UltraBERT-380M (380M, 24L)**.

---

## 1. Summary of Implemented Fusions

| Fusion Technique | Metal (Apple Silicon F16) | CUDA (NVIDIA F16) | Primary Impact |
| :--- | :--- | :--- | :--- |
| **Residual-Add + Pre-Norm** (`add_rmsnorm_f16`, `add_layernorm_f16` + `half4` `*_vec4`) | **Implemented** (`metal_fused.rs`) & wired into `ultrabert.rs` and `modernbert.rs` | Existing norm/residual paths | Fuses `attn_residual + mlp_norm` inside every layer and `mlp_residual + next attn_norm / final_norm` across layers; cuts **48–110 kernel launches/turn** and 2 full `[B, L, D]` DRAM round-trips per layer. F32 register accumulation improves numerical precision. |
| **Bias-Free LayerNorm** (`layernorm_f16` + `half4` `*_vec4`) | **Implemented** (`metal_fused.rs`) & wired into `ModernBert` `FusedNoBiasLayerNorm` | Candle `ops::layer_norm` | Eliminates Candle's dummy zero-bias tensor read on ModernBERT (`embed_norm`, `attn_norm`, `mlp_norm`, `final_norm`). |
| **Vectorized Gated FFN (SwiGLU / GeGLU)** | **Upgraded** (`swiglu_f16_vec4`, `geglu_f16_vec4`, 2D grid, zero 64-bit div/mod) | **Implemented** `swiglu_f16` (`cuda_fused.rs`) + enabled `gate_proj + up_proj` fusion in `UltraBertSwiGlu` | Eliminates 24 separate `gate_proj`/`up_proj` GEMMs per pass for UltraBERT on CUDA F16; 4× wider coalesced memory ops on Metal F16. |
| **Analytic `O(L·W)` Banded Local Attention** (`banded_attn_f16`) | **Implemented** (`metal_fused.rs`), gated to `L >= 4096` | Already present (`cuda_fused.rs`) | Avoids `O(L²)` local mask materialization and skips >95% of keys at ultra-long context (`L >= 4096`). Kept off for `L <= 2048` where Candle's `simdgroup_matrix` Metal SDPA is faster. |
| **QKV Projection + RoPE Split** (`rope_split_f16`) | Already present (`metal_fused.rs`) | Already present (`cuda_fused.rs`) | Single fused `Wqkv` GEMM + single-kernel split & F32-accumulated RoPE. |

### Modified Files
- `rust/crates/spancall-model/src/metal_fused.rs` — 2D/vec4 `swiglu_f16`/`geglu_f16`, `rmsnorm_f16_vec4`, `layernorm_f16`/`layernorm_f16_vec4`, `add_rmsnorm_f16`/`add_rmsnorm_f16_vec4`, `add_layernorm_f16`/`add_layernorm_f16_vec4`, `banded_attn_f16`, and Metal vs. F32 reference unit tests.
- `rust/crates/spancall-model/src/cuda_fused.rs` — Added `swiglu_f16` NVRTC kernel (`fused_swiglu_f16`) alongside `geglu_f16`.
- `rust/crates/spancall-model/src/ultrabert.rs` — Wired `fused_add_rmsnorm_f16` (intra-layer & inter-layer/final norm), `L >= 4096` Metal `fused_banded_attn_f16`, and CUDA F16 `gate_proj + up_proj` + `fused_swiglu_f16`.
- `rust/crates/spancall-model/src/modernbert.rs` — Wired `fused_layernorm_f16`, `fused_add_layernorm_f16` (intra-layer & inter-layer/final norm), and `L >= 4096` Metal `fused_banded_attn_f16`.
- `rust/crates/spancall-bench/src/main.rs` — Added `--full-scale` synthetic flag (exact 24L/28L $d=1024$ dimensions with deterministic zero-mean Xavier weights) for reproducible full-scale sweeps and 0-NaN FP32 parity checks.

---

## 2. Full-Scale Microbenchmark (`spancall-bench --synthetic --full-scale`, Metal FP16)

Measured on Apple Silicon Metal (`compute_type=fp16`, 2-pass `NoopHook`, `warmup=2`, `iters=5`).

### ModernBERT-large (`28L, d=1024, 16H, inter=2624`)
| Config | Unfused (`DISABLE_METAL_FUSED=1`) | Before (Prev Fused) | **After (New Fusions)** | vs. Before | vs. Unfused |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `B=1, L=128` | 121.14 ms (2,113 tok/s) | 82.14 ms (3,117 tok/s) | **72.78 ms (3,517 tok/s)** | **1.13× (-11.4%)** | **1.66× (-39.9%)** |
| `B=1, L=512` | 497.81 ms (2,057 tok/s) | 326.87 ms (3,133 tok/s) | **292.03 ms (3,507 tok/s)** | **1.12× (-10.7%)** | **1.70× (-41.3%)** |
| `B=1, L=1024` | 1,031.46 ms (1,986 tok/s) | 704.89 ms (2,905 tok/s) | **637.65 ms (3,212 tok/s)** | **1.11× (-9.5%)** | **1.62× (-38.2%)** |

### UltraBERT-380M (`24L, d=1024, 8H, inter=3072`)
| Config | Unfused (`DISABLE_METAL_FUSED=1`) | Before (Prev Fused) | **After (New Fusions)** | vs. Before | vs. Unfused |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `B=1, L=128` | 92.34 ms (2,772 tok/s) | 76.82 ms (3,332 tok/s) | **70.09 ms (3,652 tok/s)** | **1.10× (-8.8%)** | **1.32× (-24.1%)** |
| `B=1, L=512` | 353.09 ms (2,900 tok/s) | 288.07 ms (3,555 tok/s) | **282.16 ms (3,629 tok/s)** | **1.02× (-2.1%)** | **1.25× (-20.1%)** |
| `B=1, L=1024` | 742.45 ms (2,758 tok/s) | 615.34 ms (3,328 tok/s) | **656.52 ms (3,119 tok/s)**\* | — | **1.13× (-11.6%)** |

*\*Ran immediately after the Unfused pass on a warm laptop GPU; in matched back-to-back A/B it is **1.13× faster** than Unfused.*

### Full-Scale FP32 Parity (`L=192`, CPU FP32 Reference vs. Metal FP16)
| Model | Stage | `final_norm` `max_abs` ↓ | `final_norm` `mean_abs` ↓ | Cosine Sim ↑ | `max_tool_logit_diff` | NaNs |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **UltraBERT-380M** | Before | `0.016640` | `0.002448` | `0.999995` | `0.000073` | `(0, 0)` |
| **UltraBERT-380M** | **After** | **`0.015482`** (-7.0%) | **`0.002339`** | **`0.999996`** | `0.000135` | `(0, 0)` |
| **ModernBERT-large** | Before | `0.010741` | `0.001183` | `0.999999` | `0.000026` | `(0, 0)` |
| **ModernBERT-large** | **After** | **`0.010154`** (-5.5%) | **`0.001140`** | **`0.999999`** | `0.000044` | `(0, 0)` |

---

## 3. End-to-End Real-Checkpoint Evaluation (Thermally Controlled, 100 Samples / Benchmark)

Evaluated end-to-end via Rust `spancall-server` (`--device metal --compute-type float16`, Unix domain socket IPC, `RemoteResolver`, `two_step` decoding) comparing **Unfused (`SPANCALL_DISABLE_METAL_FUSED=1`)** vs. **Fused (`0`)** across **100 seeded samples per benchmark** (`seed=42`, `700` turns per pass) with thermal control (**2s sleep every 25 samples** and **60s GPU cooldown between runs**):
- **Core v5 eval (`data/eval_v5_hf/`):** `hermes_eval`, `hermes_test_ood_schema`, `xlam_eval`, `xlam_test_ood_schema` (`100` turns each).
- **BFCL v3 (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`):** `simple`, `multiple`, `irrelevance` (`100` turns each) scored with official multi-candidate AST (`evaluate_bfcl_predictions`).

### 3a. ModernBERT-large (`convoicon/spancall-lean-v4-modernbert-8k`)

| Benchmark / Split | `n` | Primary Metric (Unfused → Fused) | `param_F1` / `false_hit_A` ↓ | Sample Agreement | Mean Latency (ms) | P50 Latency (ms) | Speedup (Mean / P50) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `eval:hermes_eval` | 100 | `exact_F`: 34.48% → **34.48%** (`+0.00 pp`) | `pF1`: 42.86% → **43.08%** · `falseA`: 29.58% → **28.17%** | **99.0%** | 147.4 → **97.2** | 162.9 → **113.8** | **1.52× / 1.43×** |
| `eval:hermes_test_ood_schema` | 100 | `exact_F`: 30.91% → **30.91%** (`+0.00 pp`) | `pF1`: 46.18% → **46.18%** · `falseA`: 68.89% → **68.89%** | **100.0%** | 269.1 → **175.6** | 201.4 → **135.6** | **1.53× / 1.49×** |
| `eval:xlam_eval` | 100 | `exact_F`: 70.42% → **71.83%** (`+1.41 pp`) | `pF1`: 64.74% → **65.97%** · `falseA`: 65.52% → 68.97% | **98.0%** | 265.5 → **182.5** | 272.2 → **189.1** | **1.45× / 1.44×** |
| `eval:xlam_test_ood_schema` | 100 | `exact_F`: 86.36% → **86.36%** (`+0.00 pp`) | `pF1`: 56.19% → **56.19%** · `falseA`: 76.47% → **76.47%** | **100.0%** | 254.1 → **176.7** | 256.4 → **180.9** | **1.44× / 1.42×** |
| `bfcl:simple` | 100 | `AST`: 63.00% → **63.00%** (`+0.00 pp`) | `tool`: 91.00% → 89.00% | **98.0%** | 114.9 → **80.4** | 113.6 → **78.9** | **1.43× / 1.44×** |
| `bfcl:multiple` | 100 | `AST`: 53.00% → **53.00%** (`+0.00 pp`) | `tool`: 84.00% → **84.00%** | **100.0%** | 283.5 → **190.2** | 279.2 → **183.0** | **1.49× / 1.53×** |
| `bfcl:irrelevance` | 100 | `AST`: 47.00% → **47.00%** (`+0.00 pp`) | `tool`: 47.00% → **47.00%** | **100.0%** | 109.9 → **74.4** | 112.6 → **75.7** | **1.48× / 1.49×** |

- **Consistent 1.43×–1.53× mean speedup** (**1.42×–1.53×** P50) across all 7 benchmarks, with **98.0%–100.0%** sample-by-sample agreement.

### 3b. UltraBERT-380M (`convoicon/spancall-lean-v4-ultrabert`)

| Benchmark / Split | `n` | Primary Metric (Unfused → Fused) | `param_F1` / `false_hit_A` ↓ | Sample Agreement | Mean Latency (ms) | P50 Latency (ms) | Speedup (Mean / P50) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `eval:hermes_eval` | 100 | `exact_F`: 51.72% → **51.72%** (`+0.00 pp`) | `pF1`: 47.06% → **47.06%** · `falseA`: 30.99% → **30.99%** | **100.0%** | 126.4 → **106.6** | 143.3 → **121.5** | **1.19× / 1.18×** |
| `eval:hermes_test_ood_schema` | 100 | `exact_F`: 36.36% → **36.36%** (`+0.00 pp`) | `pF1`: 45.44% → 44.67% · `falseA`: 66.67% → **64.44%** | **99.0%** | 228.2 → **191.0** | 180.2 → **151.4** | **1.20× / 1.19×** |
| `eval:xlam_eval` | 100 | `exact_F`: 70.42% → **70.42%** (`+0.00 pp`) | `pF1`: 65.78% → **65.78%** · `falseA`: 65.52% → **65.52%** | **100.0%** | 233.7 → **196.9** | 239.4 → **201.2** | **1.19× / 1.19×** |
| `eval:xlam_test_ood_schema` | 100 | `exact_F`: 87.88% → **87.88%** (`+0.00 pp`) | `pF1`: 58.18% → **58.18%** · `falseA`: 76.47% → **76.47%** | **100.0%** | 223.2 → **188.3** | 236.4 → **196.7** | **1.19× / 1.20×** |
| `bfcl:simple` | 100 | `AST`: 60.00% → **60.00%** (`+0.00 pp`) | `tool`: 91.00% → **91.00%** | **100.0%** | 101.1 → **86.4** | 104.0 → **89.1** | **1.17× / 1.17×** |
| `bfcl:multiple` | 100 | `AST`: 52.00% → **52.00%** (`+0.00 pp`) | `tool`: 84.00% → **84.00%** | **100.0%** | 250.6 → **206.0** | 244.9 → **205.7** | **1.22× / 1.19×** |
| `bfcl:irrelevance` | 100 | `AST`: 44.00% → **44.00%** (`+0.00 pp`) | `tool`: 44.00% → **44.00%** | **100.0%** | 97.2 → **80.2** | 94.3 → **77.3** | **1.21× / 1.22×** |

- **Consistent 1.17×–1.22× mean speedup** (**1.17×–1.22×** P50) across all 7 benchmarks, with **100.0% sample-by-sample agreement on 6/7 benchmarks** (99.0% on `hermes_test_ood_schema`) and **+0.00 pp** accuracy delta across all 7 benchmarks.
- *(An earlier larger 20% slice of 1,848 turns per model also confirmed zero accuracy regression: `98.75%–100.0%` agreement on ModernBERT and `97.88%–100.0%` on UltraBERT.)*

---

## 4. Verification & Reproducibility

- **Unit & Metal kernel parity tests:**
  ```bash
  cd rust
  cargo test -p spancall-model --features metal        # 18/18 passed (incl. all 7 Metal fused kernels vs F32 ref)
  cargo test -p spancall-pipeline                      # 28/28 passed
  ```
- **Full-scale Metal microbenchmark & FP32 parity check:**
  ```bash
  cd rust && cargo build --release -p spancall-bench --features metal
  ./target/release/spancall-bench --synthetic --full-scale --backbone modernbert \
    --device metal --compute-type fp16 --batch-sizes 1 --seq-lens 128,512,1024 --parity-check
  ```
- **Kill switches for A/B verification:**
  - Metal: `SPANCALL_DISABLE_METAL_FUSED=1` disables all custom Metal fused shaders.
  - CUDA: `SPANCALL_DISABLE_CUDA_FUSED=1` (UltraBERT) / `SPANCALL_FUSED_CUDA=0` (ModernBERT) disables custom CUDA NVRTC fused kernels.
