# SpanCall CTranslate2 Engine — Parity & Performance Comparison

This document summarizes the accuracy parity, latency, throughput, startup time, and footprint of running **SpanCall** (`convoicon/spancall-lean-v4-modernbert-8k`, 395M ModernBERT-large, `two_step` decoding) on our patched **CTranslate2 (`4.9.2`)** backend versus **PyTorch** and **Rust/Candle**.

---

## 1. Architecture & Converter Overview

CTranslate2's `TransformerEncoder` was extended (`patches/ctranslate2_spancall.patch`) with two minimal primitives required for ModernBERT and UltraBERT backbones:

1. **Bidirectional sliding-window attention with on-device mask caching** (`src/layers/attention.cc`): masks `|i - j| > sliding_window / 2` for encoder self-attention (`!is_decoder && sliding_window > 0`) using a thread-safe 32-entry cache keyed by `(device, device_index, dtype, L_q, L_k, half_window)`.
2. **Optional-norm residual flag** (`residual_connection` in `attention_layer.h` / `attention_layer.cc` / `attention_spec.py`): preserves the residual addition on ModernBERT layer 0 where `attn_norm` is `Identity()` after `embeddings.norm`.
3. **Native `ModernBertLoader` + SpanCall bundle exporter** (`spancall/infer/ct2_export.py`, `spancall/infer/ct2_encoder.py`):
   - Maps ModernBERT bias-free LayerNorms with explicit zero `beta` (so CTranslate2 runs `ops::LayerNorm` instead of `ops::RMSNorm`), per-layer RoPE bases (`160000.0` global / `10000.0` local), alternating local-128 / global attention, and GeGLU `Wi` chunking.
   - Also supports UltraBERT-380M (RMSNorm, SwiGLU, per-layer RoPE and window radii).
   - Keeps the lightweight prediction heads (`ToolHead` + `LeanPointerHead`, 2.89M params, 11.0 MB) in **FP32** (`spancall_heads.pt`) to preserve the `min_joint_margin = 0.02` gate calibration.

Synthetic CUDA & CPU FP32 encoder parity (`tests/test_ct2_export.py`, both short `L=24` and sliding-window `L=160` with variable-length batching): **`max_abs_diff = 4.77e-07`**.

---

## 2. Benchmark Accuracy Parity & Batched Speedup (NVIDIA Tesla T4, SM 7.5)

Evaluated on **1,000 shuffled turns** (500 `hermes_eval` + 500 `xlam_eval`) from Hugging Face `convoicon/spancall` (`config="v4"`, `seed=42`) using the official `ToolCallEvaluator` (`B=8`, `max_tokens_per_batch=8192`, `two_step` decoding; see `notebooks/spancall_ctranslate2_benchmark_parity.ipynb`):

| Split | Backend | `exact_F` | Δ `exact_F` | `tool_acc_F` | `param_F1` | `false_hit_A` ↓ | Agree vs PT-fp32 | Margin MAE | ms / sample | Speedup vs PT-fp32 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hermes_eval` *(nF=228)* | `pytorch_fp32` | `0.5263` | ref | `0.8684` | `0.6573` | `0.5551` | 100.00% | 0.00000 | 392.72 | 1.00× |
| `hermes_eval` | `pytorch_fp16` | `0.5263` | +0.00 pp | `0.8728` | `0.6573` | `0.5588` | 97.20% | 0.04541 | 406.78 | 0.97× |
| `hermes_eval` | `ct2_float32` | `0.5263` | **+0.00 pp** | `0.8728` | `0.6537` | `0.5515` | 98.00% | 0.03832 | 309.34 | **1.27×** |
| `hermes_eval` | **`ct2_float16`** | **`0.5263`** | **+0.00 pp** | **`0.8684`** | **`0.6602`** | **`0.5551`** | **97.40%** | **0.04655** | **131.13** | **2.99×** *(3.10× vs PT-fp16)* |
| `hermes_eval` | `ct2_int8_float16` | `0.5263` | +0.00 pp | `0.8553` | `0.6608` | `0.5478` | 93.80% | 0.24108 | 133.33 | 2.95× |
| `xlam_eval` *(nF=255)* | `pytorch_fp32` | `0.7843` | ref | `0.8980` | `0.8104` | `0.5102` | 100.00% | 0.00000 | 194.05 | 1.00× |
| `xlam_eval` | `pytorch_fp16` | `0.7804` | -0.39 pp | `0.8941` | `0.8067` | `0.5061` | 99.60% | 0.03682 | 194.05 | 1.00× |
| `xlam_eval` | `ct2_float32` | `0.7843` | **+0.00 pp** | `0.9020` | `0.8128` | `0.5061` | 99.60% | 0.03106 | 150.38 | **1.29×** |
| `xlam_eval` | **`ct2_float16`** | **`0.7843`** | **+0.00 pp** | **`0.8980`** | **`0.8104`** | **`0.5102`** | **100.00%** | **0.03824** | **52.20** | **3.72×** *(3.72× vs PT-fp16)* |
| `xlam_eval` | `ct2_int8_float16` | `0.7804` | -0.39 pp | `0.9020` | `0.8108` | `0.5061` | 96.80% | 0.20697 | 52.17 | 3.72× |

### Key Accuracy & Speedup Takeaways
- **`ct2_float16` is the recommended GPU production mode:** **+0.00 pp `exact_F` delta** on both `hermes_eval` and `xlam_eval`, **100.00% sample-by-sample agreement on `xlam_eval`** (0 mismatches out of 500), **97.40% agreement on `hermes_eval`** (matching PyTorch `fp16`'s 97.20%), at **3.0×–3.7× lower latency** than PyTorch CUDA (`131 ms` vs `407 ms` on Hermes; `52 ms` vs `194 ms` on xLAM).
- **`ct2_int8_float16`** cuts disk size in half again (**378 MB** vs 753 MB FP16 / 1.59 GB FP32) and matches `ct2_float16` latency on T4, with a slight `-0.39 pp` `exact_F` dip on `xlam_eval` and higher `joint_margin` MAE (`0.21–0.24`).

---

## 3. Single-Stream Soak & Encoder `B × L` Sweep (NVIDIA Tesla T4)

Measured in `notebooks/spancall_ctranslate2_gpu.ipynb` (60s sustained load per backend, 3 candidate tools, `two_step` decoding):

### 3a. 60-Second End-to-End Sustained Soak & Startup

| Backend | Disk (`model.bin`) | Load Time | Turns / 60s | Throughput (req/s) | Mean (ms) | P50 (ms) | Parity (4/4 demo) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`ct2_float16`** | **753 MB** | **3.75 s** | **978** | **16.29–17.17** | **58.2–61.4** | **54.4** | **4/4** |
| **`ct2_int8_float16`** | **378 MB** | **2.04 s** | **987** | **16.26–16.45** | **60.8–61.5** | **53.3–54.7** | **4/4** |
| `pytorch_fp16` | 1,590 MB | 40.17 s | 764 | 12.39–12.73 | 78.5–80.6 | 74.4–76.9 | 4/4 |
| `pytorch_fp32` | 1,590 MB | 39.94 s | — | 5.99 | 166.9 | 167.3 | 4/4 |
| `ct2_float32` | 1,506 MB | 6.89 s | — | 5.61 | 178.2 | 178.4 | 4/4 |

- **11×–20× faster model startup** (`2.0–3.8 s` vs `40 s`), **+29%–38% higher sustained QPS**, and **2×–4× smaller checkpoint on disk**.

### 3b. Encoder Sweep Highlights (`B = 1..32`, `L = 128..4096`, T4)

| `(B, L)` | `ct2_float16` | `ct2_int8_float16` | `pytorch_fp16` | Best CT2 vs PT |
| :--- | ---: | ---: | ---: | ---: |
| `(1, 128)` | 11.66 ms | **11.22 ms** | 28.89 ms | **2.58× faster** |
| `(8, 128)` | **60.80 ms** *(16.8k tok/s)* | 61.23 ms | 76.46 ms *(13.4k tok/s)* | **1.26× faster** |
| `(1, 256)` | 18.80 ms | **18.75 ms** | 30.76 ms | **1.64× faster** |
| `(32, 256)` | 534.4 ms | **529.0 ms** *(15.5k tok/s)* | 566.2 ms *(14.5k tok/s)* | **1.07× faster** |
| `(1, 512)` | 44.08 ms | 43.93 ms | **38.28 ms** | 0.87× |
| `(1, 1024)` | 130.5 ms | 130.2 ms | **79.6 ms** | 0.61× |
| `(1, 4096)` | 1,932 ms | 2,547 ms | **494.8 ms** | 0.26× *(T4 SM 7.5 unfused attn)* |

> **Note on `L ≥ 1024` on Tesla T4 (SM 7.5):** Turing T4 does not support FlashAttention-2 (requires SM ≥ 8.0), so CTranslate2 falls back to unfused dense `O(L²)` attention while PyTorch SDPA uses Cutlass memory-efficient attention. On typical SpanCall prompts (`L ≈ 150–400`, including the `hermes_eval` & `xlam_eval` benchmarks above), CTranslate2 CUDA `float16` is **3.0×–3.7× faster** than PyTorch.

---

## 4. Apple Silicon Comparison (MacBook Air M-Series)

Single-turn two-step decoding on the 4-prompt multi-tool suite (`L ≈ 284` + `L ≈ 195`):

| Engine / Backend | Load Time | Mean Latency / Turn | Speedup vs Rust CPU | Parity (`joint_margin`) |
| :--- | ---: | ---: | ---: | :---: |
| PyTorch MPS (`fp16`) | ~26.7 s | **233.9 ms** | 10.0× | fp16 drift on abstention |
| **CTranslate2 MPS (`float32`)** | 1,225 ms | **287.0 ms** | **8.2×** | **4/4 exact** (`Δ ≤ 1e-4`) |
| **CTranslate2 CPU (`float32`, 8 threads)** | **622 ms** | **~290 ms** *(125 ms/pass @ L=122)* | ~8.1× | **4/4 exact** (`Δ ≤ 1e-4`) |
| PyTorch MPS (`fp32`) | ~26.7 s | 362.1 ms | 6.5× | 4/4 *(with collapse_guard)* |
| PyTorch CPU (`fp32`) | 26,698 ms | 406.6 ms | 5.8× | reference (`4/4`) |
| Rust/Candle CPU (`fp32`, unaccelerated build) | 5,827 ms | 2,346.8 ms | 1.0× | **4/4 exact** (`Δ = 0.0000`) |

---

## 5. Quickstart

```bash
# Convert a SpanCall checkpoint to CTranslate2 FP16
python -m spancall.infer.ct2_export \
  --source convoicon/spancall-lean-v4-modernbert-8k \
  --out results/ct2_v4_modernbert_8k_fp16 \
  --quantization float16

# Run end-to-end SpanCall inference on CTranslate2
PYTHONPATH=. python scripts/run_ct2_spancall.py \
  --bundle results/ct2_v4_modernbert_8k_fp16 \
  --device cuda \
  --compute-type float16
```

Reproducible notebooks:
- GPU throughput & soak suite: `notebooks/spancall_ctranslate2_gpu.ipynb`
- GPU benchmark accuracy parity: `notebooks/spancall_ctranslate2_benchmark_parity.ipynb`
