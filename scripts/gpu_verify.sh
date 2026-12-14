#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR_FP16="${1:-results/v4_1_modernbert_kv/candle_fp16}"
MODEL_DIR_INT8="${2:-results/v4_1_modernbert_kv/candle_int8}"

echo "==> 1. Building spancall-bench (--release --features cuda)"
cargo build --manifest-path rust/Cargo.toml --release -p spancall-bench --features cuda

echo "==> 2. Running GPU kernel parity tests"
cargo test --manifest-path rust/Cargo.toml -p spancall-model --features cuda -- --ignored gpu_

BENCH=rust/target/release/spancall-bench

for p in 256 2048; do
  if [ -d "$MODEL_DIR_FP16" ]; then
    echo "==> 3a. FP16 Fused vs Unfused (P=$p)"
    SPANCALL_FUSED_CUDA=0 "$BENCH" --model-dir "$MODEL_DIR_FP16" --device cuda --compute-type float16 --kv-prefix-len "$p" --kv-suffix-len 128 --warmup 10 --iters 50
    SPANCALL_FUSED_CUDA=1 "$BENCH" --model-dir "$MODEL_DIR_FP16" --device cuda --compute-type float16 --kv-prefix-len "$p" --kv-suffix-len 128 --warmup 10 --iters 50
  fi
  if [ -d "$MODEL_DIR_INT8" ]; then
    echo "==> 3b. INT8 Fused (P=$p)"
    "$BENCH" --model-dir "$MODEL_DIR_INT8" --device cuda --compute-type int8_float16 --kv-prefix-len "$p" --kv-suffix-len 128 --warmup 10 --iters 50
  fi
done
