#!/usr/bin/env bash
set -euo pipefail

# Launch a local OpenAI-compatible vLLM server for Qwen 3.5 tool-calling eval.
#
# Usage:
#   ./scripts/runtime/serve_vllm_qwen35.sh                           # default: Qwen/Qwen3.5-2B on :8000
#   ./scripts/runtime/serve_vllm_qwen35.sh Qwen/Qwen3.5-4B 8000      # custom model & port
#   TOOL_PARSER=qwen3_xml TP_SIZE=2 ./scripts/runtime/serve_vllm_qwen35.sh Qwen/Qwen3.5-9B
#
# Then point the eval notebook at it:
#   export LLM_BASE_URL="http://127.0.0.1:8000/v1"
#   # or set EXTERNAL_BASE_URL = "http://127.0.0.1:8000/v1" in Cell 0.

MODEL="${1:-${MODEL:-Qwen/Qwen3.5-2B}}"
PORT="${2:-${PORT:-8000}}"
HOST="${HOST:-127.0.0.1}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
TP_SIZE="${TP_SIZE:-1}"
TOOL_PARSER="${TOOL_PARSER:-qwen3_coder}"       # or qwen3_xml depending on vLLM version
REASONING_PARSER="${REASONING_PARSER:-qwen3}"   # set "" to disable

export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

CMD=(
  vllm serve "$MODEL"
  --host "$HOST"
  --port "$PORT"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --tensor-parallel-size "$TP_SIZE"
  --enable-auto-tool-choice
  --tool-call-parser "$TOOL_PARSER"
  --trust-remote-code
)

if [[ -n "$REASONING_PARSER" ]]; then
  CMD+=(--reasoning-parser "$REASONING_PARSER")
fi

echo "Launching: ${CMD[*]}"
echo "OpenAI base_url: http://${HOST}:${PORT}/v1"
exec "${CMD[@]}"
