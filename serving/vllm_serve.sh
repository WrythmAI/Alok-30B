#!/usr/bin/env bash
set -euo pipefail

# Wrythm AI :: Alok-30B v2.0 — vLLM OpenAI Server (BF16 + 1.5 DFlash-2)
MODEL="${ALOK_MODEL:-WrythmAI/Alok-30B}"
DRAFTER="${ALOK_DRAFTER:-WrythmAI/Alok-30B-assistant}"
ENABLE_DFLASH="${ALOK_ENABLE_DFLASH:-1}"
TP_SIZE="${ALOK_TP:-1}"
MAX_LEN="${ALOK_MAX_MODEL_LEN:-131072}"     # Up to 1048576 (1M native context)
GPU_MEM="${ALOK_GPU_MEM_UTIL:-0.90}"
HOST="${ALOK_HOST:-0.0.0.0}"
PORT="${ALOK_PORT:-8000}"

ARGS=(
  "${MODEL}" --host "${HOST}" --port "${PORT}"
  --tensor-parallel-size "${TP_SIZE}" --max-model-len "${MAX_LEN}"
  --gpu-memory-utilization "${GPU_MEM}" --dtype bfloat16
  --reasoning-parser muse --tool-call-parser muse
  --enable-auto-tool-choice --served-model-name "Alok-30B"
)
if [[ "${ENABLE_DFLASH}" == "1" ]]; then
  ARGS+=(--speculative-config "{\"method\": \"dflash\", \"model\": \"${DRAFTER}\", \"num_speculative_tokens\": 15}")
fi

echo "[Alok-30B] Launching vLLM on http://${HOST}:${PORT} (tp=${TP_SIZE}, dflash2=${ENABLE_DFLASH})"
exec vllm serve "${ARGS[@]}"
