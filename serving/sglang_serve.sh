#!/usr/bin/env bash
set -euo pipefail

# Wrythm AI :: Alok-30B v2.0 — SGLang Server (BF16 + 1.5 DFlash-2)
MODEL="${ALOK_MODEL:-WrythmAI/Alok-30B}"
DRAFTER="${ALOK_DRAFTER:-WrythmAI/Alok-30B-assistant}"
ENABLE_DFLASH="${ALOK_ENABLE_DFLASH:-1}"
TP_SIZE="${ALOK_TP:-1}"
HOST="${ALOK_HOST:-0.0.0.0}"
PORT="${ALOK_PORT:-30000}"

ARGS=(
  -m sglang.launch_server --model-path "${MODEL}"
  --host "${HOST}" --port "${PORT}" --tp "${TP_SIZE}" --dtype bfloat16
  --reasoning-parser muse --tool-call-parser muse --served-model-name "Alok-30B"
)
if [[ "${ENABLE_DFLASH}" == "1" ]]; then
  ARGS+=(--speculative-algorithm DFLASH --speculative-draft-model-path "${DRAFTER}" --speculative-num-draft-tokens 16)
fi

echo "[Alok-30B] Launching SGLang on http://${HOST}:${PORT} (tp=${TP_SIZE}, dflash2=${ENABLE_DFLASH})"
exec python3 "${ARGS[@]}"
