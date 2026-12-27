#!/usr/bin/env bash
set -euo pipefail

# Wrythm AI :: Alok-30B v2.0 — llama.cpp Server (1.5 Vision/Video + DFlash-2)
QUANT="${ALOK_QUANT:-UD-Q4_K_XL}"           # UD-Q4_K_XL | UD-IQ4_XS | Q6_K | Q8_0
MODEL_DIR="${ALOK_MODEL_DIR:-./models}"
MODEL_FILE="${ALOK_MODEL_FILE:-${MODEL_DIR}/Alok-30B-${QUANT}.gguf}"
MMPROJ_FILE="${ALOK_MMPROJ:-${MODEL_DIR}/mmproj-Alok-30B-Q8_0.gguf}"
DFLASH_FILE="${ALOK_DFLASH:-${MODEL_DIR}/dflash-Alok-30B-INT4-Q4_K.gguf}"
ENABLE_VISION="${ALOK_ENABLE_VISION:-1}"
ENABLE_DFLASH="${ALOK_ENABLE_DFLASH:-1}"
USE_HF_DIRECT="${ALOK_USE_HF:-0}"           # Set 1 to stream directly via `-hf`
HOST="${ALOK_HOST:-0.0.0.0}"
PORT="${ALOK_PORT:-8080}"
CTX_SIZE="${ALOK_CTX:-32768}"               # Up to 1048576 (1M native context)
SLOTS="${ALOK_SLOTS:-1}"
THREADS="${ALOK_THREADS:-$(nproc 2>/dev/null || echo 8)}"

ARGS=(
  -ngl 99 -t "${THREADS}" -np "${SLOTS}" -c "${CTX_SIZE}"
  -b 2048 -ub 512 -fa on --jinja
  --temp 1.0 --top-p 0.95 --top-k 64 --repeat-penalty 1.0
  --host "${HOST}" --port "${PORT}"
)

if [[ "${USE_HF_DIRECT}" == "1" ]]; then
  ARGS=(-hf "WrythmAI/Alok-30B-GGUF:${QUANT}" "${ARGS[@]}")
  [[ "${ENABLE_DFLASH}" == "1" ]] && ARGS+=(--spec-type draft-dflash2 --spec-draft-n-max 15 -ngld 99)
else
  if [[ ! -f "${MODEL_FILE}" ]]; then
    echo "[ERROR] Missing ${MODEL_FILE}. Download from WrythmAI/Alok-30B-GGUF or set ALOK_USE_HF=1." >&2
    exit 1
  fi
  ARGS=(-m "${MODEL_FILE}" "${ARGS[@]}")
  [[ "${ENABLE_VISION}" == "1" && -f "${MMPROJ_FILE}" ]] && ARGS+=(--mmproj "${MMPROJ_FILE}")
  [[ "${ENABLE_DFLASH}" == "1" && -f "${DFLASH_FILE}" ]] && ARGS+=(-md "${DFLASH_FILE}" -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 15)
fi

echo "[Alok-30B] Launching llama-server on http://${HOST}:${PORT} (quant=${QUANT}, ctx=${CTX_SIZE}, dflash2=${ENABLE_DFLASH})"
exec llama-server "${ARGS[@]}"
