#!/usr/bin/env bash
set -euo pipefail
vllm serve WrythmAI/Alok-30B \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --enable-auto-tool-choice \
  --port 8000
