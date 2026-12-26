#!/usr/bin/env bash
set -euo pipefail
python3 -m sglang.launch_server \
  --model-path WrythmAI/Alok-30B \
  --dtype bfloat16 \
  --context-length 131072 \
  --port 8000
