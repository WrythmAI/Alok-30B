#!/usr/bin/env bash
set -euo pipefail
# Peak-IQ 4-Bit (UD-Q4_K_XL, 18.24 GB, 0.00921 Mean KLD, 96.42% Top-1) + Vision (mmproj Q8_0)
llama-server \
  -hf WrythmAI/Alok-30B-GGUF:UD-Q4_K_XL \
  --mmproj-url https://huggingface.co/WrythmAI/Alok-30B-GGUF/resolve/main/mmproj-Alok-30B-Q8_0.gguf \
  -ngl 99 --jinja -fa on -c 32768 --cache-type-k q8_0 --cache-type-v q8_0 \
  --temp 0.6 --top-p 0.95 --port 8080
