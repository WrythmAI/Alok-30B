# Alok-30B Deployment & Hardware Sizing Guide

## 1. Choosing the Right Release for Your Hardware

| Available VRAM / Unified Memory | Recommended Release | Download Size | Certified Fidelity vs. BF16 | Runtime |
|---|---|---:|---:|---|
| **`24 GB` GPU (`RTX 4090 / 3090 / 7900 XTX`)** or **`32 GB` Mac** | **`Alok-30B-UD-Q4_K_XL.gguf`** + `mmproj-Q8_0` | `18.24 GB` (+`2.06 GB`) | **`96.42%` Top-1** (KLD `0.00921`) | `llama.cpp` / Ollama / LM Studio |
| **`32 GB` GPU (`RTX 5090`)** or **`32–48 GB` Mac** | **`Alok-30B-Q6_K.gguf`** + `mmproj-Q8_0` | `23.19 GB` (+`2.06 GB`) | **`98.63%` Top-1** (KLD `0.00210`) | `llama.cpp` / Ollama / LM Studio |
| **`48–64 GB` Mac** or **`40–80 GB` Datacenter GPU** | **`Alok-30B-Q8_0.gguf`** + `mmproj-Q8_0` | `29.61 GB` (+`2.06 GB`) | **`98.92%` Top-1** (KLD `0.00087`) | `llama.cpp` / LM Studio |
| **`80 GB+` (`H100 / H200 / MI300X`)** or **`128 GB` Mac** | **Full `BF16` (`WrythmAI/Alok-30B`)** or **`AlokMetalDecoderV4` FP8** | `59.58 GB` (`33.2 GB` FP8) | **`100.00%` BF16** (`93.75%` FP8) | `vLLM` / `SGLang` / `transformers` / `MetalV4` |

## 2. Recommended Sampling & Effort Defaults

* **General & Reasoning (`low` / `medium` / `high`):** `temperature = 0.6`, `top_p = 0.95`
* **Deterministic Coding / Math / Audits:** `temperature = 0.0` (greedy)
* **Recommended `max_new_tokens`:** `off` (`1024–2048`), `low` (`2048–4096`), `medium` (`4096–8192`), `high` (`4096–16384`)

## 3. Running `llama.cpp` with Vision & Long Context

```bash
llama-server \
  -hf WrythmAI/Alok-30B-GGUF:UD-Q4_K_XL \
  --mmproj-url https://huggingface.co/WrythmAI/Alok-30B-GGUF/resolve/main/mmproj-Alok-30B-Q8_0.gguf \
  -ngl 99 --jinja -fa on -c 65536 --cache-type-k q8_0 --cache-type-v q8_0 \
  --temp 0.6 --top-p 0.95 --port 8080
```
