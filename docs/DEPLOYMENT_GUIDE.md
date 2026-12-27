# Alok-30B v2.0 — Deployment Guide

## 1. Official Zero-Penalty Sampling Contract
| Parameter | Official Value | Notes |
|---|---|---|
| `temperature` | `1.0` | Use `0.0` only for deterministic debugging |
| `top_p` | `0.95` | Standard nucleus sampling |
| `top_k` | `64` | Embedded in `generation_config.json` |
| `repetition_penalty` / `repeat_penalty` | `1.0` | Never set `> 1.0` during reasoning |
| `reasoning_effort` | `off` \| `low` \| `medium` \| `high` | Passed via `chat_template_kwargs` |

## 2. Live Published Artifacts & Hardware Matrix
- **Server BF16:** `WrythmAI/Alok-30B` (`59.6 GB`, 12 shards, Image + Video + 1M context)
- **Server Drafter:** `WrythmAI/Alok-30B-assistant` (`5.54 GB` BF16 1.5 DFlash-2)
- **GGUF Suite (`WrythmAI/Alok-30B-GGUF`):**

| File | Size (GB / GiB) | Protection Recipe | Target Hardware |
|---|---:|---|---|
| `Alok-30B-Q8_0.gguf` | `29.61 GB` / `27.58 GiB` | Pure `Q8_0` near-lossless reference | 48–64 GB Mac · A100 / RTX 6000 |
| `Alok-30B-Q6_K.gguf` | `23.90 GB` / `22.26 GiB` | 128-chunk imatrix + `token_embd`, `output`, `attn_k/v` = `Q8_0` | RTX 5090 32 GB · 36–48 GB Mac |
| `Alok-30B-UD-Q4_K_XL.gguf` *(Hero 24 GB)* | `20.38 GB` / `18.98 GiB` | 128-chunk imatrix + all `attn_*` & heads `Q8_0` + 13 Global `ffn_down` `Q6_K` | RTX 4090/3090 24 GB · 32 GB Mac |
| `Alok-30B-UD-IQ4_XS.gguf` *(Hero 16 GiB)* | `16.10 GB` / `14.99 GiB` | 128-chunk imatrix + GQA `attn_k/v` = `Q8_0` + heads `Q6_K` | **16 GB GPU (RTX 4080 / 5070 Ti)** · 24 GB Mac |
| `mmproj-Alok-30B-Q8_0.gguf` | `2.06 GB` / `1.91 GiB` | 1.5 Image + Video projector (compact) | Pair with any GGUF |
| `mmproj-Alok-30B-BF16.gguf` | `3.85 GB` / `3.59 GiB` | 1.5 Image + Video projector (lossless) | Pair with `Q8_0` / `Q6_K` |
| `dflash-Alok-30B-INT4-Q4_K.gguf` | `1.88 GB` / `1.75 GiB` | 1.5 DFlash-2 drafter (`2.43x` lossless verified: `197.7 tok/s`) | `--spec-type draft-dflash2 --spec-draft-n-max 15` |

## 3. Quick Launch
```bash
# llama.cpp (Vision + Lossless DFlash-2 | requires llama.cpp >= #35153)
./serving/llama_cpp_serve.sh                       # Default: UD-Q4_K_XL (24 GB)
ALOK_QUANT=UD-IQ4_XS ./serving/llama_cpp_serve.sh  # 16 GiB GPU tier

# vLLM / SGLang (BF16 + DFlash-2)
./serving/vllm_serve.sh
./serving/sglang_serve.sh

# Ollama
ollama create alok-30b -f serving/Modelfile.ollama && ollama run alok-30b
```
