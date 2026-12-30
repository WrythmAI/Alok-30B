# Alok-30B v2.0 — Deployment Guide

## 1. Official Zero-Penalty Sampling Contract
| Parameter | Official Value | Notes |
|---|---|---|
| `temperature` | `1.0` | Use `0.0` only for deterministic debugging |
| `top_p` | `0.95` | Standard nucleus sampling |
| `top_k` | `64` | Embedded in `templates/generation_config.json` |
| `repetition_penalty` / `repeat_penalty` | `1.0` | Never set `> 1.0` during reasoning |
| `reasoning_effort` | `off` \| `low` \| `medium` \| `high` | Passed via `chat_template_kwargs` |

## 2. Live Published Artifacts & MI300X Verified Speed Matrix
- **Flagship BF16:** [`WrythmAI/Alok-30B`](https://huggingface.co/WrythmAI/Alok-30B) (`59.6 GB`, `12` shards, `29,776,626,688` params, Image + Video + `1M` context)
- **BF16 Speculative Drafter:** [`WrythmAI/Alok-30B-assistant`](https://huggingface.co/WrythmAI/Alok-30B-assistant) (`5.54 GB` Pure BF16 `DFlash-2`)
- **128-Chunk imatrix GGUF Suite ([`WrythmAI/Alok-30B-GGUF`](https://huggingface.co/WrythmAI/Alok-30B-GGUF)):**

| File | Size (GiB / GB) | Standalone | Lossless `DFlash-2` | MATH-100 (`High`) | Target Hardware |
|---|---:|---:|---:|---:|---|
| `Alok-30B-Q8_0.gguf` | `27.58 GiB` (`29.6 GB`) | `71.7 tok/s` | **`220.0 tok/s` (`3.07×`, `27.5%`)** | **`96.0%`** (`714.0` tok) | `48–64 GB` Mac · `A100` / `MI300X` |
| `Alok-30B-Q6_K.gguf` | `22.26 GiB` (`23.9 GB`) | `74.6 tok/s` | **`217.5 tok/s` (`2.92×`, `26.0%`)** | **`96.0%`** (`724.0` tok) | `RTX 5090 32 GB` · `36–48 GB` Mac |
| `Alok-30B-UD-Q4_K_XL.gguf` *(Hero 24 GB)* | `18.98 GiB` (`20.4 GB`) | `81.5 tok/s` | **`205.7 tok/s` (`2.52×`, `28.1%`)** | **`96.0%`** (`682.1` tok) | `RTX 3090/4090 24 GB` · `32 GB` Mac |
| `Alok-30B-UD-IQ4_XS.gguf` *(16 GB VRAM Fit)* | **`14.99 GiB`** (`16.1 GB`) | `95.5 tok/s` | **`215.8 tok/s` (`2.26×`, `28.2%`)** | **`96.0%`** (`729.7` tok) | **`16 GB` GPU (`RTX 4080 / 5070 Ti`)** · `24 GB` Mac |
| `mmproj-Alok-30B-Q8_0.gguf` | `2.06 GB` | — | — | — | Compact Image + Video projector |
| `mmproj-Alok-30B-BF16.gguf` | `3.85 GB` | — | — | — | Lossless BF16 Image + Video projector (`77.63%` MMMU-Pro) |
| `dflash-Alok-30B-INT4-Q4_K.gguf` | `1.88 GB` | — | — | — | `--spec-type draft-dflash2 --spec-draft-n-max 15` |
| `alok_v2_imatrix.dat` | `26.8 MB` | — | — | — | 128-chunk multi-domain calibration matrix |
| `SHA256SUMS.txt` | Verified | — | — | — | Verify with `sha256sum -c SHA256SUMS.txt` |

## 3. Quick Launch
```bash
# llama.cpp (Vision + Lossless DFlash-2)
bash serving/llama_cpp_serve.sh                       # Default: UD-Q4_K_XL (24 GB VRAM)
ALOK_QUANT=UD-IQ4_XS bash serving/llama_cpp_serve.sh  # 14.99 GiB (16 GB VRAM tier)

# vLLM / SGLang (BF16 + DFlash-2)
bash serving/vllm_serve.sh
bash serving/sglang_serve.sh

# Ollama
ollama run hf.co/WrythmAI/Alok-30B-GGUF:UD-Q4_K_XL
ollama create alok-30b -f serving/Modelfile.ollama && ollama run alok-30b
```

## 4. Choosing `reasoning_effort` in Production
| Mode | MATH-100 Acc | Avg Tok | Use Case |
|---|---:|---:|---|
| `"off"` | `86.0%` | `193.8` | Instant chat, routing & classification (`81.0%` zero-think compliance) |
| `"low"` | **`96.0%`** | **`334.4`** | Best default for math/code (`<½` tokens of `"high"`) |
| `"medium"` | `95.0%` | `730.0` | Balanced multi-step engineering & workflows |
| `"high"` | **`96.0%`** | `714.0` | Full 32K Olympiad math, PhD science & complex vision |
