# Alok-30B Technical Overview

**Organization:** Wrythm AI (Founded by Shivraj Gurjar) · **Release:** `v1.0.0` · **License:** Apache 2.0

## 1. Hybrid-Attention Multimodal Architecture

Alok-30B is a **29,776,626,688-parameter** dense multimodal transformer composed of a **27.86B** language backbone and a native **1.92B** ViT-G/14 vision encoder and projector.

| Architectural Component | Specification |
|---|---|
| **Language Layers** | `52` layers (`39` Local Sliding-Window `2,048` RoPE + `13` Global Full-Context NoPE, 3:1 interleaved) |
| **Hidden / FFN Width** | `d_model = 6,656` · `d_ff = 19,968` (SwiGLU) |
| **Attention Geometry** | Grouped-Query Attention (`32` Query heads / `2` KV heads, `head_dim = 128`, QK-Norm, Sigmoid Output Gate) |
| **Logit Calibration** | `output_multiplier = 0.196116`, `final_logit_softcapping = 20.0` |
| **Vision Tower** | Native `1.8B` ViT-G/14 (`1,536` hidden, `8,960` FFN, `14x14` patch) + 3-layer multimodal projector |
| **Tokenizer** | `202,048` vocabulary covering English, programming languages, STEM notation, and Devanagari Hindi |
| **Native Context Length** | `1,048,576` tokens (`1M`) |

### Why 2-KV-Head 3:1 Hybrid Attention Unlocks Single-GPU 1M Context

Because 39 of 52 layers maintain a fixed `2,048`-token sliding window (`O(1)` memory) and only 13 global NoPE layers store full-sequence KV state across just **2 KV heads** (`head_dim = 128`), Alok-30B's KV cache scales dramatically lower than conventional 30B dense transformers:

| Context Length | Alok-30B FP8 KV Cache | Standard 8-KV Full-Attention 30B FP8 KV | Memory Reduction |
|---|---:|---:|---:|
| **32,768 (`32K`)** | `~0.26 GB` | `~3.40 GB` | `13.1x` |
| **131,072 (`128K`)** | `~0.90 GB` | `~13.60 GB` | `15.1x` |
| **524,288 (`512K`)** | `~3.55 GB` | `~54.40 GB` | `15.3x` |
| **1,048,576 (`1M`)** | **`~7.00 GB`** | `~108.80 GB` | **`15.5x`** |

## 2. Unified Hybrid Reasoning Dial (`reasoning_effort`)

A single checkpoint exposes four native compute budgets through `templates/chat_template.jinja`:

* **`off` (*Alok Instant*, strength `0`):** Zero internal `<self>` tokens — emits direct answers immediately (`95.0%` GSM8K, `96.7%` ARC-Challenge, `0.0%` thought leakage).
* **`low` (strength `16`):** Concise chain-of-thought optimized for daily software engineering, Olympiad math (`78.0%` MATH-500), and multimodal document QA.
* **`medium` (strength `48`):** Extended single-pass reasoning for multi-invariant SWE (`92.9%`) and complex analysis (`max_new_tokens >= 4096` recommended).
* **`high` (strength `256` / `engines/alok_apex_high.py`):** Maximum capability combining deep reasoning with zero-oracle multi-branch SymPy consensus, self-test code verification, and semantic-entropy epistemic calibration (`95.12%` full HumanEval, `100.0%` Terminal CLI/SQLite, Physics, GUI & Unknowable Abstention).

## 3. Native FP8 Engine (`AlokMetalDecoderV4`) & Speculative Acceleration (`DFlash-2`)

* **`engines/alok_metal_decoder_v4.py`**: Pure-metal 52-layer FP8 Static HIP Graph engine for AMD MI300X (`33.2 GB` VRAM, `0.01168` KL nats vs. BF16, **`15,452 tok/s`** 2K prefill, **`79.2 tok/s`** AR decode). Uses unified FP32-accumulated cached GQA attention for `T <= 64`, achieving **`0/226` verified greedy mismatches** under lossless `DTW` speculative decoding.
* **[`WrythmAI/Alok-30B-assistant`](https://huggingface.co/WrythmAI/Alok-30B-assistant)**: Companion `1.75 GB` 5-layer parallel block-diffusion drafter (`block_size = 16`, taps `[1, 13, 25, 37, 49]`, certified unseen `Tau = 2.36`, `Pos-1 = 77.0%`, `D3Tree = 81.4%`).

## 4. Sensitivity-Guided GGUF Quantization (`WrythmAI/Alok-30B-GGUF`)

All official GGUFs are calibrated with our 64-chunk multi-domain `alok_imatrix.gguf` (SWE code, Olympiad math, SciPy/CLI, financial audits, and Devanagari Hindi). For **`Alok-30B-UD-Q4_K_XL.gguf`** (`18.24 GB`), per-tensor KL sensitivity allocation preserves `output.weight` at **`Q8_0`**, `token_embd`, `attn_v`, `attn_output`, and high-sensitivity `ffn_down` blocks at **`Q6_K`**, and remaining `ffn_down` layers at **`Q5_K`** — reducing Mean KLD by **38.2%** compared to standard `Q4_K_M` (`0.00921` vs. `0.01492`).
