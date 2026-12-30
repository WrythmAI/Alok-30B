# Alok-30B v2.0 — Technical Overview

**Alok-30B** is **Wrythm AI's** `29.78B`-parameter dense multimodal hybrid-reasoning model (founded by **Shivraj Gurjar**, Apache 2.0), derived transparently from [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`29,776,626,688` total parameters, `1,048,576` native context window, and `809/809` pristine `1.8B ViT-G/14` image + video encoder tensors).

## 1. Hybrid-Attention Architecture & 4-Mode Reasoning Control
- **Backbone (`27.86B` LLM):** `52` dense Transformer layers in a `3:1` hybrid layout — `39` Local Sliding-Window Attention layers (`2,048` RoPE) interleaved with `13` Global Full-Attention NoPE layers, `hidden_dim = 6,656`, `FFN = 19,968` (`SwiGLU`), `GQA 32 Q / 2 KV` heads (`head_dim = 128`, QK-Norm, Sigmoid Output Gate).
- **Multimodal Tower (`1.92B`):** All `809/809` tensors of the native `ViT-G/14` image & video encoder are preserved intact in `BF16` (`77.63%` MMMU-Pro Vision-Only, `1,343 / 1,730`, native `≤4096px`).
- **Embedded `chat_template_v3`:** Unified 4-mode `reasoning_effort` router (`"off"`, `"low"`, `"medium"`, `"high"`), switching dynamically per request with zero reload.

## 2. Exact Consolidation Upgrade & Head-to-Head Proof vs. Base
Alok-30B applies an exact **FP32→BF16 consolidated reasoning upgrade** (`416 A1 + 352 ED-SVD + 320 Rec` surgical consolidation) with **`0 NaN / 0 Inf`** verified across all `12` BF16 shards (`59.6 GB`).

| Evaluation | `Alok-30B` | `Muse-Glimmer-1.5-30B` (Base) | Delta |
|---|---:|---:|---|
| **Relay 10A Head-to-Head (120 items)** | **`59.17%`** | `35.00%` | **`+24.17%` accuracy** at **`−38.7%` fewer tokens** |
| **Adversarial SWE (24 tasks)** | **`100.0%`** | — | `24 / 24` verified pass rate |

## 3. Verified Flagship Evaluation Summary (9 Live HF Leaderboards + 4 Standards)
- **Competition & Grade-School Math:** AIME 2026 **`95.83%`** (`cons@4 100.0%`) · AIME 2025 **`95.83%`** · HMMT Feb 2026 **`87.88%`** · MATH-500 **`99.20%`** · GSM8K **`97.04%`** (`1,280 / 1,319`).
- **STEM & Knowledge:** GPQA Diamond **`91.41%`** (`181 / 198`) · MMLU-Pro **`85.90%`** (`10,336 / 12,032`, Math `95.34%`, Bio `93.44%`, Chem `92.23%`, Physics `91.61%`).
- **Structured Output & Instructions:** IFStruct v1.0 **`96.90%`** (`1,938 / 2,000`, zero constrained decoding) · IFEval **`91.31%` / `93.46%`** · IFBench **`75.67%`**.
- **Coding & Vision:** LiveCodeBench v6 **`91.19%`** Full / **`89.14%`** `test6` · HumanEval **`99.39%` / `93.90%+`** · MBPP **`96.03%` / `79.89%+`** · MMMU-Pro Vision **`77.63%`** (`1,343 / 1,730`).

## 4. Lossless `DFlash-2` & 128-Chunk Multi-Domain `imatrix` GGUFs
- **Mathematically Lossless Speculative Decoding:** `DFlash-2` (`5.54 GB` BF16 in `WrythmAI/Alok-30B-assistant`; `1.88 GB` INT4 Q4_K GGUF in `WrythmAI/Alok-30B-GGUF`) verifies candidate blocks (`block_size=16`, taps `[1, 13, 25, 37, 49]`) in parallel against `Alok-30B`'s exact target distribution — delivering **`220.0 tok/s` (`3.07×`) on `Q8_0`**, **`217.5 tok/s` (`2.92×`) on `Q6_K`**, **`205.7 tok/s` (`2.52×`) on `UD-Q4_K_XL`**, and **`215.8 tok/s` (`2.26×`) on `UD-IQ4_XS` (`14.99 GiB`)**.
- **128-Chunk Calibration (`alok_v2_imatrix.dat`):** Flat **`96.0%`** (`96/100`) MATH-100 retention across all four published GGUF tiers.
