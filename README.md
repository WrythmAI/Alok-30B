<p align="center">
  <img src="assets/alok30b_hero_banner.png" alt="Alok-30B by Wrythm AI — 29.78B Dense Multimodal Hybrid-Reasoning Model" width="100%"/>
</p>

<p align="center">
  <a href="https://huggingface.co/WrythmAI/Alok-30B"><img src="https://img.shields.io/badge/Hugging_Face-Alok--30B-FF3B1F?style=flat-square&labelColor=111216" alt="HF Flagship"/></a>
  <a href="https://huggingface.co/WrythmAI/Alok-30B-GGUF"><img src="https://img.shields.io/badge/GGUF_Suite-14.99_GiB+-23242B?style=flat-square&labelColor=111216" alt="GGUF Suite"/></a>
  <a href="https://huggingface.co/WrythmAI/Alok-30B-assistant"><img src="https://img.shields.io/badge/DFlash--2-3.07x_(220_tok/s)-23242B?style=flat-square&labelColor=111216" alt="DFlash-2 Assistant"/></a>
  <a href="https://huggingface.co/collections/WrythmAI/alok-30b-6b2f8e1718d2a81a94884c5a"><img src="https://img.shields.io/badge/Collection-WrythmAI-23242B?style=flat-square&labelColor=111216" alt="HF Collection"/></a>
  <a href="https://wrythm.tech"><img src="https://img.shields.io/badge/Web-wrythm.tech-23242B?style=flat-square&labelColor=111216" alt="wrythm.tech"/></a>
  <a href="https://github.com/WrythmAI/Alok-30B/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/WrythmAI/Alok-30B/ci.yml?style=flat-square&label=CI&labelColor=111216" alt="CI"/></a>
  <img src="https://img.shields.io/badge/HF_Leaderboards-9_Live-23242B?style=flat-square&labelColor=111216" alt="9 Live HF Leaderboards"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-23242B?style=flat-square&labelColor=111216" alt="Apache 2.0"/></a>
</p>

<p align="center">
  <a href="https://huggingface.co/WrythmAI/Alok-30B"><strong>HF BF16 Flagship</strong></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/WrythmAI/Alok-30B-GGUF"><strong>HF GGUF Suite</strong></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/WrythmAI/Alok-30B-assistant"><strong>HF DFlash-2 Drafter</strong></a> &nbsp;·&nbsp;
  <a href="docs/DEPLOYMENT_GUIDE.md"><strong>Deployment Guide</strong></a> &nbsp;·&nbsp;
  <a href="docs/TECHNICAL_OVERVIEW.md"><strong>Technical Overview</strong></a> &nbsp;·&nbsp;
  <a href="https://wrythm.tech"><strong>wrythm.tech ↗</strong></a>
</p>

---

# Alok-30B

**Alok-30B** is **Wrythm AI's** flagship **`29.78B`-parameter dense multimodal hybrid-reasoning model** (pure `BF16` backbone + native `ViT-G/14` image & video encoder, **`1M`-token native context**, **Apache 2.0**), founded by **Shivraj Gurjar**. This repository hosts the official serving scripts, OpenAI-compatible clients, multimodal image & video examples, AST-safe tool-calling cookbook, `Alok-SV` self-verification helper, `chat_template.jinja` v3, machine-readable verified benchmarks, and CI validation pipeline.

Built on [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) via an exact FP32→BF16 consolidated reasoning upgrade (`416 A1 + 352 ED-SVD + 320 Rec`) with all `809/809` native `ViT-G/14` tensors preserved pristine, **Alok-30B** combines frontier competition math, PhD science, strict zero-grammar structured output, native vision, and **`220.0 tok/s` mathematically lossless `DFlash-2` acceleration** inside a practical single-GPU footprint.

### Five Key Engineering Highlights

- **Frontier Reasoning & Competition Math:** **`91.41%`** GPQA Diamond · **`95.83%`** AIME 2025 & 2026 (`100.0%` `cons@4` / `pass@4` on AIME '26) · **`87.88%`** HMMT Feb 2026 · **`99.20%`** MATH-500 · **`97.04%`** GSM8K.
- **Zero-Grammar Structured Output:** **`96.90%`** IFStruct v1.0 (`1,938 / 2,000`, `0.0%` clips) across JSON (`97.00%`) and YAML (`96.80%`) with **zero constrained decoding**.
- **Native `ViT-G/14` Image + Video Vision:** **`77.63%`** MMMU-Pro Vision-Only (`1,343 / 1,730`, native `≤4096px`), with `809/809` vision tensors untouched in BF16.
- **Unified 4-Mode `reasoning_effort` Router:** Switch `"off"` (`193.8` avg tok, `86.0%`), `"low"` (**`334.4` avg tok, `96.0%` — `<½` tokens of `"high"`**), `"medium"` (`95.0%`), and `"high"` (**`96.0%` deep 32K**) per API call with zero model reload.
- **`220.0 tok/s` Lossless `DFlash-2` & `16 GB` VRAM Fit:** Flat **`96.0%`** MATH-100 retention across all four 128-chunk imatrix GGUFs (`27.58 GiB` down to **`14.99 GiB` `UD-IQ4_XS`**) at **`2.26×–3.07×`** lossless single-user speedup.

---

## Release Ecosystem

| Component | Hub / Link | Format & Highlights |
|---|---|---|
| **[`WrythmAI/Alok-30B`](https://huggingface.co/WrythmAI/Alok-30B)** | Hugging Face | Pure `BF16` Safetensors (`12` shards, `59.6 GB`, `29,776,626,688` params, `0` NaN/Inf) + **9 live `.eval_results/*.yaml`** + `SHA256SUMS.txt` |
| **[`WrythmAI/Alok-30B-GGUF`](https://huggingface.co/WrythmAI/Alok-30B-GGUF)** | Hugging Face | 4 official **128-chunk imatrix** GGUFs (`Q8_0`, `Q6_K`, `UD-Q4_K_XL`, `UD-IQ4_XS` `14.99 GiB`) + `mmproj` BF16/Q8_0 + **`1.88 GB`** INT4 `DFlash-2` + `Modelfile` |
| **[`WrythmAI/Alok-30B-assistant`](https://huggingface.co/WrythmAI/Alok-30B-assistant)** | Hugging Face | Companion **`5.54 GB` Pure `BF16` `DFlash-2`** lossless speculative drafter (`DFlash2DraftModel`) |
| **[Alok-30B Collection](https://huggingface.co/collections/WrythmAI/alok-30b-6b2f8e1718d2a81a94884c5a)** | Hugging Face | Official unified release collection |
| **[wrythm.tech](https://wrythm.tech)** | Web | Official Wrythm AI website, brand system & announcements |

---

## Verified Benchmark Performance

<p align="center">
  <img src="assets/alok30b_flagship_benchmarks.png" alt="Alok-30B Flagship Benchmark Suite — 13 Verified Benchmarks" width="100%"/>
</p>

All official scores were measured directly on the live published `WrythmAI/Alok-30B` Pure BF16 weights (`+ mmproj-Alok-30B-BF16.gguf` for vision, native `≤4096px` PNG) on **AMD Instinct MI300X (`192 GB` HBM3)** via `llama.cpp` ROCm HIP (`rocWMMA=ON`, pure contiguous `F16` KV cache). Uniform zero-shot protocol: `reasoning_effort="high"` (`512` anchor), `temperature=1.0`, `top_p=0.95`, `top_k=64`, `repeat_penalty=1.0`, `presence_penalty=0.0`, `max_tokens=32768`, `-sps 0.0`, `cache_prompt=False`, zero tools, zero RAG, zero constrained decoding. *(GPQA Diamond used `max_new_tokens=65536`.)*

### Table 1 — All 9 Live Hugging Face Official Dataset Leaderboards

| Benchmark | HF Dataset Leaderboard | Canonical Eval YAML | Split / N | Score | Details |
|---|---|---|---:|---:|---|
| **GPQA Diamond** | [`Idavidrein/gpqa`](https://huggingface.co/datasets/Idavidrein/gpqa) | [`.eval_results/gpqa_diamond.yaml`](https://huggingface.co/WrythmAI/Alok-30B/blob/main/.eval_results/gpqa_diamond.yaml) | `198 / 198` | **`91.41%`** | `181 / 198` zero-shot `pass@1` graduate STEM |
| **IFStruct v1.0** | [`LiquidAI/ifstruct-v1.0`](https://huggingface.co/datasets/LiquidAI/ifstruct-v1.0) | [`.eval_results/ifstruct.yaml`](https://huggingface.co/WrythmAI/Alok-30B/blob/main/.eval_results/ifstruct.yaml) | `2,000 / 2,000` | **`96.90%`** | `1,938 / 2,000` · JSON `97.00%` · YAML `96.80%` · `0.0%` clips · **zero grammar forcing** |
| **AIME 2026** | [`MathArena/aime_2026`](https://huggingface.co/datasets/MathArena/aime_2026) | [`.eval_results/aime_2026.yaml`](https://huggingface.co/WrythmAI/Alok-30B/blob/main/.eval_results/aime_2026.yaml) | `30 × 4 = 120` | **`95.83%`** | `avg@4 = 95.83%` · **`cons@4 = 100.0%`** · **`pass@4 = 100.0%`** |
| **AIME 2025** | [`MathArena/aime_2025`](https://huggingface.co/datasets/MathArena/aime_2025) | [`.eval_results/aime_2025.yaml`](https://huggingface.co/WrythmAI/Alok-30B/blob/main/.eval_results/aime_2025.yaml) | `30 × 4 = 120` | **`95.83%`** | `avg@4 = 95.83%` · `cons@4 = 96.67%` · `pass@4 = 96.67%` |
| **HMMT Feb 2026** | [`MathArena/hmmt_feb_2026`](https://huggingface.co/datasets/MathArena/hmmt_feb_2026) | [`.eval_results/hmmt_feb_2026.yaml`](https://huggingface.co/WrythmAI/Alok-30B/blob/main/.eval_results/hmmt_feb_2026.yaml) | `33 × 4 = 132` | **`87.88%`** | `avg@4 = 87.88%` · `cons@4 = 90.91%` · `pass@4 = 93.94%` |
| **GSM8K** | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) | [`.eval_results/gsm8k.yaml`](https://huggingface.co/WrythmAI/Alok-30B/blob/main/.eval_results/gsm8k.yaml) | `1,319 / 1,319` | **`97.04%`** | `1,280 / 1,319` zero-shot CoT |
| **MMLU-Pro** | [`TIGER-Lab/MMLU-Pro`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | [`.eval_results/mmlu_pro.yaml`](https://huggingface.co/WrythmAI/Alok-30B/blob/main/.eval_results/mmlu_pro.yaml) | `12,032 / 12,032` | **`85.90%`** | `10,336 / 12,032` · `1,705.8` avg tok · `0.24%` clips |
| **MMMU-Pro (Vision)** | [`MMMU/MMMU_Pro`](https://huggingface.co/datasets/MMMU/MMMU_Pro) | [`.eval_results/mmmu_pro.yaml`](https://huggingface.co/WrythmAI/Alok-30B/blob/main/.eval_results/mmmu_pro.yaml) | `1,730 / 1,730` | **`77.63%`** | `1,343 / 1,730` strict 10-option vision-only (`native ≤4096px`) · `2,886.3` avg tok |
| **IFBench** | [`allenai/IFBench_test`](https://huggingface.co/datasets/allenai/IFBench_test) | [`.eval_results/ifbench.yaml`](https://huggingface.co/WrythmAI/Alok-30B/blob/main/.eval_results/ifbench.yaml) | `300 / 300` | **`75.67%`** | `prompt_level_loose = 75.67%` (`P-Strict = 72.67%`, `I-Loose = 77.03%`) |

### Table 2 — Additional Vaulted Standard Benchmarks (4 / 4)

| Benchmark | Split / Metric | Score | Breakdown |
|---|---|---:|---|
| **MATH-500** | `500 / 500` (Symbolic Equivalence) | **`99.20%`** | `100.0%` on stratified 100-item quant baseline |
| **IFEval** | Prompt Strict / Instruction Loose | **`91.31%`** / **`93.46%`** | Standard zero-shot instruction compliance |
| **LiveCodeBench v6** | Full (`454`) / `test6` (`175`) | **`91.19%`** / **`89.14%`** | Easy **`100.0%`** (`110`) · Medium **`98.58%`** (`141`) · Hard **`81.28%`** (`203`) |
| **EvalPlus — HumanEval** | `164 / 164` Base / Plus (`HumanEval+`) | **`99.39%`** / **`93.90%`** | `163/164` Base · `154/164` Plus · `0.0%` clips |
| **EvalPlus — MBPP** | `378 / 378` Base / Plus (`MBPP+`) | **`96.03%`** / **`79.89%`** | `363/378` Base · `302/378` Plus · `0.53%` clips |

Machine-readable ground truth: **[`benchmarks/results.json`](benchmarks/results.json)**.

<p align="center">
  <img src="assets/alok30b_domain_deepdive.png" alt="MMLU-Pro 14-Domain, MMMU-Pro Vision Top-12, and IFStruct v1.0 Deep-Dive" width="100%"/>
</p>

<details>
<summary><strong>Full 14-Domain MMLU-Pro Breakdown — <code>10,336 / 12,032</code> (<code>85.90%</code>)</strong></summary>

| Domain | Accuracy | `n` | Domain | Accuracy | `n` |
|---|---:|---:|---|---:|---:|
| **Math** | **`95.34%`** | `1,351` | **Psychology** | `84.46%` | `798` |
| **Biology** | **`93.44%`** | `717` | **Engineering** | `83.90%` | `969` |
| **Chemistry** | **`92.23%`** | `1,132` | **Health** | `79.83%` | `818` |
| **Physics** | **`91.61%`** | `1,299` | **Other** | `79.11%` | `924` |
| **Business** | **`91.51%`** | `789` | **Philosophy** | `77.56%` | `499` |
| **Computer Science** | **`89.76%`** | `410` | **History** | `73.49%` | `381` |
| **Economics** | **`89.22%`** | `844` | **Law** | `69.30%` | `1,101` |

</details>

<details>
<summary><strong>Full 30-Subject MMMU-Pro Vision-Only Breakdown — <code>1,343 / 1,730</code> (<code>77.63%</code>)</strong></summary>

| Subject | Accuracy | `n` | Subject | Accuracy | `n` |
|---|---:|---:|---|---:|---:|
| **Finance** | **`95.00%`** | `60` | **Sociology** | `79.63%` | `54` |
| **Electronics** | **`93.33%`** | `60` | **Literature** | `78.85%` | `52` |
| **Math** | **`93.33%`** | `60` | **Physics** | `78.33%` | `60` |
| **Materials** | **`91.67%`** | `60` | **Biology** | `76.27%` | `59` |
| **Economics** | **`91.53%`** | `59` | **Manage** | `76.00%` | `50` |
| **Marketing** | **`89.83%`** | `59` | **Clinical_Medicine** | `74.58%` | `59` |
| **Accounting** | `87.93%` | `58` | **Geography** | `71.15%` | `52` |
| **Chemistry** | `85.00%` | `60` | **Design** | `68.33%` | `60` |
| **Energy_and_Power** | `84.48%` | `58` | **Art** | `67.92%` | `53` |
| **Public_Health** | `84.48%` | `58` | **Mechanical_Engineering** | `67.80%` | `59` |
| **Pharmacy** | `84.21%` | `57` | **Psychology** | `66.67%` | `60` |
| **Architecture_and_Engineering** | `83.33%` | `60` | **History** | `64.29%` | `56` |
| **Basic_Medical_Science** | `80.77%` | `52` | **Diagnostics_and_Laboratory_Medicine** | `53.33%` | `60` |
| **Art_Theory** | `80.00%` | `55` | **Agriculture** | `50.00%` | `60` |
| **Computer_Science** | `80.00%` | `60` | **Music** | `50.00%` | `60` |

</details>

<details>
<summary><strong>IFStruct v1.0 Format & Structure Breakdown — <code>1,938 / 2,000</code> (<code>96.90%</code>)</strong></summary>

| Slice | Accuracy | Items | Validator |
|---|---:|---:|---|
| **Overall** | **`96.90%`** | `2,000` | Official `Liquid4All/ifstruct` (`0.0%` clips, `1,349.2` avg tok) |
| **JSON** / **YAML** | **`97.00%`** / **`96.80%`** | `1,000` / `1,000` | Zero constrained decoding |
| **Wrapped Key** / **Bare List** | **`98.12%`** / **`95.65%`** | `1,011` / `989` | Zero grammar forcing |

</details>

<details>
<summary><strong>Exact Reproducibility Protocol</strong></summary>

- **Weights:** Live published `WrythmAI/Alok-30B` Pure BF16 (`+ mmproj-Alok-30B-BF16.gguf` for vision, native `≤4096px` PNG).
- **Runtime:** AMD Instinct MI300X (`192 GB` HBM3) · `llama.cpp` ROCm HIP (`rocWMMA=ON`) · pure contiguous `F16` KV cache.
- **Sampling:** Zero-shot CoT · `reasoning_effort="high"` (`512` anchor) · `temperature=1.0` · `top_p=0.95` · `top_k=64` · `repeat_penalty=1.0` · `presence_penalty=0.0` · `max_tokens=32768` *(GPQA Diamond: `max_new_tokens=65536`)* · `-sps 0.0` · `cache_prompt=False` · no tools · no RAG · no grammar forcing.

</details>

---

## Architecture & Consolidation Upgrade Proof

| Specification | Exact Value |
|---|---|
| **Total Parameters** | **`29,776,626,688`** (`27.86B` LLM + `1.92B` `ViT-G/14` Vision Tower & Projector · `59.6 GB` across `12` BF16 shards) |
| **Transformer Geometry** | `52` layers (`39` Local Sliding-Window `2,048` RoPE + `13` Global Full-Attention NoPE, `3:1` interleaved) |
| **Hidden / FFN Dimension** | `6,656` / `19,968` (`SwiGLU`) |
| **Attention** | Grouped-Query Attention (`32` Q / `2` KV heads, `head_dim = 128`, QK-Norm, Sigmoid Output Gate) |
| **Native Context Window** | **`1,048,576`** tokens (`1M`) |
| **Multimodal & Integrity** | **`809 / 809`** `ViT-G/14` image+video tensors pristine · **`0 NaN / 0 Inf`** |
| **Base Lineage (Apache 2.0)** | [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) → FP32→BF16 consolidated upgrade (`416 A1 + 352 ED-SVD + 320 Rec`) |

<p align="center">
  <img src="assets/alok30b_base_upgrade.png" alt="Alok-30B vs Base Muse-Glimmer-1.5-30B Upgrade Proof" width="100%"/>
</p>

See **[`docs/TECHNICAL_OVERVIEW.md`](docs/TECHNICAL_OVERVIEW.md)** for full architectural and consolidation notes.

---

## Native 4-Mode `reasoning_effort` Router

<p align="center">
  <img src="assets/alok30b_4mode_router.png" alt="Alok-30B 4-Mode reasoning_effort Router Curve" width="100%"/>
</p>

Measured on published `Alok-30B-Q8_0.gguf` across stratified `MATH-100` (`20` per Level 1–5; BF16 100-item ref: `100.0%`, full `500/500`: `99.20%`):

| `reasoning_effort` | MATH-100 Acc | Avg Total Tok | Think / Answer | Zero-Think % | Wall | Recommended For |
|---|---:|---:|---:|---:|---:|---|
| **`"off"`** | **`86.0%`** | **`193.8`** | `18.9` / `175.0` | **`81.0%`** | `140.0s` | Instant chat, routing & concise edits |
| **`"low"`** | **`96.0%`** | **`334.4`** | `213.4` / `121.0` | `0.0%` | `253.1s` | **Sweet spot** — matches `"high"` at `<½` tokens |
| **`"medium"`** | `95.0%` | `730.0` | `612.0` / `118.0` | `0.0%` | `525.7s` | Multi-step engineering & structured workflows |
| **`"high"`** | **`96.0%`** | `714.0` | `606.0` / `107.9` | `0.0%` | `473.2s` | Olympiad math, PhD science & complex vision |

---

## Published 128-Chunk imatrix GGUF Suite & Lossless `DFlash-2`

<p align="center">
  <img src="assets/alok30b_gguf_dflash2.png" alt="Alok-30B 128-Chunk imatrix GGUF Suite and Lossless DFlash-2" width="100%"/>
</p>

| Quant (`WrythmAI/Alok-30B-GGUF`) | Size | Standalone | Lossless `DFlash-2` | Speedup · Accept | MATH-100 (`High`) | Target Hardware |
|---|---:|---:|---:|---:|---:|---|
| **[`Alok-30B-Q8_0.gguf`](https://huggingface.co/WrythmAI/Alok-30B-GGUF/resolve/main/Alok-30B-Q8_0.gguf)** | `27.58 GiB` (`29.6 GB`) | `71.7 tok/s` | **`220.0 tok/s`** | **`3.07×`** · `27.5%` | **`96.0%`** (`714.0` tok) | `48+ GB` Mac / `A100` / `MI300X` |
| **[`Alok-30B-Q6_K.gguf`](https://huggingface.co/WrythmAI/Alok-30B-GGUF/resolve/main/Alok-30B-Q6_K.gguf)** | `22.26 GiB` (`23.9 GB`) | `74.6 tok/s` | **`217.5 tok/s`** | **`2.92×`** · `26.0%` | **`96.0%`** (`724.0` tok) | `RTX 5090 32 GB` / `48 GB` Mac |
| **[`Alok-30B-UD-Q4_K_XL.gguf`](https://huggingface.co/WrythmAI/Alok-30B-GGUF/resolve/main/Alok-30B-UD-Q4_K_XL.gguf)** | `18.98 GiB` (`20.4 GB`) | `81.5 tok/s` | **`205.7 tok/s`** | **`2.52×`** · `28.1%` | **`96.0%`** (`682.1` tok) | `RTX 3090/4090 24 GB` / `32 GB` Mac |
| **[`Alok-30B-UD-IQ4_XS.gguf`](https://huggingface.co/WrythmAI/Alok-30B-GGUF/resolve/main/Alok-30B-UD-IQ4_XS.gguf)** | **`14.99 GiB`** (`16.1 GB`) | `95.5 tok/s` | **`215.8 tok/s`** | **`2.26×`** · `28.2%` | **`96.0%`** (`729.7` tok) | **`16 GB` VRAM GPU** / `24 GB` Mac |

Companions: `mmproj-Alok-30B-BF16.gguf` (`3.85 GB`), `mmproj-Alok-30B-Q8_0.gguf` (`2.06 GB`), `dflash-Alok-30B-INT4-Q4_K.gguf` (`1.88 GB`), `SHA256SUMS.txt` · BF16 Drafter: [`WrythmAI/Alok-30B-assistant`](https://huggingface.co/WrythmAI/Alok-30B-assistant) (`5.54 GB`).

---

## Quickstart & Cookbook

All scripts enforce official zero-penalty flagship sampling (`temp=1.0, top_p=0.95, top_k=64, repeat_penalty=1.0`).

```bash
# 1. Local llama.cpp Server (Vision + Lossless DFlash-2)
bash serving/llama_cpp_serve.sh                       # Default: UD-Q4_K_XL (24 GB VRAM)
ALOK_QUANT=UD-IQ4_XS bash serving/llama_cpp_serve.sh  # Ultra-compact 14.99 GiB (16 GB VRAM)

# 2. Ollama (zero setup)
ollama run hf.co/WrythmAI/Alok-30B-GGUF:UD-Q4_K_XL
ollama create alok-30b -f serving/Modelfile.ollama

# 3. Production BF16 Serving (vLLM / SGLang + DFlash-2)
bash serving/vllm_serve.sh
bash serving/sglang_serve.sh
```

```bash
# 4. Python Quickstart, Image+Video Multimodal, Tools, Clients & Alok-SV
pip install -r requirements.txt
python examples/transformers_quickstart.py --effort low
python examples/multimodal_vision.py --image document.png
python examples/tool_calling.py
python examples/openai_client.py
python examples/cli_chat.py
python examples/alok_sv_verifier.py --prompt "Prove there are infinitely many primes."
```

See **[`docs/DEPLOYMENT_GUIDE.md`](docs/DEPLOYMENT_GUIDE.md)** and `serving/docker-compose.yml` for full container recipes.

---

## Repository Structure

```text
Alok-30B/
├── .github/workflows/ci.yml        # Automated Python, shell, JSON, YAML & Jinja2 CI checks
├── assets/                         # 6 high-DPI PNG + standalone SVG showcase charts
├── benchmarks/results.json         # Machine-readable verified v2 ground-truth metrics
├── docs/
│   ├── TECHNICAL_OVERVIEW.md       # Hybrid architecture, consolidation & DFlash-2 engineering
│   └── DEPLOYMENT_GUIDE.md         # Sampling contract, VRAM matrix & serving recipes
├── engines/                        # Optional reference runtime modules
├── examples/
│   ├── alok_sv_verifier.py         # Alok-SV self-verified Best-of-N helper
│   ├── cli_chat.py                 # Interactive CLI with live reasoning-effort switching
│   ├── multimodal_vision.py        # Native ViT-G/14 image & video example
│   ├── openai_client.py            # OpenAI-compatible client (chat_template_kwargs)
│   ├── tool_calling.py             # AST-safe tool-calling cookbook
│   └── transformers_quickstart.py  # BF16 Transformers 4-mode quickstart
├── serving/
│   ├── Modelfile.ollama            # Verified temp=1.0 zero-penalty Ollama Modelfile
│   ├── docker-compose.yml          # Containerized serving stack
│   ├── llama_cpp_serve.sh          # llama.cpp + Vision + DFlash-2 launcher
│   ├── sglang_serve.sh             # SGLang BF16 + DFlash-2 launcher
│   └── vllm_serve.sh               # vLLM BF16 + DFlash-2 launcher
├── templates/
│   ├── chat_template.jinja         # Embedded chat_template_v3 (4-mode reasoning router)
│   └── generation_config.json      # Official zero-penalty generation config
├── CHANGELOG.md · CITATION.cff · CODE_OF_CONDUCT.md
└── CONTRIBUTING.md · LICENSE · NOTICE · SECURITY.md · pyproject.toml · requirements.txt
```

---

## Security, Contributing, License & Citation

- **Security:** [SECURITY.md](SECURITY.md) &nbsp;·&nbsp; **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md) &nbsp;·&nbsp; **Code of Conduct:** [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) &nbsp;·&nbsp; **Changelog:** [CHANGELOG.md](CHANGELOG.md)
- **License & Attribution:** Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Derivative work built transparently upon [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) by **Wrythm AI** ([wrythm.tech](https://wrythm.tech) · `wrythmai@gmail.com`).

```bibtex
@misc{wrythmai2026alok30b,
  title  = {Alok-30B: Dense Multimodal Hybrid-Reasoning Open-Weights Model},
  author = {Shivraj Gurjar and Wrythm AI},
  year   = {2026},
  url    = {https://github.com/WrythmAI/Alok-30B}
}
```
