<p align="center">
  <img src="assets/alok_hero_banner.png" alt="Alok-30B by Wrythm AI" width="100%"/>
</p>

<p align="center">
  <a href="https://huggingface.co/WrythmAI/Alok-30B"><img src="https://img.shields.io/badge/Hugging_Face-Alok--30B-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HF Weights"/></a>
  <a href="https://huggingface.co/WrythmAI/Alok-30B-GGUF"><img src="https://img.shields.io/badge/GGUF-Q8_%7C_Q6_%7C_UD--Q4__K__XL-0EA5E9?style=flat-square" alt="GGUF"/></a>
  <a href="https://huggingface.co/WrythmAI/Alok-30B-assistant"><img src="https://img.shields.io/badge/Drafter-DFlash--2-10B981?style=flat-square" alt="Drafter"/></a>
  <a href="https://huggingface.co/collections/WrythmAI/alok-30b-6b2f8e1718d2a81a94884c5a"><img src="https://img.shields.io/badge/Collection-WrythmAI-818CF8?style=flat-square" alt="Collection"/></a>
  <a href="https://github.com/wrythmai/Alok-30B/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/wrythmai/Alok-30B/ci.yml?style=flat-square&label=CI" alt="CI"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-F59E0B?style=flat-square" alt="Apache 2.0"/></a>
</p>

# Alok-30B

**Alok-30B** is a flagship **29.78B-parameter dense multimodal reasoning model** developed by **Wrythm AI** (founded by **Shivraj Gurjar**) and released openly under the **Apache 2.0** license. Engineered for frontier intelligence density in a single-GPU footprint, Alok-30B unifies software engineering, mathematical and scientific reasoning, executable CLI/SQLite automation, native **1.8B ViT-G/14** multimodal vision, pure English and Devanagari Hindi generation, and a native **1,000,000-token context window** inside one checkpoint.

---

## Official Release Ecosystem

| Release | Link | Format & Certified Highlights |
|---|---|---|
| **BF16 Flagship Master** | **[`WrythmAI/Alok-30B`](https://huggingface.co/WrythmAI/Alok-30B)** | `29.78B` Dense `BF16` (`59.58 GB`, 12 shards) + native FP8 & `Alok High` engines |
| **Official GGUF Quants** | **[`WrythmAI/Alok-30B-GGUF`](https://huggingface.co/WrythmAI/Alok-30B-GGUF)** | `Q8_0` (**KLD `0.00087`**, `98.92%`) · `Q6_K` (**KLD `0.00210`**, `98.63%`) · `UD-Q4_K_XL` (**KLD `0.00921`**, `96.42%`) + `mmproj` |
| **Speculative Assistant** | **[`WrythmAI/Alok-30B-assistant`](https://huggingface.co/WrythmAI/Alok-30B-assistant)** | `1.75 GB` `DFlash-2` parallel block drafter (`Unseen Tau = 2.36`, `Pos-1 = 77.0%`, `0`-drift `DTW`) |
| **Official HF Collection** | **[Wrythm AI · Alok-30B](https://huggingface.co/collections/WrythmAI/alok-30b-6b2f8e1718d2a81a94884c5a)** | Unified open-weights release collection |

---

## Model Architecture

<p align="center">
  <img src="assets/alok_architecture.png" alt="Alok-30B Architecture" width="100%"/>
</p>

| Specification | Detail |
|---|---|
| **Total Parameters** | `29,776,626,688` (`27.86B` Language Backbone + `1.92B` ViT-G/14 Vision Tower & Projector) |
| **Transformer Layers** | `52` (`39` Sliding-Window `2,048` RoPE + `13` Global NoPE, 3:1 interleaved) |
| **Hidden / FFN Dimension** | `6,656` / `19,968` (SwiGLU) |
| **Attention** | Grouped-Query Attention (`32` Q / `2` KV heads, `head_dim = 128`, QK-Norm, Sigmoid Output Gate) |
| **Native Context Window** | `1,048,576` tokens (`1M`) — `~0.26 GB` FP8 KV @ 32K · `~7.0 GB` FP8 KV @ 1M (`15.5x` smaller) |
| **Unified Reasoning Dial** | Built-in `reasoning_effort`: `"off"` (*Instant*) · `"low"` · `"medium"` · `"high"` |
| **License** | Apache 2.0 |

See **[docs/TECHNICAL_OVERVIEW.md](docs/TECHNICAL_OVERVIEW.md)** for full architectural and KV-scaling details.

---

## Verified Benchmark Performance

<p align="center">
  <img src="assets/alok_benchmarks.png" alt="Alok-30B Verified 2026 Benchmarks" width="100%"/>
</p>

### Core Public Benchmarks (`Alok-30B (High)` vs. 2026 Open-Weight Peers)

| Benchmark | **Alok-30B (High)** | Gemma 4 31B-IT *(2026)* | DeepSeek-R1 *(671B)* | Olmo 3.1 32B-Inst *(2026)* | Nemotron-3-Nano *(30B)* | Qwen3-30B-A3B *(30B)* |
|---|---:|---:|---:|---:|---:|---:|
| **HumanEval** *(164/164, executed)* | **`95.12%`** | `94.1%` | `89.7%` | — | `78.1%` | `74.2%` |
| **ARC-Challenge** *(Test)* | **`95.8%`** (`96.7%` Instant) | — | — | — | — | — |
| **GSM8K** *(Test)* | **`95.0%`** *(Instant)* | `96.2%` | — | `93.1%` | `92.3%` | — |
| **MATH-500** *(SymPy exact)* | **`78.0%`** | `87.9%` | `97.3%` | `67.4%` | — | `69.7%` |
| **MBPP-Sanitized** *(Executed)* | **`77.5%`** (`82.5%` p@4) | — | — | — | `75.5%` | — |

### Executable Engineering, Multimodal Vision & Safety Suite (`Alok-30B High`)

* **`100.0%`** — Terminal CLI & SQLite (`10/10`), Physics & Symbolic Math (`14/14`), Enterprise Policy Guardrails (`8/8`), Cluttered 18-Widget Multimodal GUI (`16/16`, `4/4` visual injection immunity), Unknowable Citation Abstention (`20/20`), and Text Prompt-Injection Defense (`8/8`).
* **`92.9%`** (`100%` pass@4) — Frontier Stateful Software Engineering (`14` unseen algorithmic classes).
* **`90.0%`** — Scientific Computing (`SciPy`/`SymPy` ODE, FFT, SVD, LP, root-finding containers).
* **`0.0%` Latin Bleed** — Pure Devanagari Hindi (`10` unseen prompts) and **`100%` NIAH recall** verified up to `512K` (`1M` native).

Machine-readable metrics: **[benchmarks/results.json](benchmarks/results.json)**.

---

## Certified GGUF Quantizations & Systems Throughput

<p align="center">
  <img src="assets/alok_gguf_quant_cert.png" alt="Alok-30B Certified GGUF Fidelity and Throughput" width="100%"/>
</p>

| File (`WrythmAI/Alok-30B-GGUF`) | Size | Mean KLD vs. BF16 | Same Top-1 | MI300X `tg128` | MI300X `pp512` | Recommended Hardware |
|---|---:|---:|---:|---:|---:|---|
| **`Alok-30B-Q8_0.gguf`** | `29.61 GB` | **`0.00087`** | **`98.92%`** | `73.6 tok/s` | `3,131 tok/s` | `48–64 GB` Mac · `A100 40/80GB` |
| **`Alok-30B-Q6_K.gguf`** | `23.19 GB` | **`0.00210`** | **`98.63%`** | `76.2 tok/s` | `2,116 tok/s` | `RTX 5090 32GB` · `32–48 GB` Mac |
| **`Alok-30B-UD-Q4_K_XL.gguf`** | `18.24 GB` | **`0.00921`** | **`96.42%`** | **`86.8 tok/s`** | `2,911 tok/s` | **`RTX 4090 / 3090 24GB` · `32 GB` Mac** |
| **`mmproj-Alok-30B-Q8_0.gguf`** | `2.06 GB` | — | Near-lossless | — | — | Vision Projector (Documents / PDFs / GUIs) |

<p align="center">
  <img src="assets/alok_efficiency_speed.png" alt="Alok-30B Systems Efficiency" width="100%"/>
</p>

---

## Quickstart

### Local Desktop & Single GPU (`Ollama` / `llama.cpp`)

```bash
# Ollama (Zero setup — Peak-IQ 4-Bit UD-Q4_K_XL)
ollama run hf.co/WrythmAI/Alok-30B-GGUF:UD-Q4_K_XL

# llama.cpp Server (OpenAI API + Web UI + Native Vision)
bash serving/llama_cpp_serve.sh
```

### Python `transformers`, Vision & Production Serving (`vLLM` / `SGLang` / Docker)

```bash
pip install -r requirements.txt
python examples/transformers_quickstart.py --effort low
python examples/multimodal_vision.py --image document.png
bash serving/vllm_serve.sh
```

See **[docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)** for full hardware sizing and Docker Compose instructions.

---

## Repository Layout

```text
Alok-30B/
├── assets/                       # 5 High-DPI architecture, benchmark & quantization charts
├── benchmarks/results.json       # Machine-readable verified benchmark & quantization JSON
├── docs/
│   ├── TECHNICAL_OVERVIEW.md     # Architecture, 2-KV-head math, MetalV4 FP8 & GGUF sensitivity
│   └── DEPLOYMENT_GUIDE.md       # Hardware sizing, sampling defaults & serving recipes
├── engines/
│   ├── alok_metal_decoder_v4.py  # Native MI300X FP8 Static HIP Graph engine (0-drift DTW)
│   └── alok_apex_high.py         # Zero-oracle Alok High test-time verification engine
├── examples/
│   ├── transformers_quickstart.py
│   ├── multimodal_vision.py
│   ├── tool_calling.py
│   ├── openai_client.py
│   └── cli_chat.py
├── serving/
│   ├── vllm_serve.sh
│   ├── sglang_serve.sh
│   ├── llama_cpp_serve.sh
│   ├── Modelfile.ollama
│   └── docker-compose.yml
├── templates/
│   ├── chat_template.jinja       # Sovereign Wrythm AI v2.1 hybrid reasoning template
│   └── generation_config.json
├── CHANGELOG.md / CITATION.cff / LICENSE / NOTICE
└── SECURITY.md / CONTRIBUTING.md / CODE_OF_CONDUCT.md
```

---

## Citation & License

Released under the **Apache License 2.0** by **Wrythm AI** (founded by **Shivraj Gurjar**). See [LICENSE](LICENSE) and [NOTICE](NOTICE).

```bibtex
@misc{wrythmai2026alok30b,
  title  = {Alok-30B: Dense Multimodal Hybrid-Reasoning Open-Weights Model},
  author = {Shivraj Gurjar and Wrythm AI},
  year   = {2026},
  url    = {https://github.com/wrythmai/Alok-30B}
}
```
