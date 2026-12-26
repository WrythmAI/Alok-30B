# Changelog — Alok-30B

## [v1.0.0] — 2026-12-26

### Official Open-Weights Release (Apache License 2.0)
* **Flagship Weights (`WrythmAI/Alok-30B`):** Released exact `29,776,626,688`-parameter dense `BF16` multimodal hybrid-reasoning master (`12` shards, `59.58 GB`) with native `1.8B` ViT-G/14 vision encoder and `1M`-token context window.
* **Sovereign Chat Template v2.1:** Embedded unified 4-mode `reasoning_effort` dial (`off` / `low` / `medium` / `high`) and native `<atem:function_calls>` tool calling.
* **Official `imatrix` GGUFs (`WrythmAI/Alok-30B-GGUF`):** Released single-file `Q8_0` (`0.00087` KLD, `98.92%` Top-1), `Q6_K` (`0.00210` KLD, `98.63%` Top-1), sensitivity-protected `UD-Q4_K_XL` (`0.00921` KLD, `96.42%` Top-1), `mmproj` (`Q8_0` & `BF16`), and `alok_imatrix.gguf`.
* **Production Engines & Speculative Assistant (`WrythmAI/Alok-30B-assistant`):** Released `AlokMetalDecoderV4` (`0`-drift FP8 `DTW`), `Alok High` test-time verification engine (`alok_apex_high.py`), and synced `1.75 GB` `DFlash-2` drafter.
