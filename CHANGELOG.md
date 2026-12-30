# Changelog

## [2.0.0] - 2026-12-30
### Added & Verified
- Published **9 live Hugging Face Official Dataset Leaderboards** (`.eval_results/*.yaml` on `WrythmAI/Alok-30B`): GPQA Diamond `91.41%`, IFStruct v1.0 `96.90%` (zero grammar), AIME 2026 `95.83%`, AIME 2025 `95.83%`, HMMT Feb 2026 `87.88%`, GSM8K `97.04%`, MMLU-Pro `85.90%`, MMMU-Pro Vision `77.63%`, IFBench `75.67%`.
- Added verified vaulted standards: MATH-500 `99.20%`, IFEval `91.31%` / `93.46%`, LiveCodeBench v6 `91.19%` / `89.14%`, EvalPlus HumanEval `99.39%` / `93.90%+`, MBPP `96.03%` / `79.89%+`.
- Built exact FP32→BF16 consolidated upgrade on `Muse-Glimmer-1.5-30B` (`29,776,626,688` params, `0` NaN/Inf, `809/809` `ViT-G/14` tensors pristine, `+24.17%` at `-38.7%` tokens on Relay 10A, `100.0%` Adv-SWE).
- Shipped 4/4 **128-chunk imatrix** GGUF suite (`Q8_0` `27.58 GiB`, `Q6_K` `22.26 GiB`, `UD-Q4_K_XL` `18.98 GiB`, `UD-IQ4_XS` `14.99 GiB` 16 GB VRAM fit) — flat `96.0%` MATH-100 retention across all 4 tiers.
- Verified lossless `DFlash-2` acceleration up to **`220.0 tok/s` (`3.07×`)** (`5.54 GB` BF16 assistant + `1.88 GB` INT4 GGUF drafter).
- Upgraded `assets/` to 6 unified high-DPI PNG + standalone SVG showcase charts, synced `benchmarks/results.json`, `docs/`, `NOTICE`, and GitHub org profile.
