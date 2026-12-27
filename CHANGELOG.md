# Changelog

## [2.0.0] - 2026-12-27
### Added
- Upgraded backbone to `Muse-Glimmer-1.5-30B` (`29.78B` dense, 52 layers, `1M` native context, pristine `1.8B ViT-G/14` Image + Video encoder).
- Shipped `chat_template.jinja` v3 (`off=0`, `low=8`, `medium=96`, `high=512`) and zero-penalty `generation_config.json` (`temp=1.0, top_p=0.95, top_k=64, repetition_penalty=1.0`).
- Completed 11-relay MI300X training & `ED-SVD` spectral consolidation (`0` NaN/Inf, `0.00466 nats` low-entropy KL).
- Published 1.5-matched DFlash-2 drafters (`WrythmAI/Alok-30B-assistant` BF16 & `dflash-Alok-30B-INT4-Q4_K.gguf`, verified `2.43x` lossless speedup at `197.7 tok/s`).
- Published 128-chunk imatrix GGUF suite (`Q8_0`, `Q6_K`, `UD-Q4_K_XL`, `UD-IQ4_XS` `14.99 GiB`) + fresh 1.5 Image+Video `mmproj` projectors (`BF16` & `Q8_0`).
- Upgraded all serving scripts, Docker Compose, AST-safe tool calling, Image+Video multimodal script, CLI `/think` toggle, and added `examples/alok_sv_verifier.py`.

## [1.2.0] - 2026-11-15
- Initial public release of Alok-30B v1.x weights, GGUFs, and serving utilities.
