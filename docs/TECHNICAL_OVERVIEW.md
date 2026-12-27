# Alok-30B v2.0 — Technical Overview

**Alok-30B** is Wrythm AI's 30B dense multimodal reasoning model (founded by Shivraj Gurjar), built on the 52-layer `Muse-Glimmer-1.5-30B` hybrid-attention architecture (`29,776,626,688` total parameters, `1,048,576` native context window, and an untouched `1.8B ViT-G/14` image + video vision encoder).

## 1. Architecture & 4-Mode Reasoning Control
- **Backbone:** 52 dense Transformer layers in a 3:1 hybrid layout — **39 Local Sliding-Window Attention layers** interleaved with **13 Global Full-Attention layers** (`[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]`), using 2-KV-head Grouped-Query Attention (GQA).
- **Multimodal Tower:** All `809` tensors of the `1.8B ViT-G/14` image & video encoder remain mathematically untouched (`0` delta).
- **Native 4-Mode Reasoning Ladder (`chat_template.jinja` v3):** `off` (`0` tokens instant), `low` (`8`), `medium` (`96`), and `high` (`512`, matching upstream `xhigh=512`).

## 2. 11-Relay Orthogonal Post-Training & Consolidation Stack
1. **Null-Space Sovereign Foundation (`NS-SVD`, `A1/B1`):** Locks identity, prompt-injection defense, Pure Devanagari Hindi, and `off=0` routing strictly orthogonal to the top-128 reasoning subspace (`92.61%` reasoning energy protected).
2. **`InfoDens-CoT` & `DIV-RLVR`:** Compresses redundant self-talk while preserving full symbolic depth on hard tasks (`ADRA` difficulty-aware allocation).
3. **Observation-Masked Multi-Turn `Agent-SMEPO` & `Two-Axis Causal MT-RGPO`:** Trained on executed Bash/Python debugging, regression-gated multi-file repositories (`Adv-SWE`), computational science (`SciLoop`), and cross-document enterprise reconciliation (`Briefcase`), masking 100% of environment output tokens.
4. **Layer-40 `EpiGate-Probe` + Entropy-Partitioned KL Trust Region:** Internal certainty probe (`0.7905` 5-fold CV AUROC) paired with tight low-entropy KL locking and unlocked high-entropy strategic forks.
5. **Topology-Aware `Spec-Grad SVD` (`r=96` Global / `r=48` Local):** Captures `61.48%` of held-out multi-turn reasoning energy vs `0.75%` for random LoRA (`81.5x` stronger), focusing `2x` rank and `1.5x` LR on the 13 Global Full-Attention layers.
6. **Eigen-Deconflicted Dual-SVD (`ED-SVD`) Consolidation:** Consolidates all multi-stage intelligence updates via exact thin `QR-SVD`, damping constructive overshoot (`77,117` modes) and projecting strictly orthogonal to `A1` (`Max |V_m @ Q1| = 6.02e-09`), keeping low-entropy KL drift at `0.00466 nats` with exact FP32->BF16 folding (`0` NaN/Inf).

## 3. Lossless Speculative Decoding & 128-Chunk Imatrix GGUFs
- **DFlash-2 Compatibility:** Tight low-entropy KL (`0.00466 nats`) preserves seamless compatibility with our 1.5-matched DFlash-2 drafters (`WrythmAI/Alok-30B-assistant` and `dflash-Alok-30B-INT4-Q4_K.gguf`), verified at **`2.43x` lossless decode speedup** (`81.3 -> 197.7 tok/s` on MI300X `UD-Q4_K_XL`).
- **128-Chunk Multi-Domain Imatrix (`alok_v2_imatrix.dat`):** Calibrated across Olympiad math, contest code, multi-turn SWE, computational physics, and Pure Hindi, explicitly protecting `token_embd`, `output.weight`, and 2-KV-head GQA `attn_k/v` tensors.
