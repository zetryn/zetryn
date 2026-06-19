# Zetryn Model Architecture & Design Philosophy

## Overview

Zetryn builds specialized LLMs for crypto, web3, and DeFi — fine-tuned from open-source base models using QLoRA. This document explains the design decisions behind the model family: why models differ across versions, effort variants, and tiers.

---

## 1. Version Progression (1.0 → 2.0 → 3.0)

Each major version represents a meaningful leap in capability, not just a routine update.

### What changes across versions

| Version | Focus | Example Changes |
|---------|-------|----------------|
| **1.0** | Baseline | First working crypto agent, 11 tools, 12k training samples |
| **2.0** | Better capability | Larger + higher quality dataset, improved LoRA config, better tool accuracy |
| **3.0** | Architecture upgrade | New base model (e.g. Qwen2.5 → Qwen3), better reasoning distillation |
| **4.0+** | New modalities | Chart image analysis (multi-modal), RLHF/DPO alignment, voice input |

### What stays the same

- Model name prefix (`easfus`, `medifus`, `hardes`)
- Core identity and tool interface
- Serving infrastructure (vLLM compatible)
- API contract — callers don't need to change code between versions

### When to bump MAJOR

A new major version is warranted when:
- **Base model changes** (Qwen2.5-7B → Qwen3-7B)
- **Paradigm shift** (adding multi-modal, switching from SFT-only to RLHF)
- **Breaking change** in tool calling format or system prompt structure
- **Significant capability jump** that makes previous version clearly obsolete

Minor improvements (more data, tweaked hyperparameters, small dataset additions) are tracked as git tags (`v1.1`, `v1.2`) within the same stable branch — not a new HuggingFace repo.

---

## 2. Effort Variants: `-x` vs `-lx`

Every model tier ships in two effort variants optimized for different use cases.

### Standard (`-x`)

```
zetryn/easfus-x-1.0-7b
```

- **Behavior:** Direct response — perceive input, select tool or answer immediately
- **Latency:** ~200-500ms (target)
- **Use case:** Real-time trading bots, price alerts, quick portfolio checks, live agent loops
- **Training data:** Standard Q&A + tool calling examples

### Extended Reasoning (`-lx`)

```
zetryn/easfus-lx-1.0-7b
```

- **Behavior:** Explicit chain-of-thought before final action — reasons through the problem step by step, then executes
- **Latency:** ~2-8 seconds (acceptable for deep analysis)
- **Use case:** Institutional-grade analysis, complex DeFi strategy evaluation, risk assessment reports
- **Training data:** Standard data + reasoning traces (thinking steps before answer)

### How `-lx` reasoning works

The model generates an internal monologue before committing to an action:

```
User: Should I long ETH here at $3,240?

[lx reasoning trace]
- Current price $3,240, 20W SMA at $3,180 → price above SMA, slight premium
- RSI 48.2 → neutral, not overbought
- BTC dominance 54% → not alt season yet, ETH may lag BTC
- Whale netflow: +$2.4M inflow past 24h → accumulation signal
- Risk: potential BTC correction could drag ETH down 8-12%
- Conclusion: cautious long entry acceptable with tight stop at $3,050

[final response]
Cautious long at current levels is reasonable...
```

The `-x` variant skips the trace and goes directly to the final response — faster but less transparent.

### Technical implementation

`-lx` models are trained with datasets containing explicit `<think>...</think>` blocks before the assistant response, similar to DeepSeek-R1's distillation approach. This teaches the model to allocate more compute to reasoning before acting.

---

## 3. Model Hierarchy: easfus vs medifus vs hardes

The three tiers differ not just in size but in **base architecture and inherent capability**.

### Tier overview

| Tier | Model | Size | Base Model | Architecture |
|------|-------|------|-----------|-------------|
| **Light** | easfus | 7B | Qwen2.5-7B-Instruct | 28 layers, 3.5B active |
| **Mid** | medifus | 14B | Qwen2.5-14B-Instruct | 48 layers, 7B active |
| **Heavy** | hardes | 32B | DeepSeek-R1-Distill-Qwen-32B | 64 layers, reasoning-distilled |

### easfus — 7B Light

Built on Qwen2.5-7B-Instruct, optimized for speed and efficiency.

- **Strength:** Sub-second response, low VRAM (runs on consumer GPUs via quantization), cost-efficient for high-frequency agent tasks
- **Weakness:** Limited reasoning depth on complex multi-step problems
- **Target:** Retail traders, automated bots, mobile/edge deployment (quantized GGUF)
- **Serving:** Ollama (dev), vLLM (prod), 4-bit GGUF ~4GB

### medifus — 14B Mid

Built on Qwen2.5-14B-Instruct, the balanced workhorse.

- **Strength:** Noticeably better reasoning than 7B, handles longer context and more complex analysis, still fast enough for semi-realtime use
- **Weakness:** ~2x VRAM and cost vs easfus
- **Target:** Semi-automated trading systems, portfolio managers, daily briefing generation
- **Serving:** vLLM with A100 40GB recommended

### hardes — 32B Heavy

Built on **DeepSeek-R1-Distill-Qwen-32B** — this is what makes hardes architecturally distinct.

- **Base model is already reasoning-distilled:** DeepSeek-R1-Distill has been trained via knowledge distillation from R1 (a large reasoning model). This means hardes inherits strong chain-of-thought reasoning **before any Zetryn fine-tuning** — it's not just bigger, it thinks differently.
- **Strength:** Institutional-grade analysis, multi-step DeFi strategy, deep fundamental research, highest accuracy
- **Weakness:** Requires A100 80GB or H100 for serving, expensive, slow (~5-15s per response)
- **Target:** Hedge funds, quant desks, research reports, complex on-chain forensics
- **Serving:** vLLM on A100 80GB / H100

### Why hardes uses DeepSeek-R1-Distill instead of Qwen2.5-32B

Qwen2.5-32B-Instruct exists and is a strong model, but for hardes — positioned as the "institutional-grade" tier — reasoning depth matters more than raw instruction-following. DeepSeek-R1-Distill-Qwen-32B carries distilled reasoning traces from a much larger model (R1), giving hardes a structural advantage in:

- Multi-step financial reasoning
- Identifying logical inconsistencies in DeFi protocols
- Generating defensible, traceable analysis

This aligns with hardes being the `-lx` natural counterpart — even the `-x` variant of hardes reasons more deeply than medifus-lx.

---

## 4. Capability Matrix

| Capability | easfus | medifus | hardes |
|-----------|--------|---------|--------|
| Real-time price + TA | ✅ Fast | ✅ Fast | ✅ |
| Multi-tool agent loop | ✅ | ✅ | ✅ |
| DeFi protocol analysis | ⚠️ Basic | ✅ Good | ✅ Deep |
| On-chain forensics | ⚠️ Basic | ✅ Good | ✅ Expert |
| Institutional report | ❌ | ⚠️ Adequate | ✅ |
| Multi-step reasoning | ⚠️ | ✅ | ✅ Expert |
| Edge/mobile deployment | ✅ | ❌ | ❌ |
| Cost efficiency | ✅✅✅ | ✅✅ | ✅ |

---

## 5. Recommended Usage by Role

| Role | Recommended Model |
|------|------------------|
| Retail trader bot | `easfus-x` |
| DeFi power user | `easfus-lx` or `medifus-x` |
| Quantitative analyst | `medifus-lx` |
| Institutional desk | `hardes-x` or `hardes-lx` |
| Research / forensics | `hardes-lx` |
| Resource-constrained (local) | `easfus-x` quantized via Ollama |
