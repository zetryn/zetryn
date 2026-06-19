# zetryn/easfus-x-1.0-7b

**Zetryn Easfus X** — Lightweight crypto AI agent optimized for fast execution, real-time web3 decisions, and on-chain interactions.

## Model Overview

| Property | Value |
|----------|-------|
| Version | 1.0 (stable) |
| Base Model | Qwen2.5-7B-Instruct |
| Fine-tune Method | QLoRA (rank=64, alpha=128) |
| Specialization | Crypto AI Agent — function calling, web3 tool use |
| Target Latency | <500ms inference |
| Context Length | 8192 tokens |
| Output Format | Structured JSON + chain-of-thought |

## Zetryn Model Family

| Model | Tier | Effort | Description |
|-------|------|--------|-------------|
| `zetryn/easfus-x-{N}.0-7b` | Light | Standard | Fast execution, low latency |
| `zetryn/easfus-lx-{N}.0-7b` | Light | Extended | Extended reasoning before action |
| `zetryn/medifus-x-{N}.0-14b` | Mid | Standard | Balanced analysis + agent |
| `zetryn/medifus-lx-{N}.0-14b` | Mid | Extended | Deep analysis hybrid |
| `zetryn/hardes-x-{N}.0-32b` | Heavy | Standard | Full analysis engine |
| `zetryn/hardes-lx-{N}.0-32b` | Heavy | Extended | Institutional-grade deep research |

## Capabilities

- Real-time technical analysis (OHLCV, indicators, pattern recognition)
- Function calling for DEX/CEX APIs
- On-chain data interpretation
- Trade execution reasoning (entry, SL, TP, position sizing)
- Memecoin narrative & sentiment detection
- Web3 wallet & contract interaction planning

## Quick Start

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Latest stable
model = AutoModelForCausalLM.from_pretrained("zetryn/easfus-x-1.0-7b")
tokenizer = AutoTokenizer.from_pretrained("zetryn/easfus-x-1.0-7b")

# Specific git tag
model = AutoModelForCausalLM.from_pretrained("zetryn/easfus-x-1.0-7b", revision="v1.0")
```

## Versioning Policy

Zetryn follows a **major-version-in-name** strategy:

| Phase | Location | Duration |
|-------|----------|----------|
| `alpha` / `beta` | GitHub only | Until QA passes |
| `stable` | GitHub + HuggingFace | Active |
| `deprecated` | HuggingFace (warning banner) | 90 days |
| `deleted` | Removed from HuggingFace | After 90 days |

Only **stable** releases are pushed to HuggingFace.
When a new major version releases, the previous version enters a **90-day deprecation window** before removal.
All history is preserved on [GitHub](https://github.com/zetryn) via versioned branches.

```
GitHub branches
├── stable/easfus-x-1.0   ← current stable
├── dev/easfus-x-2.0-alpha
└── dev/easfus-x-2.0-beta
```

## Changelog

| Version | Date | Notes |
|---------|------|-------|
| v1.0 | TBD | Initial stable release |

## Training

See `training/` directory for fine-tuning scripts and configs.
See `dataset/` directory for dataset preparation pipelines.

## License

Apache 2.0 — inherits from Qwen2.5 base model license.
