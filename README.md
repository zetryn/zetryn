# Zetryn AI

**Specialized language models for crypto, web3, and DeFi.**

Zetryn builds fine-tuned LLMs designed specifically for crypto trading agents, on-chain analysis, memecoin scanning, and web3 decision-making — where general-purpose models fall short.

---

## Model Family

| Model | Size | Tier | Status |
|-------|------|------|--------|
| [zetryn/easfus-x-1.0-7b](https://huggingface.co/zetryn/easfus-x-1.0-7b) | 7B | Light · Standard | 🔄 Training |
| zetryn/easfus-lx-1.0-7b | 7B | Light · Extended | 📋 Planned |
| zetryn/medifus-x-1.0-14b | 14B | Mid · Standard | 📋 Planned |
| zetryn/medifus-lx-1.0-14b | 14B | Mid · Extended | 📋 Planned |
| zetryn/hardes-x-1.0-32b | 32B | Heavy · Standard | 📋 Planned |
| zetryn/hardes-lx-1.0-32b | 32B | Heavy · Extended | 📋 Planned |

### Tier System

```
easfus  →  7B   lightweight, <500ms latency, real-time agent execution
medifus → 14B   balanced analysis + agent, mid-tier reasoning
hardes  → 32B   deep analysis, institutional-grade, high accuracy
```

### Effort Suffix

```
-x   standard   fast response, minimal reasoning overhead
-lx  extended   longer chain-of-thought before action
```

---

## Capabilities

- **Technical Analysis** — OHLCV pattern recognition, RSI/MACD/Bollinger interpretation, multi-timeframe confluence
- **Fundamental Analysis** — tokenomics evaluation, on-chain metrics, liquidity depth assessment
- **Memecoin Intelligence** — rug detection, honeypot scanning, KOL sentiment, narrative detection
- **Web3 Agent** — structured function calling for DEX/CEX APIs, wallet analysis, gas estimation
- **Prediction Markets** — Polymarket signal interpretation, crowd sentiment aggregation
- **Portfolio Management** — rebalancing recommendations, cross-chain position analysis

---

## Quickstart

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model     = AutoModelForCausalLM.from_pretrained("zetryn/easfus-x-1.0-7b")
tokenizer = AutoTokenizer.from_pretrained("zetryn/easfus-x-1.0-7b")

messages = [{"role": "user", "content": "Analyze BTC/USDT on 1h. Should I long or short?"}]
inputs   = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True)
outputs  = model.generate(inputs, max_new_tokens=512, temperature=0.7)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## Repository Structure

```
zetryn-ai/
├── easfus-x-7b/
│   ├── dataset/
│   │   └── scripts/          # data pipeline: generate, merge, clean
│   ├── training/
│   │   ├── configs/          # QLoRA hyperparameters
│   │   └── kaggle/           # training notebook (Kaggle T4 x2)
│   ├── inference/
│   │   ├── agent.py          # agentic loop with tool dispatch
│   │   └── prompts/          # system prompts
│   └── README.md
├── VERSIONING.md             # release & deprecation policy
└── CLAUDE.md                 # project conventions
```

---

## Training

All models are fine-tuned using **QLoRA** on top of open-source base models via [Unsloth](https://github.com/unslothai/unsloth).

| Model | Base | Method | Dataset |
|-------|------|--------|---------|
| easfus-x-1.0-7b | Qwen2.5-7B-Instruct | QLoRA r=64 | [zetryn/easfus-crypto-agent-dataset](https://huggingface.co/datasets/zetryn/easfus-crypto-agent-dataset) |
| medifus-x-1.0-14b | Qwen2.5-14B-Instruct | QLoRA r=64 | TBD |
| hardes-x-1.0-32b | DeepSeek-R1-Distill-Qwen-32B | QLoRA r=64 | TBD |

---

## Versioning Policy

Only **stable** releases are published to HuggingFace. Alpha and beta versions stay on GitHub branches.

```
dev/alpha  →  dev/beta  →  stable (HuggingFace)  →  deprecated 90 days  →  deleted
```

Major version bumps (1.0 → 2.0) create a new HuggingFace repo.
Minor updates (v1.1, v1.2) are tracked as git tags within the same branch.

See [VERSIONING.md](./VERSIONING.md) for full policy.

---

## Dataset

Training data is publicly available on HuggingFace:

**[zetryn/easfus-crypto-agent-dataset](https://huggingface.co/datasets/zetryn/easfus-crypto-agent-dataset)**

13,669 samples across three layers:
- **Layer 1** — Agent behavior: function calling, tool use, agentic reasoning
- **Layer 2** — Domain knowledge: finance Q&A, Polymarket predictions, memecoin sentiment

---

## License

Model weights follow the license of their respective base models (Apache 2.0 for Qwen2.5).
Code in this repository is licensed under [MIT](./LICENSE).
