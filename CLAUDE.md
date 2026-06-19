# Zetryn — Project Instructions for Claude

## Project Overview

Zetryn adalah organisasi AI yang membangun specialized LLM untuk domain crypto, web3, dan DeFi.
Semua model di-fine-tune dari open-source base models menggunakan QLoRA.

## Model Family

### Tier Names
| Tier | Nama | Size | Deskripsi |
|------|------|------|-----------|
| Light | `easfus` | 7B | Fast execution, low latency agent |
| Mid | `medifus` | 14B | Balanced analysis + agent |
| Heavy | `hardes` | 32B | Full analysis, institutional-grade |

> PENTING: Selalu tulis `medifus` bukan ~~medifush~~

### Effort Suffix
- `x` = standard (fast)
- `lx` = extended reasoning (lebih lambat, lebih akurat)

### Naming Convention
```
HuggingFace : zetryn/{tier}-{effort}-{MAJOR}.0-{size}b
GitHub branch: stable/{tier}-{effort}-{MAJOR}.0
               dev/{tier}-{effort}-{MAJOR}.{MINOR}-{alpha|beta}
Git tag      : v{MAJOR}.{MINOR}
```

### Contoh Lengkap
```
zetryn/easfus-x-1.0-7b       zetryn/easfus-lx-1.0-7b
zetryn/medifus-x-1.0-14b     zetryn/medifus-lx-1.0-14b
zetryn/hardes-x-1.0-32b      zetryn/hardes-lx-1.0-32b
```

## Versioning Policy

- Hanya **stable** yang di-push ke HuggingFace
- Alpha/beta hanya ada di GitHub
- MAJOR baru = repo HuggingFace baru (`easfus-x-2.0-7b`)
- MINOR baru = git tag saja (`v1.1`, `v1.2`), tidak buat repo baru
- Versi lama: `deprecated` tag + warning banner **90 hari** → hapus dari HuggingFace
- GitHub menyimpan semua history via branch `stable/` dan `dev/`

## Directory Structure

```
zetryn/
├── CLAUDE.md                     ← file ini
├── VERSIONING.md                 ← policy lengkap
└── easfus-x-7b/                  ← project model pertama
    ├── README.md
    ├── VERSIONING.md
    ├── dataset/
    │   ├── raw/                  ← data mentah
    │   ├── processed/            ← JSONL siap training
    │   └── scripts/
    │       ├── generate_agent_dataset.py
    │       ├── merge_datasets.py
    │       └── build_layer2.py
    ├── training/
    │   ├── configs/qlora_config.yaml
    │   └── colab/train_easfus_x_7b.ipynb
    ├── inference/
    │   ├── agent.py
    │   └── prompts/system_prompt.txt
    └── scripts/
        └── setup_local.sh
```

## Dataset

HuggingFace repo: `zetryn/easfus-crypto-agent-dataset`

| File | Samples | Keterangan |
|------|---------|------------|
| `final_train.jsonl` | 21,361 | Dipakai untuk training |
| `final_eval.jsonl` | 2,374 | Dipakai untuk evaluasi |

Dataset terdiri dari Layer 1 (agent behavior) + Layer 2 (domain knowledge):
- Layer 1: zetryn synthetic + hermes function-calling + sentient crypto agent
- Layer 2: finance instruct + polymarket prediction + memecoin tweets

Format: ShareGPT (`messages` array dengan role system/user/assistant)

## Tech Stack

| Kebutuhan | Tool |
|-----------|------|
| Environment | conda (`conda activate zetryn`) |
| Fine-tuning | Unsloth + QLoRA + TRL |
| Training cloud | Kaggle (gratis, T4 GPU) atau RunPod |
| Serving | vLLM (prod) / Ollama (dev) |
| Dataset hub | HuggingFace Datasets |
| Model hub | HuggingFace Models |
| Experiment tracking | WandB |

## Base Models

| Zetryn Model | Base Model |
|-------------|-----------|
| easfus (7B) | Qwen2.5-7B-Instruct |
| medifus (14B) | Qwen2.5-14B-Instruct |
| hardes (32B) | DeepSeek-R1-Distill-Qwen-32B |

## HuggingFace

- Username: `zetryn` (lowercase)
- Dataset: `zetryn/easfus-crypto-agent-dataset`
- Token disimpan di: `~/.cache/huggingface/token`
- Login: `hf auth login`

## Environment

- OS: Linux
- Python: 3.11 (conda env: `zetryn`)
- Local GPU: tidak ada NVIDIA (AMD integrated only)
- Training: cloud (Kaggle / RunPod)
- Inference local: Ollama dengan model quantized

## Workflow Training

```
1. Prepare dataset lokal
2. Upload ke zetryn/easfus-crypto-agent-dataset
3. Buka Kaggle notebook
4. Training ~15-20 jam (T4 x2 Kaggle)
5. Push model ke zetryn/easfus-x-1.0-7b
6. Test inference
7. Jika lulus QA → tag v1.0 → stable
```
