"""
Merge external HuggingFace datasets dengan dataset Zetryn.
Mengkonversi berbagai format ke ShareGPT standar kita.

Jalankan: conda run -n zetryn python dataset/scripts/merge_datasets.py
"""

import json
import random
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

PROCESSED_DIR = Path(__file__).parent.parent / "processed"
SYSTEM_PROMPT  = (Path(__file__).parent.parent / "../inference/prompts/system_prompt.txt").read_text()


# ── Converter functions ────────────────────────────────────────────────────────

def convert_hermes(sample: dict) -> dict | None:
    """NousResearch/hermes-function-calling-v1 → ShareGPT format."""
    conversations = sample.get("conversations", [])
    if not conversations:
        return None

    messages = []
    for msg in conversations:
        role = msg.get("from", "")
        content = msg.get("value", "")

        if role == "system":
            # Ganti system prompt mereka dengan system prompt Easfus
            messages.append({"role": "system", "content": SYSTEM_PROMPT})
        elif role == "human":
            messages.append({"role": "user", "content": content})
        elif role == "gpt":
            messages.append({"role": "assistant", "content": content})
        else:
            continue

    # Pastikan ada minimal system + user + assistant
    roles = [m["role"] for m in messages]
    if "system" not in roles or "user" not in roles or "assistant" not in roles:
        return None

    return {"messages": messages}


def convert_sentient_crypto(sample: dict) -> dict | None:
    """SentientAGI/crypto-agent-safe-function-calling → ShareGPT format."""
    query = sample.get("query", "")
    thinking = sample.get("thinking trajectory", "")
    answers = sample.get("answers", "[]")
    domain = sample.get("domain", "")
    attack = sample.get("attack", "")

    # "None" (string) = sample legitimate, ambil semua
    # "memory injection" = adversarial, skip
    if str(attack) != "None":
        return None

    try:
        tool_calls = json.loads(answers) if isinstance(answers, str) else answers
    except json.JSONDecodeError:
        return None

    # Build tool_call string
    tool_call_str = "\n".join(
        f'<tool_call>\n{json.dumps(tc)}\n</tool_call>'
        for tc in tool_calls
    )

    assistant_content = f"{thinking}\n\n{tool_call_str}" if thinking else tool_call_str

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
            {"role": "assistant", "content": assistant_content},
        ]
    }


# ── Load & convert ─────────────────────────────────────────────────────────────

def load_and_convert() -> list[dict]:
    all_samples = []

    # 1. Dataset sintetis kita sendiri
    print("\n[1/3] Loading Zetryn synthetic dataset...")
    for split in ["train.jsonl", "eval.jsonl"]:
        path = PROCESSED_DIR / split
        if path.exists():
            data = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            all_samples.extend(data)
            print(f"      {split}: {len(data)} samples")

    # 2. Hermes function calling (konversi format)
    print("\n[2/3] Loading NousResearch/hermes-function-calling-v1...")
    try:
        hermes = load_dataset("NousResearch/hermes-function-calling-v1", split="train")
        converted = 0
        for sample in tqdm(hermes, desc="Converting Hermes"):
            result = convert_hermes(sample)
            if result:
                all_samples.append(result)
                converted += 1
        print(f"      Converted: {converted}/{len(hermes)} samples")
    except Exception as e:
        print(f"      Skipped: {e}")

    # 3. Crypto agent dataset
    print("\n[3/3] Loading SentientAGI/crypto-agent-safe-function-calling...")
    try:
        crypto_ds = load_dataset("SentientAGI/crypto-agent-safe-function-calling", split="train")
        converted = 0
        for sample in tqdm(crypto_ds, desc="Converting Crypto"):
            result = convert_sentient_crypto(sample)
            if result:
                all_samples.append(result)
                converted += 1
        print(f"      Converted: {converted}/{len(crypto_ds)} samples")
    except Exception as e:
        print(f"      Skipped: {e}")

    return all_samples


def save_merged(samples: list[dict], train_ratio: float = 0.9) -> None:
    random.seed(42)
    random.shuffle(samples)

    split = int(len(samples) * train_ratio)
    train = samples[:split]
    eval_ = samples[split:]

    train_path = PROCESSED_DIR / "train_merged.jsonl"
    eval_path  = PROCESSED_DIR / "eval_merged.jsonl"

    train_path.write_text("\n".join(json.dumps(s) for s in train))
    eval_path.write_text("\n".join(json.dumps(s) for s in eval_))

    print(f"\n=== Merged Dataset Saved ===")
    print(f"  train_merged.jsonl : {len(train)} samples")
    print(f"  eval_merged.jsonl  : {len(eval_)} samples")
    print(f"  Total              : {len(samples)} samples")
    print(f"  Saved to           : {PROCESSED_DIR}")


if __name__ == "__main__":
    print("zetryn/easfus-x-7b — Dataset Merger")
    print("=" * 40)
    samples = load_and_convert()
    save_merged(samples)
