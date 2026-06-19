"""
Dataset merger for easfus v1.1
Combines v1.0 final dataset + layer3 (DeFi, multi-turn, error recovery, on-chain)

Run:
  conda run -n zetryn python dataset/scripts/build_layer3.py
  conda run -n zetryn python dataset/scripts/merge_v1_1.py
"""

import json
import random
from pathlib import Path

random.seed(42)

PROCESSED_DIR = Path(__file__).parent.parent / "processed"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        print(f"  [SKIP] Not found: {path.name}")
        return []
    data = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    print(f"  [OK]  {path.name}: {len(data)} samples")
    return data


def main():
    print("zetryn/easfus-x-7b — v1.1 Dataset Merge")
    print("=" * 45)

    print("\n[1/2] Loading v1.0 final dataset...")
    v1_train = load_jsonl(PROCESSED_DIR / "final_train.jsonl")
    v1_eval  = load_jsonl(PROCESSED_DIR / "final_eval.jsonl")

    print("\n[2/2] Loading Layer 3 (v1.1 additions)...")
    l3_train = load_jsonl(PROCESSED_DIR / "layer3_train.jsonl")
    l3_eval  = load_jsonl(PROCESSED_DIR / "layer3_eval.jsonl")

    train = v1_train + l3_train
    eval_ = v1_eval  + l3_eval

    random.shuffle(train)
    random.shuffle(eval_)

    out_train = PROCESSED_DIR / "v1_1_train.jsonl"
    out_eval  = PROCESSED_DIR / "v1_1_eval.jsonl"

    out_train.write_text("\n".join(json.dumps(s) for s in train))
    out_eval.write_text("\n".join(json.dumps(s) for s in eval_))

    print(f"\n=== v1.1 Dataset Ready ===")
    print(f"  v1.0 train  : {len(v1_train):,}")
    print(f"  Layer 3     : +{len(l3_train):,}")
    print(f"  v1.1 train  : {len(train):,} → v1_1_train.jsonl")
    print(f"  v1.1 eval   : {len(eval_):,} → v1_1_eval.jsonl")
    print(f"\nNext: upload v1_1_train.jsonl + v1_1_eval.jsonl ke HuggingFace")
    print(f"  hf upload zetryn/easfus-crypto-agent-dataset {PROCESSED_DIR}/v1_1_train.jsonl v1_1_train.jsonl")
    print(f"  hf upload zetryn/easfus-crypto-agent-dataset {PROCESSED_DIR}/v1_1_eval.jsonl v1_1_eval.jsonl")


if __name__ == "__main__":
    main()
