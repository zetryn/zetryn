"""
Dataset cleaner — hapus sample yang tidak relevan dengan crypto/finance/web3.
Jalankan: conda run -n zetryn python dataset/scripts/clean_dataset.py
"""

import json
import random
from pathlib import Path

random.seed(42)
PROCESSED_DIR = Path(__file__).parent.parent / "processed"

# Keyword SPESIFIK crypto/web3/trading — harus ada minimal 1
CRYPTO_KEYWORDS = [
    # Crypto assets
    "bitcoin", "btc", "ethereum", "eth", "solana", "sol", "bnb",
    "xrp", "doge", "pepe", "shib", "avax", "matic", "link",
    "crypto", "cryptocurrency", "altcoin", "token", "coin",
    # DeFi & Web3
    "defi", "blockchain", "web3", "nft", "dao", "dex", "cex",
    "uniswap", "aave", "staking", "yield farming", "liquidity pool",
    "smart contract", "on-chain", "gas fee", "wallet",
    # Trading spesifik
    "ohlcv", "candlestick", "rsi", "macd", "bollinger",
    "funding rate", "open interest", "liquidation", "leverage",
    "take profit", "stop loss", "orderbook", "market cap",
    # Memecoin
    "memecoin", "meme coin", "pumpfun", "rug pull", "honeypot",
    # Function calls kita
    "get_price", "get_ohlcv", "get_indicators", "scan_memecoin",
    "execute_trade", "get_funding_rate", "get_wallet_balance",
    # Polymarket
    "polymarket", "prediction market",
]

FINANCE_KEYWORDS = [
    "stock", "equity", "bond", "forex", "interest rate", "inflation",
    "earnings", "revenue", "balance sheet", "cash flow", "dividend",
    "ipo", "hedge fund", "commodity", "futures", "options",
    "exchange rate", "monetary policy", "fiscal", "gdp",
    "investment", "portfolio", "asset management", "fund",
]

# Pattern yang LANGSUNG discard — jelas tidak relevan
DISCARD_PATTERNS = [
    "working from home", "save money this winter",
    "liver cancer", "cancer", "medical", "health condition",
    "restaurant", "whole foods", "grocery", "recipe",
    "hotel", "airbnb", "getaway", "vacation", "travel destination",
    "workout", "fitness", "exercise routine",
    "chicago, il", "new york city", "seattle",
    "organic apples", "vegan cheese",
    "power bi", "cisco systems",
    "working long hours",
]


def is_relevant(sample: dict) -> bool:
    user_msg = next(
        (m["content"] for m in sample["messages"] if m["role"] == "user"), ""
    ).lower()
    assistant_msg = next(
        (m["content"] for m in sample["messages"] if m["role"] == "assistant"), ""
    ).lower()
    combined = user_msg + " " + assistant_msg

    # Hard discard — cek di user message dan assistant
    if any(kw in combined for kw in DISCARD_PATTERNS):
        return False

    # Harus ada minimal 1 keyword crypto ATAU finance di user message
    # (bukan di combined — agar tool_call dari Hermes non-crypto tidak lolos)
    return (
        any(kw in user_msg for kw in CRYPTO_KEYWORDS) or
        any(kw in user_msg for kw in FINANCE_KEYWORDS)
    )


def clean_and_rebuild():
    all_clean = []
    all_removed = 0

    for fname in ["layer2_train.jsonl", "layer2_eval.jsonl",
                  "train_merged.jsonl", "eval_merged.jsonl"]:
        path = PROCESSED_DIR / fname
        if not path.exists():
            continue
        data = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        clean = [s for s in data if is_relevant(s)]
        removed = len(data) - len(clean)
        all_removed += removed
        all_clean.extend(clean)
        print(f"  {fname:<30} {len(data):>6} → {len(clean):>6} (removed {removed})")

    # Rebuild final dataset
    random.shuffle(all_clean)
    split     = int(len(all_clean) * 0.9)
    train     = all_clean[:split]
    eval_     = all_clean[split:]

    (PROCESSED_DIR / "final_train.jsonl").write_text(
        "\n".join(json.dumps(s) for s in train)
    )
    (PROCESSED_DIR / "final_eval.jsonl").write_text(
        "\n".join(json.dumps(s) for s in eval_)
    )

    print(f"\n{'='*45}")
    print(f"  Total removed   : {all_removed:,} irrelevant samples")
    print(f"  final_train     : {len(train):,} samples")
    print(f"  final_eval      : {len(eval_):,} samples")
    print(f"  TOTAL CLEAN     : {len(all_clean):,} samples")


if __name__ == "__main__":
    print("zetryn/easfus-x-7b — Dataset Cleaner")
    print("=" * 45)
    clean_and_rebuild()
