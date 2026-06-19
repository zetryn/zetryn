"""
Layer 2 Dataset Builder — zetryn/easfus-x-7b
Mengkonversi 3 sumber dataset ke format ShareGPT:
  1. sujet-ai/Sujet-Finance-Instruct-177k  → domain knowledge finance/crypto
  2. kachoio/polymarket-5min-crypto        → prediksi arah harga
  3. Gopher-Lab/memecoin_all_tweets        → analisa sentimen memecoin

Jalankan: conda run -n zetryn python dataset/scripts/build_layer2.py
"""

import json
import random
import re
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

random.seed(42)

PROCESSED_DIR = Path(__file__).parent.parent / "processed"
SYSTEM_PROMPT = (Path(__file__).parent.parent / "../inference/prompts/system_prompt.txt").read_text()

# Batas sample per sumber agar dataset seimbang
MAX_FINANCE    = 15_000
MAX_POLYMARKET = 8_000
MAX_TWEETS     = 400     # pakai semua, memang sedikit


# ── Helper ────────────────────────────────────────────────────────────────────

def make_sample(user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def strip_html(text: str) -> str:
    """Hapus HTML tags dari teks tweet."""
    return re.sub(r"<[^>]+>", "", text).strip()


# ── Converter 1: Finance Instruct ─────────────────────────────────────────────

RELEVANT_TASKS = {"qa", "qa_with_context", "qa_conversation", "sentiment_analysis"}

# Konten harus mengandung minimal 1 keyword ini agar dipakai
FINANCE_CONTENT_KEYWORDS = [
    "bitcoin", "btc", "ethereum", "eth", "crypto", "blockchain",
    "token", "defi", "stock", "equity", "market", "trading",
    "investment", "fund", "portfolio", "asset", "bond", "forex",
    "interest rate", "inflation", "gdp", "earnings", "revenue",
    "balance sheet", "cash flow", "dividend", "ipo", "hedge",
    "commodity", "futures", "options", "derivative", "exchange",
    "financial", "bank", "monetary", "fiscal", "economy",
]

# Template pertanyaan ulang agar terasa natural sebagai crypto agent
FINANCE_USER_TEMPLATES = [
    "{question}",
    "As a crypto analyst, {question}",
    "From a trading perspective, {question}",
    "Help me understand: {question}",
]


def convert_finance_instruct(sample: dict) -> dict | None:
    task     = sample.get("task_type", "")
    user_msg = sample.get("user_prompt", "").strip()
    answer   = sample.get("answer", "").strip()

    if task not in RELEVANT_TASKS:
        return None
    if not user_msg or not answer:
        return None
    if len(answer) < 20 or len(answer) > 2000:
        return None

    # Wajib ada keyword finance/crypto di konten asli
    combined = (user_msg + " " + answer).lower()
    if not any(kw in combined for kw in FINANCE_CONTENT_KEYWORDS):
        return None

    template = random.choice(FINANCE_USER_TEMPLATES)
    user = template.format(question=user_msg)

    return make_sample(user, answer)


def load_finance_instruct(max_samples: int) -> list[dict]:
    print("\n[1/3] sujet-ai/Sujet-Finance-Instruct-177k")
    ds = load_dataset("sujet-ai/Sujet-Finance-Instruct-177k", split="train")

    # Filter task yang relevan dulu, lalu sample
    relevant = [s for s in ds if s.get("task_type") in RELEVANT_TASKS]
    print(f"      Relevan (task filter): {len(relevant):,} / {len(ds):,}")

    random.shuffle(relevant)
    subset = relevant[:max_samples]

    results = []
    for s in tqdm(subset, desc="      Converting"):
        r = convert_finance_instruct(s)
        if r:
            results.append(r)

    print(f"      Converted: {len(results):,} samples")
    return results


# ── Converter 2: Polymarket Price Prediction ──────────────────────────────────

COIN_NAMES = {
    "btc": "Bitcoin (BTC)",
    "eth": "Ethereum (ETH)",
    "sol": "Solana (SOL)",
    "xrp": "XRP",
    "doge": "Dogecoin (DOGE)",
    "bnb": "BNB",
    "hype": "HYPE",
}

POLYMARKET_USER_TEMPLATES = [
    "Polymarket data for {coin} in the 5-minute window {start} to {end}: "
    "volume=${volume:.0f}, liquidity=${liquidity:.0f}. "
    "Based on prediction market signals, will {coin} go Up or Down?",

    "Analyze this Polymarket 5-minute crypto market: "
    "Asset={coin}, Window={start}→{end}, "
    "Volume=${volume:.0f}, Liquidity=${liquidity:.0f}. "
    "What's the predicted direction?",

    "Given prediction market data — {coin}, time window {start} to {end}, "
    "market volume ${volume:.0f} with ${liquidity:.0f} liquidity — "
    "what direction does the crowd predict?",
]

OUTCOME_REASONING = {
    "Up": (
        "The prediction market resolved **Up**.\n\n"
        "**Signal Analysis:**\n"
        "- Market participants bet on upward movement\n"
        "- Volume and liquidity suggest conviction in direction\n"
        "- Short 5-minute window favors momentum continuation\n\n"
    ),
    "Down": (
        "The prediction market resolved **Down**.\n\n"
        "**Signal Analysis:**\n"
        "- Market participants anticipated downward pressure\n"
        "- Selling/hedging flow dominated in this window\n"
        "- Short-term bearish momentum confirmed by outcome\n\n"
    ),
}


def convert_polymarket(sample: dict) -> dict | None:
    slug     = sample.get("slug", "")
    outcome  = sample.get("outcome", "")
    volume   = sample.get("volume", 0) or 0
    liquidity = sample.get("liquidity", 0) or 0
    start    = str(sample.get("market_start", ""))[:16]
    end      = str(sample.get("market_end", ""))[:16]

    if not outcome or not slug:
        return None

    # Ekstrak nama coin dari slug (format: btc-updown-5m-...)
    coin_key = slug.split("-")[0].lower()
    coin     = COIN_NAMES.get(coin_key, coin_key.upper())

    template  = random.choice(POLYMARKET_USER_TEMPLATES)
    user      = template.format(
        coin=coin, start=start, end=end,
        volume=volume, liquidity=liquidity
    )

    reasoning = OUTCOME_REASONING.get(outcome, "")
    assistant = (
        f"{reasoning}"
        f"```json\n"
        f'{{\n'
        f'  "asset": "{coin}",\n'
        f'  "window": "{start} → {end}",\n'
        f'  "market_volume_usd": {volume:.2f},\n'
        f'  "market_liquidity_usd": {liquidity:.2f},\n'
        f'  "predicted_direction": "{outcome}",\n'
        f'  "signal_source": "polymarket_prediction_market",\n'
        f'  "confidence": "market_consensus"\n'
        f"}}\n"
        f"```"
    )

    return make_sample(user, assistant)


def load_polymarket(max_samples: int) -> list[dict]:
    print("\n[2/3] kachoio/polymarket-5-minute-crypto-up-down-markets")
    ds = load_dataset(
        "kachoio/polymarket-5-minute-crypto-up-down-markets",
        "markets"
    )

    all_rows = []
    for split_name, split_ds in ds.items():
        all_rows.extend(list(split_ds))

    print(f"      Total rows semua coin: {len(all_rows):,}")
    random.shuffle(all_rows)
    subset = all_rows[:max_samples]

    results = []
    for s in tqdm(subset, desc="      Converting"):
        r = convert_polymarket(s)
        if r:
            results.append(r)

    # Distribusi outcome
    ups   = sum(1 for r in results if '"Up"'   in r["messages"][2]["content"])
    downs = sum(1 for r in results if '"Down"' in r["messages"][2]["content"])
    print(f"      Converted: {len(results):,} (Up={ups}, Down={downs})")
    return results


# ── Converter 3: Memecoin Tweets ──────────────────────────────────────────────

TWEET_USER_TEMPLATES = [
    "Analyze this memecoin tweet and give a market signal assessment:\n\n\"{text}\"",
    "A crypto influencer tweeted: \"{text}\"\n\nWhat does this signal for the mentioned tokens?",
    "Evaluate the sentiment and trading implication of this tweet:\n\n\"{text}\"",
    "Tweet from @{username}: \"{text}\"\n\nBreak down the market sentiment.",
]


def build_tweet_analysis(tweet: dict) -> str:
    text      = tweet.get("Text", "").strip()
    cashtags  = re.findall(r'\$([A-Za-z]+)', tweet.get("HTML", "") + text)
    hashtags  = tweet.get("Hashtags", []) or []
    likes     = tweet.get("Likes", 0) or 0
    retweets  = tweet.get("Retweets", 0) or 0
    views     = tweet.get("Views", 0) or 0
    username  = tweet.get("Username", "unknown")

    # Tentukan sentiment sederhana berdasarkan kata kunci
    text_lower = text.lower()
    bullish_words = ["affordable", "bullish", "moon", "pump", "buy", "gem", "launch", "🚀", "🔥", "💎"]
    bearish_words = ["dump", "rug", "scam", "bearish", "sell", "dead", "⚠️"]
    bull_score = sum(1 for w in bullish_words if w in text_lower)
    bear_score = sum(1 for w in bearish_words if w in text_lower)

    if bull_score > bear_score:
        sentiment = "Bullish"
        implication = "Positive narrative building around mentioned tokens. Watch for short-term pump potential."
    elif bear_score > bull_score:
        sentiment = "Bearish/Warning"
        implication = "Negative signals detected. Exercise caution with mentioned tokens."
    else:
        sentiment = "Neutral/Informational"
        implication = "Informational tweet, minimal directional bias."

    engagement = likes + retweets * 3
    if engagement > 100:
        reach = "High reach — potential for viral spread"
    elif engagement > 20:
        reach = "Moderate reach"
    else:
        reach = "Low reach — niche audience"

    tokens = list(set(cashtags))[:5]

    assistant = (
        f"**Memecoin Tweet Analysis**\n\n"
        f"**Sentiment:** {sentiment}\n"
        f"**Mentioned tokens:** {', '.join(['$'+t for t in tokens]) if tokens else 'None detected'}\n"
        f"**Hashtags:** {', '.join(['#'+h for h in hashtags[:5]]) if hashtags else 'None'}\n"
        f"**Engagement:** {likes} likes · {retweets} RTs · {views:,} views → {reach}\n\n"
        f"**Market Signal:**\n{implication}\n\n"
        f"```json\n"
        f"{{\n"
        f'  "author": "@{username}",\n'
        f'  "sentiment": "{sentiment}",\n'
        f'  "tokens_mentioned": {json.dumps(tokens)},\n'
        f'  "engagement_score": {engagement},\n'
        f'  "signal": "{sentiment.split("/")[0].lower()}",\n'
        f'  "action": "monitor",\n'
        f'  "confidence": "low"\n'
        f"}}\n"
        f"```\n\n"
        f"**Note:** Single tweets are low-confidence signals. "
        f"Cross-reference with on-chain data and broader sentiment before trading."
    )
    return assistant


def convert_memecoin_tweet(sample: dict) -> dict | None:
    tweet = sample.get("Tweet", {})
    if not isinstance(tweet, dict):
        return None

    text     = tweet.get("Text", "").strip()
    username = tweet.get("Username", "")
    is_rt    = tweet.get("IsRetweet", False)

    if not text or is_rt or len(text) < 20:
        return None

    # Skip tweet yang hanya link
    if text.startswith("http") and len(text.split()) < 5:
        return None

    template = random.choice(TWEET_USER_TEMPLATES)
    user     = template.format(text=text[:280], username=username)
    assistant = build_tweet_analysis(tweet)

    return make_sample(user, assistant)


def load_memecoin_tweets() -> list[dict]:
    print("\n[3/3] Gopher-Lab/memecoin_all_tweets")
    ds = load_dataset("Gopher-Lab/memecoin_all_tweets_2024-08-08_10-48-28", split="train")
    print(f"      Total rows: {len(ds)}")

    results = []
    for s in tqdm(ds, desc="      Converting"):
        r = convert_memecoin_tweet(s)
        if r:
            results.append(r)

    print(f"      Converted: {len(results)} samples")
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def save_layer2(samples: list[dict]) -> None:
    random.shuffle(samples)
    split     = int(len(samples) * 0.9)
    train     = samples[:split]
    eval_     = samples[split:]

    train_path = PROCESSED_DIR / "layer2_train.jsonl"
    eval_path  = PROCESSED_DIR / "layer2_eval.jsonl"

    train_path.write_text("\n".join(json.dumps(s) for s in train))
    eval_path.write_text("\n".join(json.dumps(s) for s in eval_))

    print(f"\n{'='*45}")
    print(f"  Layer 2 Dataset Saved")
    print(f"{'='*45}")
    print(f"  layer2_train.jsonl : {len(train):>6,} samples")
    print(f"  layer2_eval.jsonl  : {len(eval_):>6,} samples")
    print(f"  Total              : {len(samples):>6,} samples")
    print(f"  Lokasi             : {PROCESSED_DIR}")


def merge_all_layers() -> None:
    """Gabung Layer 1 (merged) + Layer 2 menjadi final dataset."""
    all_samples = []

    # Layer 1
    for fname in ["train_merged.jsonl", "eval_merged.jsonl"]:
        path = PROCESSED_DIR / fname
        if path.exists():
            data = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            all_samples.extend(data)

    # Layer 2
    for fname in ["layer2_train.jsonl", "layer2_eval.jsonl"]:
        path = PROCESSED_DIR / fname
        if path.exists():
            data = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            all_samples.extend(data)

    random.shuffle(all_samples)
    split  = int(len(all_samples) * 0.9)
    train  = all_samples[:split]
    eval_  = all_samples[split:]

    (PROCESSED_DIR / "final_train.jsonl").write_text("\n".join(json.dumps(s) for s in train))
    (PROCESSED_DIR / "final_eval.jsonl").write_text("\n".join(json.dumps(s) for s in eval_))

    print(f"\n{'='*45}")
    print(f"  FINAL MERGED DATASET")
    print(f"{'='*45}")
    print(f"  final_train.jsonl  : {len(train):>6,} samples")
    print(f"  final_eval.jsonl   : {len(eval_):>6,} samples")
    print(f"  TOTAL              : {len(all_samples):>6,} samples")
    print(f"\n  Siap untuk training di Kaggle!")


if __name__ == "__main__":
    print("zetryn/easfus-x-7b — Layer 2 Dataset Builder")
    print("=" * 45)

    layer2 = []
    layer2.extend(load_finance_instruct(MAX_FINANCE))
    layer2.extend(load_polymarket(MAX_POLYMARKET))
    layer2.extend(load_memecoin_tweets())

    print(f"\nTotal Layer 2: {len(layer2):,} samples")
    save_layer2(layer2)
    merge_all_layers()
