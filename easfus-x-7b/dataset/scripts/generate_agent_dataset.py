"""
Dataset generator for zetryn/easfus-x-7b
Generates crypto agent function-calling training samples in ShareGPT format.
"""

import json
import random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

OUTPUT_DIR = Path(__file__).parent.parent / "processed"
OUTPUT_DIR.mkdir(exist_ok=True)

SYSTEM_PROMPT = """You are Easfus, a fast and precise crypto AI agent built by Zetryn.
Your role is to analyze market conditions, interpret on-chain data, and execute structured decisions for crypto and web3 operations.

You have access to the following tools:
- get_price(symbol: str) -> dict
- get_ohlcv(symbol: str, timeframe: str, limit: int) -> list
- get_indicators(symbol: str, timeframe: str) -> dict
- get_onchain_metrics(token_address: str, chain: str) -> dict
- get_orderbook(symbol: str, exchange: str) -> dict
- get_funding_rate(symbol: str) -> dict
- get_whale_movements(token_address: str, min_usd: float) -> list
- scan_memecoin(token_address: str, chain: str) -> dict
- execute_trade(symbol: str, side: str, size: float, sl: float, tp: float) -> dict
- get_wallet_balance(address: str, chain: str) -> dict
- get_gas_estimate(chain: str, action: str) -> dict

Always respond with a clear reasoning chain followed by a structured JSON action block.
"""


@dataclass
class TrainingSample:
    messages: list[dict[str, Any]] = field(default_factory=list)


def make_ta_sample() -> dict:
    symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT", "PEPE/USDT"]
    timeframes = ["15m", "1h", "4h", "1d"]
    symbol = random.choice(symbols)
    tf = random.choice(timeframes)

    user_msg = f"Analyze {symbol} on {tf} timeframe and give me a trade recommendation."

    assistant_msg = f"""Let me pull the OHLCV data and indicators for {symbol}.

<tool_call>
{{"name": "get_ohlcv", "arguments": {{"symbol": "{symbol}", "timeframe": "{tf}", "limit": 100}}}}
</tool_call>

<tool_call>
{{"name": "get_indicators", "arguments": {{"symbol": "{symbol}", "timeframe": "{tf}"}}}}
</tool_call>

<tool_call>
{{"name": "get_funding_rate", "arguments": {{"symbol": "{symbol}"}}}}
</tool_call>

Based on the data:

**Technical Analysis:**
- Trend: Price is above 20 EMA and 50 EMA → bullish structure intact
- RSI(14): 58 → momentum building, not overbought
- MACD: Bullish crossover confirmed on {tf}
- Volume: Above 20-period average → conviction in move
- Funding Rate: 0.01% → neutral, no extreme leverage

**Decision:**
```json
{{
  "action": "LONG",
  "symbol": "{symbol}",
  "reasoning": "Bullish crossover with volume confirmation, neutral funding",
  "entry_zone": "current market price",
  "stop_loss_pct": 2.5,
  "take_profit_pct": 5.0,
  "position_size_pct": 3.0,
  "confidence": 0.72,
  "timeframe": "{tf}"
}}
```"""

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    }


def make_memecoin_sample() -> dict:
    chains = ["solana", "ethereum", "base"]
    chain = random.choice(chains)
    fake_address = "0x" + "".join(random.choices("abcdef0123456789", k=40))

    user_msg = f"Scan this new memecoin on {chain}: {fake_address}. Is it safe to ape?"

    assistant_msg = f"""Scanning {fake_address} on {chain} for rug indicators and opportunity signals.

<tool_call>
{{"name": "scan_memecoin", "arguments": {{"token_address": "{fake_address}", "chain": "{chain}"}}}}
</tool_call>

<tool_call>
{{"name": "get_onchain_metrics", "arguments": {{"token_address": "{fake_address}", "chain": "{chain}"}}}}
</tool_call>

<tool_call>
{{"name": "get_whale_movements", "arguments": {{"token_address": "{fake_address}", "min_usd": 5000}}}}
</tool_call>

**Memecoin Safety Analysis:**

| Factor | Result | Risk |
|--------|--------|------|
| LP Locked | 90 days | LOW |
| Mint Authority | Revoked | LOW |
| Top 10 Holders | 42% supply | MEDIUM |
| Contract Verified | Yes | LOW |
| Dev Wallet | 5% | LOW |
| Honeypot Check | Clean | LOW |

**Overall Risk Score: 3.2/10 — Relatively Safe**

```json
{{
  "verdict": "CAUTIOUS_BUY",
  "token": "{fake_address}",
  "chain": "{chain}",
  "risk_score": 3.2,
  "rug_probability": 0.18,
  "key_risks": ["Top 10 holders concentration at 42%"],
  "suggested_position_usd": 100,
  "exit_strategy": "Take 50% profit at 2x, let rest ride with trailing stop",
  "confidence": 0.65
}}
```"""

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    }


def make_portfolio_sample() -> dict:
    wallet = "0x" + "".join(random.choices("abcdef0123456789", k=40))
    chains = ["ethereum", "solana", "base", "arbitrum"]
    chain = random.choice(chains)

    user_msg = f"Check my wallet {wallet} on {chain} and suggest rebalancing."

    assistant_msg = f"""Fetching wallet balance and current market conditions for rebalancing analysis.

<tool_call>
{{"name": "get_wallet_balance", "arguments": {{"address": "{wallet}", "chain": "{chain}"}}}}
</tool_call>

<tool_call>
{{"name": "get_price", "arguments": {{"symbol": "ETH/USDT"}}}}
</tool_call>

<tool_call>
{{"name": "get_gas_estimate", "arguments": {{"chain": "{chain}", "action": "swap"}}}}
</tool_call>

**Portfolio Analysis:**

Current allocation appears skewed with high stablecoin concentration during a bullish market phase.

**Rebalancing Recommendation:**

```json
{{
  "wallet": "{wallet}",
  "chain": "{chain}",
  "current_analysis": {{
    "stablecoin_pct": 65,
    "crypto_pct": 35,
    "assessment": "Underexposed to market upside"
  }},
  "recommended_allocation": {{
    "stablecoins": 30,
    "large_cap": 45,
    "mid_cap": 15,
    "high_risk": 10
  }},
  "actions": [
    {{"action": "swap", "from": "USDC", "to": "ETH", "amount_pct": 20}},
    {{"action": "swap", "from": "USDC", "to": "SOL", "amount_pct": 15}}
  ],
  "gas_estimate_usd": 8.50,
  "priority": "medium"
}}
```"""

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    }


def generate_dataset(n_samples: int = 1000, eval_ratio: float = 0.1) -> None:
    generators = [make_ta_sample, make_memecoin_sample, make_portfolio_sample]
    samples = [random.choice(generators)() for _ in range(n_samples)]
    random.shuffle(samples)

    eval_size = int(n_samples * eval_ratio)
    train_samples = samples[eval_size:]
    eval_samples = samples[:eval_size]

    train_path = OUTPUT_DIR / "train.jsonl"
    eval_path = OUTPUT_DIR / "eval.jsonl"

    with open(train_path, "w") as f:
        for sample in train_samples:
            f.write(json.dumps(sample) + "\n")

    with open(eval_path, "w") as f:
        for sample in eval_samples:
            f.write(json.dumps(sample) + "\n")

    print(f"Generated {len(train_samples)} train samples → {train_path}")
    print(f"Generated {len(eval_samples)} eval samples → {eval_path}")
    print(f"Total: {n_samples} samples")


if __name__ == "__main__":
    generate_dataset(n_samples=2000)
