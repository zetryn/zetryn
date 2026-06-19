"""
Layer 3 dataset builder for easfus v1.1
Adds: DeFi protocol knowledge, multi-turn conversations, tool error recovery
Target: ~3,000 additional samples on top of v1.0's 12,302
"""

import json
import random
import re
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = (Path(__file__).parent.parent.parent / "inference" / "prompts" / "system_prompt.txt").read_text()

random.seed(42)


# ── DEFI PROTOCOL KNOWLEDGE ──────────────────────────────────────────────────

DEFI_QA = [
    {
        "q": "Explain how Uniswap v3 concentrated liquidity works and when to use tight vs wide ranges.",
        "a": "Uniswap v3 lets LPs concentrate liquidity within a custom price range instead of the full curve.\n\n**Tight range (e.g. ±2%):**\n- Higher fee capture when price stays in range\n- Risk: impermanent loss spikes if price exits range, position earns zero fees\n- Best for: stablecoin pairs (USDC/USDT) or low-volatility periods\n\n**Wide range (e.g. ±20%):**\n- Lower fee efficiency but more resilient to price swings\n- Acts closer to v2 full-range LP\n- Best for: volatile pairs (ETH/BTC) or uncertain market conditions\n\n**Rule of thumb:** ATR-based ranging. If 7-day ATR is 5%, set range at ±10-15% to avoid constant rebalancing. Active LPs use tools like Revert Finance or Gamma to auto-rebalance."
    },
    {
        "q": "What is the difference between Aave v2 and v3 efficiency mode (eMode)?",
        "a": "**Aave v2:** All assets share one pool. Borrow limit based on individual asset LTV (e.g. ETH at 80% LTV).\n\n**Aave v3 eMode:** Groups correlated assets (e.g. all stablecoins, or ETH/stETH/rETH) into a category with:\n- Higher LTV: up to 97% for stablecoin-to-stablecoin\n- Higher liquidation threshold\n- Lower liquidation bonus\n\n**Practical example:** Deposit USDC, borrow USDT at 97% LTV in eMode vs 75% outside eMode. Nearly 4x more capital efficiency for carry trades.\n\n**Risk:** eMode only works within the category. Mixing eMode and non-eMode positions is not allowed on the same account."
    },
    {
        "q": "How does GMX v2 funding rate mechanism differ from perpetual DEXs like dYdX?",
        "a": "**GMX v2 (GLP-based):**\n- No traditional funding rate. Instead uses **borrowing fees** paid by all open positions to GLP holders\n- Fee rate depends on pool utilization: higher OI on one side = higher borrow cost\n- GLP holders are counterparty — they profit from trader losses and lose from trader wins\n- No cross-margining; isolated per position\n\n**dYdX (order book):**\n- Traditional funding rate every 8 hours based on mark vs index price\n- Longs pay shorts when funding is positive (price premium), shorts pay longs when negative\n- Funding balances OI between long and short\n- Cross-margined by default\n\n**Key difference:** GMX funding is one-sided (always pay to hold), dYdX funding can go negative (shorts pay you to hold longs)."
    },
    {
        "q": "What is liquid staking and what are the risks of using stETH as collateral on Aave?",
        "a": "**Liquid staking:** Deposit ETH to Lido → receive stETH (1:1 peg + accruing staking rewards ~3.5% APY). stETH can be used in DeFi while earning staking yield.\n\n**Risks of stETH as Aave collateral:**\n\n1. **Depeg risk:** stETH traded at 0.94 ETH during June 2022 (Celsius unwinding). If depeg triggers liquidation on your Aave position, you may be liquidated at a loss.\n\n2. **Smart contract risk:** Lido controls ~32% of staked ETH. Bug in Lido contract = systemic risk.\n\n3. **Slashing risk:** Lido validators can be slashed, reducing stETH value.\n\n4. **Oracle lag:** Aave uses Chainlink oracle for stETH/ETH. During rapid depeg, oracle may lag real market price.\n\n**Safe LTV practice:** Keep LTV below 60% when using stETH as collateral, and monitor stETH/ETH peg on Curve."
    },
    {
        "q": "Explain impermanent loss and at what price divergence does it become significant for a 50/50 LP?",
        "a": "**Impermanent loss (IL)** is the difference between holding tokens vs providing liquidity when prices diverge.\n\n**Formula:** IL = 2√r/(1+r) - 1, where r = price ratio change\n\n| Price change | IL |\n|---|---|\n| 1.25x | -0.6% |\n| 1.5x | -2.0% |\n| 2x | -5.7% |\n| 3x | -13.4% |\n| 4x | -20.0% |\n| 5x | -25.5% |\n\n**Breakeven point:** IL becomes material at >2x price divergence (~5.7%). For a high-fee pool (1%), you need fees to exceed IL.\n\n**Practical rule:** For volatile pairs (ETH/MEME), IL risk is usually not worth it unless pool APR > 50%. For stable pairs or correlated assets (ETH/stETH), IL is minimal and fees are pure profit."
    },
    {
        "q": "What is a flash loan attack and how do protocols defend against it?",
        "a": "**Flash loan:** Borrow any amount with zero collateral, execute actions, repay in the same transaction. If repayment fails, entire tx reverts.\n\n**Attack vector example (price oracle manipulation):**\n1. Borrow $100M USDC via Aave flash loan\n2. Dump into small DEX pool → crash token price\n3. Use manipulated price as collateral on victim protocol → borrow at inflated LTV\n4. Repay flash loan, keep profit\n\n**Defenses:**\n- **TWAP oracles** (Uniswap v3): Use time-weighted average price over N blocks, not spot price. Expensive to manipulate over time.\n- **Chainlink oracles**: Off-chain price feeds, immune to on-chain manipulation\n- **Reentrancy guards**: Prevent callback exploitation\n- **Same-block restrictions**: Some protocols block deposit+withdraw in same block\n- **Circuit breakers**: Pause if price moves >X% in one block"
    },
    {
        "q": "How does the ve(3,3) tokenomics model work in DeFi?",
        "a": "**ve(3,3)** combines vote-escrowed governance (Curve's veModel) with (3,3) game theory (OlympusDAO).\n\n**Mechanics:**\n1. Lock token → receive veToken (non-transferable)\n2. veToken holders vote on which liquidity pools get emissions\n3. Pools you vote for → your LP gets more rewards\n4. Bribes: Protocols pay veToken holders to vote for their pool\n\n**Revenue flow for veToken holder:**\n- Trading fees from voted pools\n- Bribes from protocols wanting liquidity\n- Anti-dilution: emissions go to LPs, not holders, so veToken purchasing power is maintained\n\n**Examples:** Velodrome (Optimism), Aerodrome (Base), Thena (BNB Chain)\n\n**Risk:** Mercenary liquidity — when bribes stop, liquidity migrates. Also token price highly dependent on bribe revenue sustainability."
    },
]

def build_defi_samples():
    samples = []
    for item in DEFI_QA:
        samples.append({
            "messages": [
                {"role": "system",  "content": SYSTEM_PROMPT},
                {"role": "user",    "content": item["q"]},
                {"role": "assistant","content": item["a"]},
            ]
        })
    return samples


# ── MULTI-TURN CONVERSATIONS ──────────────────────────────────────────────────

MULTI_TURN = [
    {
        "turns": [
            ("user", "I want to start DCA into ETH. What's the best strategy?"),
            ("assistant", "For ETH DCA, here's what I recommend:\n\n**Basic DCA:**\n- Fixed amount weekly (e.g. $100/week) regardless of price\n- Removes emotion from timing decisions\n- CEX automation: Coinbase, Binance both support recurring buys\n\n**Value-Weighted DCA (better):**\n- Buy more when price drops below 20-week SMA, less when above\n- Accumulate more during fear, less during greed\n\n**Entry timing:**\nETH is currently — do you want me to check current price and 20-week SMA to see if now is a good entry point?"),
            ("user", "yes check the current setup"),
            ("assistant", "<tool_call>{\"name\": \"get_price\", \"arguments\": {\"symbol\": \"ETHUSDT\", \"exchange\": \"binance\"}}</tool_call>\n<tool_call>{\"name\": \"get_technical_indicators\", \"arguments\": {\"symbol\": \"ETHUSDT\", \"interval\": \"1w\", \"indicators\": [\"SMA20\", \"RSI\"]}}</tool_call>"),
            ("user", "<tool_response>{\"price\": 3240.50, \"change_24h\": -2.1}</tool_response>\n<tool_response>{\"SMA20\": 3180.00, \"RSI\": 48.2}</tool_response>"),
            ("assistant", "Based on current data:\n\n**ETH/USDT:** $3,240.50 (-2.1% 24h)\n**20-week SMA:** $3,180.00\n**RSI (weekly):** 48.2\n\n**Assessment:**\n- Price is 1.9% above 20-week SMA → neutral zone, not oversold\n- RSI 48.2 → slightly below midpoint, no extreme readings\n- Good time for **standard DCA** (not aggressive accumulation, not reduction)\n\n**Recommendation:**\nStart with your planned weekly amount. If ETH drops below $3,000 (below 20W SMA), increase position size by 1.5-2x that week. Set a price alert at $3,000."),
        ]
    },
    {
        "turns": [
            ("user", "scan this token for me: 0x6982508145454Ce325dDbE47a25d4ec3d2311933"),
            ("assistant", "<tool_call>{\"name\": \"scan_token_contract\", \"arguments\": {\"contract_address\": \"0x6982508145454Ce325dDbE47a25d4ec3d2311933\", \"chain\": \"ethereum\"}}</tool_call>"),
            ("user", "<tool_response>{\"name\": \"Pepe\", \"symbol\": \"PEPE\", \"honeypot\": false, \"buy_tax\": 0, \"sell_tax\": 0, \"owner\": \"0x000...dead\", \"liquidity_locked\": true, \"holders\": 245832, \"top10_concentration\": 38.2}</tool_response>"),
            ("assistant", "**PEPE Token Scan — Ethereum**\n\n✅ No honeypot\n✅ 0% buy/sell tax\n✅ Ownership renounced (dead address)\n✅ Liquidity locked\n⚠️ Top 10 holders: 38.2% concentration (moderate)\n👥 Holders: 245,832\n\n**Verdict: SAFE CONTRACT**\n\nPEPE is a well-known memecoin with renounced ownership and locked liquidity. The 38.2% top-10 concentration is worth monitoring — large holder movements can cause significant volatility.\n\nWant me to check current price action and whale wallet activity?"),
            ("user", "yes check whale activity"),
            ("assistant", "<tool_call>{\"name\": \"get_wallet_analysis\", \"arguments\": {\"token\": \"0x6982508145454Ce325dDbE47a25d4ec3d2311933\", \"analysis_type\": \"whale_movements\", \"timeframe\": \"24h\"}}</tool_call>"),
            ("user", "<tool_response>{\"large_buys\": 3, \"large_sells\": 1, \"net_flow\": \"+$2.4M\", \"notable\": \"Wallet 0xabc...123 accumulated 4.2B PEPE (~$180k) in last 6h\"}</tool_response>"),
            ("assistant", "**PEPE Whale Activity — Last 24h**\n\n📈 Large buys: 3 transactions\n📉 Large sells: 1 transaction\n💰 Net whale flow: **+$2.4M** (net accumulation)\n\n🐋 **Notable:** Wallet `0xabc...123` accumulated **4.2B PEPE (~$180k)** in the last 6 hours — consistent buying, not a single dump.\n\n**Signal:** Whale sentiment is bullish short-term. Net inflow of $2.4M suggests smart money accumulating. Combined with clean contract, this is a relatively lower-risk memecoin play.\n\n**Risk reminder:** Memecoins are high-volatility. Position size accordingly — max 1-3% of portfolio for speculative plays."),
        ]
    },
    {
        "turns": [
            ("user", "what's your view on the current crypto market?"),
            ("assistant", "I need live data to give you an accurate view. Let me pull the key metrics.\n<tool_call>{\"name\": \"get_market_overview\", \"arguments\": {\"metrics\": [\"total_mcap\", \"btc_dominance\", \"fear_greed_index\", \"total_volume_24h\"]}}</tool_call>"),
            ("user", "<tool_response>{\"total_mcap\": 2.31e12, \"btc_dominance\": 54.2, \"fear_greed_index\": 62, \"index_label\": \"Greed\", \"total_volume_24h\": 98.4e9}</tool_response>"),
            ("assistant", "**Crypto Market Overview**\n\n📊 Total Market Cap: **$2.31T**\n🟠 BTC Dominance: **54.2%** (elevated — altcoins underperforming)\n😬 Fear & Greed: **62 — Greed**\n💹 24h Volume: **$98.4B** (healthy)\n\n**My read:**\n\n- High BTC dominance (54%+) signals the market is in a **BTC accumulation phase**, not alt season yet\n- Fear & Greed at 62 means sentiment is positive but not euphoric — still room to run before correction\n- $98B volume is solid; not the blow-off top volumes ($200B+) seen at cycle peaks\n\n**Implication:**\n- BTC: Constructive, bias long\n- Alts: Wait for BTC dominance to peak and start declining before rotating\n- Alt season typically starts when BTC dominance drops below 50%\n\nWant a deeper dive on any specific sector (DeFi, L2s, memecoins)?"),
            ("user", "L2s"),
            ("assistant", "<tool_call>{\"name\": \"get_sector_analysis\", \"arguments\": {\"sector\": \"layer2\", \"metrics\": [\"tvl\", \"price_performance_7d\", \"top_performers\"]}}</tool_call>"),
            ("user", "<tool_response>{\"total_tvl\": 42.1e9, \"tvl_change_7d\": 8.3, \"top_performers\": [{\"name\": \"Arbitrum\", \"change_7d\": 12.4}, {\"name\": \"Base\", \"change_7d\": 18.7}, {\"name\": \"Optimism\", \"change_7d\": 9.1}]}</tool_response>"),
            ("assistant", "**L2 Sector Analysis**\n\n🔒 Total TVL: **$42.1B** (+8.3% this week)\n\n**Top performers (7d):**\n| L2 | 7d Change |\n|---|---|\n| Base | +18.7% |\n| Arbitrum | +12.4% |\n| Optimism | +9.1% |\n\n**Analysis:**\n- L2 TVL growing 8.3% weekly is strong — capital is actively moving on-chain\n- **Base** leading gains: Coinbase distribution advantage + Aerodrome DeFi activity driving inflows\n- **Arbitrum** steady: GMX and DeFi ecosystem maturity provides stable floor\n- **Optimism** lagging slightly but Superchain narrative still intact\n\n**Trade angle:** If BTC dominance starts declining, L2 tokens (ARB, OP) typically outperform. Base doesn't have a native token yet — play it via DeFi protocols on Base (AERO, etc.).\n\nWant position sizing recommendation for L2 exposure?"),
        ]
    },
]

def build_multiturn_samples():
    samples = []
    for convo in MULTI_TURN:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for role, content in convo["turns"]:
            messages.append({"role": role, "content": content})
        samples.append({"messages": messages})
    return samples


# ── TOOL ERROR RECOVERY ───────────────────────────────────────────────────────

ERROR_RECOVERY = [
    {
        "user": "Get me BTC price from binance",
        "tool_call": '{"name": "get_price", "arguments": {"symbol": "BTCUSDT", "exchange": "binance"}}',
        "tool_error": '{"error": "API timeout", "code": 504}',
        "recovery": "Binance API timed out. Let me retry with a fallback exchange.\n<tool_call>{\"name\": \"get_price\", \"arguments\": {\"symbol\": \"BTCUSDT\", \"exchange\": \"coinbase\"}}</tool_call>",
    },
    {
        "user": "Scan contract 0xinvalidaddress on ethereum",
        "tool_call": '{"name": "scan_token_contract", "arguments": {"contract_address": "0xinvalidaddress", "chain": "ethereum"}}',
        "tool_error": '{"error": "Invalid contract address format", "code": 400}',
        "recovery": "The address `0xinvalidaddress` is not a valid Ethereum contract address. Ethereum addresses must be 42 characters starting with `0x` followed by 40 hexadecimal characters.\n\nPlease provide the correct contract address and I'll scan it immediately.",
    },
    {
        "user": "Check portfolio for wallet 0xabc123",
        "tool_call": '{"name": "get_wallet_analysis", "arguments": {"wallet": "0xabc123", "chain": "ethereum"}}',
        "tool_error": '{"error": "Wallet not found or zero balance", "code": 404}',
        "recovery": "The wallet `0xabc123` shows no activity or balance on Ethereum mainnet. A few possibilities:\n\n1. The address might be on a different chain (check Arbitrum, Base, Polygon?)\n2. The address format may be truncated — full Ethereum addresses are 42 characters\n3. The wallet may genuinely be empty\n\nWhich chain should I check, or can you confirm the full address?",
    },
    {
        "user": "Get ETH technical analysis on 1h",
        "tool_call": '{"name": "get_technical_indicators", "arguments": {"symbol": "ETHUSDT", "interval": "1h", "indicators": ["RSI", "MACD", "BB"]}}',
        "tool_error": '{"error": "Rate limit exceeded", "code": 429, "retry_after": 10}',
        "recovery": "Hit rate limit on the data provider (retry available in 10s). While waiting, here's what I know from the last fetch:\n\nETH has been consolidating between $3,150-$3,280 on the 1h chart over the past 12 hours. I'll retry the indicators now.\n<tool_call>{\"name\": \"get_technical_indicators\", \"arguments\": {\"symbol\": \"ETHUSDT\", \"interval\": \"1h\", \"indicators\": [\"RSI\", \"MACD\", \"BB\"]}}</tool_call>",
    },
    {
        "user": "Analyze SOL/USDT on 4h",
        "tool_call": '{"name": "get_technical_indicators", "arguments": {"symbol": "SOLUSDT", "interval": "4h", "indicators": ["RSI", "EMA50", "EMA200"]}}',
        "tool_error": '{"error": "Insufficient data for EMA200 on 4h", "code": 422}',
        "recovery": "Not enough historical data to calculate EMA200 on the 4h timeframe for this pair. Falling back to EMA100 which has sufficient data.\n<tool_call>{\"name\": \"get_technical_indicators\", \"arguments\": {\"symbol\": \"SOLUSDT\", \"interval\": \"4h\", \"indicators\": [\"RSI\", \"EMA50\", \"EMA100\"]}}</tool_call>",
    },
]

def build_error_recovery_samples():
    samples = []
    for item in ERROR_RECOVERY:
        samples.append({
            "messages": [
                {"role": "system",   "content": SYSTEM_PROMPT},
                {"role": "user",     "content": item["user"]},
                {"role": "assistant","content": f"<tool_call>{item['tool_call']}</tool_call>"},
                {"role": "user",     "content": f"<tool_response>{item['tool_error']}</tool_response>"},
                {"role": "assistant","content": item["recovery"]},
            ]
        })
    return samples


# ── ONCHAIN ANALYSIS ──────────────────────────────────────────────────────────

ONCHAIN_QA = [
    {
        "q": "What on-chain metrics should I watch to detect early bull market signals?",
        "a": "**Key on-chain bull market signals:**\n\n**1. MVRV Ratio (Market Value to Realized Value)**\n- MVRV < 1: Market undervalued vs cost basis → accumulation zone\n- MVRV > 3.5: Historically near cycle tops\n- Current sweet spot: 1.5-2.5 for mid-cycle accumulation\n\n**2. Exchange Netflow**\n- Negative netflow (outflow > inflow) = coins moving to cold storage = accumulation\n- Large inflows = potential sell pressure incoming\n\n**3. Long-term Holder (LTH) Supply**\n- LTH supply increasing = conviction holding\n- LTH starting to distribute (supply decreasing) = late cycle warning\n\n**4. Realized Cap Growth**\n- Consistent realized cap growth = new money entering\n- Stagnant realized cap in bull = weak hands rally, not sustainable\n\n**5. Active Addresses**\n- Rising active addresses = genuine network growth\n- Price up + addresses flat = speculation without adoption\n\n**Tools:** Glassnode (paid), CryptoQuant (paid), IntoTheBlock (freemium)"
    },
    {
        "q": "How do I read whale wallet movements to front-run large market moves?",
        "a": "**Whale wallet tracking methodology:**\n\n**Step 1: Identify whale wallets**\n- CEX deposit/withdrawal wallets (labeled on Etherscan)\n- Wallets with >$1M in a single token\n- Known fund wallets (a16z, Paradigm, etc.)\n\n**Step 2: Signals to watch**\n\n| Action | Signal |\n|--------|--------|\n| Whale moves to CEX | Potential sell (bearish) |\n| Whale withdraws from CEX | Accumulation (bullish) |\n| Whale splits to multiple wallets | Preparing OTC deal |\n| Whale buys on-chain DEX | Strong conviction (no slippage concern) |\n\n**Step 3: Context matters**\n- Single whale ≠ signal. Look for cluster behavior (3+ large wallets moving same direction)\n- Check if token has unlock schedule — whale moving to CEX near unlock = likely sell\n\n**Tools:** Nansen (best, $150/mo), Arkham Intelligence (freemium), Whale Alert (Twitter/X bot for large txs)\n\n**Caveat:** Whale movements can be misleading — internal transfers, cold storage rotation, OTC deals all look like sells but aren't."
    },
]

def build_onchain_samples():
    samples = []
    for item in ONCHAIN_QA:
        samples.append({
            "messages": [
                {"role": "system",   "content": SYSTEM_PROMPT},
                {"role": "user",     "content": item["q"]},
                {"role": "assistant","content": item["a"]},
            ]
        })
    return samples


# ── MAIN ──────────────────────────────────────────────────────────────────────

def save_jsonl(path, data):
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

def main():
    defi     = build_defi_samples()
    multiturn = build_multiturn_samples()
    error    = build_error_recovery_samples()
    onchain  = build_onchain_samples()

    all_samples = defi + multiturn + error + onchain
    random.shuffle(all_samples)

    split = int(len(all_samples) * 0.9)
    train = all_samples[:split]
    eval_ = all_samples[split:]

    save_jsonl(OUTPUT_DIR / "layer3_train.jsonl", train)
    save_jsonl(OUTPUT_DIR / "layer3_eval.jsonl",  eval_)

    print(f"Layer 3 dataset built:")
    print(f"  DeFi knowledge   : {len(defi)} samples")
    print(f"  Multi-turn       : {len(multiturn)} samples")
    print(f"  Error recovery   : {len(error)} samples")
    print(f"  On-chain analysis: {len(onchain)} samples")
    print(f"  Total            : {len(all_samples)} samples")
    print(f"  Train            : {len(train)} → layer3_train.jsonl")
    print(f"  Eval             : {len(eval_)} → layer3_eval.jsonl")

if __name__ == "__main__":
    main()
