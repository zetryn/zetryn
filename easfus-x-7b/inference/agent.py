"""
Easfus Agent — inference runtime for zetryn/easfus-x-7b
Handles tool dispatch, agentic loop, and structured output parsing.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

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

TOOL_CALL_PATTERN = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL
)
JSON_BLOCK_PATTERN = re.compile(
    r"```json\s*(\{.*?\})\s*```", re.DOTALL
)


@dataclass
class AgentMessage:
    role: str
    content: str


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class AgentResult:
    response: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_action: dict[str, Any] | None = None


class EasfusAgent:
    def __init__(
        self,
        model_path: str = "zetryn/easfus-x-7b",
        tools: dict[str, Callable] | None = None,
        max_iterations: int = 5,
        temperature: float = 0.7,
    ):
        self.model_path = model_path
        self.tools = tools or {}
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.conversation: list[AgentMessage] = []
        self._model = None
        self._tokenizer = None

    def load_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        print(f"Easfus loaded: {self.model_path}")

    def _extract_tool_calls(self, text: str) -> list[ToolCall]:
        calls = []
        for match in TOOL_CALL_PATTERN.finditer(text):
            try:
                data = json.loads(match.group(1))
                calls.append(ToolCall(
                    name=data["name"],
                    arguments=data.get("arguments", {}),
                ))
            except (json.JSONDecodeError, KeyError):
                continue
        return calls

    def _extract_final_action(self, text: str) -> dict | None:
        matches = JSON_BLOCK_PATTERN.findall(text)
        if not matches:
            return None
        try:
            return json.loads(matches[-1])
        except json.JSONDecodeError:
            return None

    def _call_tool(self, tool_call: ToolCall) -> str:
        if tool_call.name not in self.tools:
            return json.dumps({"error": f"Tool '{tool_call.name}' not registered"})
        try:
            result = self.tools[tool_call.name](**tool_call.arguments)
            return json.dumps(result)
        except Exception as e:
            return json.dumps({"error": str(e)})

    def _generate(self, messages: list[dict]) -> str:
        import torch

        inputs = self._tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                input_ids=inputs,
                max_new_tokens=1024,
                temperature=self.temperature,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        return self._tokenizer.decode(
            outputs[0][inputs.shape[1]:], skip_special_tokens=True
        )

    def run(self, user_input: str) -> AgentResult:
        self.conversation.append(AgentMessage(role="user", content=user_input))

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": m.role, "content": m.content} for m in self.conversation]

        for iteration in range(self.max_iterations):
            response = self._generate(messages)
            tool_calls = self._extract_tool_calls(response)

            if not tool_calls:
                final_action = self._extract_final_action(response)
                self.conversation.append(
                    AgentMessage(role="assistant", content=response)
                )
                return AgentResult(
                    response=response,
                    tool_calls=[],
                    final_action=final_action,
                )

            messages.append({"role": "assistant", "content": response})

            tool_results = []
            for call in tool_calls:
                result = self._call_tool(call)
                tool_results.append(
                    f"<tool_result name=\"{call.name}\">\n{result}\n</tool_result>"
                )

            tool_result_msg = "\n".join(tool_results)
            messages.append({"role": "user", "content": tool_result_msg})

        return AgentResult(response="Max iterations reached.", tool_calls=[], final_action=None)

    def reset(self):
        self.conversation = []


# Example usage
if __name__ == "__main__":
    # Mock tools for testing without real APIs
    def mock_get_price(symbol: str) -> dict:
        prices = {"BTC/USDT": 67500, "ETH/USDT": 3250, "SOL/USDT": 165}
        return {"symbol": symbol, "price": prices.get(symbol, 1.0), "timestamp": 1700000000}

    def mock_get_indicators(symbol: str, timeframe: str) -> dict:
        return {
            "symbol": symbol, "timeframe": timeframe,
            "rsi": 58.4, "macd": {"value": 120, "signal": 85, "histogram": 35},
            "ema_20": 66800, "ema_50": 64200, "volume_ratio": 1.4,
        }

    agent = EasfusAgent(
        model_path="zetryn/easfus-x-7b",
        tools={
            "get_price": mock_get_price,
            "get_indicators": mock_get_indicators,
        }
    )

    # agent.load_model()  # uncomment when model is available
    print("Easfus Agent initialized. Call agent.load_model() then agent.run(query)")
