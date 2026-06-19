"""
Dataset explorer — lihat isi dataset dengan mudah.
Jalankan: conda run -n zetryn python dataset/scripts/explore_dataset.py
"""

import json
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

console = Console()
TRAIN_FILE = Path(__file__).parent.parent / "processed/train.jsonl"
EVAL_FILE  = Path(__file__).parent.parent / "processed/eval.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def show_stats(train: list, eval_: list):
    table = Table(title="Dataset Statistics", box=box.ROUNDED)
    table.add_column("Split", style="cyan")
    table.add_column("Samples", justify="right", style="green")
    table.add_column("Avg Messages", justify="right")
    table.add_column("Avg Chars (assistant)", justify="right")

    for name, data in [("train", train), ("eval", eval_)]:
        avg_msgs = sum(len(s["messages"]) for s in data) / len(data)
        avg_chars = sum(
            len(m["content"])
            for s in data
            for m in s["messages"]
            if m["role"] == "assistant"
        ) / len(data)
        table.add_row(name, str(len(data)), f"{avg_msgs:.1f}", f"{avg_chars:.0f}")

    console.print(table)


def show_sample(sample: dict, index: int):
    console.print(f"\n[bold yellow]── Sample #{index} ──[/bold yellow]")

    for msg in sample["messages"]:
        role = msg["role"]
        content = msg["content"]

        if role == "system":
            # system prompt terlalu panjang, tampilkan ringkasan
            console.print(Panel(
                content[:200] + "...",
                title="[blue]SYSTEM[/blue]",
                border_style="blue"
            ))
        elif role == "user":
            console.print(Panel(content, title="[green]USER[/green]", border_style="green"))
        elif role == "assistant":
            console.print(Panel(
                content[:800] + ("..." if len(content) > 800 else ""),
                title="[magenta]ASSISTANT (Easfus)[/magenta]",
                border_style="magenta"
            ))


def show_tool_calls_count(data: list):
    """Hitung berapa banyak tool call yang ada per sample."""
    tool_call_counts = []
    for sample in data:
        count = sum(
            msg["content"].count("<tool_call>")
            for msg in sample["messages"]
            if msg["role"] == "assistant"
        )
        tool_call_counts.append(count)

    avg = sum(tool_call_counts) / len(tool_call_counts)
    max_ = max(tool_call_counts)
    has_tools = sum(1 for c in tool_call_counts if c > 0)

    console.print(f"\n[bold]Tool Call Stats (train set):[/bold]")
    console.print(f"  Samples with tool calls : {has_tools}/{len(data)} ({100*has_tools/len(data):.0f}%)")
    console.print(f"  Avg tool calls/sample   : {avg:.1f}")
    console.print(f"  Max tool calls in 1 msg : {max_}")


if __name__ == "__main__":
    console.print("\n[bold cyan]zetryn/easfus-x-7b — Dataset Explorer[/bold cyan]\n")

    train = load_jsonl(TRAIN_FILE)
    eval_ = load_jsonl(EVAL_FILE)

    # 1. Statistik umum
    show_stats(train, eval_)

    # 2. Hitung tool calls
    show_tool_calls_count(train)

    # 3. Tampilkan 3 contoh sample berbeda
    console.print("\n[bold]Showing 3 random samples:[/bold]")
    import random
    for i, idx in enumerate(random.sample(range(len(train)), 3)):
        show_sample(train[idx], idx)
        if i < 2:
            input("\n[Enter untuk sample berikutnya...]")
