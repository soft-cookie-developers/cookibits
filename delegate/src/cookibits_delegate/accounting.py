"""The call log: one JSON line per tool call, with the local cost and outcome.

The 20-task evaluation reads this log, so every tool records here, including
calls that fail.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .gateway import Completion


@dataclass
class Usage:
    """Local model usage summed over the requests of one tool call."""
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_seconds: float = 0.0

    def add(self, completion: Completion) -> None:
        self.requests += 1
        self.prompt_tokens += completion.prompt_tokens
        self.completion_tokens += completion.completion_tokens
        self.model_seconds += completion.seconds

    def line(self) -> str:
        return (f"local model: {self.requests} requests, {self.prompt_tokens:,} tokens in, "
                f"{self.completion_tokens:,} out, {self.model_seconds:.0f} s")


@dataclass
class Ledger:
    path: Path
    start: float = field(default_factory=time.time)

    def record(self, tool: str, usage: Usage, outcome: str, **details) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "tool": tool,
            "outcome": outcome,
            "wall_seconds": round(time.time() - self.start, 1),
            "requests": usage.requests,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "model_seconds": round(usage.model_seconds, 1),
            **details,
        }
        with self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
