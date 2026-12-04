"""Sampling modes from the Qwen3.8 model card.

instruct: no thinking. temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5.
low, xhigh: thinking, temperature 1.0, top_p 0.95, top_k 20, presence_penalty 0,
with the chat template's reasoning_effort set to that level.

The template's medium level is not offered: measured on LiveCodeBench it spent
87% of xhigh's tokens and scored below low (bench/results, effort test).

Each mode caps its answer length well below the context window. One answer
that runs to the end of a 128K window holds most of the KV cache and stalls
every other request on the server for many minutes. The caps sit above the
90th percentile of the effort test's answers (xhigh 32.8k on LiveCodeBench
easy and medium, low 7.8k), so they cut off only answers that are going
nowhere.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sampling:
    name: str
    thinking: bool
    temperature: float
    top_p: float
    presence_penalty: float
    max_answer_tokens: int
    effort: str | None = None
    top_k: int = 20
    min_p: float = 0.0

    def request_fields(self) -> dict:
        kwargs: dict = {"enable_thinking": self.thinking}
        if self.effort:
            kwargs["reasoning_effort"] = self.effort
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "presence_penalty": self.presence_penalty,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "chat_template_kwargs": kwargs,
        }


MODES = {
    m.name: m
    for m in (
        Sampling("instruct", False, 0.7, 0.8, 1.5, 8192),
        Sampling("low", True, 1.0, 0.95, 0.0, 16384, "low"),
        Sampling("xhigh", True, 1.0, 0.95, 0.0, 49152, "xhigh"),
    )
}
