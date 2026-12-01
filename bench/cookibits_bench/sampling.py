"""Sampling profiles from the Qwen3.8 model card.

Thinking mode: temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0.
Instruct (non-thinking) mode: temperature 0.7, top_p 0.8, top_k 20, min_p 0,
presence_penalty 1.5. repetition_penalty is 1.0 in both, which is the server default.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SamplingProfile:
    name: str
    thinking: bool
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float

    def completion_fields(self) -> dict:
        """Sampling fields for a vLLM completions request on a rendered prompt."""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "presence_penalty": self.presence_penalty,
            "extra_body": {"top_k": self.top_k, "min_p": self.min_p},
        }

    def request_fields(self) -> dict:
        """Fields for a vLLM chat request: the sampling plus the thinking switch."""
        fields = self.completion_fields()
        fields["extra_body"]["chat_template_kwargs"] = {"enable_thinking": self.thinking}
        return fields


THINKING = SamplingProfile("thinking", True, 1.0, 0.95, 20, 0.0, 0.0)
INSTRUCT = SamplingProfile("instruct", False, 0.7, 0.8, 20, 0.0, 1.5)

PROFILES = {p.name: p for p in (THINKING, INSTRUCT)}
