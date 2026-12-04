"""Requests to the Cookibits gateway: chat completions and token counts."""
from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from .config import Config
from .sampling import Sampling

# Tokens kept free between the prompt and the end of the context window, for
# the chat template's own tokens and counting differences.
CONTEXT_MARGIN = 512


class GatewayError(RuntimeError):
    pass


@dataclass(frozen=True)
class Completion:
    content: str
    reasoning: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


class Gateway:
    def __init__(self, config: Config, transport: httpx.BaseTransport | None = None):
        self.model = config.model
        self.context = config.context
        self._client = httpx.Client(
            base_url=config.url,
            headers={"Authorization": f"Bearer {config.key}"},
            timeout=httpx.Timeout(config.timeout, connect=10.0),
            transport=transport,
        )

    def count_tokens(self, messages: list[dict]) -> int:
        """Prompt tokens for these messages, as the server's tokenizer counts them."""
        system = [m["content"] for m in messages if m["role"] == "system"]
        body = {
            "model": self.model,
            "messages": [m for m in messages if m["role"] != "system"],
        }
        if system:
            body["system"] = "\n\n".join(system)
        return self._post("/messages/count_tokens", body)["input_tokens"]

    def chat(self, messages: list[dict], sampling: Sampling) -> Completion:
        """One chat completion, capped at the mode's answer length or the rest of the context."""
        room = self.context - self.count_tokens(messages) - CONTEXT_MARGIN
        if room <= 0:
            raise GatewayError("prompt does not fit in the context window")
        max_tokens = min(sampling.max_answer_tokens, room)
        start = time.perf_counter()
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                **sampling.request_fields()}
        data = self._post("/chat/completions", body)
        choice = data["choices"][0]
        message = choice["message"]
        return Completion(
            content=message.get("content") or "",
            reasoning=message.get("reasoning_content") or message.get("reasoning") or "",
            finish_reason=choice.get("finish_reason") or "",
            prompt_tokens=data["usage"]["prompt_tokens"],
            completion_tokens=data["usage"]["completion_tokens"],
            seconds=time.perf_counter() - start,
        )

    def _post(self, path: str, body: dict) -> dict:
        response = self._client.post(path, json=body)
        if response.status_code != 200:
            raise GatewayError(f"{path}: HTTP {response.status_code}: {response.text[:300]}")
        return response.json()
