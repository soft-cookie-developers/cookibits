"""The served model's chat template, for prompts the chat API cannot express.

Continuing an answer that stopped mid-thought needs the exact text the server
fed the model: the rendered conversation, its generation prompt, and the
reasoning so far. The chat API cannot send that, because the template always
closes the thinking block of an assistant message. So the prompt is rendered
here, from the same template file the server loads, and sent to the
completions endpoint.

Rendering follows the settings transformers uses for chat templates, so the
text matches what the server builds for the same messages.
"""

from __future__ import annotations

import os
from pathlib import Path

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment


def _raise(message: str):
    raise TemplateError(message)


class ChatTemplate:
    def __init__(self, source: str):
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        env.globals["raise_exception"] = _raise
        self._template = env.from_string(source)

    @classmethod
    def from_env(cls) -> "ChatTemplate":
        return cls(Path(os.environ["COOKIBITS_BENCH_CHAT_TEMPLATE"]).read_text())

    def generation_prompt(self, messages: list[dict], variables: dict) -> str:
        """The conversation followed by the opening of the assistant's turn.

        variables are the chat template variables the request set, such as
        enable_thinking and reasoning_effort.
        """
        return self._template.render(messages=messages, add_generation_prompt=True, **variables)
