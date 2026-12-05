import json
from pathlib import Path

import httpx
import pytest

from cookibits_delegate.config import Config
from cookibits_delegate.gateway import CONTEXT_MARGIN, Gateway, GatewayError
from cookibits_delegate.sampling import MODES


def gateway(prompt_tokens, context=131072, seen=None):
    def handle(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/messages/count_tokens"):
            return httpx.Response(200, json={"input_tokens": prompt_tokens})
        seen.append((request, body))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "hi", "reasoning_content": "r"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1}})
    config = Config("http://box/v1", "secret", "m", context, Path("/tmp"), 5)
    return Gateway(config, httpx.MockTransport(handle))


def test_answer_is_capped_by_the_mode():
    seen = []
    completion = gateway(1000, seen=seen).chat([{"role": "user", "content": "x"}], MODES["low"])
    request, body = seen[0]
    assert body["max_tokens"] == MODES["low"].max_answer_tokens
    assert body["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert request.headers["authorization"] == "Bearer secret"
    assert (completion.content, completion.reasoning) == ("hi", "r")


def test_answer_is_capped_by_the_room_left_in_the_context():
    seen = []
    gateway(130000, seen=seen).chat([{"role": "user", "content": "x"}], MODES["xhigh"])
    assert seen[0][1]["max_tokens"] == 131072 - 130000 - CONTEXT_MARGIN


def test_prompt_that_fills_the_context_is_refused():
    with pytest.raises(GatewayError):
        gateway(131000, seen=[]).chat([{"role": "user", "content": "x"}], MODES["instruct"])
