"""Concurrent chat completions against the gateway with resumable JSONL output.

Each finished request is appended to the output file as one JSON record, so an
interrupted run continues where it stopped. A failed request is recorded with
its error and retried only by a later invocation, never in a loop here.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path

import openai

from .sampling import SamplingProfile

# Long thinking requests run for many minutes without streaming.
REQUEST_TIMEOUT_S = 3600


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    api_key: str
    model: str
    concurrency: int
    context: int

    @classmethod
    def from_env(cls) -> "Endpoint":
        key = Path(os.environ["COOKIBITS_BENCH_KEY_FILE"]).read_text().strip()
        return cls(
            base_url=os.environ["COOKIBITS_BENCH_URL"],
            api_key=key,
            model=os.environ["COOKIBITS_BENCH_MODEL"],
            concurrency=int(os.environ.get("COOKIBITS_BENCH_CONCURRENCY", "8")),
            context=int(os.environ.get("COOKIBITS_BENCH_CONTEXT", "65536")),
        )

    def with_concurrency(self, concurrency: int) -> "Endpoint":
        """This endpoint with a per-run concurrency, or unchanged for 0.

        Long thinking requests need less concurrency than the server allows:
        concurrent sequences share one KV cache, and once it is full the
        server preempts and recomputes them, which costs more than it gains.
        """
        return replace(self, concurrency=concurrency) if concurrency else self


@dataclass(frozen=True)
class ChatRequest:
    id: str
    messages: list[dict]


def load_records(path: Path) -> dict[str, dict]:
    """Latest record per request id."""
    records: dict[str, dict] = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                record = json.loads(line)
                records[record["id"]] = record
    return records


def _reasoning_text(message) -> str:
    extra = message.model_extra or {}
    return extra.get("reasoning_content") or extra.get("reasoning") or ""


def _complete(
    client: openai.OpenAI,
    endpoint: Endpoint,
    profile: SamplingProfile,
    max_tokens: int,
    request: ChatRequest,
) -> dict:
    record = {"id": request.id, "profile": profile.name, "max_tokens": max_tokens}
    start = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=endpoint.model,
            messages=request.messages,
            max_tokens=max_tokens,
            n=1,
            **profile.request_fields(),
        )
    except openai.OpenAIError as e:
        record.update(error=f"{type(e).__name__}: {e}", seconds=time.perf_counter() - start)
        return record
    choice = response.choices[0]
    record.update(
        content=choice.message.content or "",
        reasoning=_reasoning_text(choice.message),
        finish_reason=choice.finish_reason,
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
        seconds=time.perf_counter() - start,
    )
    return record


def run_requests(
    endpoint: Endpoint,
    profile: SamplingProfile,
    max_tokens: int,
    requests: list[ChatRequest],
    out_path: Path,
) -> dict[str, dict]:
    """Run every request that has no successful record yet; return all records."""
    done = {k for k, r in load_records(out_path).items() if "error" not in r}
    pending = [r for r in requests if r.id not in done]
    print(f"{len(requests)} requests, {len(requests) - len(pending)} already done, "
          f"{len(pending)} to run at concurrency {endpoint.concurrency}", flush=True)

    client = openai.OpenAI(
        base_url=endpoint.base_url,
        api_key=endpoint.api_key,
        timeout=REQUEST_TIMEOUT_S,
        max_retries=0,
    )
    lock = threading.Lock()
    started = time.perf_counter()
    tokens = 0
    with out_path.open("a") as out, ThreadPoolExecutor(endpoint.concurrency) as pool:
        futures = [
            pool.submit(_complete, client, endpoint, profile, max_tokens, r) for r in pending
        ]
        for n, future in enumerate(as_completed(futures), 1):
            record = future.result()
            with lock:
                out.write(json.dumps(record) + "\n")
                out.flush()
            tokens += record.get("completion_tokens", 0)
            elapsed = time.perf_counter() - started
            status = record.get("finish_reason") or record.get("error", "")[:80]
            print(f"[{n}/{len(pending)}] {record['id']} {status} "
                  f"{record.get('completion_tokens', 0)} tok {record['seconds']:.0f}s | "
                  f"aggregate {tokens / elapsed:.0f} tok/s", flush=True)

    records = load_records(out_path)
    failed = [k for k in (r.id for r in requests) if "error" in records.get(k, {"error": 1})]
    if failed:
        print(f"{len(failed)} requests failed; rerun the same command to retry them: "
              f"{failed[:5]}", file=sys.stderr)
    return records


def completion_budget(endpoint: Endpoint, requested: int, prompt_margin: int) -> int:
    """Completion tokens that fit beside a prompt of up to prompt_margin tokens."""
    return min(requested, endpoint.context - prompt_margin)
