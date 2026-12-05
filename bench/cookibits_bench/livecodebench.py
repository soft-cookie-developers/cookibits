"""LiveCodeBench code generation, pass@1.

Prompts, code extraction and grading come from LiveCodeBench itself (the
OpenAIChat prompt style). Only the request path differs: requests go through
the gateway with the model card's sampling, which LiveCodeBench's own OpenAI
runner cannot send (it fixes presence_penalty and has no top_k).

Grading calls LiveCodeBench's codegen_metrics directly rather than its
custom_evaluator entry point, whose argument parser imports torch only to
count GPUs.

Problems are read from the single release file at a pinned dataset revision.
The dataset's loading script downloads every release (4.5 GB) and filters
afterwards, even when asked for one release.

A problem's hidden tests are stored compressed and expand to tens or hundreds
of megabytes each, so a full release does not fit in memory at once. Problems
are indexed by file offset and built one at a time for generation, and in
batches for grading.

    python -m cookibits_bench.livecodebench generate --run-dir DIR [--limit N]
    python -m cookibits_bench.livecodebench evaluate --run-dir DIR
    python -m cookibits_bench.livecodebench extend --run-dir DIR

extend resumes answers the context window cut off, after the server's window
has grown. Each one continues from its own reasoning, so the result is what a
run with the larger window would have produced; answers that finished are
untouched, since a larger budget would not have changed them. Sampling a new
answer instead would bias the score upwards, because a fresh draw tends to be
shorter than the one that ran out of room.

Generation needs the network. Evaluation runs the generated programs and
needs none, so it can run in an isolated container.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import itertools
import statistics
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download
from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
from lcb_runner.evaluation import codegen_metrics, extract_instance_results
from lcb_runner.lm_styles import LMStyle
from lcb_runner.prompts.code_generation import format_prompt_generation
from lcb_runner.utils.extraction_utils import extract_code

from .chat_template import ChatTemplate
from .client import (ChatRequest, Continuation, Endpoint, completion_budget, load_records,
                     run_continuations, run_requests)
from .sampling import PROFILES

STYLE = LMStyle.OpenAIChat
# Longest LiveCodeBench prompt is well under this; the rest is the completion budget.
PROMPT_MARGIN = 4096
# Re-tokenizing a continuation prompt can differ from the generated tokens by a
# few tokens; this keeps the continuation inside the window regardless.
CONTINUATION_MARGIN = 512


DATASET = "livecodebench/code_generation_lite"
# Tag vN holds only the problems added in release N; release_vN holds every
# problem up to and including release N, as in LiveCodeBench's own tags.
_FILES = ["test.jsonl"] + [f"test{n}.jsonl" for n in range(2, 7)]
RELEASE_FILES = {
    **{f"v{n}": _FILES[n - 1:n] for n in range(1, 7)},
    **{f"release_v{n}": _FILES[:n] for n in range(1, 7)},
}


@dataclass(frozen=True)
class _ProblemRef:
    """Where a problem's record sits in the downloaded release files."""

    question_id: str
    difficulty: str
    path: str
    offset: int


def _index(release: str) -> list[_ProblemRef]:
    """Every problem in the release, sorted by id, without keeping its tests."""
    refs = []
    for name in RELEASE_FILES[release]:
        path = hf_hub_download(
            DATASET,
            name,
            repo_type="dataset",
            revision=os.environ["LCB_DATASET_REVISION"],
        )
        with open(path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                record = json.loads(line)
                refs.append(_ProblemRef(record["question_id"], record["difficulty"], path, offset))
    return sorted(refs, key=lambda r: r.question_id)


def _selected(config: dict) -> list[_ProblemRef]:
    """The problems a run covers: its release, difficulty filter and limit."""
    refs = _index(config["release"])
    if config.get("difficulties"):
        refs = [r for r in refs if r.difficulty in config["difficulties"]]
    if config["limit"]:
        refs = refs[: config["limit"]]
    return refs


def _problems(refs: Iterable[_ProblemRef]) -> Iterator[CodeGenerationProblem]:
    """Build each problem only when it is reached."""
    for ref in refs:
        with open(ref.path, "rb") as f:
            f.seek(ref.offset)
            yield CodeGenerationProblem(**json.loads(f.readline()))


def _batches(items: Iterable, size: int) -> Iterator[list]:
    it = iter(items)
    while batch := list(itertools.islice(it, size)):
        yield batch


def generate(args: argparse.Namespace) -> int:
    endpoint = Endpoint.from_env().with_concurrency(args.concurrency)
    profile = PROFILES[args.profile]
    max_tokens = completion_budget(endpoint, args.max_tokens, PROMPT_MARGIN)
    config = {
        "suite": "livecodebench",
        "release": args.release,
        "difficulties": args.difficulty,
        "limit": args.limit,
        "model": endpoint.model,
        "profile": profile.__dict__,
        "max_tokens": max_tokens,
        "concurrency": endpoint.concurrency,
    }
    refs = _selected(config)
    config["problems"] = len(refs)
    requests = [ChatRequest(p.question_id, format_prompt_generation(p, STYLE))
                for p in _problems(refs)]

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    records = run_requests(endpoint, profile, max_tokens, requests, run_dir / "generations.jsonl")
    return 0 if all("error" not in records[r.id] for r in requests) else 1


def _settled(record: dict) -> dict:
    """The record to continue from: a failed continuation keeps its starting point."""
    return record.get("prior", record)


def extend(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    records = load_records(run_dir / "generations.jsonl")
    endpoint = Endpoint.from_env().with_concurrency(args.concurrency)
    profile = PROFILES[config["profile"]["name"]]
    template = ChatTemplate.from_env()

    refs = _selected(config)
    cut_off = [
        r for r in refs
        if _settled(records[r.question_id]).get("finish_reason") == "length"
        and "continued_from_tokens" not in _settled(records[r.question_id])
    ]
    if args.limit:
        cut_off = cut_off[: args.limit]
    continuations = []
    for p in _problems(cut_off):
        prior = _settled(records[p.question_id])
        prompt = template.generation_prompt(format_prompt_generation(p, STYLE),
                                            profile.template_kwargs())
        used = prior["prompt_tokens"] + prior["completion_tokens"]
        budget = endpoint.context - used - CONTINUATION_MARGIN
        if budget <= 0:
            print(f"{p.question_id}: no room to continue in a {endpoint.context}-token window",
                  file=sys.stderr)
            return 1
        continuations.append(Continuation(p.question_id, prompt + prior["reasoning"], prior, budget))

    config["extended_context"] = endpoint.context
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    records = run_continuations(endpoint, profile, continuations, run_dir / "generations.jsonl")
    return 0 if all("error" not in records[c.id] for c in continuations) else 1


def evaluate(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    records = load_records(run_dir / "generations.jsonl")
    refs = _selected(config)
    missing = [r.question_id for r in refs if "content" not in records.get(r.question_id, {})]
    if missing:
        print(f"{len(missing)} problems have no generation, e.g. {missing[:5]}; "
              "finish generate first.", file=sys.stderr)
        return 1

    # Problems are graded independently, so batches give the same grades as one
    # call over the whole release while holding only one batch of tests.
    graded = []
    for batch in _batches(_problems(refs), args.batch_size):
        codes = [[extract_code(records[p.question_id]["content"], STYLE)] for p in batch]
        _, results, metadata = codegen_metrics(
            [p.get_evaluation_sample() for p in batch],
            codes,
            k_list=[1],
            num_process_evaluate=args.workers,
            timeout=args.timeout,
        )
        graded += [
            {"question_id": p.question_id, "difficulty": p.difficulty.value,
             "passed": all(ok), "code": code[0], "metadata": meta}
            for p, ok, code, meta in zip(batch, extract_instance_results(results), codes, metadata)
        ]
        print(f"graded {len(graded)}/{len(refs)}", flush=True)
    (run_dir / "graded.json").write_text(json.dumps(graded, indent=1))

    by_difficulty: dict[str, list[bool]] = collections.defaultdict(list)
    for g in graded:
        by_difficulty[g["difficulty"]].append(g["passed"])
    usage = [records[r.question_id] for r in refs]
    summary = {
        "suite": "livecodebench",
        "release": config["release"],
        "difficulties": config.get("difficulties"),
        "problems": len(refs),
        "limit": config["limit"],
        "profile": config["profile"]["name"],
        "max_tokens": config["max_tokens"],
        "extended_context": config.get("extended_context"),
        "continued": sum("continued_from_tokens" in records[r.question_id] for r in refs),
        "pass@1": 100 * statistics.fmean(g["passed"] for g in graded),
        "pass@1_by_difficulty": {
            k: {"n": len(v), "pass@1": 100 * statistics.fmean(v)}
            for k, v in sorted(by_difficulty.items())
        },
        "finish_reasons": dict(collections.Counter(r["finish_reason"] for r in usage)),
        "completion_tokens_mean": statistics.fmean(r["completion_tokens"] for r in usage),
        "completion_tokens_median": statistics.median(r["completion_tokens"] for r in usage),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="cookibits_bench.livecodebench")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--run-dir", required=True)
    gen.add_argument("--concurrency", type=int, default=0,
                     help="concurrent requests; defaults to COOKIBITS_BENCH_CONCURRENCY")
    gen.add_argument("--release", choices=sorted(RELEASE_FILES), default="v6")
    gen.add_argument("--profile", choices=sorted(PROFILES), default="thinking")
    gen.add_argument("--difficulty", nargs="+", choices=["easy", "medium", "hard"],
                     help="only these difficulties; default all")
    gen.add_argument("--max-tokens", type=int, default=1 << 20,
                     help="cap on completion tokens; the context window also caps it")
    gen.add_argument("--limit", type=int, default=0, help="first N problems only (pilot)")
    gen.set_defaults(func=generate)

    ext = sub.add_parser("extend")
    ext.add_argument("--run-dir", required=True)
    ext.add_argument("--concurrency", type=int, default=0,
                     help="concurrent requests; defaults to COOKIBITS_BENCH_CONCURRENCY")
    ext.add_argument("--limit", type=int, default=0, help="first N cut-off answers only (pilot)")
    ext.set_defaults(func=extend)

    ev = sub.add_parser("evaluate")
    ev.add_argument("--run-dir", required=True)
    ev.add_argument("--workers", type=int, default=12)
    ev.add_argument("--timeout", type=int, default=6, help="seconds per test (LiveCodeBench default)")
    ev.add_argument("--batch-size", type=int, default=32,
                    help="problems whose tests are held in memory at once")
    ev.set_defaults(func=evaluate)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
