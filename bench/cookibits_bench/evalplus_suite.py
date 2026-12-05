"""EvalPlus HumanEval+ and MBPP+, pass@1.

The prompt and system message match EvalPlus's OpenAI chat provider, and
sanitizing and grading use EvalPlus itself. Requests go through the gateway
with the model card's sampling, which EvalPlus's provider cannot send (it
fixes top_p, has no top_k, and abandons any request that takes over 100 s).

    python -m cookibits_bench.evalplus_suite generate --dataset humaneval --profile instruct --run-dir DIR
    python -m cookibits_bench.evalplus_suite evaluate --dataset humaneval --run-dir DIR

Generation needs the network. Evaluation runs the generated programs and
needs none, so it can run in an isolated container.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.evaluate import evaluate as evalplus_evaluate
from evalplus.sanitize import sanitize

from .client import ChatRequest, Endpoint, completion_budget, load_records, run_requests
from .sampling import PROFILES

# Copied from evalplus 0.3.1: evalplus/codegen.py and evalplus/gen/util/openai_request.py.
SYSTEM_MESSAGE = "You are a helpful assistant good at coding."
INSTRUCTION_PREFIX = (
    "Please provide a self-contained Python script that solves the following "
    "problem in a markdown code block:"
)
PROMPT_MARGIN = 2048
LOADERS = {"humaneval": get_human_eval_plus, "mbpp": get_mbpp_plus}


def _messages(task_prompt: str) -> list[dict]:
    user = INSTRUCTION_PREFIX + f"\n```python\n{task_prompt.strip()}\n```"
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]


def generate(args: argparse.Namespace) -> int:
    endpoint = Endpoint.from_env().with_concurrency(args.concurrency)
    profile = PROFILES[args.profile]
    max_tokens = completion_budget(endpoint, args.max_tokens, PROMPT_MARGIN)
    problems = LOADERS[args.dataset]()
    requests = [ChatRequest(task_id, _messages(t["prompt"])) for task_id, t in problems.items()]

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({
        "suite": "evalplus",
        "dataset": args.dataset,
        "problems": len(problems),
        "model": endpoint.model,
        "profile": profile.__dict__,
        "max_tokens": max_tokens,
        "concurrency": endpoint.concurrency,
    }, indent=2))
    records = run_requests(endpoint, profile, max_tokens, requests, run_dir / "generations.jsonl")
    return 0 if all("error" not in records[r.id] for r in requests) else 1


def evaluate(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    problems = LOADERS[config["dataset"]]()
    records = load_records(run_dir / "generations.jsonl")
    missing = [k for k in problems if "content" not in records.get(k, {})]
    if missing:
        print(f"{len(missing)} problems have no generation, e.g. {missing[:5]}; "
              "finish generate first.", file=sys.stderr)
        return 1

    samples_path = run_dir / "samples.jsonl"
    with samples_path.open("w") as f:
        for task_id, task in problems.items():
            solution = sanitize(records[task_id]["content"], entrypoint=task["entry_point"])
            f.write(json.dumps({"task_id": task_id, "solution": solution}) + "\n")

    evalplus_evaluate(config["dataset"], samples=str(samples_path), parallel=args.workers)

    results = json.loads((run_dir / "samples_eval_results.json").read_text())["eval"]
    base = [r[0]["base_status"] == "pass" for r in results.values()]
    plus = [r[0]["base_status"] == r[0]["plus_status"] == "pass" for r in results.values()]
    usage = [records[k] for k in problems]
    summary = {
        "suite": "evalplus",
        "dataset": config["dataset"],
        "problems": len(problems),
        "profile": config["profile"]["name"],
        "max_tokens": config["max_tokens"],
        "pass@1_base": 100 * statistics.fmean(base),
        "pass@1_plus": 100 * statistics.fmean(plus),
        "finish_reasons": dict(collections.Counter(r["finish_reason"] for r in usage)),
        "completion_tokens_mean": statistics.fmean(r["completion_tokens"] for r in usage),
        "completion_tokens_median": statistics.median(r["completion_tokens"] for r in usage),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="cookibits_bench.evalplus_suite")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--run-dir", required=True)
    gen.add_argument("--concurrency", type=int, default=0,
                     help="concurrent requests; defaults to COOKIBITS_BENCH_CONCURRENCY")
    gen.add_argument("--dataset", choices=sorted(LOADERS), required=True)
    gen.add_argument("--profile", choices=sorted(PROFILES), required=True)
    gen.add_argument("--max-tokens", type=int, default=1 << 20,
                     help="cap on completion tokens; the context window also caps it")
    gen.set_defaults(func=generate)

    ev = sub.add_parser("evaluate")
    ev.add_argument("--run-dir", required=True)
    ev.add_argument("--workers", type=int, default=8)
    ev.set_defaults(func=evaluate)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
