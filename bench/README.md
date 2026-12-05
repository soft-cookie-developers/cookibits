# Coding benchmarks

Standard coding benchmarks run against a Cookibits deployment through its
gateway, so the numbers describe the stack people actually use: the served
model, its quantization, the context window and the gateway in front of it.

| Suite | What it measures | Harness |
|---|---|---|
| LiveCodeBench v6 | Competitive programming problems, pass@1 | LiveCodeBench, pinned commit |
| EvalPlus | HumanEval+ and MBPP+ function synthesis, pass@1 on base and extended tests | evalplus 0.3.1 |
| Aider Polyglot | 225 Exercism exercises in C++, Go, Java, JavaScript, Python and Rust, edited in place, 2 tries | aider 0.86.2 |

Pinned versions are in [versions.env](versions.env). Results are in
[results/](results/).

## How requests are made

Each harness keeps its own prompts, answer extraction and grading. For
LiveCodeBench and EvalPlus a small client ([cookibits_bench/](cookibits_bench/))
replaces the harness's OpenAI runner, because those runners cannot send the
sampling the model card specifies (top_k, presence_penalty, the thinking
switch) and EvalPlus gives up on any request that takes over 100 seconds.
Aider sends the same sampling through a model settings file.

Sampling follows the Qwen3.8 model card:

| Profile | temperature | top_p | top_k | min_p | presence_penalty |
|---|---|---|---|---|---|
| thinking | 1.0 | 0.95 | 20 | 0 | 0 |
| instruct | 0.7 | 0.8 | 20 | 0 | 1.5 |

The completion budget is whatever the context window leaves after the prompt
(a fixed prompt margin per suite; half the window for Aider, whose prompts
carry the exercise files).

## Isolation

Everything runs in one image built on aider's polyglot image, with a 12 GB
memory cap. Generating answers needs the network to reach the gateway;
grading LiveCodeBench and EvalPlus runs the generated programs in a container
with no network. Aider's harness interleaves editing and testing, so its tests
run in the container that talks to the gateway, as upstream intends.

## Running

```bash
cp bench/bench.env.example bench/bench.env   # then edit
cookibits-gateway keys add bench > "$COOKIBITS_BENCH_KEY_FILE"
bench/setup.sh
```

The gateway's `[upstream] timeout_s` must exceed the longest request. Thinking
runs with a 60k token budget take over 20 minutes per request under full
concurrency, so set it to 3600.

```bash
bench/run.sh evalplus generate he-instruct --dataset humaneval --profile instruct
bench/run.sh evalplus evaluate he-instruct
bench/run.sh livecodebench generate lcb-v6
bench/run.sh livecodebench evaluate lcb-v6
bench/run.sh aider polyglot
bench/run.sh aider-stats polyglot
```

Each generate step resumes when rerun: finished requests are kept and failed
ones are retried. Summaries land in `$COOKIBITS_BENCH_ROOT/runs/<run>/summary.json`.

## After the context window grows

LiveCodeBench answers that ran out of budget can be continued rather than
regenerated. Copy the run directory, raise `COOKIBITS_BENCH_CONTEXT` to the new
window, point `COOKIBITS_BENCH_CHAT_TEMPLATE` at the served model's
`chat_template.jinja`, then:

```bash
bench/run.sh livecodebench extend lcb-v6-128k
bench/run.sh livecodebench evaluate lcb-v6-128k
```

Each cut-off answer resumes from its own reasoning through the completions
endpoint, so the result is what a run with the larger window would have
produced. Answers that finished are left alone; a larger budget would not have
changed them. Regenerating the cut-off answers instead would inflate the
score, since a fresh sample tends to be shorter than one that ran out of room.
