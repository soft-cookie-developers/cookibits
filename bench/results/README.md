# Coding benchmark results, November 2026

Every request went through the Cookibits gateway with a dedicated key, against
the deployed model: Qwen3.8-27B, W4A16 AutoRound with int8 attention heads,
served by vLLM 0.28.0 on one 24 GB GPU with a 65,536-token context window
(prompt and completion together). Sampling follows the model card: thinking
mode uses temperature 1.0, top_p 0.95, top_k 20, presence_penalty 0;
non-thinking mode uses temperature 0.7, top_p 0.8, top_k 20,
presence_penalty 1.5. One sample per problem.

| Suite | Mode | Problems | Score |
|---|---|---|---|
| LiveCodeBench v6 | thinking | 175 | **70.9** pass@1 |
| LiveCodeBench release_v6 | thinking | 1,055 | **80.7** pass@1 |
| HumanEval+ | non-thinking | 164 | 98.2 base, 93.3 plus |
| HumanEval+ | thinking | 164 | 98.2 base, **94.5** plus |
| MBPP+ | non-thinking | 378 | 91.3 base, 77.8 plus |
| MBPP+ | thinking | 378 | 96.6 base, **81.7** plus |
| Aider Polyglot | thinking, diff | 225 | **65.3** after 2 tries, 26.2 first try |

## LiveCodeBench against the model card

The model card reports 90.3 on LiveCodeBench v6. On the same 175 problems this
deployment scores 70.9. The gap is almost entirely the completion budget.

The card states no evaluation settings for LiveCodeBench. Its best-practice
section recommends up to 262,144 tokens of reasoning for thinking mode. Here a
completion gets 61,440 tokens: the 65,536 window minus a 4,096-token margin for
the prompt. Answers that ran out of budget ended mid-thought with no code and
were graded as failures.

| | v6 (175) | release_v6 (1,055) |
|---|---|---|
| Finished within budget | 134 | 937 |
| correct when finished | 124 (92.5%) | 851 (90.8%) |
| Hit the 61,440-token cap | 41 (23.4%) | 118 (11.2%) |
| of those, hard problems | 38 | 113 |
| Median completion tokens | 23,389 | 8,362 |

When the model finishes, it is right 92.5% of the time on v6, in line with the
card's 90.3. The score at this context length is a property of the deployment,
not a measurement of the model's ceiling. release_v6 scores higher than v6
because its 880 older problems are easier on average (82.6 on those alone) and
need less reasoning to finish.

By difficulty, release_v6: easy 99.1 (322), medium 90.9 (383), hard 52.6
(350). Per-problem results with finish reasons are in
`lcb-release-v6/problems.json` and `lcb-v6/problems.json`.

## Aider Polyglot

225 exercises across six languages, diff edit format, two tries, the second
seeing the first try's test output. Completions were capped at 32,768 tokens,
half the window, leaving the rest for exercise files and test output.

| Language | Exercises | First try | After 2 tries | Rate |
|---|---|---|---|---|
| JavaScript | 49 | 13 | 42 | 85.7 |
| Python | 34 | 12 | 26 | 76.5 |
| Rust | 30 | 10 | 19 | 63.3 |
| C++ | 26 | 3 | 14 | 53.8 |
| Go | 39 | 14 | 21 | 53.8 |
| Java | 47 | 7 | 25 | 53.2 |

99.6% of replies were well-formed edits (one malformed), with no syntax errors
and no test timeouts. 76 replies exhausted their token budget while still
thinking, the same limit seen in LiveCodeBench. Mean wall time was 978 s per
exercise at three concurrent exercises.

## EvalPlus

Thinking mode helps most on MBPP+ (+5.3 base, +3.9 plus). Answers are short
(median 1,257 tokens on HumanEval+ and 691 on MBPP+ in thinking mode), and one
answer in 542 hit the budget, so context length plays no part in these scores.

## Files

Each run directory holds the `config.json` the harness wrote at generation
time and the `summary.json` it wrote after grading. `polyglot/` holds the
model settings passed to aider, aider's own statistics and the per-language
counts. Raw generations stay on the benchmark host.
