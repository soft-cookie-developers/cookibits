# Coding benchmark results, November and December 2026

Every request went through the Cookibits gateway with a dedicated key, against
the deployed model: Qwen3.8-27B, W4A16 AutoRound with int8 attention heads,
served by vLLM 0.28.0 on one 24 GB GPU with MTP speculative decoding. Sampling
follows the model card: thinking mode uses temperature 1.0, top_p 0.95, top_k
20, presence_penalty 0; non-thinking mode uses temperature 0.7, top_p 0.8,
top_k 20, presence_penalty 1.5. One sample per problem.

The suites ran in two rounds, differing only in the context window:

- **64K:** a 65,536-token window with a bf16 KV cache on FlashAttention.
- **128K:** a 131,072-token window with an int8 per-token-head KV cache on the
  Triton backend, and the split-KV verify kernel for speculative decoding. The
  same 5.2 GiB cache holds twice the tokens. Perplexity (8.149 against 8.153)
  and GSM8K (95.5 both) are unchanged.

| Suite | Mode | Problems | 64K | 128K |
|---|---|---|---|---|
| LiveCodeBench v6 | thinking | 175 | 70.9 | **84.6** |
| LiveCodeBench release_v6 | thinking | 1,055 | 80.7 | **87.7** |
| Aider Polyglot, after 2 tries | thinking, diff | 225 | 65.3 | **73.8** |
| Aider Polyglot, first try | thinking, diff | 225 | 26.2 | **32.0** |
| HumanEval+ (base / plus) | non-thinking | 164 | 98.2 / 93.3 | not rerun |
| HumanEval+ (base / plus) | thinking | 164 | 98.2 / 94.5 | not rerun |
| MBPP+ (base / plus) | non-thinking | 378 | 91.3 / 77.8 | not rerun |
| MBPP+ (base / plus) | thinking | 378 | 96.6 / 81.7 | not rerun |

EvalPlus was not rerun at 128K: one answer in 542 reached the 64K budget, so
the larger window cannot change those scores.

## LiveCodeBench against the model card

The model card reports 90.3 on LiveCodeBench v6 and states no evaluation
settings for it; its best-practice section recommends up to 262,144 tokens of
reasoning in thinking mode.

At 64K a completion had 61,440 tokens, and 41 of the 175 v6 answers ran out
mid-thought and were graded as failures. For the 128K round those answers were
**continued, not regenerated**: each resumed from its own reasoning, through
the completions endpoint, with the served chat template rendered locally and
the reasoning so far appended. The server counted each resumed prompt within
one token of the original prompt plus its 61,440 reasoning tokens, so the
result is what a single run with the larger window would have produced.
Answers that had finished were left alone, since a larger budget would not
have changed them, and their grades were unchanged on regrading. Regenerating
the cut-off answers instead would have inflated the score, because a fresh
sample tends to be shorter than one that ran out of room.

| | v6, 64K | v6, 128K | release_v6, 64K | release_v6, 128K |
|---|---|---|---|---|
| pass@1 | 70.9 | 84.6 | 80.7 | 87.7 |
| Easy | 100.0 | 100.0 | 99.1 | 99.1 |
| Medium | 88.5 | 92.3 | 90.9 | 91.6 |
| Hard | 43.8 | 71.3 | 52.6 | 72.9 |
| Out of budget | 41 | 6 | 118 | 13 |
| Correct when finished | 92.5% | 87.6% | 90.8% | 88.8% |

Of the 118 cut-off answers on release_v6, 105 finished in the larger window
and 74 of those were correct. The median one needed about 23k tokens beyond the
old cap. 13 still ran out at 131,072 tokens.

The remaining gap to the card's 90.3 on v6 is 5.7 points. Two known
differences account for part of it: 6 answers still ran out of budget, and the
weights here are 4-bit, which was never compared against full precision on
this suite. "Correct when finished" fell because the answers that needed more
room are the hardest ones, and they pass less often than the ones that
finished early.

Per-problem results with finish reasons are in each LiveCodeBench directory's
`problems.json`. `lcb-v6-128k/` is derived from `lcb-release-v6-128k/`: the
v6 problems are a subset of release_v6, answered by the same records.

## Aider Polyglot

225 exercises across six languages, diff edit format, two tries, the second
seeing the first try's test output. A reply could use half the window: 32,768
tokens at 64K and 65,536 at 128K. Aider runs are multi-turn, so the 128K round
is a fresh run rather than a continuation.

| Language | Exercises | 64K: first / after 2 | 128K: first / after 2 | 128K rate |
|---|---|---|---|---|
| JavaScript | 49 | 13 / 42 | 14 / 43 | 87.8 |
| Python | 34 | 12 / 26 | 10 / 28 | 82.4 |
| Go | 39 | 14 / 21 | 20 / 28 | 71.8 |
| Rust | 30 | 10 / 19 | 12 / 22 | 73.3 |
| Java | 47 | 7 / 25 | 13 / 29 | 61.7 |
| C++ | 26 | 3 / 14 | 3 / 16 | 61.5 |

| | 64K | 128K |
|---|---|---|
| Replies that exhausted their budget | 76 | 9 |
| Well-formed edits | 99.6% | 96.9% (7 malformed) |
| Wall time per exercise, 3 at a time | 978 s | 1,020 s |
| Completion tokens | 3.9M | 7.9M |

Two caveats on the comparison. Each round is one sample per exercise, so a
difference of about 3 points is within run-to-run noise. And the 128K round
ran on a rebuilt Aider image whose base image, Rust toolchain and npm packages
are not pinned (issue #7), so the toolchains are not identical between rounds.

## EvalPlus

Thinking mode helps most on MBPP+ (+5.3 base, +3.9 plus). Answers are short
(median 1,257 tokens on HumanEval+ and 691 on MBPP+ in thinking mode).

## Files

Each run directory holds the `config.json` the harness wrote at generation
time and the `summary.json` it wrote after grading. The `polyglot*/`
directories hold the model settings passed to Aider, Aider's own statistics
and the per-language counts. Raw generations stay on the benchmark host.
