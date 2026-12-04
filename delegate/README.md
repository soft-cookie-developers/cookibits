# cookibits-delegate

An MCP server that lets Claude Code hand bounded work to the Cookibits model:
reading long text to answer a question, and code changes a test command can
verify. It runs on the machine where Claude Code runs and reaches the model
through the gateway with its own client key.

## Tools

### `summarize(question, path | text, max_words, mode)`

Answers a question from a file or text, citing line numbers as `[L12-L30]`.

- A document that fits in one request is answered in one pass. A longer one is
  read in parts of about 32k tokens, two at a time, and the partial answers are
  merged. Parts with nothing relevant are dropped before the merge.
- Lines longer than 4,000 characters are cut, and the cut is marked.
- `mode`: `instruct` (default, no reasoning), `low` or `xhigh` (reasoning
  first, at that effort).

### `implement(spec, files, test_command, repo, read_only, max_rounds, effort, test_timeout)`

Edits `files` until `test_command` exits 0, then returns the diff and a saved
patch.

- Works in a throwaway git worktree of `repo`: its HEAD plus the caller's
  uncommitted changes and untracked files. The caller's working tree is never
  touched and nothing is committed. Apply the result with `git apply <patch>`.
- The model sees the spec, the current content of `files` and `read_only`, and
  the end of the last test output. It answers with SEARCH/REPLACE blocks in
  Aider's format. Edits to any path outside `files` are refused.
- Each round is a fresh request, so the prompt stays the size of the files.
- The loop stops by itself, with one of these statuses:

| Status | Meaning |
|---|---|
| `passed` | the test command exited 0 after an edit |
| `already_passing` | it exited 0 before any edit |
| `round_cap` | `max_rounds` ran (default 4, at most 8) and the tests still fail |
| `no_progress` | a round changed nothing, or the tests failed exactly as before |
| `too_large` | the round prompt does not fit in the context window |

- `effort`: `low` for boilerplate and simple functions, `xhigh` (default) for
  algorithmic or multi-step work. The template's `medium` is not offered; see
  the effort test in `bench/results`.

## Answer length

Each mode caps its answer: `instruct` 8,192 tokens, `low` 16,384, `xhigh`
49,152, or less when the prompt leaves less room. One answer allowed to run to
the end of a 128K window holds most of the server's KV cache and stalls every
other request for many minutes. The caps sit above the 90th percentile of
answer lengths measured in the effort test.

## Call log

Every call appends one line to `$COOKIBITS_STATE/calls.jsonl`: the tool, the
outcome, wall time, and the local model's requests, prompt and completion
tokens and time. `implement` also records rounds, effort and diff size.
Patches are kept in `$COOKIBITS_STATE/patches/`.

## Setup

1. Create a gateway key for this client on the model host, and save it on the
   client machine in a file only you can read:

   ```sh
   cookibits-gateway keys add claude-code    # prints the key once; restart the gateway
   ```

2. Install, in its own virtual environment:

   ```sh
   python3 -m venv ~/.local/share/cookibits-delegate
   ~/.local/share/cookibits-delegate/bin/pip install ./delegate
   ```

3. Register it with Claude Code, for all projects:

   ```sh
   claude mcp add --scope user cookibits \
     --env COOKIBITS_URL=<gateway URL ending in /v1> \
     --env COOKIBITS_KEY_FILE=<path to the key file> \
     -- ~/.local/share/cookibits-delegate/bin/cookibits-delegate
   ```

   A round of `implement` at `xhigh` can take several minutes. Raise Claude
   Code's tool timeout to match, for example `MCP_TOOL_TIMEOUT=3600000`
   (milliseconds) in the environment Claude Code starts from.

Settings, all read from the environment:

| Variable | Default | Meaning |
|---|---|---|
| `COOKIBITS_URL` | required | gateway base URL including `/v1` |
| `COOKIBITS_KEY_FILE` | required | file holding this client's key |
| `COOKIBITS_MODEL` | `qwen3.8-27b` | served model name |
| `COOKIBITS_CONTEXT` | `131072` | context window in tokens |
| `COOKIBITS_STATE` | `~/.local/state/cookibits-delegate` | call log and patches |
| `COOKIBITS_TIMEOUT` | `3600` | seconds one model request may take |

## Test

```sh
pip install './delegate[test]'
pytest delegate
```

The tests use a scripted stand-in for the gateway and a temporary git
repository, so they need neither the model nor the network.
