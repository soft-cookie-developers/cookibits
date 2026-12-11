"""implement: edit files until a test command passes, in a throwaway worktree.

Each round shows the model the task, the current content of the files it may
edit, any read-only files, and the last test output. The model answers with
SEARCH/REPLACE blocks, which are applied before the tests run again.

The loop ends by itself, never by asking the caller:
  passed           the test command exits 0
  already_passing  it exited 0 before any edit
  round_cap        max_rounds rounds ran and the tests still fail
  no_progress      a round changed nothing, or the tests failed exactly as
                   in the round before
  too_large        the prompt does not fit in the context window

Each round is a fresh conversation, so the prompt stays the size of the
files rather than growing with every attempt.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .accounting import Ledger, Usage
from .edits import EditFormatError, apply, normalize, parse
from .gateway import CONTEXT_MARGIN, Gateway
from .sampling import MODES
from .testrun import TestRun, run_tests
from .workspace import Workspace

# Room left for the answer when checking that a round's prompt fits.
MIN_ANSWER_TOKENS = 16384
MAX_ROUNDS_LIMIT = 8

SYSTEM = """You are a careful software engineer making a change so that a test command passes.

Answer with SEARCH/REPLACE blocks only, one per change, in this exact format:

path/to/file.ext
```
<<<<<<< SEARCH
exact lines from the current file
=======
the lines that replace them
>>>>>>> REPLACE
```

Rules:
- The SEARCH section must match the current file exactly, including indentation. Include enough lines to be unique.
- To create a file, use an empty SEARCH section.
- Edit only the files listed as editable. Never change tests or read-only files to make them pass.
- Keep changes minimal and in the style of the surrounding code."""


@dataclass
class Outcome:
    status: str
    rounds: int
    max_rounds: int
    diff: str
    patch_path: Path | None
    last_run: TestRun | None
    note: str
    usage: Usage

    def report(self) -> str:
        lines = [f"status: {self.status}", f"rounds: {self.rounds} of {self.max_rounds}"]
        if self.note:
            lines.append(f"note: {self.note}")
        if self.patch_path:
            lines.append(f"patch: {self.patch_path} (apply with: git apply {self.patch_path})")
        lines.append(self.usage.line())
        if self.last_run and not self.last_run.passed:
            lines += ["", "last test output (end):", self.last_run.tail(60, 6000)]
        lines += ["", "diff:" if self.diff else "diff: none", self.diff]
        return "\n".join(lines).rstrip() + "\n"


def implement(gateway: Gateway, ledger: Ledger, patches: Path, repo: Path, spec: str,
              files: list[str], test_command: str, read_only: list[str],
              max_rounds: int, effort: str, test_timeout: float) -> Outcome:
    max_rounds = max(1, min(max_rounds, MAX_ROUNDS_LIMIT))
    editable = {normalize(f) for f in files} - {""}
    if len(editable) != len(files):
        raise ValueError("files must be relative paths inside the repository")
    usage = Usage()
    with Workspace(repo) as ws:
        outcome = _loop(gateway, ws, usage, spec, sorted(editable), read_only,
                        test_command, max_rounds, MODES[effort], test_timeout)
        outcome.diff = ws.diff()
    if outcome.diff:
        patches.mkdir(parents=True, exist_ok=True)
        outcome.patch_path = patches / f"implement-{time.strftime('%Y%m%d-%H%M%S')}.patch"
        outcome.patch_path.write_text(outcome.diff)
    ledger.record("implement", usage, outcome.status, rounds=outcome.rounds,
                  max_rounds=max_rounds, effort=effort, files=len(editable),
                  diff_lines=outcome.diff.count("\n"), note=outcome.note,
                  test_seconds=round(outcome.last_run.seconds, 1) if outcome.last_run else None)
    return outcome


def _loop(gateway, ws, usage, spec, editable, read_only, test_command, max_rounds,
          sampling, test_timeout) -> Outcome:
    def done(status, rounds, run, note=""):
        return Outcome(status, rounds, max_rounds, "", None, run, note, usage)

    run = run_tests(test_command, ws.root, test_timeout)
    if run.passed:
        return done("already_passing", 0, run)
    problems: list[str] = []
    for round_number in range(1, max_rounds + 1):
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": _prompt(ws.root, spec, editable, read_only,
                                                        test_command, run, problems)}]
        prompt_tokens = gateway.count_tokens(messages)
        if prompt_tokens + MIN_ANSWER_TOKENS + CONTEXT_MARGIN > gateway.context:
            return done("too_large", round_number - 1, run,
                        f"round prompt is {prompt_tokens:,} tokens")
        completion = gateway.chat(messages, sampling)
        usage.add(completion)
        try:
            edits = parse(completion.content)
        except EditFormatError as error:
            edits, problems = [], [f"Your edit blocks were malformed: {error}"]
        else:
            problems = []
        applied = apply(ws.root, edits, set(editable))
        problems += applied.failures
        if not applied.changed:
            reason = "the answer was cut off at the token limit" \
                if completion.finish_reason == "length" else "no edit could be applied"
            return done("no_progress", round_number, run,
                        f"{reason}; {'; '.join(problems) or 'the answer had no edit blocks'}")
        previous = run
        run = run_tests(test_command, ws.root, test_timeout)
        if run.passed:
            return done("passed", round_number, run)
        if run.signature() == previous.signature():
            return done("no_progress", round_number, run,
                        "the tests failed exactly as in the round before")
    return done("round_cap", max_rounds, run)


def _prompt(root: Path, spec: str, editable: list[str], read_only: list[str],
            test_command: str, run: TestRun, problems: list[str]) -> str:
    parts = [f"## Task\n\n{spec}", "## Files you may edit"]
    for path in editable:
        parts.append(_file_block(root, path, "does not exist yet; create it with an empty SEARCH section"))
    if read_only:
        parts.append("## Read-only files (for reference; do not edit)")
        for path in read_only:
            parts.append(_file_block(root, path, "does not exist"))
    parts.append(f"## Test command\n\n`{test_command}`")
    parts.append(f"## Latest test run (failed)\n\n```\n{run.tail()}\n```")
    if problems:
        parts.append("## Problems with your previous edits\n\n" + "\n".join(f"- {p}" for p in problems))
    return "\n\n".join(parts)


def _file_block(root: Path, path: str, missing: str) -> str:
    file = root / path
    if not file.exists():
        return f"{path}\n({missing})"
    content = file.read_text(errors="replace")
    if content and not content.endswith("\n"):
        content += "\n"
    return f"{path}\n```\n{content}```"
