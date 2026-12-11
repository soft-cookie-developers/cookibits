"""Running the caller's test command in the workspace."""
from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

# The model sees at most this much of a test run, from the end, where test
# runners put their failure summaries.
FEEDBACK_LINES = 200
FEEDBACK_CHARS = 16000

# Parts of test output that change between identical runs.
_VOLATILE = [
    re.compile(r"\d+(\.\d+)?\s?(ms|s|sec|seconds)\b"),
    re.compile(r"0x[0-9a-fA-F]+"),
]


@dataclass(frozen=True)
class TestRun:
    passed: bool
    output: str
    seconds: float

    def tail(self, lines: int = FEEDBACK_LINES, chars: int = FEEDBACK_CHARS) -> str:
        kept = self.output.splitlines()[-lines:]
        text = "\n".join(kept)[-chars:]
        cut = len(self.output.splitlines()) - len(kept)
        return (f"[{cut} earlier lines omitted]\n{text}" if cut > 0 else text)

    def signature(self) -> str:
        """The output with timings and addresses removed, to compare two runs."""
        text = self.output
        for pattern in _VOLATILE:
            text = pattern.sub("#", text)
        return text


def run_tests(command: str, cwd: Path, timeout: float) -> TestRun:
    start = time.perf_counter()
    try:
        run = subprocess.run(command, shell=True, cwd=cwd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired as expired:
        output = (expired.stdout or b"").decode(errors="replace")
        return TestRun(False, f"{output}\n[test command timed out after {timeout:.0f} s]",
                       time.perf_counter() - start)
    return TestRun(run.returncode == 0, run.stdout.decode(errors="replace"),
                   time.perf_counter() - start)
