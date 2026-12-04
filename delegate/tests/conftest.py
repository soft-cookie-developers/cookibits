from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from cookibits_delegate.accounting import Ledger
from cookibits_delegate.gateway import Completion


class StubGateway:
    """Answers chat requests from a script and counts 3 characters as a token."""

    def __init__(self, answers, context: int = 131072):
        self.answers = list(answers)
        self.context = context
        self.prompts: list[list[dict]] = []

    def count_tokens(self, messages):
        return sum(len(m["content"]) for m in messages) // 3

    def chat(self, messages, sampling, max_tokens=None):
        self.prompts.append(messages)
        answer = self.answers.pop(0)
        content = answer(messages) if callable(answer) else answer
        return Completion(content, "", "stop", self.count_tokens(messages), len(content) // 3, 0.1)


@pytest.fixture
def ledger(tmp_path):
    return Ledger(tmp_path / "state" / "calls.jsonl")


@pytest.fixture
def repo(tmp_path):
    """A git repository with a failing test for an unimplemented function."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "calc.py").write_text("def add(a, b):\n    raise NotImplementedError\n")
    (root / "test_calc.py").write_text(
        "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    for args in (["init", "-q"], ["add", "."],
                 ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"]):
        subprocess.run(["git", "-C", str(root), *args], check=True)
    return root
