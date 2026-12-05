import json
import subprocess
import sys

from cookibits_delegate.implement import implement

FIX = """calc.py
<<<<<<< SEARCH
    raise NotImplementedError
=======
    return a + b
>>>>>>> REPLACE
"""
WRONG = """calc.py
<<<<<<< SEARCH
    raise NotImplementedError
=======
    return a - b
>>>>>>> REPLACE
"""
STILL_WRONG = """calc.py
<<<<<<< SEARCH
    return a - b
=======
    return a * b
>>>>>>> REPLACE
"""


def run(gateway, ledger, repo, tmp_path, max_rounds=4, files=("calc.py",)):
    return implement(gateway, ledger, tmp_path / "patches", repo, "Implement add.",
                     list(files), f"{sys.executable} -m pytest -q -p no:cacheprovider", ["test_calc.py"],
                     max_rounds, "low", 60)


def test_passes_and_returns_a_patch_without_touching_the_caller(repo, ledger, tmp_path):
    outcome = run(StubGatewayOf([FIX]), ledger, repo, tmp_path)
    assert outcome.status == "passed" and outcome.rounds == 1
    assert "+    return a + b" in outcome.diff
    assert "NotImplementedError" in (repo / "calc.py").read_text()
    assert subprocess.run(["git", "-C", str(repo), "apply", "--check", str(outcome.patch_path)]).returncode == 0
    worktrees = subprocess.run(["git", "-C", str(repo), "worktree", "list"], capture_output=True, text=True)
    assert len(worktrees.stdout.splitlines()) == 1
    record = json.loads(ledger.path.read_text().splitlines()[-1])
    assert record["tool"] == "implement" and record["outcome"] == "passed" and record["requests"] == 1


def test_feeds_back_the_failure_and_tries_again(repo, ledger, tmp_path):
    def fix_after_failure(messages):
        assert "assert -1 == 5" in messages[1]["content"]
        return FIX.replace("raise NotImplementedError", "return a - b")
    outcome = run(StubGatewayOf([WRONG, fix_after_failure]), ledger, repo, tmp_path)
    assert outcome.status == "passed" and outcome.rounds == 2


def test_stops_when_no_edit_applies(repo, ledger, tmp_path):
    outcome = run(StubGatewayOf(["I think the code is fine."]), ledger, repo, tmp_path)
    assert outcome.status == "no_progress" and outcome.rounds == 1
    assert outcome.diff == "" and outcome.patch_path is None


def test_stops_at_the_round_cap(repo, ledger, tmp_path):
    outcome = run(StubGatewayOf([WRONG, STILL_WRONG]), ledger, repo, tmp_path, max_rounds=2)
    assert outcome.status == "round_cap" and outcome.rounds == 2
    assert "a * b" in outcome.diff


def test_stops_when_the_failure_repeats(repo, ledger, tmp_path):
    same_failure = WRONG.replace("return a - b", "return a - b  # still")
    outcome = run(StubGatewayOf([WRONG, same_failure.replace("raise NotImplementedError", "return a - b")]),
                  ledger, repo, tmp_path)
    assert outcome.status == "no_progress"
    assert "exactly as in the round before" in outcome.note


def test_model_cannot_edit_the_test(repo, ledger, tmp_path):
    cheat = "test_calc.py\n<<<<<<< SEARCH\n    assert add(2, 3) == 5\n=======\n    assert True\n>>>>>>> REPLACE\n"
    outcome = run(StubGatewayOf([cheat]), ledger, repo, tmp_path)
    assert outcome.status == "no_progress"
    assert "not in the list" in outcome.note


def test_uncommitted_work_is_carried_into_the_worktree(repo, ledger, tmp_path):
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    outcome = run(StubGatewayOf([]), ledger, repo, tmp_path)
    assert outcome.status == "already_passing" and outcome.rounds == 0


def StubGatewayOf(answers):
    from conftest import StubGateway
    return StubGateway(answers)
