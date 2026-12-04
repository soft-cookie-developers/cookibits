import json

from cookibits_delegate import summarize as module
from cookibits_delegate.summarize import NOTHING, summarize


def test_single_part_is_answered_in_one_request(ledger):
    from conftest import StubGateway
    gateway = StubGateway(["The build failed on a missing header [L2]."])
    out = summarize(gateway, ledger, "Why did it fail?", "ok\nfatal: x.h not found\n",
                    "build.log", 100, "instruct")
    assert out.startswith("The build failed")
    assert "2| fatal" in gateway.prompts[0][1]["content"]
    record = json.loads(ledger.path.read_text())
    assert record["parts"] == 1 and record["requests"] == 1


def test_long_text_is_split_and_merged_skipping_empty_parts(ledger, monkeypatch):
    from conftest import StubGateway
    monkeypatch.setattr(module, "PART_TOKENS", 200)
    text = "\n".join(f"line {i}" for i in range(400))
    answers = [lambda m: "Found it [L5]." if "1| line 0" in m[1]["content"] else NOTHING] * 20
    gateway = StubGateway(answers)
    out = summarize(gateway, ledger, "Where?", text, "big.txt", 50, "instruct")
    assert out.startswith("Found it [L5].")
    record = json.loads(ledger.path.read_text())
    assert record["parts"] > 1 and record["requests"] == record["parts"]


def test_two_relevant_parts_are_merged(ledger, monkeypatch):
    from conftest import StubGateway
    monkeypatch.setattr(module, "PART_TOKENS", 200)
    text = "\n".join(f"line {i}" for i in range(400))
    gateway = StubGateway([lambda m: "A [L1]." for _ in range(20)] + ["Merged."])
    gateway.answers = [lambda m: "A [L1]."] * len(module.chunk(
        module.numbered_lines(text), 200, lambda t: len(t) // 3)) + ["Merged."]
    out = summarize(gateway, ledger, "Where?", text, "big.txt", 50, "instruct")
    assert out.startswith("Merged.")
    assert "From lines 1-" in gateway.prompts[-1][1]["content"]
