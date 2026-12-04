"""summarize: answer a question from a long document, citing line numbers.

A document that fits in one request is answered in one pass. A longer one is
split into line ranges; each range is answered on its own, and a last request
merges the partial answers.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .accounting import Ledger, Usage
from .chunking import chunk, numbered_lines
from .gateway import Gateway
from .sampling import MODES

# Tokens of document per request. Smaller parts read faster on this server
# (attention cost grows with depth) and two run at once.
PART_TOKENS = 32768
PARALLEL_PARTS = 2
NOTHING = "NOTHING RELEVANT"

PART_SYSTEM = (
    "You answer a question using only the document text you are given. "
    "Each line starts with its line number and a bar. Cite the lines that support "
    "each statement as [L12] or [L12-L30]. Do not guess beyond the text. "
    f"If the text contains nothing that answers the question, reply exactly: {NOTHING}"
)
MERGE_SYSTEM = (
    "You combine partial answers to one question, each drawn from a different part "
    "of the same document, into a single answer. Keep every line citation that "
    "supports a statement you keep. Drop repetition. Do not add facts that are not "
    "in the partial answers."
)


def summarize(gateway: Gateway, ledger: Ledger, question: str, text: str,
              source: str, max_words: int, mode: str) -> str:
    sampling = MODES[mode]
    usage = Usage()
    lines = numbered_lines(text)
    count = lambda part: gateway.count_tokens([{"role": "user", "content": part}])
    parts = chunk(lines, PART_TOKENS, count)
    limit = f"Answer in at most {max_words} words."

    def ask(part):
        prompt = (f"Question: {question}\n\n{limit}\n\n"
                  f"Document {source}, lines {part.first_line} to {part.last_line} "
                  f"of {len(lines)}:\n\n{part.text}")
        return gateway.chat([{"role": "system", "content": PART_SYSTEM},
                             {"role": "user", "content": prompt}], sampling)

    try:
        with ThreadPoolExecutor(PARALLEL_PARTS) as pool:
            completions = list(pool.map(ask, parts))
        for completion in completions:
            usage.add(completion)
        answers = [c.content.strip() for c in completions]
        relevant = [(p, a) for p, a in zip(parts, answers)
                    if not a.upper().startswith(NOTHING)]
        if len(parts) == 1 or len(relevant) <= 1:
            answer = relevant[0][1] if relevant else NOTHING
        else:
            joined = "\n\n".join(f"From lines {p.first_line}-{p.last_line}:\n{a}"
                                 for p, a in relevant)
            completion = gateway.chat(
                [{"role": "system", "content": MERGE_SYSTEM},
                 {"role": "user", "content": f"Question: {question}\n\n{limit}\n\n{joined}"}],
                sampling)
            usage.add(completion)
            answer = completion.content.strip()
        if any(c.finish_reason == "length" for c in completions):
            answer += "\n\n(Some parts' answers hit the answer length limit and may be incomplete.)"
    except Exception as error:
        ledger.record("summarize", usage, "error", source=source, lines=len(lines),
                      parts=len(parts), error=str(error)[:300])
        raise
    ledger.record("summarize", usage, "answered", source=source, lines=len(lines),
                  parts=len(parts), mode=mode)
    return (f"{answer}\n\n---\nsource: {source}, {len(lines)} lines in {len(parts)} "
            f"part(s); {usage.line()}")


def read_source(path: str | None, text: str | None) -> tuple[str, str]:
    """The document text and a name for it, from exactly one of path and text."""
    if (path is None) == (text is None):
        raise ValueError("give exactly one of path and text")
    if path is not None:
        file = Path(path).expanduser()
        return file.read_text(errors="replace"), str(file)
    return text, "inline text"
