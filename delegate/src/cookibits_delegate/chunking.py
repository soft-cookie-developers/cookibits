"""Splitting a document into numbered line ranges that each fit a token budget.

Every line is prefixed with its 1-based number, so answers can cite the lines
they came from and Claude can check them against the source.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

# Lines longer than this are cut. Logs with minified payloads would otherwise
# put a single line over the budget.
MAX_LINE_CHARS = 4000

# A first guess at characters per token, on the low side so the guess rarely
# overshoots. Each chunk is then measured with the server's tokenizer.
CHARS_PER_TOKEN = 3.0


@dataclass(frozen=True)
class Chunk:
    first_line: int
    last_line: int
    text: str


def numbered_lines(text: str) -> list[str]:
    lines = []
    for number, line in enumerate(text.splitlines(), start=1):
        if len(line) > MAX_LINE_CHARS:
            line = f"{line[:MAX_LINE_CHARS]} [line cut, {len(line) - MAX_LINE_CHARS} more chars]"
        lines.append(f"{number}| {line}\n")
    return lines


def chunk(lines: list[str], budget: int, count: Callable[[str], int]) -> list[Chunk]:
    """Consecutive line ranges, each at most budget tokens by count()."""
    chunks = []
    start = 0
    while start < len(lines):
        end, chars = start, 0
        while end < len(lines) and (chars + len(lines[end])) / CHARS_PER_TOKEN <= budget:
            chars += len(lines[end])
            end += 1
        end = max(end, start + 1)
        while True:
            text = "".join(lines[start:end])
            tokens = count(text)
            if tokens <= budget or end - start == 1:
                break
            end = start + max(1, int((end - start) * budget / tokens * 0.95))
        chunks.append(Chunk(start + 1, end, text))
        start = end
    return chunks
