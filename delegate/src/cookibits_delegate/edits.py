"""Parsing and applying SEARCH/REPLACE edit blocks.

The format is Aider's, which the model wrote well-formed 96.9 to 99.6% of the
time in the Aider Polyglot runs:

    path/to/file.py
    ```python
    <<<<<<< SEARCH
    lines to find
    =======
    lines to put in their place
    >>>>>>> REPLACE
    ```

An empty SEARCH section creates a file that does not exist yet.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

SEARCH = re.compile(r"^<{5,9} SEARCH\s*$")
DIVIDER = re.compile(r"^={5,9}\s*$")
REPLACE = re.compile(r"^>{5,9} REPLACE\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


class EditFormatError(ValueError):
    pass


@dataclass(frozen=True)
class Edit:
    path: str
    search: str
    replace: str


@dataclass
class Applied:
    changed: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


def parse(text: str) -> list[Edit]:
    lines = text.splitlines()
    edits = []
    i = 0
    while i < len(lines):
        if not SEARCH.match(lines[i]):
            i += 1
            continue
        path = _path_before(lines, i)
        search, i = _section(lines, i + 1, DIVIDER, "=======")
        replace, i = _section(lines, i + 1, REPLACE, ">>>>>>> REPLACE")
        edits.append(Edit(path, search, replace))
        i += 1
    return edits


def apply(root: Path, edits: list[Edit], editable: set[str]) -> Applied:
    """Apply edits under root, only to editable paths. Each edit succeeds or fails alone."""
    result = Applied()
    for edit in edits:
        path = normalize(edit.path)
        if path not in editable:
            result.failures.append(f"{edit.path}: not in the list of files you may edit")
            continue
        target = root / path
        reason = _apply_one(target, edit)
        if reason:
            result.failures.append(f"{edit.path}: {reason}")
        elif path not in result.changed:
            result.changed.append(path)
    return result


def normalize(path: str) -> str:
    """A repository-relative POSIX path, refusing anything that leaves the repository."""
    pure = PurePosixPath(path.strip().strip("`"))
    if pure.is_absolute() or ".." in pure.parts:
        return ""
    return str(pure)


def _path_before(lines: list[str], index: int) -> str:
    for j in range(index - 1, -1, -1):
        line = lines[j].strip()
        if line and not FENCE.match(line):
            return line.rstrip(":").strip("*` ")
    raise EditFormatError(f"line {index + 1}: SEARCH block with no file path before it")


def _section(lines: list[str], start: int, end: re.Pattern, marker: str) -> tuple[str, int]:
    for j in range(start, len(lines)):
        if end.match(lines[j]):
            body = lines[start:j]
            return ("\n".join(body) + "\n") if body else "", j
    raise EditFormatError(f"line {start}: block is missing its {marker} line")


def _apply_one(target: Path, edit: Edit) -> str | None:
    if not edit.search:
        if target.exists() and target.read_text().strip():
            return "SEARCH is empty but the file already has content"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(edit.replace)
        return None
    if not target.exists():
        return "file does not exist; use an empty SEARCH section to create it"
    content = target.read_text()
    if edit.search in content:
        target.write_text(content.replace(edit.search, edit.replace, 1))
        return None
    replaced = _replace_ignoring_trailing_space(content, edit.search, edit.replace)
    if replaced is None:
        return "SEARCH text not found; it must match the file's current lines exactly"
    target.write_text(replaced)
    return None


def _replace_ignoring_trailing_space(content: str, search: str, replace: str) -> str | None:
    have = content.splitlines(keepends=True)
    want = [line.rstrip() for line in search.splitlines()]
    for start in range(len(have) - len(want) + 1):
        if all(have[start + k].rstrip() == want[k] for k in range(len(want))):
            new = replace if replace.endswith("\n") or not replace else replace + "\n"
            return "".join(have[:start]) + new + "".join(have[start + len(want):])
    return None
