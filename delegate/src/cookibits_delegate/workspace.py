"""A throwaway git worktree holding a copy of the caller's checkout.

The worktree starts from HEAD plus the caller's uncommitted changes and
untracked files, so the model sees exactly what the caller sees. Nothing in it
is committed, and the caller's own working tree is never touched. The result
is a patch against that starting state, which the caller applies with
`git apply`.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


class WorkspaceError(RuntimeError):
    pass


def git(cwd: Path, *args: str, input: bytes | None = None) -> bytes:
    run = subprocess.run(["git", "-C", str(cwd), *args], input=input,
                         capture_output=True)
    if run.returncode != 0:
        raise WorkspaceError(f"git {' '.join(args[:2])}: {run.stderr.decode(errors='replace')[:300]}")
    return run.stdout


class Workspace:
    def __init__(self, repo: Path):
        self.repo = Path(git(repo, "rev-parse", "--show-toplevel").decode().strip())
        self.root: Path | None = None
        self._baseline = ""

    def __enter__(self) -> "Workspace":
        self.root = Path(tempfile.mkdtemp(prefix="cookibits-implement-"))
        git(self.repo, "worktree", "add", "--quiet", "--detach", str(self.root), "HEAD")
        try:
            self._copy_uncommitted()
            git(self.root, "add", "--all")
            self._baseline = git(self.root, "write-tree").decode().strip()
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc) -> None:
        subprocess.run(["git", "-C", str(self.repo), "worktree", "remove", "--force",
                        str(self.root)], capture_output=True)
        shutil.rmtree(self.root, ignore_errors=True)
        subprocess.run(["git", "-C", str(self.repo), "worktree", "prune"], capture_output=True)

    def diff(self) -> str:
        """Everything changed since the starting state, as a patch."""
        git(self.root, "add", "--all")
        return git(self.root, "diff", "--cached", "--binary", self._baseline).decode(errors="replace")

    def _copy_uncommitted(self) -> None:
        changes = git(self.repo, "diff", "HEAD", "--binary")
        if changes:
            git(self.root, "apply", "--binary", "--whitespace=nowarn", input=changes)
        untracked = git(self.repo, "ls-files", "--others", "--exclude-standard", "-z")
        for name in filter(None, untracked.decode().split("\0")):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.repo / name, target)
