"""The MCP server: tool definitions for Claude Code.

Tool descriptions are what Claude reads when deciding to delegate, so they
state what each tool is good for, what it costs, and what comes back.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from mcp.server import MCPServer

from .accounting import Ledger
from .config import Config
from .gateway import Gateway
from .implement import implement as run_implement
from .summarize import read_source, summarize as run_summarize

INSTRUCTIONS = (
    "These tools run a local model on the user's own GPU, so they cost no Claude tokens "
    "beyond the call and its result. Delegate work whose result is cheap to check: reading "
    "long text to answer a question, and code changes that a test command can verify. "
    "Keep design, debugging and judgment calls yourself. If a delegated task fails, take "
    "it over or drop it; send it again only with a changed spec or test."
)


def build_server(config: Config) -> MCPServer:
    server = MCPServer("cookibits", instructions=INSTRUCTIONS)
    gateway = Gateway(config)
    log = config.state_dir / "calls.jsonl"

    @server.tool()
    def summarize(question: str, path: str | None = None, text: str | None = None,
                  max_words: int = 300,
                  mode: Literal["instruct", "low", "xhigh"] = "instruct") -> str:
        """Answer a question about a long file or text with the local model, instead of reading it yourself.

        Good for build and test logs, large source files, documentation and papers.
        Give exactly one of `path` (a file on this machine) or `text`. The answer cites
        line numbers as [L12-L30], so you can spot-check the source. Documents longer
        than about 32k tokens are read in parts and merged. `mode` "instruct" (default)
        is fastest; "xhigh" reasons first and suits questions that need inference across
        the text. Takes seconds to a few minutes.
        """
        document, source = read_source(path, text)
        return run_summarize(gateway, Ledger(log), question, document, source, max_words, mode)

    @server.tool()
    def implement(spec: str, files: list[str], test_command: str, repo: str = ".",
                  read_only: list[str] | None = None, max_rounds: int = 4,
                  effort: Literal["low", "xhigh"] = "xhigh",
                  test_timeout: int = 600) -> str:
        """Have the local model edit files until `test_command` passes, then review its patch.

        Use for well-scoped changes you can verify with a test you write or already have:
        a function to implement, boilerplate, a mechanical refactor, tests for existing
        code. Write the test first and pass it in `read_only` so the model can see it.

        Runs in a throwaway git worktree of `repo` (its HEAD plus your uncommitted and
        untracked files); your working tree is never touched and nothing is committed.
        `files` are repository-relative paths the model may edit or create; it can edit
        nothing else. The loop stops by itself: tests pass, `max_rounds` (at most 8) runs
        out, or a round makes no progress.

        `effort` "low" for boilerplate and simple functions (about 4x fewer tokens, seconds
        per round); "xhigh" (default) for anything algorithmic or multi-step (minutes per
        round).

        Returns the status, the diff to review, and the path of a saved patch to apply
        with `git apply`. On failure it also returns the end of the last test output.
        """
        outcome = run_implement(
            gateway, Ledger(log), config.state_dir / "patches", Path(repo).expanduser(),
            spec, files, test_command, read_only or [], max_rounds, effort, test_timeout)
        return outcome.report()

    return server
