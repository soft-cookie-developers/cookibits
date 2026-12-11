"""Entry point: run the MCP server over stdio, as Claude Code starts it."""
from __future__ import annotations

from .config import Config
from .server import build_server


def main() -> None:
    build_server(Config.from_env()).run("stdio")


if __name__ == "__main__":
    main()
