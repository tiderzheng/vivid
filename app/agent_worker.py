from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent.worker import run_worker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.agent_worker",
        description="Internal Vivid agent worker process. Do not call directly; use app.agent_cli or app.mcp_server.",
    )
    parser.add_argument("--db", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--runner", default=None)
    parser.add_argument("--max-workers", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_worker(
        db_path=Path(args.db),
        data_dir=Path(args.data_dir),
        job_id=args.job_id,
        runner=args.runner,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    raise SystemExit(main())
