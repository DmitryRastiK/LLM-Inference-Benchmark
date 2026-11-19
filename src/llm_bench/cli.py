"""Command-line entry point for the benchmark."""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from llm_bench.config import ConfigError, load_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench", description="Benchmark an inference server."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run a benchmark using a TOML configuration.")
    run.add_argument("--config", required=True, type=Path, metavar="FILE")
    report = commands.add_parser("report", help="Build an HTML report from saved runs.")
    report.add_argument("run_dirs", nargs="+", type=Path, metavar="RUN_DIR")
    report.add_argument("--output", required=True, type=Path, metavar="FILE")
    commands.add_parser("demo", help="Run a local demonstration without a model.")

    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            load_config(args.config, os.environ)
        except ConfigError as error:
            parser.error(str(error))

    parser.exit(1, f"bench {args.command}: this command is not implemented yet.\n")
