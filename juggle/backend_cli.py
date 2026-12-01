"""Offline commands for generating and running the planner regression bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluation import (
    CASE_BUNDLE_PATH,
    REPORT_PATH,
    run_evaluation,
    save_case_bundle,
    write_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("make-cases", help="write deterministic synthetic cases")
    make.add_argument("--count", type=int, default=40)
    make.add_argument("--seed", type=int, default=470)
    make.add_argument("--output", type=Path, default=CASE_BUNDLE_PATH)
    evaluate = commands.add_parser("evaluate", help="run solver checks and effort simulation")
    evaluate.add_argument("--scenarios", type=int, default=1_000)
    evaluate.add_argument("--seed", type=int, default=470)
    evaluate.add_argument("--cases", type=Path, default=CASE_BUNDLE_PATH)
    evaluate.add_argument("--output", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    if args.command == "make-cases":
        save_case_bundle(args.output, count=args.count, seed=args.seed)
        print(f"Wrote {args.count} synthetic cases to {args.output}")
        return 0

    from .evaluation import load_case_bundle

    cases = load_case_bundle(args.cases)
    report = run_evaluation(cases, scenarios=args.scenarios, seed=args.seed)
    write_report(report, args.output)
    print(json.dumps({key: value for key, value in report.items() if key != "per_case"}, indent=2))
    print(f"Report: {args.output}")
    return 1 if report["invalid_cases"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
