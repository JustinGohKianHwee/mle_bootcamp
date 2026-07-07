"""Day 11 — compare two run folders (candidate vs baseline), writing a compare report.

Usage:
    python scripts/compare_runs.py \
        --baseline outputs/day11_random \
        --candidate outputs/day11_impression \
        [--out outputs/compare_report.md] \
        [--top-k 10]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bootcamp.experiment.compare import compare_run_folders, render_compare_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare candidate vs baseline run folders.")
    parser.add_argument("--baseline", required=True, help="Baseline run folder.")
    parser.add_argument("--candidate", required=True, help="Candidate run folder.")
    parser.add_argument("--out", default=None, help="Where to write compare_report.md.")
    parser.add_argument("--top-k", type=int, default=10, help="Max slice regressions to show.")
    args = parser.parse_args()

    result = compare_run_folders(args.baseline, args.candidate, regression_top_k=args.top_k)
    report = render_compare_report(result, top_k=args.top_k)

    out_path = Path(args.out) if args.out else Path(args.candidate) / "compare_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")

    print(f"global deltas (candidate - baseline): {result.global_deltas}")
    print(f"Wrote compare report: {out_path}")


if __name__ == "__main__":
    main()
