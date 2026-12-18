"""Sample-by-sample OMR-NED benchmark comparison and regression gate.

Produces GitHub-flavored Markdown tables suitable for PR summaries
(``$GITHUB_STEP_SUMMARY``) and enforces per-page regression limits so an improved
average can never mask a broken page.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

from scripts.omr_benchmark.store import BenchmarkRecord, JsonlBenchmarkStore


def _finite_ned(rec: BenchmarkRecord) -> float | None:
    if rec.error is not None or rec.ned is None:
        return None
    return rec.ned if math.isfinite(rec.ned) else None


def _mean_pct(records: dict[str, BenchmarkRecord], attr: str = "ned") -> float:
    vals = [
        getattr(r, attr)
        for r in records.values()
        if r.error is None
        and getattr(r, attr) is not None
        and math.isfinite(getattr(r, attr))
    ]
    return 100.0 * statistics.mean(vals) if vals else float("nan")


def _median_pct(records: dict[str, BenchmarkRecord], attr: str = "ned") -> float:
    vals = [
        getattr(r, attr)
        for r in records.values()
        if r.error is None
        and getattr(r, attr) is not None
        and math.isfinite(getattr(r, attr))
    ]
    return 100.0 * statistics.median(vals) if vals else float("nan")


def _failure_count(records: dict[str, BenchmarkRecord]) -> int:
    return sum(1 for r in records.values() if _finite_ned(r) is None)


def _fmt_pct(val: float | None) -> str:
    return "failed" if val is None else f"{100.0 * val:.2f}%"


def _fmt_stat(val: float) -> str:
    return "n/a" if val != val else f"{val:.2f}%"


def summarize_records(head: dict[str, BenchmarkRecord], label: str = "head") -> str:
    """Format a single-run Markdown summary table."""
    lines = [
        "| Run | Mean NED | Median NED | Rhythm | Pitch | Lift | Failures | Samples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {label} | {_fmt_stat(_mean_pct(head))} | {_fmt_stat(_median_pct(head))} "
            f"| {_fmt_stat(_mean_pct(head, 'rhythm_ned'))} | {_fmt_stat(_mean_pct(head, 'pitch_ned'))} "
            f"| {_fmt_stat(_mean_pct(head, 'lift_ned'))} | {_failure_count(head)} | {len(head)} |"
        ),
    ]
    return "\n".join(lines)


def compare_records(
    base: dict[str, BenchmarkRecord],
    head: dict[str, BenchmarkRecord],
    *,
    max_regression_pp: float = 0.0,
) -> tuple[str, list[tuple[str, float | None, float | None]]]:
    """Compare two benchmark runs and return ``(markdown_report, regressions)``.

    A sample is counted as a regression if it newly failed or its NED increased by
    more than ``max_regression_pp`` percentage points.
    """
    only_base = sorted(set(base) - set(head))
    only_head = sorted(set(head) - set(base))
    only_one = sorted(set(base) ^ set(head))
    common = sorted(set(base) & set(head), key=lambda s: (len(s), s))

    changed: list[tuple[str, float | None, float | None, float]] = []
    regressions: list[tuple[str, float | None, float | None]] = []

    for sid in common:
        b, h = base[sid], head[sid]
        b_ned = _finite_ned(b)
        h_ned = _finite_ned(h)
        if b_ned == h_ned and b.error == h.error:
            continue
        if b_ned is not None and h_ned is None:
            delta_pp = float("inf")
            regressions.append((sid, b_ned, None))
        elif b_ned is None and h_ned is not None:
            delta_pp = float("-inf")
        elif b_ned is not None and h_ned is not None:
            delta_pp = (h_ned - b_ned) * 100.0
            if delta_pp > max_regression_pp:
                regressions.append((sid, b_ned, h_ned))
        else:
            delta_pp = 0.0
        changed.append((sid, b_ned, h_ned, delta_pp))

    for sid in only_base:
        b_ned = _finite_ned(base[sid])
        if b_ned is not None:
            regressions.append((sid, b_ned, None))
            changed.append((sid, b_ned, None, float("inf")))

    # Show worst regressions first.
    changed.sort(key=lambda item: (-item[3], item[0]))

    base_mean = _mean_pct(base)
    head_mean = _mean_pct(head)
    mean_delta = head_mean - base_mean if (base_mean == base_mean and head_mean == head_mean) else float("nan")

    lines = [
        "| Run | Mean NED | Median NED | Rhythm | Pitch | Lift | Failures | Samples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| base | {_fmt_stat(base_mean)} | {_fmt_stat(_median_pct(base))} "
            f"| {_fmt_stat(_mean_pct(base, 'rhythm_ned'))} | {_fmt_stat(_mean_pct(base, 'pitch_ned'))} "
            f"| {_fmt_stat(_mean_pct(base, 'lift_ned'))} | {_failure_count(base)} | {len(base)} |"
        ),
        (
            f"| head | {_fmt_stat(head_mean)} | {_fmt_stat(_median_pct(head))} "
            f"| {_fmt_stat(_mean_pct(head, 'rhythm_ned'))} | {_fmt_stat(_mean_pct(head, 'pitch_ned'))} "
            f"| {_fmt_stat(_mean_pct(head, 'lift_ned'))} | {_failure_count(head)} | {len(head)} |"
        ),
        "",
    ]
    if mean_delta == mean_delta:
        lines.append(f"Mean NED change: **{mean_delta:+.2f} pp** (lower is better).")
    lines.append(
        f"{len(changed)} of {len(common)} common sample(s) changed; "
        f"**{len(regressions)} regression(s)** (threshold: >{max_regression_pp:.2f} pp)."
    )
    if only_base:
        lines.append(f"Samples missing from head (counted as regressions): {', '.join(only_base)}")
    if only_head:
        lines.append(f"New samples only in head: {', '.join(only_head)}")
    if only_one and not only_base and not only_head:  # pragma: no cover - defensive
        lines.append(f"Samples only in one run: {', '.join(only_one)}")
    if changed:
        lines += ["", "| Sample | Base | Head | Delta (pp) |", "|---|---:|---:|---:|"]
        for sid, b_ned, h_ned, delta_pp in changed:
            if delta_pp == float("inf"):
                d_str = "REGRESSED (failed)"
            elif delta_pp == float("-inf"):
                d_str = "FIXED"
            else:
                d_str = f"{delta_pp:+.2f}"
            lines.append(f"| {sid} | {_fmt_pct(b_ned)} | {_fmt_pct(h_ned)} | {d_str} |")

    return "\n".join(lines), regressions


def compare_files(
    head_path: Path,
    base_path: Path | None = None,
    *,
    max_regression_pp: float = 0.0,
) -> tuple[str, list[tuple[str, float | None, float | None]]]:
    head = JsonlBenchmarkStore(head_path).load_records()
    if base_path is None:
        return summarize_records(head), []
    base = JsonlBenchmarkStore(base_path).load_records()
    return compare_records(base, head, max_regression_pp=max_regression_pp)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two JSONL OMR-NED benchmark runs.")
    parser.add_argument("head", type=Path, help="JSONL file for the candidate run.")
    parser.add_argument("--base", type=Path, default=None, help="JSONL file for the baseline run.")
    parser.add_argument(
        "--max-regression-pp",
        type=float,
        default=0.0,
        help="Maximum tolerated per-sample NED increase in percentage points (default: 0.0).",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 if any sample regresses beyond --max-regression-pp.",
    )
    args = parser.parse_args(argv)
    report, regressions = compare_files(
        args.head, args.base, max_regression_pp=args.max_regression_pp
    )
    sys.stdout.write(report + "\n")
    if args.fail_on_regression and regressions:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
