"""Inspect individual sample scores and token-level diffs from a JSONL benchmark file."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from scripts.omr_benchmark.store import BenchmarkRecord, JsonlBenchmarkStore
from tests.helpers.musicxml_eval import format_token_diff


def _sorted_records(records: dict[str, BenchmarkRecord]) -> list[BenchmarkRecord]:
    """Return records in canonical worst-first order (failures first, then highest NED)."""
    return sorted(
        records.values(),
        key=lambda r: (0 if r.error else 1, -(r.ned or 0.0), r.sample_id),
    )


def format_sample_list(records: dict[str, BenchmarkRecord]) -> str:
    """List all samples sorted by worst NED first (failures at the top)."""
    if not records:
        return "No samples in benchmark file."
    rows = _sorted_records(records)
    width = max(len(r.sample_id) for r in rows) + 2
    lines = [
        f"{'#':>3}  {'sample_id':<{width}}{'NED':>8}{'rhythm':>9}{'pitch':>9}{'lift':>9}  status",
        "-" * (width + 50),
    ]
    for idx, rec in enumerate(rows):
        if rec.error is not None:
            lines.append(f"{idx:>3}  {rec.sample_id:<{width}}{'FAILED':>8}{'':>9}{'':>9}{'':>9}  {rec.error[:60]}")
        else:
            ned_s = f"{(rec.ned or 0.0) * 100:.2f}%"
            r_s = f"{(rec.rhythm_ned or 0.0) * 100:.2f}%"
            p_s = f"{(rec.pitch_ned or 0.0) * 100:.2f}%"
            l_s = f"{(rec.lift_ned or 0.0) * 100:.2f}%"
            lines.append(
                f"{idx:>3}  {rec.sample_id:<{width}}{ned_s:>8}{r_s:>9}{p_s:>9}{l_s:>9}  "
                f"dist={rec.distance} ({rec.expected_len}/{rec.actual_len})"
            )
    return "\n".join(lines)


def resolve_record(records: dict[str, BenchmarkRecord], selector: str) -> BenchmarkRecord:
    """Resolve a record by exact ``sample_id`` or 0-based index matching ``--list`` order."""
    if selector in records:
        return records[selector]
    if selector.isdigit():
        ordered = _sorted_records(records)
        idx = int(selector)
        if 0 <= idx < len(ordered):
            return ordered[idx]
    raise KeyError(f"Sample {selector!r} not found (available: {len(records)} sample(s))")


def format_sample_diff(record: BenchmarkRecord, *, max_lines: int = 200) -> str:
    """Render header + token-level diff for one benchmark record."""
    header = [f"Sample: {record.sample_id} (dataset={record.dataset})"]
    if record.error is not None:
        header.append(f"ERROR: {record.error}")
        return "\n".join(header)
    header.append(
        f"NED={(record.ned or 0.0) * 100:.2f}% "
        f"(dist={record.distance}, ref={record.expected_len}, pred={record.actual_len}, "
        f"matches={record.match_count})"
    )
    if not record.diff_events:
        header.append("Exact match — zero token differences.")
        return "\n".join(header)
    header.append(format_token_diff(record.diff_events, show_matches=False, max_lines=max_lines))
    return "\n".join(header)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect token diffs from a JSONL benchmark run.")
    parser.add_argument("jsonl", type=Path, help="Path to benchmark JSONL file.")
    parser.add_argument("--list", action="store_true", dest="list_all", help="List all samples.")
    parser.add_argument("--sample", type=str, default=None, help="Sample ID or 0-based index.")
    parser.add_argument("--max-lines", type=int, default=200, help="Max diff lines to print.")
    args = parser.parse_args(argv)

    records = JsonlBenchmarkStore(args.jsonl).load_records()
    if args.list_all or args.sample is None:
        sys.stdout.write(format_sample_list(records) + "\n")
        return 0
    try:
        rec = resolve_record(records, args.sample)
    except KeyError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(format_sample_diff(rec, max_lines=args.max_lines) + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
