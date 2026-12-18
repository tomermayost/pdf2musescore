"""Crash-safe JSONL store for OMR-NED benchmark runs.

Each line represents a single evaluated sample (human-readable UTF-8 JSON),
supporting crash-safe ``--continue`` appends, ``--update`` rescoring, and compact
storage of non-match token diff events + per-field expected token counts for
confusion-matrix reporting.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tests.helpers.musicxml_eval import NedResult, TokenEvent

log = logging.getLogger(__name__)

_COUNT_FIELDS = ("rhythm", "pitch", "lift", "articulation", "slur")


@dataclass
class BenchmarkRecord:
    """Single sample outcome stored as one JSONL row."""

    sample_id: str
    dataset: str
    ned: float | None = None
    distance: int | None = None
    expected_len: int | None = None
    actual_len: int | None = None
    rhythm_ned: float | None = None
    pitch_ned: float | None = None
    lift_ned: float | None = None
    articulation_ned: float | None = None
    slur_ned: float | None = None
    match_count: int = 0
    diff_events: list[TokenEvent] = field(default_factory=list)
    expected_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    elapsed_s: float = 0.0
    error: str | None = None
    expected_xml_rel: str | None = None
    actual_xml_rel: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkRecord:
        return cls(
            sample_id=str(data["sample_id"]),
            dataset=str(data.get("dataset", "")),
            ned=data.get("ned"),
            distance=data.get("distance"),
            expected_len=data.get("expected_len"),
            actual_len=data.get("actual_len"),
            rhythm_ned=data.get("rhythm_ned"),
            pitch_ned=data.get("pitch_ned"),
            lift_ned=data.get("lift_ned"),
            articulation_ned=data.get("articulation_ned"),
            slur_ned=data.get("slur_ned"),
            match_count=int(data.get("match_count", 0)),
            diff_events=list(data.get("diff_events", [])),
            expected_counts=dict(data.get("expected_counts", {})),
            elapsed_s=float(data.get("elapsed_s", 0.0)),
            error=data.get("error"),
            expected_xml_rel=data.get("expected_xml_rel"),
            actual_xml_rel=data.get("actual_xml_rel"),
        )


def build_success_record(
    sample_id: str,
    dataset: str,
    result: NedResult,
    events: Sequence[TokenEvent],
    *,
    elapsed_s: float = 0.0,
    expected_xml_rel: str | None = None,
    actual_xml_rel: str | None = None,
) -> BenchmarkRecord:
    """Create a compact BenchmarkRecord keeping match counts, error events, and token totals."""
    match_count = 0
    diff_events: list[TokenEvent] = []
    field_counters: dict[str, Counter[str]] = {f: Counter() for f in _COUNT_FIELDS}

    for ev in events:
        if ev["event_type"] == "match":
            match_count += 1
        else:
            diff_events.append(ev)
        for f in _COUNT_FIELDS:
            val = ev.get(f"exp_{f}")
            if val is not None and val != "_":
                field_counters[f][str(val)] += 1

    return BenchmarkRecord(
        sample_id=sample_id,
        dataset=dataset,
        ned=result.ned,
        distance=result.distance,
        expected_len=result.expected_len,
        actual_len=result.actual_len,
        rhythm_ned=result.rhythm_ned,
        pitch_ned=result.pitch_ned,
        lift_ned=result.lift_ned,
        articulation_ned=result.articulation_ned,
        slur_ned=result.slur_ned,
        match_count=match_count,
        diff_events=diff_events,
        expected_counts={f: dict(c) for f, c in field_counters.items() if c},
        elapsed_s=round(elapsed_s, 3),
        error=None,
        expected_xml_rel=expected_xml_rel,
        actual_xml_rel=actual_xml_rel,
    )


def build_failure_record(
    sample_id: str,
    dataset: str,
    error: str,
    *,
    elapsed_s: float = 0.0,
    expected_xml_rel: str | None = None,
    actual_xml_rel: str | None = None,
) -> BenchmarkRecord:
    """Create a failure BenchmarkRecord when OMR or scoring raises an exception."""
    return BenchmarkRecord(
        sample_id=sample_id,
        dataset=dataset,
        elapsed_s=round(elapsed_s, 3),
        error=error[:500],
        expected_xml_rel=expected_xml_rel,
        actual_xml_rel=actual_xml_rel,
    )


class JsonlBenchmarkStore:
    """Append-only crash-safe JSONL store for benchmark results."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load_records(self) -> dict[str, BenchmarkRecord]:
        """Load records keyed by ``sample_id`` (latest entry wins on duplicates)."""
        records: dict[str, BenchmarkRecord] = {}
        if not self.path.is_file():
            return records
        with self.path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    data = json.loads(stripped)
                    rec = BenchmarkRecord.from_dict(data)
                    records[rec.sample_id] = rec
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    log.warning("Skipping malformed JSONL line %d in %s: %s", line_no, self.path.name, exc)
        return records

    def already_processed_ids(self) -> set[str]:
        return set(self.load_records())

    def reset(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def append(self, record: BenchmarkRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_leading_nl = False
        if self.path.is_file() and self.path.stat().st_size > 0:
            with self.path.open("rb") as rfh:
                rfh.seek(-1, 2)
                needs_leading_nl = rfh.read(1) != b"\n"
        with self.path.open("a", encoding="utf-8") as fh:
            if needs_leading_nl:
                fh.write("\n")
            fh.write(record.to_json() + "\n")
            fh.flush()

    def rewrite(self, records: Sequence[BenchmarkRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(rec.to_json() + "\n")
        tmp_path.replace(self.path)
