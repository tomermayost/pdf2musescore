"""Pure-Python MusicXML rhythm invariant checks and MuseScore ``.mscx`` garbage-rest scanner.

Zero dependency on ``homr`` or ``MuseScore4.exe`` so Tier 1 unit tests run in < 2s in CI.
"""

from __future__ import annotations

import copy
import difflib
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from pdf2musescore.musicxml import sanitize_score

TYPE_QUARTERS: dict[str, Fraction] = {
    "breve": Fraction(8, 1),
    "whole": Fraction(4, 1),
    "half": Fraction(2, 1),
    "quarter": Fraction(1, 1),
    "eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
    "128th": Fraction(1, 32),
    "256th": Fraction(1, 64),
    "512th": Fraction(1, 128),
    "1024th": Fraction(1, 256),
}

GARBAGE_REST_TYPES: frozenset[str] = frozenset({"128th", "256th", "512th", "1024th"})
DOUBLE_DOT_GARBAGE_TYPES: frozenset[str] = frozenset({"16th", "32nd", "64th"})


@dataclass
class RhythmDefectReport:
    """Categorized MusicXML rhythm defects matching MuseScore 4 ``[2009]`` failure classes.

    Note: ``same_voice_overlaps`` also flags ``homr``-specific cross-staff voice-ID
    collisions (from ``_join_voice``), whereas valid third-party grand-staff MusicXML
    may legally reuse a voice ID across staves (MuseScore splits those by staff on import).
    """

    duration_type_mismatches: list[str] = field(default_factory=list)
    same_voice_overlaps: list[str] = field(default_factory=list)
    intra_tuplet_gaps: list[str] = field(default_factory=list)
    unpaired_or_nested_tuplets: list[str] = field(default_factory=list)
    non_dyadic_measure_extents: list[str] = field(default_factory=list)
    non_dyadic_primary_voice_gaps: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return not any(self.counts().values())

    def counts(self) -> dict[str, int]:
        return {
            "duration_type_mismatches": len(self.duration_type_mismatches),
            "same_voice_overlaps": len(self.same_voice_overlaps),
            "intra_tuplet_gaps": len(self.intra_tuplet_gaps),
            "unpaired_or_nested_tuplets": len(self.unpaired_or_nested_tuplets),
            "non_dyadic_measure_extents": len(self.non_dyadic_measure_extents),
            "non_dyadic_primary_voice_gaps": len(self.non_dyadic_primary_voice_gaps),
        }

    def summary(self) -> str:
        nonzero = {k: v for k, v in self.counts().items() if v > 0}
        if not nonzero:
            return "clean"
        return ", ".join(f"{k}={v}" for k, v in nonzero.items())


@dataclass(frozen=True)
class GarbageRestReport:
    """Result of comparing reloaded ``.mscx`` rests against source MusicXML."""

    synthesized_rests: list[str]
    source_flagged_count: int
    mscx_flagged_count: int

    @property
    def is_clean(self) -> bool:
        return len(self.synthesized_rests) == 0


@dataclass(frozen=True)
class CoincidenceMetrics:
    """Displacement and cross-voice onset preservation metrics between two score trees."""

    shifted_events: int
    max_shift_ticks: int
    coincident_kept: int
    coincident_total: int


@dataclass
class _TimedEvent:
    doc_idx: int
    onset: int
    dur: int
    div: int
    nominal_q: Fraction | None
    staff: str
    voice: str
    elem: ET.Element
    is_rest: bool
    is_measure_rest: bool
    has_tm: bool
    tuplet_marks: list[tuple[str, str]]  # (type, number)


def _is_dyadic_ticks(ticks: int, div: int) -> bool:
    if ticks == 0:
        return True
    if div <= 0:
        return False
    return (Fraction(ticks, 4 * div) * 128).denominator == 1


def _safe_int(text: str | None, default: int) -> int:
    if not text:
        return default
    try:
        return int(text.strip())
    except ValueError:
        return default


def _voice_sort_key(voice: str) -> tuple[int, str]:
    try:
        return (0, f"{int(voice):08d}")
    except ValueError:
        return (1, voice)


def _parse_measure_timed_events(
    measure: ET.Element,
    *,
    div: int,
    nominal_q: Fraction | None,
) -> tuple[list[_TimedEvent], int, int, Fraction | None]:
    """Walk one measure in document order and return timed primary events + updated meter state."""
    cur = 0
    max_cur = 0
    cur_div = div
    cur_nom = nominal_q
    events: list[_TimedEvent] = []
    doc_idx = 0

    for ch in measure:
        tag = ch.tag
        if tag == "attributes":
            d_el = ch.find("divisions")
            if d_el is not None and d_el.text:
                # Boundary divisions changes are tracked; mid-measure changes are not rescaled.
                parsed_d = _safe_int(d_el.text, cur_div)
                if parsed_d > 0:
                    cur_div = parsed_d
            t_el = ch.find("time")
            if t_el is not None:
                if t_el.find("senza-misura") is not None:
                    cur_nom = None
                else:
                    beats = _safe_int(t_el.findtext("beats"), 0)
                    btype = _safe_int(t_el.findtext("beat-type"), 0)
                    if beats > 0 and btype > 0:
                        cur_nom = Fraction(beats * 4, btype)
        elif tag == "note":
            if ch.find("grace") is not None or ch.find("cue") is not None:
                continue
            if ch.find("chord") is not None:
                continue
            dur = max(0, _safe_int(ch.findtext("duration"), 0))
            rest_el = ch.find("rest")
            is_rest = rest_el is not None
            is_mrest = rest_el is not None and rest_el.get("measure") == "yes"
            staff = (ch.findtext("staff") or "1").strip() or "1"
            voice = (ch.findtext("voice") or "1").strip() or "1"
            tups = [
                (t.get("type") or "", t.get("number") or "1")
                for t in ch.findall("notations/tuplet")
                if t.get("type") in ("start", "stop")
            ]
            events.append(
                _TimedEvent(
                    doc_idx=doc_idx,
                    onset=cur,
                    dur=dur,
                    div=cur_div,
                    nominal_q=cur_nom,
                    staff=staff,
                    voice=voice,
                    elem=ch,
                    is_rest=is_rest,
                    is_measure_rest=is_mrest,
                    has_tm=ch.find("time-modification") is not None,
                    tuplet_marks=tups,
                )
            )
            doc_idx += 1
            cur += dur
            max_cur = max(max_cur, cur)
        elif tag == "backup":
            dur = max(0, _safe_int(ch.findtext("duration"), 0))
            cur = max(0, cur - dur)
        elif tag == "forward":
            dur = max(0, _safe_int(ch.findtext("duration"), 0))
            cur += dur
            max_cur = max(max_cur, cur)

    return events, max_cur, cur_div, cur_nom


def part_split_voices(part: ET.Element) -> set[str]:
    """Return XML voice IDs that overlap themselves across different staves anywhere in ``part``."""
    split: set[str] = set()
    div = 1
    nom_q: Fraction | None = None
    for measure in part.findall("measure"):
        events, _, div, nom_q = _parse_measure_timed_events(measure, div=div, nominal_q=nom_q)
        by_v: dict[str, list[_TimedEvent]] = {}
        for ev in events:
            by_v.setdefault(ev.voice, []).append(ev)
        for v, evs in by_v.items():
            if len({e.staff for e in evs}) <= 1:
                continue
            evs_sorted = sorted(evs, key=lambda e: (e.onset, e.dur, e.doc_idx))
            for i in range(1, len(evs_sorted)):
                prev = evs_sorted[i - 1]
                cur = evs_sorted[i]
                if cur.onset < prev.onset + prev.dur and cur.staff != prev.staff:
                    split.add(v)
                    break
    return split


def _expected_note_quarters(note: ET.Element) -> Fraction | None:
    tp = (note.findtext("type") or "").strip()
    if not tp or tp not in TYPE_QUARTERS:
        return None
    q = TYPE_QUARTERS[tp]
    dots = len(note.findall("dot"))
    if dots > 0:
        q = q * Fraction((1 << (dots + 1)) - 1, 1 << dots)
    tm = note.find("time-modification")
    if tm is not None:
        actual = _safe_int(tm.findtext("actual-notes"), 1)
        normal = _safe_int(tm.findtext("normal-notes"), 1)
        if actual > 0 and normal > 0:
            q = q * Fraction(normal, actual)
    return q


def _primary_voices_by_staff(events: list[_TimedEvent]) -> dict[str, str]:
    """Map each staff in a measure to its primary XML voice ID.

    Chooses the lowest numeric voice ID whose earliest timed event in this measure
    sits on that staff, breaking cross-staff ties by preferring voices that start on
    that staff.
    """
    first_staff_by_voice: dict[str, str] = {}
    staves_present: set[str] = set()
    voices_by_staff: dict[str, set[str]] = {}

    for ev in sorted(events, key=lambda e: (e.onset, e.doc_idx)):
        staves_present.add(ev.staff)
        voices_by_staff.setdefault(ev.staff, set()).add(ev.voice)
        first_staff_by_voice.setdefault(ev.voice, ev.staff)

    primary: dict[str, str] = {}
    for staff in sorted(staves_present, key=_voice_sort_key):
        candidates = voices_by_staff[staff]
        chosen = min(
            candidates,
            key=lambda v: (0 if first_staff_by_voice[v] == staff else 1, _voice_sort_key(v)),
        )
        primary[staff] = chosen
    return primary


def inspect_musicxml_rhythm_defects(root: ET.Element) -> RhythmDefectReport:
    """Inspect a MusicXML score tree for all 6 MuseScore 4 ``[2009]`` rhythm defect classes.

    In addition to strict MuseScore ``[2009]`` causes, ``same_voice_overlaps`` intentionally
    reports ``homr``-specific cross-staff voice-ID collisions (e.g. ``_join_voice`` merges),
    even though third-party grand-staff MusicXML may legally share a voice ID across staves.
    """
    report = RhythmDefectReport()

    for part_idx, part in enumerate(root.findall("part"), start=1):
        pid = part.get("id") or f"P{part_idx}"
        split_vs = part_split_voices(part)
        div = 1
        nom_q: Fraction | None = None

        for m_idx, measure in enumerate(part.findall("measure"), start=1):
            mnum = measure.get("number") or str(m_idx)
            events, max_cur, div, nom_q = _parse_measure_timed_events(
                measure, div=div, nominal_q=nom_q
            )
            eff_div = events[0].div if events else div
            if not events:
                if max_cur > 0 and not _is_dyadic_ticks(max_cur, eff_div):
                    report.non_dyadic_measure_extents.append(
                        f"{pid} M{mnum}: cursor_extent={max_cur}/{4 * eff_div}"
                    )
                continue

            # 1. Duration / type mismatches (skipping measure rests, typeless rests, and whole-bar rests)
            for ev in events:
                if ev.is_measure_rest:
                    continue
                if ev.is_rest and ev.nominal_q is not None and Fraction(ev.dur, 1) == ev.nominal_q * ev.div:
                    continue
                exp_q = _expected_note_quarters(ev.elem)
                if exp_q is None:
                    continue
                exp_ticks = exp_q * ev.div
                if exp_ticks != Fraction(ev.dur, 1):
                    report.duration_type_mismatches.append(
                        f"{pid} M{mnum} s={ev.staff} v={ev.voice} @{ev.onset}: "
                        f"dur={ev.dur} != exp={exp_ticks}"
                    )

            # Check same-voice overlaps across ALL staves sharing an XML <voice> ID so
            # homr 1.0.0 cross-staff `_join_voice` collisions (e.g. H01 M6 v=5, L14 M23 v=1)
            # are reported explicitly rather than silently hidden by `part_split_voices`.
            by_raw_voice: dict[str, list[_TimedEvent]] = {}
            for ev in events:
                by_raw_voice.setdefault(ev.voice, []).append(ev)
            for raw_v, r_evs in by_raw_voice.items():
                r_evs.sort(key=lambda e: (e.onset, e.doc_idx))
                prev_end = 0
                prev_staff = ""
                for ev in r_evs:
                    if ev.onset < prev_end:
                        cross = f" (cross-staff {prev_staff}->{ev.staff})" if prev_staff != ev.staff else ""
                        report.same_voice_overlaps.append(
                            f"{pid} M{mnum} v={raw_v}: @{ev.onset} overlaps prev_end={prev_end}{cross}"
                        )
                    if ev.onset + ev.dur >= prev_end:
                        prev_end = ev.onset + ev.dur
                        prev_staff = ev.staff

            # Group events per part rule (split by staff only if that voice overlaps across staves)
            grouped: dict[tuple[str | None, str], list[_TimedEvent]] = {}
            for ev in events:
                vkey: tuple[str | None, str] = (ev.staff, ev.voice) if ev.voice in split_vs else (None, ev.voice)
                grouped.setdefault(vkey, []).append(ev)

            primary_by_staff = _primary_voices_by_staff(events)
            primary_voice_ids = set(primary_by_staff.values())

            voice_clean_paired_exempt: dict[tuple[str | None, str], bool] = {}
            voice_ends: dict[tuple[str | None, str], tuple[int, int]] = {}

            for vkey, evs in grouped.items():
                evs.sort(key=lambda e: (e.onset, e.doc_idx))
                vlabel = f"{pid} M{mnum} v={vkey[1]}" + (f"(s={vkey[0]})" if vkey[0] is not None else "")
                is_primary_voice = (
                    (vkey[0] is not None and primary_by_staff.get(vkey[0]) == vkey[1])
                    or (vkey[0] is None and vkey[1] in primary_voice_ids)
                )

                # 6. Non-dyadic primary-voice gaps
                prev_end = 0
                has_nondyadic_gap = False
                for ev in evs:
                    gap = ev.onset - prev_end
                    if gap > 0 and not _is_dyadic_ticks(gap, ev.div):
                        has_nondyadic_gap = True
                        if is_primary_voice:
                            report.non_dyadic_primary_voice_gaps.append(
                                f"{vlabel}: gap={prev_end}..{ev.onset} ({gap}/{4 * ev.div})"
                            )
                    prev_end = max(prev_end, ev.onset + ev.dur)
                voice_ends[vkey] = (prev_end, evs[-1].div)

                # 3. Intra-tuplet gaps & 4. Unpaired / nested tuplets keyed by (part, voice_key, number)
                open_tuplets: dict[tuple[str, tuple[str | None, str], str], list[Any]] = {}
                # value: [start_onset, last_end, dur_sum, had_gap, non_dyadic_lead_gap, is_nested]
                voice_had_bad_tuplet = False
                paired_tuplet_dur_sum = 0
                prev_ev_end = 0

                for ev in evs:
                    # Check gaps for already-open tuplets before processing this event's marks
                    for tkey, st_info in list(open_tuplets.items()):
                        if ev.onset > st_info[1]:
                            st_info[3] = True
                            report.intra_tuplet_gaps.append(
                                f"{vlabel} tuplet#{tkey[2]}: gap={st_info[1]}..{ev.onset}"
                            )

                    stops = [num for kind, num in ev.tuplet_marks if kind == "stop"]
                    starts = [num for kind, num in ev.tuplet_marks if kind == "start"]

                    # Process stop before start when both appear on the same note
                    for num in stops:
                        tkey = (pid, vkey, num)
                        if tkey not in open_tuplets:
                            voice_had_bad_tuplet = True
                            report.unpaired_or_nested_tuplets.append(
                                f"{vlabel} tuplet#{num} @{ev.onset}: stray stop"
                            )
                        else:
                            st_info = open_tuplets.pop(tkey)
                            is_nested = bool(st_info.pop())
                            run_lead_gap = st_info.pop()
                            st_info[1] = max(st_info[1], ev.onset + ev.dur)
                            if ev.onset >= st_info[0] and num not in starts:
                                st_info[2] += ev.dur
                            if not st_info[3]:
                                # Flag homr#250-style non-dyadic leading gap before an incomplete tuplet run
                                run_start = st_info[0]
                                if run_lead_gap > 0 and not _is_dyadic_ticks(st_info[2], ev.div):
                                    report.intra_tuplet_gaps.append(
                                        f"{vlabel} tuplet#{num}: leading_gap={run_start - run_lead_gap}..{run_start} "
                                        f"before incomplete tuplet (span={st_info[2]}/{4 * ev.div})"
                                    )
                                    voice_had_bad_tuplet = True
                                elif not is_nested:
                                    # Only add outermost tuplet spans to avoid double-counting nested notes.
                                    paired_tuplet_dur_sum += st_info[2]
                            else:
                                voice_had_bad_tuplet = True

                    # Advance every still-open tuplet on interior/nested time-modification notes
                    if ev.has_tm:
                        for tkey, st_info in open_tuplets.items():
                            if tkey[2] not in starts:
                                st_info[1] = max(st_info[1], ev.onset + ev.dur)
                                st_info[2] += ev.dur

                    lead_gap = ev.onset - prev_ev_end if ev.onset > prev_ev_end else 0
                    for num in sorted(starts, key=lambda n: (_safe_int(n, 0), n)):
                        tkey = (pid, vkey, num)
                        if tkey in open_tuplets:
                            voice_had_bad_tuplet = True
                            report.unpaired_or_nested_tuplets.append(
                                f"{vlabel} tuplet#{num} @{ev.onset}: nested/duplicate start"
                            )
                        else:
                            # [start_onset, last_end, dur_sum, had_gap, non_dyadic_lead_gap, is_nested]
                            is_nested = bool(open_tuplets)
                            nd_lead = lead_gap if (lead_gap > 0 and not _is_dyadic_ticks(lead_gap, ev.div)) else 0
                            open_tuplets[tkey] = [ev.onset, ev.onset + ev.dur, ev.dur, False, nd_lead, is_nested]

                    prev_ev_end = max(prev_ev_end, ev.onset + ev.dur)

                for tkey, st_info in open_tuplets.items():
                    voice_had_bad_tuplet = True
                    report.unpaired_or_nested_tuplets.append(
                        f"{vlabel} tuplet#{tkey[2]} @{st_info[0]}: unclosed start"
                    )

                non_tuplet_end = prev_end - paired_tuplet_dur_sum
                voice_clean_paired_exempt[vkey] = (
                    not has_nondyadic_gap
                    and not voice_had_bad_tuplet
                    and paired_tuplet_dur_sum > 0
                    and non_tuplet_end >= 0
                    and _is_dyadic_ticks(non_tuplet_end, evs[-1].div)
                )

            # 5. Non-dyadic measure extents (including trailing <forward>)
            max_voice_end = max(end for end, _ in voice_ends.values())
            extent_div = max(voice_ends.values(), key=lambda x: x[0])[1]
            if not _is_dyadic_ticks(max_cur, extent_div):
                trailing_forward_is_nondyadic = max_cur > max_voice_end
                nondyadic_voices = [
                    vk for vk, (end, vdiv) in voice_ends.items() if not _is_dyadic_ticks(end, vdiv)
                ]
                all_exempt = (
                    not trailing_forward_is_nondyadic
                    and bool(nondyadic_voices)
                    and all(voice_clean_paired_exempt.get(vk, False) for vk in nondyadic_voices)
                )
                if not all_exempt:
                    report.non_dyadic_measure_extents.append(
                        f"{pid} M{mnum}: extent={max_cur}/{4 * extent_div}"
                        + (" (trailing forward)" if trailing_forward_is_nondyadic else "")
                    )

    return report


def _is_garbage_rest(duration_type: str, dots: int) -> bool:
    if duration_type in GARBAGE_REST_TYPES:
        return True
    if dots >= 3:
        return True
    return dots >= 2 and duration_type in DOUBLE_DOT_GARBAGE_TYPES


def _load_xml_root(src: Path | ET.Element) -> ET.Element:
    if isinstance(src, ET.Element):
        return src
    return ET.parse(src).getroot()


def _part_staff_offsets(src_root: ET.Element) -> list[int]:
    """Return 1-based starting global staff index for each MusicXML part (matches ``.mscx`` order)."""
    offsets: list[int] = []
    next_global = 1
    for part in src_root.findall("part"):
        offsets.append(next_global)
        declared = _safe_int(part.findtext("./measure[1]/attributes/staves"), 0)
        if declared <= 0:
            declared = max(
                (_safe_int(el.text, 1) for el in part.findall(".//note/staff")),
                default=1,
            )
        next_global += max(1, declared)
    return offsets


def scan_mscx_garbage_rests(
    src_xml: Path | ET.Element,
    mscx_path: Path | ET.Element,
) -> GarbageRestReport:
    """Detect MuseScore-synthesized garbage rests absent from the source MusicXML.

    Maps MusicXML ``(part, local_staff)`` to global 1-based ``.mscx`` ``<Staff>`` index
    by summing each part's ``<staves>`` count in document order, and compares per-
    ``(global_staff_idx, durationType, dots)`` totals so pickup/implicit bar numbering
    drift never breaks matching.
    """
    src_root = _load_xml_root(src_xml)
    mscx_root = _load_xml_root(mscx_path)

    offsets = _part_staff_offsets(src_root)
    src_counts: dict[tuple[int, str, int], int] = {}
    for part, base_staff in zip(src_root.findall("part"), offsets, strict=True):
        for note in part.findall(".//note"):
            if note.find("rest") is None:
                continue
            tp = (note.findtext("type") or "").strip()
            dots = len(note.findall("dot"))
            if not _is_garbage_rest(tp, dots):
                continue
            local_staff = max(1, _safe_int(note.findtext("staff"), 1))
            key = (base_staff + local_staff - 1, tp, dots)
            src_counts[key] = src_counts.get(key, 0) + 1

    mscx_locs: dict[tuple[int, str, int], list[str]] = {}
    for g_staff, staff_el in enumerate(mscx_root.findall(".//Score/Staff"), start=1):
        for m_idx, measure_el in enumerate(staff_el.findall("Measure"), start=1):
            for rest_el in measure_el.findall(".//Rest"):
                dt = (rest_el.findtext("durationType") or "").strip()
                dots = _safe_int(rest_el.findtext("dots"), 0)
                if not _is_garbage_rest(dt, dots):
                    continue
                key = (g_staff, dt, dots)
                mscx_locs.setdefault(key, []).append(f"S{g_staff}M{m_idx}:{dt}(d={dots})")

    synthesized: list[str] = []
    for key, locs in sorted(mscx_locs.items()):
        excess = len(locs) - src_counts.get(key, 0)
        if excess > 0:
            synthesized.extend(locs[-excess:])

    return GarbageRestReport(
        synthesized_rests=synthesized,
        source_flagged_count=sum(src_counts.values()),
        mscx_flagged_count=sum(len(v) for v in mscx_locs.values()),
    )


def _measure_event_positions(part: ET.Element) -> dict[str, list[tuple[str, int]]]:
    out: dict[str, list[tuple[str, int]]] = {}
    div = 1
    nom_q: Fraction | None = None
    for m_idx, measure in enumerate(part.findall("measure"), start=1):
        mnum = measure.get("number") or str(m_idx)
        events, _, div, nom_q = _parse_measure_timed_events(measure, div=div, nominal_q=nom_q)
        out[mnum] = [(ev.voice, ev.onset) for ev in events]
    return out


def compute_coincidence_and_shift_metrics(
    orig_root: ET.Element,
    repaired_root: ET.Element,
) -> CoincidenceMetrics:
    """Measure onset displacement and preserved cross-voice onset coincidences."""
    shifted = 0
    max_shift = 0
    coinc_total = 0
    coinc_kept = 0

    for o_part, r_part in zip(orig_root.findall("part"), repaired_root.findall("part"), strict=False):
        o_map = _measure_event_positions(o_part)
        r_map = _measure_event_positions(r_part)
        for mnum, o_evs in o_map.items():
            r_evs = r_map.get(mnum)
            if r_evs is None or len(o_evs) != len(r_evs):
                continue
            for (_, o_onset), (_, r_onset) in zip(o_evs, r_evs, strict=True):
                delta = abs(r_onset - o_onset)
                if delta > 0:
                    shifted += 1
                    max_shift = max(max_shift, delta)
            for i in range(len(o_evs)):
                for j in range(i + 1, len(o_evs)):
                    if o_evs[i][0] != o_evs[j][0] and o_evs[i][1] == o_evs[j][1]:
                        coinc_total += 1
                        if r_evs[i][1] == r_evs[j][1]:
                            coinc_kept += 1

    return CoincidenceMetrics(
        shifted_events=shifted,
        max_shift_ticks=max_shift,
        coincident_kept=coinc_kept,
        coincident_total=coinc_total,
    )


def check_sanitization_idempotent(root: ET.Element) -> tuple[bool, str]:
    """Verify ``sanitize_score(sanitize_score(root)) == sanitize_score(root)`` canonically."""
    first = copy.deepcopy(root)
    sanitize_score(first)
    second = copy.deepcopy(first)
    sanitize_score(second)
    ET.indent(first)
    ET.indent(second)
    s1 = ET.tostring(first, encoding="unicode")
    s2 = ET.tostring(second, encoding="unicode")
    if s1 == s2:
        return True, ""
    diff = list(
        difflib.unified_diff(
            s1.splitlines(),
            s2.splitlines(),
            fromfile="sanitize_pass_1",
            tofile="sanitize_pass_2",
            n=2,
        )
    )
    return False, "\n".join(diff[:40])
