"""MusicXML meter analysis and piecewise-constant time-signature reconciliation."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from typing import NamedTuple

from ..sections import has_section_heading
from ..xml_common import SECTION_BAR_STYLES
from .tuplets import repair_missing_triplets, repair_spurious_tuplets
from .xml_utils import _insert_attr_child_in_order, _note_duration

log = logging.getLogger(__name__)


def _quarter_duration_to_time_sig(
    q: Fraction,
    preferred_beat_type: str | None = None,
) -> tuple[str, str] | None:
    if preferred_beat_type == "8" and (q * 2).denominator == 1 and int(q * 2) in (3, 5, 6, 7, 9, 12):
        return (str(int(q * 2)), "8")
    if preferred_beat_type == "2" and (q / 2).denominator == 1 and int(q / 2) in (2, 3, 4):
        return (str(int(q / 2)), "2")
    if q.denominator == 1 and 2 <= int(q) <= 6:
        return (str(int(q)), "4")
    if q.denominator == 2 and int(q * 2) in (3, 5, 7, 9):
        return (str(int(q * 2)), "8")
    return None


def _measure_voice_ticks(measure: ET.Element) -> dict[tuple[str, str], int]:
    """Sum note and ``<forward>`` durations per ``(staff, voice)`` stream, excluding measure rests."""
    children = list(measure)
    totals: dict[tuple[str, str], int] = {}
    note_keys: set[tuple[str, str]] = set()
    active_sv: tuple[str, str] | None = None

    for idx, ch in enumerate(children):
        if ch.tag == "backup":
            active_sv = None
        elif ch.tag == "note":
            if ch.find("chord") is not None or ch.find("grace") is not None:
                continue
            staff = (ch.findtext("staff") or "1").strip() or "1"
            voice = (ch.findtext("voice") or "1").strip() or "1"
            active_sv = (staff, voice)
            r_el = ch.find("rest")
            if r_el is not None and r_el.get("measure") == "yes":
                continue
            note_keys.add(active_sv)
            dur_val = _note_duration(ch)
            if dur_val > 0:
                totals[active_sv] = totals.get(active_sv, 0) + dur_val
        elif ch.tag == "forward":
            fwd_val = _note_duration(ch)
            if fwd_val <= 0:
                continue
            f_voice = (ch.findtext("voice") or "").strip()
            f_staff = (ch.findtext("staff") or "").strip()
            target_sv: tuple[str, str] | None = None
            if not f_voice:
                if active_sv is not None:
                    target_sv = active_sv
                else:
                    for nxt in children[idx + 1 :]:
                        if nxt.tag == "backup":
                            break
                        if nxt.tag == "note" and nxt.find("grace") is None:
                            ns = (nxt.findtext("staff") or "1").strip() or "1"
                            nv = (nxt.findtext("voice") or "1").strip() or "1"
                            target_sv = (ns, nv)
                            break
            else:
                if not f_staff:
                    f_staff = active_sv[0] if (active_sv is not None and active_sv[1] == f_voice) else "1"
                target_sv = (f_staff, f_voice)
            if target_sv is not None:
                totals[target_sv] = totals.get(target_sv, 0) + fwd_val

    return {sv: tot for sv, tot in totals.items() if sv in note_keys and tot > 0}


def _measure_voice1_quarters(measure: ET.Element, div: int) -> tuple[Fraction | None, bool]:
    notes = measure.findall("note")
    is_rest_only = (not notes) or all(n.find("rest") is not None for n in notes)
    if is_rest_only:
        return None, True
    principal_notes = [
        n
        for n in notes
        if n.find("chord") is None
        and n.find("grace") is None
        and not ((r := n.find("rest")) is not None and r.get("measure") == "yes")
    ]
    if not principal_notes:
        return None, False
    voices = [(n.findtext("voice") or "1").strip() or "1" for n in principal_notes]
    target_v = "1" if "1" in voices else voices[0]
    totals = _measure_voice_ticks(measure)
    total = sum(tot for (_s, v), tot in totals.items() if v == target_v)
    if total <= 0:
        return None, False
    return Fraction(total, max(1, div)), False


def _measure_all_voice_quarters(measure: ET.Element, div: int) -> list[Fraction]:
    """Return total quarter-note durations per ``(staff, voice)`` for non-chord, non-grace notes and forwards.

    Whole-measure rests (``<rest measure="yes"/>``) are excluded because their duration reflects
    the currently declared meter rather than independent rhythmic evidence.
    """
    totals = _measure_voice_ticks(measure)
    d = max(1, div)
    return [Fraction(tot, d) for tot in totals.values() if tot > 0]


def _has_section_boundary_before(measures: Sequence[ET.Element], idx: int) -> bool:
    if idx == 0:
        return True
    cur = measures[idx]
    if has_section_heading(cur):
        return True
    if cur.find("./attributes/key") is not None or cur.find("./attributes/time") is not None:
        return True
    prev = measures[idx - 1]
    for bl in prev.findall("barline"):
        if bl.find("repeat") is not None:
            return True
        style = (bl.findtext("bar-style") or "").strip().lower()
        if style in SECTION_BAR_STYLES:
            return True
    return False


class _PartMeterAnalysis(NamedTuple):
    divs: list[int]
    is_rest: list[bool]
    declared_ts: list[tuple[str, str] | None]
    active_decl_at: list[tuple[str, str] | None]
    boundary: list[bool]
    cands: list[tuple[str, str] | None]
    existing_timeline: list[tuple[str, str] | None]


def _analyze_part_meter(measures: Sequence[ET.Element]) -> _PartMeterAnalysis:
    divs: list[int] = []
    quarters: list[Fraction | None] = []
    is_rest: list[bool] = []
    declared_ts: list[tuple[str, str] | None] = []
    boundary: list[bool] = []

    cur_div = 4
    for i, m in enumerate(measures):
        for a in m.findall("attributes"):
            d_txt = (a.findtext("divisions") or "").strip()
            if d_txt.isdigit():
                cur_div = max(1, int(d_txt))
        divs.append(cur_div)
        q_val, rest_only = _measure_voice1_quarters(m, cur_div)
        quarters.append(q_val)
        is_rest.append(rest_only)

        ts_found: tuple[str, str] | None = None
        for t in m.findall("./attributes/time"):
            b = (t.findtext("beats") or "").strip()
            bt = (t.findtext("beat-type") or "").strip()
            if b.isdigit() and bt.isdigit() and int(b) > 0 and int(bt) > 0:
                ts_found = (b, bt)
        declared_ts.append(ts_found)
        boundary.append(_has_section_boundary_before(measures, i))

    cands: list[tuple[str, str] | None] = []
    active_decl_at: list[tuple[str, str] | None] = []
    existing_timeline: list[tuple[str, str] | None] = []
    active_decl: tuple[str, str] | None = None
    for i, m in enumerate(measures):
        if declared_ts[i] is not None:
            active_decl = declared_ts[i]
        active_decl_at.append(active_decl)
        existing_timeline.append(active_decl)

        if is_rest[i] or quarters[i] is None:
            cands.append(None)
            continue
        pref_bt = active_decl[1] if active_decl is not None else None
        voice_qs = _measure_all_voice_quarters(m, divs[i])
        if (
            active_decl is not None
            and Fraction(int(active_decl[0]) * 4, int(active_decl[1])) in voice_qs
        ):
            cands.append(active_decl)
        else:
            cands.append(_quarter_duration_to_time_sig(quarters[i], preferred_beat_type=pref_bt))

    return _PartMeterAnalysis(
        divs=divs,
        is_rest=is_rest,
        declared_ts=declared_ts,
        active_decl_at=active_decl_at,
        boundary=boundary,
        cands=cands,
        existing_timeline=existing_timeline,
    )


def _infer_meter_timeline(
    cands: Sequence[tuple[str, str] | None],
    declared_sets: Sequence[set[tuple[str, str]]],
    active_decl_sets: Sequence[set[tuple[str, str]]],
    boundary: Sequence[bool],
) -> list[tuple[str, str]] | None:
    n_bars = len(cands)
    raw_runs: list[tuple[tuple[str, str], list[int]]] = []
    for i, c in enumerate(cands):
        if c is None:
            continue
        if raw_runs and raw_runs[-1][0] == c:
            raw_runs[-1][1].append(i)
        else:
            raw_runs.append((c, [i]))

    valid_runs: list[list[object]] = []
    for ts, idxs in raw_runs:
        if len(idxs) >= 2 or (
            len(idxs) == 1
            and (ts in declared_sets[idxs[0]] or ts in active_decl_sets[idxs[0]])
        ):
            if valid_runs and valid_runs[-1][0] == ts:
                valid_runs[-1][2] = idxs[-1]
            else:
                valid_runs.append([ts, idxs[0], idxs[-1]])

    if not valid_runs:
        return None

    inferred: list[tuple[str, str]] = [valid_runs[0][0]] * n_bars  # type: ignore[list-item]
    for k, (ts, start_i, end_i) in enumerate(valid_runs):
        s_i, e_i = int(start_i), int(end_i)
        for j in range(s_i, e_i + 1):
            inferred[j] = ts  # type: ignore[assignment]
        if k + 1 < len(valid_runs):
            next_ts, next_s_raw, _ = valid_runs[k + 1]
            next_s = int(next_s_raw)
            split_idx = next_s
            for g in range(e_i + 1, next_s + 1):
                if boundary[g]:
                    split_idx = g
                    break
            for j in range(e_i + 1, split_idx):
                inferred[j] = ts  # type: ignore[assignment]
            for j in range(split_idx, next_s):
                inferred[j] = next_ts  # type: ignore[assignment]
        else:
            for j in range(e_i + 1, n_bars):
                inferred[j] = ts  # type: ignore[assignment]
    return inferred


def _apply_inferred_meter_to_part(
    part: ET.Element,
    measures: Sequence[ET.Element],
    analysis: _PartMeterAnalysis,
    inferred: Sequence[tuple[str, str]],
) -> int:
    changed = 0
    divs = analysis.divs
    is_rest = analysis.is_rest
    n_bars = len(measures)

    if analysis.existing_timeline != list(inferred):
        for mi, m in enumerate(measures):
            b, bt = inferred[mi]
            need_time = (mi == 0) or (inferred[mi] != inferred[mi - 1])
            for attrs in m.findall("attributes"):
                for old_t in list(attrs.findall("time")):
                    attrs.remove(old_t)
            if need_time:
                attrs = m.find("attributes")
                if attrs is None:
                    attrs = ET.Element("attributes")
                    ins_m = 1 if len(m) > 0 and m[0].tag == "print" else 0
                    m.insert(ins_m, attrs)
                t_el = ET.Element("time")
                ET.SubElement(t_el, "beats").text = b
                ET.SubElement(t_el, "beat-type").text = bt
                _insert_attr_child_in_order(attrs, t_el)
            for attrs in list(m.findall("attributes")):
                if len(attrs) == 0:
                    m.remove(attrs)

            expected_dur = max(1, int(round(divs[mi] * int(b) * 4 / max(1, int(bt)))))
            has_measure_rest = any(
                (r := n.find("rest")) is not None and r.get("measure") == "yes"
                for n in m.findall("note")
            )
            if has_measure_rest or is_rest[mi]:
                old_cursor = 0
                new_cursor = 0
                for ch in list(m):
                    if ch.tag == "note":
                        if ch.find("grace") is not None or ch.find("chord") is not None:
                            continue
                        r_el = ch.find("rest")
                        old_dur = _note_duration(ch)
                        if r_el is not None and r_el.get("measure") == "yes":
                            dur_el = ch.find("duration")
                            if dur_el is None:
                                dur_el = ET.Element("duration")
                                ch.insert(list(ch).index(r_el) + 1, dur_el)
                            if dur_el.text != str(expected_dur):
                                dur_el.text = str(expected_dur)
                            for stale_tag in ("type", "dot"):
                                for stale in list(ch.findall(stale_tag)):
                                    ch.remove(stale)
                            old_cursor += old_dur
                            new_cursor += expected_dur
                        else:
                            old_cursor += old_dur
                            new_cursor += old_dur
                    elif ch.tag == "backup":
                        old_b_dur = _note_duration(ch)
                        target_old = max(0, old_cursor - old_b_dur)
                        new_b_dur = max(0, new_cursor - target_old)
                        if new_b_dur == 0:
                            m.remove(ch)
                        elif new_b_dur != old_b_dur:
                            b_dur = ch.find("duration")
                            if b_dur is None:
                                b_dur = ET.SubElement(ch, "duration")
                            b_dur.text = str(new_b_dur)
                        old_cursor = target_old
                        new_cursor = max(0, new_cursor - new_b_dur)
                    elif ch.tag == "forward":
                        old_f_dur = _note_duration(ch)
                        new_f_dur = old_f_dur
                        if is_rest[mi] and new_cursor + old_f_dur > expected_dur:
                            new_f_dur = max(0, expected_dur - new_cursor)
                            f_dur = ch.find("duration")
                            if new_f_dur == 0:
                                m.remove(ch)
                            elif f_dur is not None:
                                f_dur.text = str(new_f_dur)
                        old_cursor += old_f_dur
                        new_cursor += new_f_dur

        transitions = [
            f"M{mi + 1}={b}/{bt}"
            for mi, (b, bt) in enumerate(inferred)
            if mi == 0 or inferred[mi] != inferred[mi - 1]
        ]
        log.info(
            "Reconciled time signatures on %s (%d bars): %s",
            part.get("id", "P1"),
            n_bars,
            ", ".join(transitions),
        )
        changed = 1

    repaired_tup_bars = 0
    for mi, m in enumerate(measures):
        if is_rest[mi]:
            continue
        b, bt = inferred[mi]
        expected_dur = max(1, int(round(divs[mi] * int(b) * 4 / max(1, int(bt)))))
        if repair_spurious_tuplets(m, expected_dur, divs[mi], (b, bt)):
            repaired_tup_bars += 1
    if repaired_tup_bars:
        log.info(
            "Repaired spurious tuplets in %d measure(s) on %s",
            repaired_tup_bars,
            part.get("id", "P1"),
        )
    if repair_missing_triplets(part, measures, divs, inferred):
        changed = 1
    return changed


def reconcile_standard_time_signatures(root: ET.Element) -> int:
    """Infer piecewise-constant meter regimes from actual measure durations and repair wrong/missing ``<time>``.

    For multi-part scores with equal measure counts, computes a single shared meter consensus
    across parts. Ties in per-bar consensus prefer the previous bar's consensus candidate first,
    then fall back deterministically to part order (first part wins).
    """
    parts = root.findall("part")
    if not parts:
        return 0

    part_measures_list = [p.findall("measure") for p in parts]
    counts = [len(ms) for ms in part_measures_list]

    if len(parts) >= 2 and len(set(counts)) == 1 and counts[0] >= 2:
        n_bars = counts[0]
        analyses = [_analyze_part_meter(ms) for ms in part_measures_list]
        shared_cands: list[tuple[str, str] | None] = []
        shared_declared_sets: list[set[tuple[str, str]]] = []
        shared_active_decl_sets: list[set[tuple[str, str]]] = []
        shared_boundary: list[bool] = []
        prev_shared_cand: tuple[str, str] | None = None

        for i in range(n_bars):
            part_cands = [a.cands[i] for a in analyses if a.cands[i] is not None]
            active_decls = [a.active_decl_at[i] for a in analyses if a.active_decl_at[i] is not None]
            if not part_cands:
                shared_cands.append(None)
            else:
                confirmed_active = [c for c in part_cands if c in active_decls]
                pool = confirmed_active if confirmed_active else part_cands
                counts_map = Counter(pool)
                chosen = max(
                    counts_map.keys(),
                    key=lambda ts: (counts_map[ts], ts == prev_shared_cand),
                )
                shared_cands.append(chosen)
                prev_shared_cand = chosen

            shared_declared_sets.append(
                {a.declared_ts[i] for a in analyses if a.declared_ts[i] is not None}
            )
            shared_active_decl_sets.append(
                {a.active_decl_at[i] for a in analyses if a.active_decl_at[i] is not None}
            )
            shared_boundary.append(any(a.boundary[i] for a in analyses))

        inferred = _infer_meter_timeline(
            shared_cands, shared_declared_sets, shared_active_decl_sets, shared_boundary
        )
        if inferred is None:
            return 0

        changed_parts = 0
        for part, measures, analysis in zip(parts, part_measures_list, analyses, strict=False):
            changed_parts += _apply_inferred_meter_to_part(part, measures, analysis, inferred)
        return changed_parts

    changed_parts = 0
    for part, measures in zip(parts, part_measures_list, strict=False):
        if len(measures) < 2:
            continue
        analysis = _analyze_part_meter(measures)
        declared_sets = [{ts} if ts is not None else set() for ts in analysis.declared_ts]
        active_decl_sets = [{ts} if ts is not None else set() for ts in analysis.active_decl_at]
        inferred = _infer_meter_timeline(
            analysis.cands, declared_sets, active_decl_sets, analysis.boundary
        )
        if inferred is None:
            continue
        changed_parts += _apply_inferred_meter_to_part(part, measures, analysis, inferred)
    return changed_parts
