"""Multi-page/movement MusicXML merging and file-level merge entrypoint."""

from __future__ import annotations

import copy
import logging
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

from musicxml_instruments import is_unpitched_percussion_label, resolve_instrument

from ..instrument_names import InstrumentPlaybackProfile
from ..options import ConversionOptions
from ..sections import has_section_heading, is_garbled_page_title, matches_running_part_name
from ..xml_common import dedup_boundary_attributes, new_boundary_attr_state
from .meter import reconcile_standard_time_signatures
from .parts import apply_score_options, sync_part_transpose
from .pitch_clef import extract_part_initial_clef, reconcile_part_octave_clefs_and_profile
from .sanitize import (
    _make_whole_rest_measure,
    _part_declared_staves,
    ensure_complete_measures,
    reconcile_part_measure_counts,
)
from .titles import (
    _ends_with_final_barline,
    _first_system_rehearsals,
    _has_explicit_title,
    _normalize_title_key,
    _validate_work_title_candidate,
    apply_work_title,
    finalize_header_credits,
)
from .xml_utils import MergeError, read_score, strip_layout_breaks, write_musicxml

log = logging.getLogger(__name__)


def _movement_title(root: ET.Element, index: int) -> str:
    for xp in ("movement-title", "work/work-title"):
        el = root.find(xp)
        if el is not None and (el.text or "").strip():
            return el.text.strip()
    return f"Page {index}"


def _mark_movement_start(measure: ET.Element, title: str, new_page: bool) -> None:
    pos = 0
    if new_page:
        measure.insert(0, ET.Element("print", {"new-page": "yes"}))
        pos = 1
    for i, child in enumerate(list(measure)):
        if child.tag == "attributes":
            pos = i + 1
            break
    direction = ET.Element("direction", {"placement": "above"})
    words = ET.SubElement(ET.SubElement(direction, "direction-type"), "words",
                          {"font-weight": "bold", "font-size": "14"})
    words.text = title
    measure.insert(pos, direction)


def merge_scores(
    roots: Sequence[ET.Element],
    title: str | None = None,
    options: ConversionOptions | None = None,
    *,
    fallback_title: str | None = None,
) -> ET.Element:
    """Concatenate pages/movements part-by-part into a single score-partwise tree.

    Only Page 1 (``roots[0]``) is inspected for score-level ``<work-title>`` / ``<movement-title>`` resolution via
    :func:`apply_work_title`; Page 2+ roots are not mutated (garbled titles, running part headers, active work/subtitle
    duplicates, and Measure-1 rehearsal marks are suppressed in both explicit-title and ``fallback_title`` modes, while
    ``fallback_title`` mode additionally suppresses tempo words and page numbers as bold section headings). After
    measure-count and meter reconciliation, unchanged continuation-page ``<divisions>``, ``<staves>``, ``<key>``,
    ``<time>``, and per-staff ``<clef>`` attributes are deduplicated via :func:`dedup_boundary_attributes`, preserving
    ``<time>`` only when a genuine new movement starts (prior page ended with a final barline or a real non-synthetic
    section heading is present).
    """
    if not roots:
        raise MergeError("No scores to merge")
    merged = copy.deepcopy(roots[0])
    base_parts = merged.findall("part")
    if not base_parts:
        raise MergeError("First score has no parts")

    for p in base_parts:
        for m in p.findall("measure"):
            p.remove(m)

    keep_breaks = bool(options.keep_line_breaks) if options is not None else False
    part_names_lower = {
        (sp.findtext("part-name") or "").strip().lower()
        for sp in merged.findall("./part-list/score-part")
        if (sp.findtext("part-name") or "").strip()
    }
    effective_title = apply_work_title(
        merged,
        title=title,
        fallback_title=fallback_title,
        part_names_lower=part_names_lower,
    )
    preserved_mtitle = ((merged.findtext("movement-title") or "").strip() or None) if effective_title else None
    is_explicit_override = bool((title or "").strip())
    is_fallback_mode = (not is_explicit_override) and bool((fallback_title or "").strip())
    effective_title_key = _normalize_title_key(effective_title) if effective_title else ""
    preserved_mtitle_key = _normalize_title_key(preserved_mtitle) if preserved_mtitle else ""
    active_work_title_key = effective_title_key
    active_subtitle_key = preserved_mtitle_key
    n_base = len(base_parts)
    counters = [0] * n_base
    active_divs = [1] * n_base
    active_times: list[tuple[str, str]] = [("4", "4")] * n_base
    part_staves = [1] * n_base
    for r in roots:
        for pi, r_part in enumerate(r.findall("part")[:n_base]):
            part_staves[pi] = max(part_staves[pi], _part_declared_staves(r_part))

    section_start_indices: set[int] = set()
    page_start_candidates: list[tuple[int, bool]] = []
    page_start_preserve_time: list[dict[int, bool]] = [{} for _ in range(n_base)]
    prev_page_ended_final = False

    for idx, root in enumerate(roots, start=1):
        title_source = merged if (idx == 1 and is_fallback_mode) else root
        mtitle = _movement_title(title_source, idx)
        has_explicit_title = _has_explicit_title(title_source)
        parts = root.findall("part")
        sys0_rehearsals = _first_system_rehearsals(parts[0] if parts else None)
        if len(parts) != n_base:
            log.warning("Section %d (%s) has %d part(s), expected %d - extra parts dropped, missing padded",
                        idx, mtitle, len(parts), n_base)
        section_parts = parts[:n_base]
        section_target = max((len(p.findall("measure")) for p in section_parts), default=0)
        prev_active_times = list(active_times)
        sec_counts = [0] * n_base
        section_preserve_time = prev_page_ended_final

        for pi, part in enumerate(section_parts):
            measures = part.findall("measure")
            sec_counts[pi] = len(measures)
            for mi, m in enumerate(measures):
                m = copy.deepcopy(m)
                if idx > 1 and mi == 0:
                    for attrs in list(m.findall("attributes")):
                        for dup_tr in list(attrs.findall("transpose")):
                            attrs.remove(dup_tr)
                        if len(attrs) == 0:
                            m.remove(attrs)
                for a in m.findall("attributes"):
                    d_txt = (a.findtext("divisions") or "").strip()
                    if d_txt.isdigit() and int(d_txt) > 0:
                        active_divs[pi] = int(d_txt)
                    for t in a.findall("time"):
                        b_txt = (t.findtext("beats") or "").strip()
                        bt_txt = (t.findtext("beat-type") or "").strip()
                        if b_txt.isdigit() and bt_txt.isdigit() and int(b_txt) > 0 and int(bt_txt) > 0:
                            active_times[pi] = (b_txt, bt_txt)
                counters[pi] += 1
                m.set("number", str(counters[pi]))
                if pi == 0 and mi > 0 and has_section_heading(m):
                    section_start_indices.add(counters[0] - 1)
                if len(roots) > 1 and mi == 0 and pi == 0:
                    if idx == 1:
                        has_tempo_dir = (
                            m.find("./direction/direction-type/metronome") is not None
                            or m.find("./direction/sound[@tempo]") is not None
                        )
                        mtitle_key = _normalize_title_key(mtitle)
                        skip_title_overlap = bool(effective_title) and has_tempo_dir
                        is_dup_of_work_title = bool(effective_title_key) and mtitle_key == effective_title_key
                        is_dup_of_subtitle = bool(preserved_mtitle_key) and mtitle_key == preserved_mtitle_key
                        is_invalid_p1_heading = (
                            bool(effective_title)
                            and not _validate_work_title_candidate(mtitle, part_names_lower=part_names_lower)[0]
                        )
                        if not (
                            skip_title_overlap
                            or is_dup_of_work_title
                            or is_dup_of_subtitle
                            or is_invalid_p1_heading
                            or has_section_heading(m)
                        ):
                            _mark_movement_start(m, mtitle, new_page=False)
                    else:
                        wt = (root.findtext("./work/work-title") or "").strip()
                        mt = (root.findtext("movement-title") or "").strip()

                        def _is_suppressed_candidate(cand: str, _sys0=sys0_rehearsals) -> bool:
                            if not cand:
                                return True
                            if is_garbled_page_title(cand):
                                return True
                            if matches_running_part_name(cand, part_names_lower):
                                return True
                            if cand in _sys0:
                                return True
                            return bool(
                                is_fallback_mode
                                and not _validate_work_title_candidate(
                                    cand, part_names_lower=part_names_lower
                                )[0]
                            )

                        wt_ok = bool(wt) and not _is_suppressed_candidate(wt)
                        mt_ok = bool(mt) and not _is_suppressed_candidate(mt)
                        wt_key = _normalize_title_key(wt) if wt_ok else ""
                        mt_key = _normalize_title_key(mt) if mt_ok else ""

                        heading_to_stamp: str | None = None
                        is_synthetic_page_heading = False
                        known_running_keys = {
                            k for k in (active_work_title_key, active_subtitle_key, effective_title_key) if k
                        }
                        if wt_ok and wt_key not in known_running_keys:
                            # Case A: new work/piece on continuation page.
                            active_work_title_key = wt_key
                            if mt_ok and mt_key != wt_key:
                                heading_to_stamp = f"{wt} \u2014 {mt}"
                                active_subtitle_key = mt_key
                            else:
                                heading_to_stamp = wt
                                active_subtitle_key = ""
                        elif mt_ok and mt_key not in known_running_keys:
                            # Case B: new distinct movement/subtitle under the active work.
                            heading_to_stamp = mt
                            active_subtitle_key = mt_key
                        elif not is_fallback_mode and not wt and not mt:
                            heading_to_stamp = f"Page {idx}"
                            is_synthetic_page_heading = True

                        had_existing_heading = has_section_heading(m)
                        if had_existing_heading or (heading_to_stamp is not None and not is_synthetic_page_heading):
                            section_preserve_time = True

                        if heading_to_stamp is None or had_existing_heading:
                            if heading_to_stamp is None and (wt or mt):
                                log.debug(
                                    "Suppressed continuation heading on page %d "
                                    "(wt=%r, mt=%r, active_wt=%r, active_mt=%r)",
                                    idx,
                                    wt,
                                    mt,
                                    active_work_title_key,
                                    active_subtitle_key,
                                )
                            if keep_breaks:
                                m.insert(0, ET.Element("print", {"new-page": "yes"}))
                        else:
                            _mark_movement_start(m, heading_to_stamp, new_page=keep_breaks)
                            # Track page-start candidates from lead part (pi == 0) only.
                            if has_explicit_title:
                                page_start_candidates.append((counters[0] - 1, prev_page_ended_final))
                if idx > 1 and mi == 0:
                    page_start_preserve_time[pi][counters[pi] - 1] = section_preserve_time
                base_parts[pi].append(m)

        if section_target > 0:
            ref_pi = max(
                range(len(section_parts)),
                key=lambda i: len(section_parts[i].findall("measure")),
            )
            section_ts_timeline: list[tuple[str, str]] = []
            ref_ts = prev_active_times[ref_pi]
            for rm in section_parts[ref_pi].findall("measure"):
                for t in rm.findall("./attributes/time"):
                    b_txt = (t.findtext("beats") or "").strip()
                    bt_txt = (t.findtext("beat-type") or "").strip()
                    if b_txt.isdigit() and bt_txt.isdigit() and int(b_txt) > 0 and int(bt_txt) > 0:
                        ref_ts = (b_txt, bt_txt)
                section_ts_timeline.append(ref_ts)

            for pi in range(n_base):
                if sec_counts[pi] >= section_target:
                    continue
                missing_bars = section_target - sec_counts[pi]
                for sec_mi in range(sec_counts[pi], section_target):
                    target_ts = section_ts_timeline[sec_mi]
                    counters[pi] += 1
                    emit_ts = target_ts if (counters[pi] == 1 or target_ts != active_times[pi]) else None
                    emit_div = active_divs[pi] if counters[pi] == 1 else None
                    b_str, bt_str = target_ts
                    expected_dur = max(
                        1, int(round(active_divs[pi] * int(b_str) * 4 / max(1, int(bt_str))))
                    )
                    base_parts[pi].append(
                        _make_whole_rest_measure(
                            str(counters[pi]),
                            expected_dur,
                            staves=part_staves[pi],
                            divisions=emit_div,
                            time_sig=emit_ts,
                        )
                    )
                    active_times[pi] = target_ts
                log.warning(
                    "Section %d (%s): part %s had %d/%d measure(s) — padded %d whole-rest measure(s)",
                    idx,
                    mtitle,
                    base_parts[pi].get("id", f"P{pi + 1}"),
                    sec_counts[pi],
                    section_target,
                    missing_bars,
                )

        prev_page_ended_final = _ends_with_final_barline(parts[0] if parts else None)
        log.info("Merged section %d: %s (%d measures)", idx, mtitle, section_target)

    has_midpage_sections = bool(section_start_indices)
    for m_idx, prev_final in page_start_candidates:
        if has_midpage_sections or prev_final:
            section_start_indices.add(m_idx)

    reconcile_part_measure_counts(merged)
    ensure_complete_measures(merged)
    reconcile_standard_time_signatures(merged)

    score_parts_by_id = {
        sp.get("id", ""): sp for sp in merged.findall("./part-list/score-part")
    }
    all_score_parts = merged.findall("./part-list/score-part")
    use_override = options is not None and options.instrument_name.lower() != "auto"
    for pi, part in enumerate(base_parts):
        sp = score_parts_by_id.get(part.get("id", ""))
        if sp is None and pi < len(all_score_parts):
            sp = all_score_parts[pi]
        inst_label = (
            options.instrument_name.strip()
            if (use_override and options is not None)
            else ((sp.findtext("part-name") or "").strip() if sp is not None else "")
        )
        if not inst_label:
            inst_label = "Piano"
        if is_unpitched_percussion_label(inst_label):
            continue
        resolved = resolve_instrument(inst_label, clef=extract_part_initial_clef(part))
        if resolved.is_unpitched:
            continue
        prof = InstrumentPlaybackProfile.from_resolved(resolved)
        if use_override:
            reconcile_part_octave_clefs_and_profile(part, prof)
        else:
            sync_part_transpose(part, prof)

    dedup_removed = 0
    for pi, part in enumerate(base_parts):
        page_starts = page_start_preserve_time[pi]
        if not page_starts:
            continue
        attr_state = new_boundary_attr_state()
        for mi, measure in enumerate(part.findall("measure")):
            dedup_removed += dedup_boundary_attributes(
                measure,
                is_later_page_start=(mi in page_starts),
                state=attr_state,
                preserve_time=page_starts.get(mi, False),
            )
    if dedup_removed:
        log.info(
            "Deduplicated %d redundant continuation-page attribute(s) across merged score",
            dedup_removed,
        )

    apply_score_options(merged, options, preserve_break_indices=section_start_indices)
    if options is None:
        strip_layout_breaks(merged, preserve_measure_indices=section_start_indices)
    if effective_title is not None:
        finalize_header_credits(merged)
    return merged


def merge_files(
    files: Sequence[Path],
    out: Path,
    title: str | None = None,
    options: ConversionOptions | None = None,
    *,
    sort_files: bool = True,
    fallback_title: str | None = None,
) -> Path:
    file_list = sorted(Path(f) for f in files) if sort_files else [Path(f) for f in files]
    log.info("Merging %d file(s) into %s (sort_files=%s)", len(file_list), out, sort_files)
    return write_musicxml(
        merge_scores([read_score(f) for f in file_list], title, options=options, fallback_title=fallback_title),
        out,
    )
