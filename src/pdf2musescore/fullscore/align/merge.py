"""Conductor metadata application, invariant verification, and multi-page merging."""

from __future__ import annotations

import copy
import logging
import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from musicxml_instruments import InstrumentFamily, resolve_instrument

from ...musicxml import (
    MergeError,
    add_courtesy_accidentals,
    apply_work_title,
    finalize_header_credits,
    normalize_unpitched_percussion_part,
    read_score,
    reconcile_part_octave_clefs_and_profile,
    set_score_part_instrument,
    strip_layout_breaks,
    write_musicxml,
)
from ...options import ConversionOptions
from ...rehearsal import PositionedRehearsal, map_range_rehearsal_marks_to_measures
from ...sections import insert_score_header_child
from ...tempo import PositionedTempo, TempoTracker, map_range_tempos_to_measures
from ..instruments import InstrumentLabel, InstrumentPlaybackProfile, is_percussion_instrument
from .key_harmony import (
    _extract_initial_clef,
    detect_score_transposition_mode,
    harmonize_page_key_signatures,
)
from .page_align import align_page_score
from .rhythm_repair import _is_rest_only_measure
from .sidecar import PageSidecar, read_page_sidecar
from .staff_reconcile import (
    compute_conductor_scaling,
    dedup_boundary_attributes,
    new_boundary_attr_state,
    reconcile_pages_to_master,
)

log = logging.getLogger(__name__)


def _insert_transpose_element(attrs: ET.Element, profile: InstrumentPlaybackProfile) -> None:
    """Insert a valid MusicXML 4.0 ``<transpose>`` element inside ``<attributes>``."""
    for old_tr in list(attrs.findall("transpose")):
        attrs.remove(old_tr)

    tr_el = ET.Element("transpose")
    ET.SubElement(tr_el, "diatonic").text = str(profile.diatonic)
    ET.SubElement(tr_el, "chromatic").text = str(profile.chromatic)
    if profile.octave_change != 0:
        ET.SubElement(tr_el, "octave-change").text = str(profile.octave_change)

    insert_idx = len(attrs)
    for idx, child in enumerate(list(attrs)):
        if child.tag in ("directive", "measure-style"):
            insert_idx = idx
            break
    attrs.insert(insert_idx, tr_el)


def _validate_transpose_element(tr: ET.Element, part_id: str) -> None:
    chrom_txt = (tr.findtext("chromatic") or "").strip()
    try:
        chrom_val = int(chrom_txt)
    except ValueError as exc:
        raise MergeError(f"Part {part_id} <transpose> has invalid/missing <chromatic>: {chrom_txt!r}") from exc
    if not (-24 <= chrom_val <= 24):
        raise MergeError(f"Part {part_id} <transpose> chromatic {chrom_val} out of range [-24, 24]")

    diat_el = tr.find("diatonic")
    if diat_el is not None:
        diat_txt = (diat_el.text or "").strip()
        try:
            diat_val = int(diat_txt)
        except ValueError as exc:
            raise MergeError(f"Part {part_id} <transpose> has invalid <diatonic>: {diat_txt!r}") from exc
        if not (-14 <= diat_val <= 14):
            raise MergeError(f"Part {part_id} <transpose> diatonic {diat_val} out of range [-14, 14]")

    oct_el = tr.find("octave-change")
    if oct_el is not None:
        oct_txt = (oct_el.text or "").strip()
        try:
            oct_val = int(oct_txt)
        except ValueError as exc:
            raise MergeError(f"Part {part_id} <transpose> has invalid <octave-change>: {oct_txt!r}") from exc
        if not (-3 <= oct_val <= 3):
            raise MergeError(f"Part {part_id} <transpose> octave-change {oct_val} out of range [-3, 3]")


_CONTRABASS_TERM_RE = re.compile(
    r"\b(?:contrabass(?:es)?|contrabbass[oi]|kontrabass[eä]?|contrebass(?:es)?|cb)\b",
    re.IGNORECASE,
)


def _resolve_section_string_flags(
    labels: Sequence[InstrumentLabel],
    part_count: int,
) -> list[bool]:
    """Return per-part ``section_strings`` flags when the full score contains an orchestral string section."""
    names = [
        labels[i].full_name if i < len(labels) else f"Part {i + 1}"
        for i in range(part_count)
    ]
    resolved_base = [resolve_instrument(name, section_strings=False) for name in names]
    bowed_count = sum(1 for r in resolved_base if r.spec.family == InstrumentFamily.BOWED_STRING)
    has_upper_or_inner = any(
        r.spec.key in ("violin", "viola", "violoncello", "strings")
        for r in resolved_base
    )
    has_explicit_contrabass = any(
        r.spec.key == "contrabass" and bool(_CONTRABASS_TERM_RE.search(r.display_name))
        for r in resolved_base
    )
    score_has_section = has_upper_or_inner or bowed_count >= 2 or has_explicit_contrabass
    return [(score_has_section or r.is_section) and not r.is_solo for r in resolved_base]


def apply_conductor_metadata(
    root: ET.Element,
    title: str | None,
    labels: Sequence[InstrumentLabel],
    *,
    keep_line_breaks: bool = False,
    is_transposed_score: bool | None = None,
    fallback_title: str | None = None,
) -> ET.Element:
    """Apply conductor score title, adaptive scaling, instrument names/sounds/transpositions, and MIDI channels."""
    part_names_lower = {
        (sp.findtext("part-name") or "").strip().lower()
        for sp in root.findall("./part-list/score-part")
        if (sp.findtext("part-name") or "").strip()
    }
    for lbl in labels:
        if lbl.full_name and lbl.full_name.strip():
            part_names_lower.add(lbl.full_name.strip().lower())
        if lbl.abbreviation and lbl.abbreviation.strip():
            part_names_lower.add(lbl.abbreviation.strip().lower())
    apply_work_title(
        root,
        title=title,
        fallback_title=fallback_title,
        part_names_lower=part_names_lower,
    )

    part_count = len(root.findall("part"))
    mm, page_h, page_w = compute_conductor_scaling(part_count)
    old_def = root.find("defaults")
    if old_def is not None:
        root.remove(old_def)
    defaults = ET.Element("defaults")
    scaling = ET.SubElement(defaults, "scaling")
    ET.SubElement(scaling, "millimeters").text = mm
    ET.SubElement(scaling, "tenths").text = "40"
    pl = ET.SubElement(defaults, "page-layout")
    ET.SubElement(pl, "page-height").text = page_h
    ET.SubElement(pl, "page-width").text = page_w
    pm = ET.SubElement(pl, "page-margins", type="both")
    ET.SubElement(pm, "left-margin").text = "140"
    ET.SubElement(pm, "right-margin").text = "120"
    ET.SubElement(pm, "top-margin").text = "120"
    ET.SubElement(pm, "bottom-margin").text = "120"

    insert_score_header_child(root, defaults)
    finalize_header_credits(root)

    if not keep_line_breaks:
        strip_layout_breaks(root)

    # Clear any stray raw <transpose> elements before emitting canonical Measure-1 transpositions
    removed_transpose = 0
    for parent in root.iter():
        for tr in list(parent.findall("transpose")):
            parent.remove(tr)
            removed_transpose += 1
    if removed_transpose:
        log.debug("Cleared %d raw <transpose> element(s) prior to canonical emission", removed_transpose)

    if is_transposed_score is None:
        is_transposed_score, _ = detect_score_transposition_mode([root], labels)

    parts_by_id = {p.get("id", ""): p for p in root.findall("part")}
    all_parts = root.findall("part")
    score_parts = root.findall("./part-list/score-part")
    section_flags = _resolve_section_string_flags(labels, len(score_parts))
    pitched_i = 0
    transposing_parts = 0

    for idx, sp in enumerate(score_parts):
        part_id = sp.get("id", f"P{idx + 1}")
        part_el = parts_by_id.get(part_id)
        if part_el is None and idx < len(all_parts):
            part_el = all_parts[idx]
        if idx < len(labels):
            inst_name, inst_abbr = labels[idx].full_name, labels[idx].abbreviation
        else:
            inst_name, inst_abbr = f"Part {idx + 1}", f"P{idx + 1}"

        initial_clef = _extract_initial_clef(part_el) if part_el is not None else None
        profile, is_perc = set_score_part_instrument(
            sp,
            inst_name,
            abbreviation=inst_abbr,
            clef=initial_clef,
            pitched_channel_index=pitched_i,
            section_strings=section_flags[idx],
        )
        if is_perc and part_el is not None:
            normalize_unpitched_percussion_part(sp, part_el, inst_name)
        if not is_perc:
            pitched_i += 1
            if part_el is not None:
                profile = reconcile_part_octave_clefs_and_profile(part_el, profile)

        should_transpose = (is_transposed_score and profile.is_transposing) or (
            not is_transposed_score and profile.fifths_shift == 0 and profile.octave_change != 0
        )
        if should_transpose and part_el is not None:
            m1 = part_el.find("measure")
            if m1 is not None:
                attrs = m1.find("attributes")
                if attrs is None:
                    attrs = ET.Element("attributes")
                    m1.insert(0, attrs)
                _insert_transpose_element(attrs, profile)
                transposing_parts += 1
                log.debug(
                    "Set playback transpose for %s (%s): diatonic=%d chromatic=%d octave=%d sound=%s",
                    part_id,
                    inst_name,
                    profile.diatonic,
                    profile.chromatic,
                    profile.octave_change,
                    profile.sound_id,
                )

    log.info(
        "Applied conductor metadata (%d parts, scaling=%smm, page=%sx%s, transposed_score=%s, transposing_parts=%d)",
        part_count,
        mm,
        page_w,
        page_h,
        is_transposed_score,
        transposing_parts,
    )
    return root


def verify_fullscore_invariants(root: ET.Element) -> dict[str, int]:
    """Verify all 6 MusicXML full-score invariants; raise MergeError on any violation."""
    parts = root.findall("part")
    score_parts = root.findall("./part-list/score-part")
    if not parts:
        raise MergeError("Full score has no <part> elements")
    if len(score_parts) != len(parts):
        raise MergeError(f"part-list count {len(score_parts)} != part count {len(parts)}")

    mcounts = {len(p.findall("measure")) for p in parts}
    if len(mcounts) != 1:
        raise MergeError(f"Inconsistent part measure counts: {sorted(mcounts)}")
    total_m = next(iter(mcounts))
    if total_m <= 0:
        raise MergeError("Full score parts contain 0 measures")

    for p in parts:
        for m in p.findall("measure"):
            times = m.findall("./attributes/time")
            if len(times) > 1:
                raise MergeError(
                    f"Measure {m.get('number')} in {p.get('id')} has {len(times)} <time> elements"
                )

    for mi in range(total_m):
        declared: list[tuple[str, str]] = []
        for p in parts:
            t_el = p.findall("measure")[mi].find("./attributes/time")
            if t_el is not None:
                declared.append(
                    ((t_el.findtext("beats") or "").strip(), (t_el.findtext("beat-type") or "").strip())
                )
        if mi == 0 and len(declared) != len(parts):
            raise MergeError(f"Measure 1: missing time signature on some parts ({len(declared)}/{len(parts)})")
        if len(declared) not in (0, len(parts)):
            raise MergeError(
                f"Measure {mi + 1}: partial time signature across parts ({len(declared)}/{len(parts)}): {Counter(declared)}"
            )
        if len(set(declared)) > 1:
            raise MergeError(f"Measure {mi + 1}: conflicting time signatures: {Counter(declared)}")

    allowed_transpose_ids: set[int] = set()
    transposing_parts = 0
    for p in parts:
        m1_transposes: list[ET.Element] = []
        for m1 in p.findall("./measure[@number='1']"):
            m1_transposes.extend(m1.findall("./attributes/transpose"))
        if len(m1_transposes) > 1:
            raise MergeError(f"Part {p.get('id')} has {len(m1_transposes)} <transpose> elements in Measure 1")
        for tr in m1_transposes:
            allowed_transpose_ids.add(id(tr))
            transposing_parts += 1
            _validate_transpose_element(tr, p.get("id") or "?")

    for tr in root.findall(".//transpose"):
        if id(tr) not in allowed_transpose_ids:
            raise MergeError("Unexpected <transpose> element outside Measure 1 attributes")

    for ch_el in root.findall(".//midi-channel"):
        txt = (ch_el.text or "").strip()
        try:
            ch_val = int(txt)
        except ValueError as exc:
            raise MergeError(f"Invalid non-integer MIDI channel {txt!r}") from exc
        if not (1 <= ch_val <= 16):
            raise MergeError(f"Out-of-range MIDI channel {ch_val} (must be 1..16)")

    note_counts = [sum(1 for n in p.findall(".//note") if n.find("rest") is None) for p in parts]
    summary = {
        "parts": len(parts),
        "measures": total_m,
        "non_empty_parts": sum(1 for c in note_counts if c > 0),
        "total_notes": sum(note_counts),
        "transposing_parts": transposing_parts,
    }
    log.info(
        "Verified all 6 full-score XML invariants (%d parts x %d measures, %d notes across %d non-empty parts, %d transposing)",
        summary["parts"],
        summary["measures"],
        summary["total_notes"],
        summary["non_empty_parts"],
        summary["transposing_parts"],
    )
    return summary


def merge_fullscore_pages(
    pages: Sequence[tuple[int, ET.Element, PageSidecar | None]],
    title: str | None = None,
    *,
    keep_line_breaks: bool = False,
    fallback_title: str | None = None,
) -> ET.Element:
    """Align per page, reconcile varying staff counts, merge sequentially, and verify invariants."""
    if not pages:
        raise MergeError("No full-score pages to merge")

    aligned_pages: list[tuple[int, ET.Element, PageSidecar | None]] = []
    inherited_ts: tuple[str, str] | None = None
    for pno, root, sidecar in pages:
        aligned_root, ending_ts = align_page_score(copy.deepcopy(root), pno, inherited_time_sig=inherited_ts)
        inherited_ts = ending_ts
        aligned_pages.append((pno, aligned_root, sidecar))

    reconciled_roots, labels = reconcile_pages_to_master(aligned_pages)
    is_transposed_score, _ = detect_score_transposition_mode(reconciled_roots, labels)

    page_nums = [pno for pno, _root, _sc in aligned_pages]
    harmonized_parts = 0
    for pno, rec_root in zip(page_nums, reconciled_roots, strict=False):
        harmonized_parts += harmonize_page_key_signatures(
            rec_root,
            labels,
            is_transposed_score=is_transposed_score,
            page_num=pno,
        )
    if harmonized_parts:
        log.info("Harmonized %d OMR key-signature outlier part(s) across full score", harmonized_parts)

    merged = copy.deepcopy(reconciled_roots[0])
    base_parts = merged.findall("part")
    for p in base_parts:
        for m in list(p.findall("measure")):
            p.remove(m)

    counters = [0] * len(base_parts)
    part_states = [new_boundary_attr_state() for _ in base_parts]
    dedup_removed = 0
    suppressed_rest_clefs = 0
    page_start_measures: list[
        tuple[int, int, tuple[PositionedTempo, ...], tuple[PositionedRehearsal, ...], tuple[int, ...]]
    ] = []
    for page_idx, (root, (_pno, _aroot, sc)) in enumerate(zip(reconciled_roots, aligned_pages, strict=False), start=1):
        start_idx = counters[0]
        parts = root.findall("part")
        page_m_count = len(parts[0].findall("measure")) if parts else 0
        page_start_measures.append(
            (
                start_idx,
                page_m_count,
                sc.effective_tempos() if sc is not None else (),
                sc.rehearsal_marks if sc is not None else (),
                sc.barline_xs if sc is not None else (),
            )
        )
        for pi, part in enumerate(parts):
            part_measures = part.findall("measure")
            is_perc_part = pi < len(labels) and is_percussion_instrument(labels[pi].full_name)
            suppress_rest_clef = (
                page_idx > 1
                and not is_perc_part
                and bool(part_states[pi]["clefs"])
                and bool(part_measures)
                and all(_is_rest_only_measure(pm) for pm in part_measures)
            )
            for mi, m in enumerate(part_measures):
                mc = copy.deepcopy(m)
                if suppress_rest_clef:
                    for attrs in list(mc.findall("attributes")):
                        for old_c in list(attrs.findall("clef")):
                            attrs.remove(old_c)
                            suppressed_rest_clefs += 1
                        if len(attrs) == 0:
                            mc.remove(attrs)
                dedup_removed += dedup_boundary_attributes(
                    mc,
                    is_later_page_start=(page_idx > 1 and mi == 0),
                    state=part_states[pi],
                )
                counters[pi] += 1
                mc.set("number", str(counters[pi]))
                base_parts[pi].append(mc)

    if suppressed_rest_clefs:
        log.info("Suppressed %d spurious clef change(s) on all-rest pitched pages", suppressed_rest_clefs)
    log.info("Deduplicated %d redundant page-boundary attributes (divisions/key/time/clef)", dedup_removed)
    apply_conductor_metadata(
        merged,
        title,
        labels,
        keep_line_breaks=keep_line_breaks,
        is_transposed_score=is_transposed_score,
        fallback_title=fallback_title,
    )
    add_courtesy_accidentals(merged)
    tempo_tracker = TempoTracker()
    for start_idx, page_m_count, p_tempos, p_marks, p_barline_xs in page_start_measures:
        if p_tempos:
            map_range_tempos_to_measures(
                merged,
                p_tempos,
                start_index=start_idx,
                measure_count=page_m_count,
                barline_xs=p_barline_xs,
                tracker=tempo_tracker,
            )
        if p_marks:
            map_range_rehearsal_marks_to_measures(
                merged,
                p_marks,
                start_index=start_idx,
                measure_count=page_m_count,
                barline_xs=p_barline_xs,
            )
    verify_fullscore_invariants(merged)
    return merged


def merge_fullscore_files(
    files: Sequence[Path],
    out: Path,
    title: str | None = None,
    options: ConversionOptions | None = None,
    *,
    fallback_title: str | None = None,
) -> Path:
    """Read per-page MusicXML + sidecar files, merge in Full Score Mode, and write ``out``."""
    ordered_files = sorted(Path(f) for f in files)
    if not ordered_files:
        raise MergeError("No full-score MusicXML files to merge")

    pages: list[tuple[int, ET.Element, PageSidecar | None]] = []
    for idx, xml_path in enumerate(ordered_files, start=1):
        root = read_score(xml_path)
        sidecar = read_page_sidecar(xml_path)
        pno = sidecar.page_number if sidecar is not None else idx
        pages.append((pno, root, sidecar))

    keep_breaks = bool(options.keep_line_breaks) if options is not None else False
    explicit_title = title if (title and title.strip()) else None
    effective_fallback = (
        None
        if explicit_title is not None
        else (fallback_title if fallback_title is not None else Path(out).stem)
    )
    merged = merge_fullscore_pages(
        pages,
        explicit_title,
        keep_line_breaks=keep_breaks,
        fallback_title=effective_fallback,
    )
    return write_musicxml(merged, Path(out))
