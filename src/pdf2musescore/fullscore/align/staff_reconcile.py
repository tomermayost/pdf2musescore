"""Variable-staff monotonic DP matching, reconciliation, boundary dedup, and scaling."""

from __future__ import annotations

import copy
import logging
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, replace
from typing import Optional, Sequence

from ...musicxml import MergeError
from ..instruments import InstrumentLabel, consolidate_page_labels, looks_low_quality_label
from .rhythm_repair import _extract_last_time, _replace_measure_notes_with_rest
from .sidecar import PageSidecar

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StaffMatchSpec:
    """Signature of one part/staff used for cross-page monotonic alignment."""

    label: InstrumentLabel
    clef: Optional[tuple[str, str]]
    fifths: Optional[str]
    y_norm: float
    pitched_notes: int = 0


def _extract_part_signature(part: ET.Element) -> tuple[Optional[tuple[str, str]], Optional[str], int]:
    clef: Optional[tuple[str, str]] = None
    fifths: Optional[str] = None
    for attr in part.findall("./measure/attributes"):
        if clef is None:
            for c_el in attr.findall("clef"):
                if c_el.get("number") in (None, "1"):
                    sign = (c_el.findtext("sign") or "").strip()
                    line = (c_el.findtext("line") or "").strip()
                    if sign and line:
                        clef = (sign, line)
                        break
        if fifths is None:
            k_el = attr.find("key/fifths")
            if k_el is not None and k_el.text is not None and k_el.text.strip():
                fifths = k_el.text.strip()
        if clef is not None and fifths is not None:
            break
    pitched = sum(1 for n in part.findall(".//note") if n.find("rest") is None)
    return clef, fifths, pitched


def _label_tokens(label: InstrumentLabel) -> set[str]:
    text = f"{label.full_name} {label.abbreviation}".lower()
    return {tok for tok in re.findall(r"[a-z0-9]+", text) if len(tok) >= 2}


def _name_similarity(a: InstrumentLabel, b: InstrumentLabel) -> float:
    if a.is_fallback or b.is_fallback:
        return 0.0
    ta = _label_tokens(a)
    tb = _label_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def _pair_alignment_score(item: StaffMatchSpec, master: StaffMatchSpec) -> float:
    score = 1.0 - abs(item.y_norm - master.y_norm)
    sim = _name_similarity(item.label, master.label)
    if not item.label.is_fallback and not master.label.is_fallback:
        score += 4.0 * sim
    if item.clef is not None and master.clef is not None:
        score += 1.2 if item.clef == master.clef else -0.8
    if item.fifths is not None and master.fifths is not None and item.fifths == master.fifths:
        score += 0.6
    return score


def match_staves_monotonic_dp(
    page_items: Sequence[StaffMatchSpec],
    master_specs: Sequence[StaffMatchSpec],
) -> list[int]:
    """Map ``K <= M`` page staves to strictly increasing master indices ``0..M-1``."""
    k = len(page_items)
    m = len(master_specs)
    if k == 0:
        return []
    if k > m:
        raise ValueError(f"Cannot monotonically map {k} items into {m} master slots")
    if k == m:
        return list(range(m))

    neg_inf = float("-inf")
    dp = [[neg_inf] * m for _ in range(k)]
    parent = [[-1] * m for _ in range(k)]

    for i in range(m - k + 1):
        dp[0][i] = _pair_alignment_score(page_items[0], master_specs[i])

    for j in range(1, k):
        best_prev_val = neg_inf
        best_prev_idx = -1
        for i in range(j, m - (k - 1 - j)):
            if dp[j - 1][i - 1] > best_prev_val:
                best_prev_val = dp[j - 1][i - 1]
                best_prev_idx = i - 1
            if best_prev_idx >= 0:
                dp[j][i] = best_prev_val + _pair_alignment_score(page_items[j], master_specs[i])
                parent[j][i] = best_prev_idx

    last_idx = max(range(k - 1, m), key=lambda i: dp[k - 1][i])
    mapping = [0] * k
    cur = last_idx
    for j in range(k - 1, -1, -1):
        mapping[j] = cur
        cur = parent[j][cur]
    return mapping


def _build_specs_for_page(
    root: ET.Element,
    sidecar: Optional[PageSidecar],
) -> list[StaffMatchSpec]:
    parts = root.findall("part")
    n = len(parts)
    specs: list[StaffMatchSpec] = []
    for idx, part in enumerate(parts):
        clef, fifths, pitched = _extract_part_signature(part)
        if sidecar is not None and idx < len(sidecar.labels):
            lbl = sidecar.labels[idx]
        else:
            lbl = InstrumentLabel(full_name=f"Part {idx + 1}", abbreviation=f"P{idx + 1}", is_fallback=True)
        if sidecar is not None and idx < len(sidecar.staff_y_norms):
            y_norm = sidecar.staff_y_norms[idx]
        else:
            y_norm = 0.5 if n <= 1 else idx / float(n - 1)
        specs.append(StaffMatchSpec(label=lbl, clef=clef, fifths=fifths, y_norm=y_norm, pitched_notes=pitched))
    return specs


def _build_rest_part_for_page(
    part_id: str,
    master_spec: StaffMatchSpec,
    reference_part: ET.Element,
) -> ET.Element:
    """Create a full-measure rest <part> matching the measure count & time signatures of ``reference_part``."""
    part = ET.Element("part", id=part_id)
    ref_measures = reference_part.findall("measure")
    active_ts = ("4", "4")
    for mi, ref_m in enumerate(ref_measures):
        ts = _extract_last_time(ref_m)
        if ts is not None:
            active_ts = ts
        b, bt = active_ts
        m_el = ET.SubElement(part, "measure", number=str(mi + 1))
        if mi == 0 or ts is not None:
            attrs = ET.SubElement(m_el, "attributes")
            if mi == 0:
                ET.SubElement(attrs, "divisions").text = "1"
                if master_spec.fifths is not None:
                    key_el = ET.SubElement(attrs, "key")
                    ET.SubElement(key_el, "fifths").text = master_spec.fifths
                if master_spec.clef is not None:
                    c_el = ET.SubElement(attrs, "clef", number="1")
                    ET.SubElement(c_el, "sign").text = master_spec.clef[0]
                    ET.SubElement(c_el, "line").text = master_spec.clef[1]
            if ts is not None:
                t_el = ET.SubElement(attrs, "time")
                ET.SubElement(t_el, "beats").text = b
                ET.SubElement(t_el, "beat-type").text = bt
        for bl in ref_m.findall("barline"):
            if (bl.get("location") or "right").strip().lower() == "left":
                m_el.append(copy.deepcopy(bl))
        expected_dur = max(1, int(round(1 * int(b) * 4 / max(1, int(bt)))))
        _replace_measure_notes_with_rest(m_el, expected_dur)
        for bl in ref_m.findall("barline"):
            if (bl.get("location") or "right").strip().lower() != "left":
                m_el.append(copy.deepcopy(bl))
    return part


def _rebuilt_score_with_parts(
    template_root: ET.Element,
    master_score_parts: Sequence[ET.Element],
    ordered_parts: Sequence[ET.Element],
) -> ET.Element:
    out = copy.deepcopy(template_root)
    pl = out.find("part-list")
    if pl is None:
        pl = ET.Element("part-list")
        out.insert(0, pl)
    for child in list(pl):
        pl.remove(child)
    for idx, sp in enumerate(master_score_parts, start=1):
        spc = copy.deepcopy(sp)
        spc.set("id", f"P{idx}")
        si = spc.find("score-instrument")
        if si is not None:
            si.set("id", f"P{idx}-I1")
        mi = spc.find("midi-instrument")
        if mi is not None:
            mi.set("id", f"P{idx}-I1")
        pl.append(spc)

    for old_p in list(out.findall("part")):
        out.remove(old_p)
    for idx, p in enumerate(ordered_parts, start=1):
        pc = copy.deepcopy(p)
        pc.set("id", f"P{idx}")
        out.append(pc)
    return out


def reconcile_pages_to_master(
    aligned_pages: Sequence[tuple[int, ET.Element, Optional[PageSidecar]]],
) -> tuple[list[ET.Element], list[InstrumentLabel]]:
    """Reconcile pages with possibly differing staff counts onto a single canonical instrument roster."""
    if not aligned_pages:
        raise MergeError("No full-score pages to reconcile")

    counts = [len(root.findall("part")) for _pno, root, _sc in aligned_pages]
    if any(c == 0 for c in counts):
        raise MergeError("One or more full-score pages have 0 parts")

    # Drop obvious empty stray detections on outlier pages when a smaller valid roster matches cleanly
    count_freq = Counter(counts)
    consensus_count = max(
        count_freq.keys(),
        key=lambda c: (count_freq[c], -c),
    )
    consensus_pages = count_freq[consensus_count]
    cleaned_pages: list[tuple[int, ET.Element, Optional[PageSidecar]]] = list(aligned_pages)

    if len(set(counts)) > 1 and (consensus_pages >= 2 or any(c < max(counts) for c in counts)):
        # Use the most common count (or largest count <= consensus with valid labels) as reference
        ref_count = consensus_count if consensus_pages >= 2 else max(
            c for c in counts if c < max(counts)
        )
        ref_idx = counts.index(ref_count)
        ref_specs = _build_specs_for_page(cleaned_pages[ref_idx][1], cleaned_pages[ref_idx][2])
        for pidx, (pno, root, sc) in enumerate(list(cleaned_pages)):
            if len(root.findall("part")) <= ref_count:
                continue
            specs = _build_specs_for_page(root, sc)
            # Match ref_count reference staves into this larger page's staves
            kept_indices = set(match_staves_monotonic_dp(ref_specs, specs))
            extra_indices = [i for i in range(len(specs)) if i not in kept_indices]
            all_extra_stray = all(
                specs[i].pitched_notes == 0 and (specs[i].label.is_fallback or looks_low_quality_label(specs[i].label.full_name))
                for i in extra_indices
            )
            if all_extra_stray:
                new_root = copy.deepcopy(root)
                all_parts = new_root.findall("part")
                all_sps = new_root.findall("./part-list/score-part")
                pl = new_root.find("part-list")
                for ei in sorted(extra_indices, reverse=True):
                    new_root.remove(all_parts[ei])
                    if pl is not None and ei < len(all_sps):
                        pl.remove(all_sps[ei])
                new_sc = None
                if sc is not None:
                    new_sc = replace(
                        sc,
                        staff_count=ref_count,
                        staff_cys=[sc.staff_cys[i] for i in sorted(kept_indices) if i < len(sc.staff_cys)],
                        staff_y_norms=[sc.staff_y_norms[i] for i in sorted(kept_indices) if i < len(sc.staff_y_norms)],
                        labels=[sc.labels[i] for i in sorted(kept_indices) if i < len(sc.labels)],
                    )
                cleaned_pages[pidx] = (pno, new_root, new_sc)
                log.info(
                    "Page %d: dropped %d empty/unlabeled stray staff detection(s) %s to match %d-part score",
                    pno,
                    len(extra_indices),
                    extra_indices,
                    ref_count,
                )

    updated_counts = [len(root.findall("part")) for _pno, root, _sc in cleaned_pages]
    max_count = max(updated_counts)

    # Pick richest master page among those with max_count
    max_indices = [i for i, c in enumerate(updated_counts) if c == max_count]
    master_idx = max(
        max_indices,
        key=lambda i: (
            sum(
                1
                for sp in _build_specs_for_page(cleaned_pages[i][1], cleaned_pages[i][2])
                if not sp.label.is_fallback and not looks_low_quality_label(sp.label.full_name)
            ),
            -i,
        ),
    )

    label_pages = [
        _build_specs_for_page(cleaned_pages[i][1], cleaned_pages[i][2])
        for i in max_indices
    ]
    consolidated_labels = consolidate_page_labels([[s.label for s in lp] for lp in label_pages])

    master_root = cleaned_pages[master_idx][1]
    master_raw_specs = _build_specs_for_page(master_root, cleaned_pages[master_idx][2])
    master_specs = [
        StaffMatchSpec(
            label=consolidated_labels[i] if i < len(consolidated_labels) else master_raw_specs[i].label,
            clef=master_raw_specs[i].clef,
            fifths=master_raw_specs[i].fifths,
            y_norm=master_raw_specs[i].y_norm,
            pitched_notes=master_raw_specs[i].pitched_notes,
        )
        for i in range(max_count)
    ]
    master_score_parts = master_root.findall("./part-list/score-part")
    if len(master_score_parts) < max_count:
        master_score_parts = [ET.Element("score-part", id=f"P{i + 1}") for i in range(max_count)]

    reconciled: list[ET.Element] = []
    for pno, root, sc in cleaned_pages:
        parts = root.findall("part")
        if len(parts) == max_count:
            reconciled.append(_rebuilt_score_with_parts(master_root, master_score_parts, parts))
            continue

        page_specs = _build_specs_for_page(root, sc)
        mapped_slots = match_staves_monotonic_dp(page_specs, master_specs)
        slot_to_part = {slot: parts[j] for j, slot in enumerate(mapped_slots)}
        ref_part = parts[0]

        ordered_parts: list[ET.Element] = []
        missing_names: list[str] = []
        for slot in range(max_count):
            if slot in slot_to_part:
                ordered_parts.append(slot_to_part[slot])
            else:
                missing_names.append(master_specs[slot].label.full_name)
                ordered_parts.append(_build_rest_part_for_page(f"P{slot + 1}", master_specs[slot], ref_part))

        log.info(
            "Page %d reconciled %d -> %d parts via monotonic DP (rest-filled %d missing/hidden: %s)",
            pno,
            len(parts),
            max_count,
            len(missing_names),
            ", ".join(missing_names),
        )
        reconciled.append(_rebuilt_score_with_parts(master_root, master_score_parts, ordered_parts))

    return reconciled, consolidated_labels


def dedup_boundary_attributes(
    measure: ET.Element,
    is_later_page_start: bool,
    state: dict[str, object],
) -> int:
    """Remove redundant divisions/key/time/clef on page boundaries while preserving genuine changes."""
    removed = 0
    for attrs in list(measure.findall("attributes")):
        if is_later_page_start:
            div_el = attrs.find("divisions")
            if div_el is not None and div_el.text and div_el.text.strip() == state["divisions"]:
                attrs.remove(div_el)
                removed += 1

            for key_el in list(attrs.findall("key")):
                fifths = key_el.findtext("fifths")
                if fifths is not None and fifths.strip() == state["fifths"]:
                    attrs.remove(key_el)
                    removed += 1

            for time_el in list(attrs.findall("time")):
                pair = (
                    (time_el.findtext("beats") or "").strip(),
                    (time_el.findtext("beat-type") or "").strip(),
                )
                if pair == state["time"]:
                    attrs.remove(time_el)
                    removed += 1

            for clef_el in list(attrs.findall("clef")):
                if clef_el.get("number") in (None, "1"):
                    cpair = (
                        (clef_el.findtext("sign") or "").strip(),
                        (clef_el.findtext("line") or "").strip(),
                    )
                    if cpair == state["clef"]:
                        attrs.remove(clef_el)
                        removed += 1

        if len(attrs) == 0:
            measure.remove(attrs)
            continue

        div_el = attrs.find("divisions")
        if div_el is not None and div_el.text:
            state["divisions"] = div_el.text.strip()
        key_el = attrs.find("key")
        if key_el is not None and key_el.findtext("fifths") is not None:
            state["fifths"] = key_el.findtext("fifths").strip()
        time_el = attrs.find("time")
        if time_el is not None:
            b = (time_el.findtext("beats") or "").strip()
            bt = (time_el.findtext("beat-type") or "").strip()
            if b and bt:
                state["time"] = (b, bt)
        for clef_el in attrs.findall("clef"):
            if clef_el.get("number") in (None, "1"):
                s = (clef_el.findtext("sign") or "").strip()
                ln = (clef_el.findtext("line") or "").strip()
                if s and ln:
                    state["clef"] = (s, ln)
    return removed


def compute_conductor_scaling(part_count: int) -> tuple[str, str, str]:
    """Return adaptive ``(millimeters, page_height_tenths, page_width_tenths)`` for A4 full scores."""
    if part_count >= 24:
        return "3.4", "3494", "2470"
    if part_count >= 16:
        mm = 4.2
    elif part_count >= 8:
        mm = 5.2
    else:
        mm = 6.5
    return f"{mm:.1f}", str(round(297 * 40 / mm)), str(round(210 * 40 / mm))
