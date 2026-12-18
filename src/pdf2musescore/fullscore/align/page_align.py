"""Single-page barline harmonization and measure alignment."""

from __future__ import annotations

import logging
import math
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from typing import Optional, Sequence

from ...musicxml import repair_spurious_tuplets
from ...xml_common import SECTION_BAR_STYLES
from .rhythm_repair import (
    _extract_last_time,
    _fraction_to_time_sig,
    _is_rest_only_measure,
    _measure_quarter_duration,
    _normalize_overfull_measure,
    _remove_all_time_elements,
    _replace_measure_notes_with_rest,
    _set_single_time,
    _time_sig_quarters,
)

log = logging.getLogger(__name__)


_STRUCTURAL_RIGHT_STYLES = frozenset({"light-light", "heavy-heavy"})

_STRUCTURAL_BAR_STYLES = SECTION_BAR_STYLES | {"heavy-light"}


def _is_structural_barline(bl: ET.Element) -> bool:
    if bl.find("repeat") is not None or bl.find("ending") is not None:
        return True
    style = (bl.findtext("bar-style") or "").strip().lower()
    return style in _STRUCTURAL_BAR_STYLES


def _tally_column_barline_votes(
    part_ms: Sequence[list[ET.Element]],
    mi: int,
) -> tuple[int, int, Counter[str], Counter[tuple[str, str]], Counter[str]]:
    """Collect per-part consensus barline votes for measure index ``mi``."""
    fwd_votes = 0
    bwd_votes = 0
    ending_start_votes: Counter[str] = Counter()
    ending_stop_votes: Counter[tuple[str, str]] = Counter()
    right_style_votes: Counter[str] = Counter()

    for ms in part_ms:
        if mi >= len(ms):
            continue
        m = ms[mi]
        seen_fwd = False
        seen_bwd = False
        seen_starts: set[str] = set()
        seen_stops: set[tuple[str, str]] = set()
        seen_styles: set[str] = set()
        for bl in m.findall("barline"):
            loc = (bl.get("location") or "right").strip().lower()
            for rep in bl.findall("repeat"):
                rep_dir = (rep.get("direction") or "").strip().lower()
                if rep_dir == "forward":
                    seen_fwd = True
                elif rep_dir == "backward":
                    seen_bwd = True
            for end in bl.findall("ending"):
                etype = (end.get("type") or "").strip().lower()
                enum = (end.get("number") or "1").strip() or "1"
                if etype == "start":
                    seen_starts.add(enum)
                elif etype in ("stop", "discontinue"):
                    seen_stops.add((etype, enum))
            style = (bl.findtext("bar-style") or "").strip().lower()
            if loc != "left" and style in _STRUCTURAL_RIGHT_STYLES:
                seen_styles.add(style)

        if seen_fwd:
            fwd_votes += 1
        if seen_bwd:
            bwd_votes += 1
        for enum in seen_starts:
            ending_start_votes[enum] += 1
        for stop_pair in seen_stops:
            ending_stop_votes[stop_pair] += 1
        for style in seen_styles:
            right_style_votes[style] += 1

    return fwd_votes, bwd_votes, ending_start_votes, ending_stop_votes, right_style_votes


def _build_consensus_barline_specs(
    num_parts: int,
    quorum: int,
    fwd_votes: int,
    bwd_votes: int,
    ending_start_votes: Counter[str],
    ending_stop_votes: Counter[tuple[str, str]],
    right_style_votes: Counter[str],
) -> Optional[
    tuple[
        bool,
        bool,
        Optional[str],
        Optional[tuple[str, str]],
        Optional[str],
        Optional[tuple[Optional[str], Optional[str], Optional[str]]],
        Optional[tuple[Optional[str], Optional[tuple[str, str]], Optional[str]]],
    ]
]:
    """Compute consensus left/right barline specs, or ``None`` when no action is needed."""
    has_fwd = fwd_votes >= quorum
    has_bwd = bwd_votes >= quorum
    ending_start_num = None
    if ending_start_votes:
        top_num, top_cnt = ending_start_votes.most_common(1)[0]
        if top_cnt >= quorum:
            ending_start_num = top_num
    ending_stop_pair = None
    if ending_stop_votes:
        top_pair, top_cnt = ending_stop_votes.most_common(1)[0]
        if top_cnt >= quorum:
            ending_stop_pair = top_pair

    right_style: Optional[str] = None
    if has_bwd:
        right_style = "light-heavy"
    elif right_style_votes:
        top_style, top_cnt = right_style_votes.most_common(1)[0]
        if top_cnt >= quorum:
            right_style = top_style

    has_consensus = any(
        (has_fwd, has_bwd, ending_start_num is not None, ending_stop_pair is not None, right_style is not None)
    )
    has_minority_noise = num_parts >= 3 and any(
        (fwd_votes > 0, bwd_votes > 0, bool(ending_start_votes), bool(ending_stop_votes), bool(right_style_votes))
    )
    if not has_consensus and not has_minority_noise:
        return None

    expected_left_spec = (
        ("heavy-light" if has_fwd else None, ending_start_num, "forward" if has_fwd else None)
        if (has_fwd or ending_start_num is not None)
        else None
    )
    expected_right_spec = (
        (right_style, ending_stop_pair, "backward" if has_bwd else None)
        if (has_bwd or ending_stop_pair is not None or right_style is not None)
        else None
    )
    return (
        has_fwd,
        has_bwd,
        ending_start_num,
        ending_stop_pair,
        right_style,
        expected_left_spec,
        expected_right_spec,
    )


def _extract_measure_structural_barlines(
    m: ET.Element,
) -> tuple[
    list[ET.Element],
    list[tuple[Optional[str], Optional[str], Optional[str]]],
    list[tuple[Optional[str], Optional[tuple[str, str]], Optional[str]]],
]:
    """Return structural ``<barline>`` elements and their normalized left/right specs."""
    structural = [bl for bl in m.findall("barline") if _is_structural_barline(bl)]
    cur_left_specs: list[tuple[Optional[str], Optional[str], Optional[str]]] = []
    cur_right_specs: list[tuple[Optional[str], Optional[tuple[str, str]], Optional[str]]] = []
    for bl in structural:
        loc = (bl.get("location") or "right").strip().lower()
        st = (bl.findtext("bar-style") or "").strip().lower() or None
        end_el = bl.find("ending")
        end_val = (
            (end_el.get("type", "").strip().lower(), (end_el.get("number") or "1").strip() or "1")
            if end_el is not None
            else None
        )
        rep_el = bl.find("repeat")
        rep_dir = rep_el.get("direction", "").strip().lower() if rep_el is not None else None
        if loc == "left":
            cur_left_specs.append((st, end_val[1] if (end_val and end_val[0] == "start") else None, rep_dir))
        else:
            cur_right_specs.append(
                (st, end_val if (end_val and end_val[0] in ("stop", "discontinue")) else None, rep_dir)
            )
    return structural, cur_left_specs, cur_right_specs


def _rewrite_measure_barlines(
    m: ET.Element,
    structural: Sequence[ET.Element],
    expected_left_spec: Optional[tuple[Optional[str], Optional[str], Optional[str]]],
    expected_right_spec: Optional[tuple[Optional[str], Optional[tuple[str, str]], Optional[str]]],
    has_fwd: bool,
    has_bwd: bool,
) -> None:
    """Replace structural barlines on ``m`` in MusicXML child order (bar-style, ending, repeat)."""
    for bl in structural:
        m.remove(bl)

    if expected_left_spec is not None:
        l_style, l_end_num, _ = expected_left_spec
        left_bl = ET.Element("barline", location="left")
        if l_style is not None:
            ET.SubElement(left_bl, "bar-style").text = l_style
        if l_end_num is not None:
            ET.SubElement(left_bl, "ending", type="start", number=l_end_num)
        if has_fwd:
            ET.SubElement(left_bl, "repeat", direction="forward")
        ins_idx = 0
        for idx, ch in enumerate(list(m)):
            if ch.tag in ("print", "attributes"):
                ins_idx = idx + 1
            else:
                break
        m.insert(ins_idx, left_bl)

    if expected_right_spec is not None:
        r_style, r_end_pair, _ = expected_right_spec
        right_bl = ET.SubElement(m, "barline", location="right")
        if r_style is not None:
            ET.SubElement(right_bl, "bar-style").text = r_style
        if r_end_pair is not None:
            ET.SubElement(right_bl, "ending", type=r_end_pair[0], number=r_end_pair[1])
        if has_bwd:
            ET.SubElement(right_bl, "repeat", direction="backward")


def _harmonize_page_barlines(
    parts: Sequence[ET.Element],
    target_measures: int,
    page_num: int,
) -> int:
    """Synchronize consensus structural barlines (repeats, endings, double bars) across all staves."""
    if len(parts) < 2 or target_measures <= 0:
        return 0

    part_ms = [p.findall("measure") for p in parts]
    quorum = max(2, math.ceil(0.30 * len(parts)))
    harmonized_cols = 0

    for mi in range(target_measures):
        fwd_votes, bwd_votes, ending_start_votes, ending_stop_votes, right_style_votes = _tally_column_barline_votes(
            part_ms, mi
        )
        consensus = _build_consensus_barline_specs(
            len(parts),
            quorum,
            fwd_votes,
            bwd_votes,
            ending_start_votes,
            ending_stop_votes,
            right_style_votes,
        )
        if consensus is None:
            continue
        (
            has_fwd,
            has_bwd,
            ending_start_num,
            ending_stop_pair,
            right_style,
            expected_left_spec,
            expected_right_spec,
        ) = consensus

        want_left = [expected_left_spec] if expected_left_spec is not None else []
        want_right = [expected_right_spec] if expected_right_spec is not None else []
        col_modified = 0
        for ms in part_ms:
            if mi >= len(ms):
                continue
            m = ms[mi]
            structural, cur_left_specs, cur_right_specs = _extract_measure_structural_barlines(m)
            left_ok = (not want_left and not cur_left_specs) or (
                want_left == cur_left_specs
                and all(
                    ch.tag in ("print", "attributes", "barline")
                    for ch in list(m)[: list(m).index(structural[0]) + 1]
                    if structural
                )
            )
            if left_ok and cur_right_specs == want_right:
                continue

            _rewrite_measure_barlines(m, structural, expected_left_spec, expected_right_spec, has_fwd, has_bwd)
            col_modified += 1

        if col_modified:
            harmonized_cols += 1
            log.info(
                "Page %d measure %d: harmonized system barlines across %d/%d parts (fwd=%s, bwd=%s, ending_start=%s, ending_stop=%s, right_style=%s)",
                page_num,
                mi + 1,
                col_modified,
                len(parts),
                has_fwd,
                has_bwd,
                ending_start_num,
                ending_stop_pair,
                right_style,
            )

    return harmonized_cols


def _select_target_measure_count(
    num_parts: int,
    part_measures_list: Sequence[list[ET.Element]],
    count_freq: Counter[int],
    counts: Sequence[int],
    page_num: int,
) -> int:
    """Choose consensus measure count, trimming ghost trailing rests or cautionary stubs."""
    pitched_by_count: Counter[int] = Counter()
    for ms, cnt in zip(part_measures_list, counts):
        if any(not _is_rest_only_measure(m) for m in ms):
            pitched_by_count[cnt] += 1

    target_measures = max(
        count_freq.keys(),
        key=lambda c: (count_freq[c], pitched_by_count[c], c),
    )
    if target_measures >= 2:
        min_shorter_parts = max(2, int(0.25 * num_parts))
        shorter_count = sum(1 for c in counts if c < target_measures)
        last_idx = target_measures - 1
        full_parts = [ms for ms in part_measures_list if len(ms) >= target_measures]
        n_full = len(full_parts)
        last_all_rest = all(_is_rest_only_measure(ms[last_idx]) for ms in full_parts)
        prev_has_notes = any(not _is_rest_only_measure(ms[last_idx - 1]) for ms in full_parts)
        prev_dbl_count = sum(
            1
            for ms in full_parts
            if any(
                bs.text in ("light-light", "heavy-heavy")
                for bs in ms[last_idx - 1].findall("barline/bar-style")
            )
        )
        cautionary_attr_count = sum(
            1
            for ms in full_parts
            if ms[last_idx].find("./attributes/key") is not None
            or ms[last_idx].find("./attributes/time") is not None
        )
        is_cautionary_tail = (
            n_full > 0
            and prev_dbl_count >= 0.50 * n_full
            and cautionary_attr_count >= 0.50 * n_full
        )
        if last_all_rest and prev_has_notes and (shorter_count >= min_shorter_parts or is_cautionary_tail):
            if shorter_count >= min_shorter_parts:
                log.info(
                    "Page %d: trimmed ghost all-rest trailing measure %d (%d/%d parts shorter, dist=%s)",
                    page_num,
                    target_measures,
                    shorter_count,
                    num_parts,
                    dict(sorted(count_freq.items())),
                )
            else:
                log.info(
                    "Page %d: trimmed system-end cautionary key/time trailing stub %d (dbl=%d/%d, attrs=%d/%d)",
                    page_num,
                    target_measures,
                    prev_dbl_count,
                    n_full,
                    cautionary_attr_count,
                    n_full,
                )
            target_measures -= 1
    return target_measures


def _collect_part_divisions(part_measures_list: Sequence[list[ET.Element]]) -> list[list[int]]:
    """Compute effective ``<divisions>`` value at each measure for every part."""
    part_divs: list[list[int]] = []
    for ms in part_measures_list:
        divs_for_part: list[int] = []
        cur_div = 4
        for m in ms:
            for a in m.findall("attributes"):
                d_txt = a.findtext("divisions")
                if d_txt and d_txt.strip().isdigit():
                    cur_div = max(1, int(d_txt.strip()))
            divs_for_part.append(cur_div)
        part_divs.append(divs_for_part)
    return part_divs


def _collect_later_measure_evidence(
    part_measures_list: Sequence[list[ET.Element]],
    part_divs: Sequence[Sequence[int]],
    target_measures: int,
    inherited_time_sig: Optional[tuple[str, str]],
) -> tuple[Counter[Fraction], bool, Optional[Fraction]]:
    """Precompute playing-part quarter durations after measure 1 to guard against fallback misreads."""
    later_q_votes: Counter[Fraction] = Counter()
    later_explicit_inh = False
    inh_q_val = _time_sig_quarters(inherited_time_sig) if inherited_time_sig is not None else None
    for later_mi in range(1, target_measures):
        for ms, divs in zip(part_measures_list, part_divs):
            if later_mi >= len(ms):
                continue
            lm = ms[later_mi]
            lq = _measure_quarter_duration(lm, divs[later_mi])
            if lq is not None:
                later_q_votes[lq] += 1
            lts = _extract_last_time(lm)
            if lts is not None and inherited_time_sig is not None and lts == inherited_time_sig:
                later_explicit_inh = True
    return later_q_votes, later_explicit_inh, inh_q_val


def _collect_measure_time_votes(
    part_measures_list: Sequence[list[ET.Element]],
    part_divs: Sequence[Sequence[int]],
    mi: int,
    active_global_ts: tuple[str, str],
) -> tuple[Counter[tuple[str, str]], Counter[tuple[str, str]], Counter[Fraction]]:
    """Gather explicit time-signature and quarter-duration votes for measure index ``mi``."""
    pitched_votes: Counter[tuple[str, str]] = Counter()
    all_votes: Counter[tuple[str, str]] = Counter()
    pitched_q_votes: Counter[Fraction] = Counter()
    for ms, divs in zip(part_measures_list, part_divs):
        if mi >= len(ms):
            continue
        m = ms[mi]
        q_dur = _measure_quarter_duration(m, divs[mi])
        if q_dur is not None:
            pitched_q_votes[q_dur] += 1
        ts = _extract_last_time(m)
        if ts is None:
            continue
        if mi == 0 or ts != active_global_ts:
            all_votes[ts] += 1
            if not _is_rest_only_measure(m):
                pitched_votes[ts] += 1
    return pitched_votes, all_votes, pitched_q_votes


def _resolve_measure_zero_ts(
    num_parts: int,
    page_num: int,
    fallback_ts: tuple[str, str],
    inherited_time_sig: Optional[tuple[str, str]],
    inh_q_val: Optional[Fraction],
    later_q_votes: Counter[Fraction],
    later_explicit_inh: bool,
    min_playing: int,
    pitched_votes: Counter[tuple[str, str]],
    all_votes: Counter[tuple[str, str]],
    pitched_q_votes: Counter[Fraction],
) -> tuple[str, str]:
    """Resolve the active global time signature for measure 1 of a page."""
    votes = pitched_votes if pitched_votes else all_votes
    if not votes:
        return fallback_ts
    chosen_ts = max(
        votes.keys(),
        key=lambda ts: (
            votes[ts],
            pitched_q_votes.get(_time_sig_quarters(ts), 0)
            if _time_sig_quarters(ts) is not None
            else 0,
        ),
    )
    if inherited_time_sig is not None and chosen_ts != inherited_time_sig:
        inh_q = inh_q_val
        ch_q = _time_sig_quarters(chosen_ts)
        strong_explicit = all_votes.get(chosen_ts, 0) >= 0.60 * num_parts
        is_homr_quarter_fallback = inherited_time_sig[1] == "8" and chosen_ts[1] == "4"
        if inh_q is not None and ch_q is not None and ch_q == inh_q and (is_homr_quarter_fallback or not strong_explicit):
            log.info(
                "Page %d measure 1: preserved inherited equivalent meter %s/%s over unprinted OMR guess %s/%s (votes=%d/%d)",
                page_num,
                inherited_time_sig[0],
                inherited_time_sig[1],
                chosen_ts[0],
                chosen_ts[1],
                all_votes.get(chosen_ts, 0),
                num_parts,
            )
            chosen_ts = inherited_time_sig
        elif (
            inh_q is not None
            and ch_q is not None
            and ch_q != inh_q
            and chosen_ts[1] == "4"
            and not strong_explicit
            and not later_explicit_inh
            and later_q_votes.get(inh_q, 0) > later_q_votes.get(ch_q, 0)
            and later_q_votes.get(inh_q, 0) >= min_playing
            and pitched_q_votes.get(ch_q, 0) < max(3, int(0.70 * max(1, sum(pitched_q_votes.values()))))
        ):
            log.info(
                "Page %d measure 1: preserved inherited meter %s/%s over minority OMR guess %s/%s (m1 votes=%d/%d, later %sq consensus=%d)",
                page_num,
                inherited_time_sig[0],
                inherited_time_sig[1],
                chosen_ts[0],
                chosen_ts[1],
                all_votes.get(chosen_ts, 0),
                num_parts,
                inh_q,
                later_q_votes.get(inh_q, 0),
            )
            chosen_ts = inherited_time_sig
    return chosen_ts


def _resolve_followup_measure_ts(
    num_parts: int,
    page_num: int,
    mi: int,
    active_global_ts: tuple[str, str],
    global_ts: Sequence[tuple[str, str]],
    inherited_time_sig: Optional[tuple[str, str]],
    min_playing: int,
    pitched_votes: Counter[tuple[str, str]],
    all_votes: Counter[tuple[str, str]],
    pitched_q_votes: Counter[Fraction],
) -> tuple[str, str]:
    """Resolve the active global time signature for measure index ``mi >= 1``."""
    explicit_accepted = False
    playing_parts = sum(pitched_q_votes.values())
    filtered_all = {
        ts: cnt
        for ts, cnt in all_votes.items()
        if (
            (ts[0].isdigit() and ts[1].isdigit() and int(ts[1]) < 16 and int(ts[0]) <= 12)
            or cnt >= 0.50 * num_parts
        )
    }
    filtered_pitched = {ts: cnt for ts, cnt in pitched_votes.items() if ts in filtered_all}
    if filtered_all:
        cand_votes = filtered_pitched if filtered_pitched else filtered_all
        top_ts = max(
            cand_votes.keys(),
            key=lambda ts: (
                cand_votes[ts],
                filtered_all[ts],
                pitched_q_votes.get(_time_sig_quarters(ts), 0)
                if _time_sig_quarters(ts) is not None
                else 0,
            ),
        )
        top_all = filtered_all[top_ts]
        top_pitched = filtered_pitched.get(top_ts, 0)
        active_q = _time_sig_quarters(active_global_ts)
        top_q = _time_sig_quarters(top_ts)
        same_span = active_q is not None and top_q is not None and active_q == top_q
        is_compound_to_quarter_fallback = same_span and active_global_ts[1] == "8" and top_ts[1] == "4"
        if same_span:
            quorum = (not is_compound_to_quarter_fallback) and (top_all >= max(3, int(0.50 * num_parts)))
        elif playing_parts >= 2 and top_pitched == 0:
            quorum = False
        else:
            quorum = (
                top_all >= max(2, int(0.25 * num_parts))
                and (top_pitched >= 2 or playing_parts < 2)
            ) or (
                playing_parts >= 3
                and top_pitched >= max(3, int(0.40 * playing_parts))
            )
        if (
            quorum
            and active_q is not None
            and top_q is not None
            and top_q != active_q
            and playing_parts >= 3
            and pitched_q_votes.get(active_q, 0) > pitched_q_votes.get(top_q, 0)
            and top_all < 0.60 * num_parts
        ):
            quorum = False

        if quorum:
            active_global_ts = top_ts
            explicit_accepted = True
            log.info(
                "Page %d measure %d: accepted global time-sig change -> %s/%s (all=%s, pitched=%s)",
                page_num,
                mi + 1,
                top_ts[0],
                top_ts[1],
                dict(all_votes),
                dict(pitched_votes),
            )
        else:
            log.debug(
                "Page %d measure %d: ignored minority/noisy time-sig votes %s (kept %s/%s)",
                page_num,
                mi + 1,
                dict(all_votes),
                active_global_ts[0],
                active_global_ts[1],
            )
    if not explicit_accepted and pitched_q_votes:
        pitched_total_q = sum(pitched_q_votes.values())
        top_q, top_q_cnt = pitched_q_votes.most_common(1)[0]
        active_q = _time_sig_quarters(active_global_ts)
        cand_ts = _fraction_to_time_sig(top_q)
        if (
            pitched_total_q >= min_playing
            and cand_ts is not None
            and active_q is not None
            and top_q != active_q
            and top_q_cnt >= min_playing
            and top_q_cnt >= 0.65 * pitched_total_q
            and pitched_q_votes.get(active_q, 0) <= 0.25 * pitched_total_q
        ):
            # Preserve compound /8 meter (e.g. 12/8) when duration consensus reverts to its quarter length
            if inherited_time_sig is not None and _time_sig_quarters(inherited_time_sig) == top_q:
                cand_ts = inherited_time_sig
            else:
                for prev_ts in reversed(global_ts):
                    if _time_sig_quarters(prev_ts) == top_q:
                        cand_ts = prev_ts
                        break
            active_global_ts = cand_ts
            log.info(
                "Page %d measure %d: inferred global time-sig change -> %s/%s from playing-part duration consensus (%d/%d parts = %s quarters)",
                page_num,
                mi + 1,
                cand_ts[0],
                cand_ts[1],
                top_q_cnt,
                pitched_total_q,
                top_q,
            )
    return active_global_ts


def _resolve_global_time_signatures(
    num_parts: int,
    part_measures_list: Sequence[list[ET.Element]],
    part_divs: Sequence[Sequence[int]],
    target_measures: int,
    page_num: int,
    fallback_ts: tuple[str, str],
    inherited_time_sig: Optional[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Build the consensus per-measure time-signature timeline for a single page."""
    later_q_votes, later_explicit_inh, inh_q_val = _collect_later_measure_evidence(
        part_measures_list, part_divs, target_measures, inherited_time_sig
    )
    global_ts: list[tuple[str, str]] = []
    active_global_ts: tuple[str, str] = fallback_ts
    min_playing = 2 if num_parts <= 4 else 3
    for mi in range(target_measures):
        pitched_votes, all_votes, pitched_q_votes = _collect_measure_time_votes(
            part_measures_list, part_divs, mi, active_global_ts
        )
        if mi == 0:
            active_global_ts = _resolve_measure_zero_ts(
                num_parts,
                page_num,
                fallback_ts,
                inherited_time_sig,
                inh_q_val,
                later_q_votes,
                later_explicit_inh,
                min_playing,
                pitched_votes,
                all_votes,
                pitched_q_votes,
            )
        else:
            active_global_ts = _resolve_followup_measure_ts(
                num_parts,
                page_num,
                mi,
                active_global_ts,
                global_ts,
                inherited_time_sig,
                min_playing,
                pitched_votes,
                all_votes,
                pitched_q_votes,
            )
        global_ts.append(active_global_ts)

    log.info("Page %d global_ts timeline: %s", page_num, [f"{b}/{bt}" for b, bt in global_ts])
    return global_ts


def _apply_page_alignment_and_repair(
    parts: Sequence[ET.Element],
    target_measures: int,
    global_ts: Sequence[tuple[str, str]],
) -> tuple[int, int, int, int, int]:
    """Trim/pad measures, enforce global time signatures, and repair rests, tuplets, and overfull bars."""
    updated_rest_measures = 0
    repaired_tuplets = 0
    normalized_overfull = 0
    padded_count = 0
    trimmed_count = 0

    for p in parts:
        ms = p.findall("measure")
        if len(ms) > target_measures:
            extras = ms[target_measures:]
            for em in extras:
                p.remove(em)
            trimmed_count += len(extras)
            ms = p.findall("measure")

        div = 4
        for mi, m in enumerate(ms):
            for a in m.findall("attributes"):
                d_txt = a.findtext("divisions")
                if d_txt and d_txt.strip().isdigit():
                    div = max(1, int(d_txt.strip()))

            b, bt = global_ts[mi]
            need_time = (mi == 0) or (global_ts[mi] != global_ts[mi - 1])
            if need_time:
                _set_single_time(m, b, bt)
            else:
                _remove_all_time_elements(m)

            expected_dur = int(round(div * int(b) * 4 / max(1, int(bt))))
            if _is_rest_only_measure(m):
                _replace_measure_notes_with_rest(m, expected_dur)
                updated_rest_measures += 1
            else:
                if repair_spurious_tuplets(m, expected_dur, div, (b, bt)):
                    repaired_tuplets += 1
                if _normalize_overfull_measure(m, expected_dur, div):
                    normalized_overfull += 1

        while len(p.findall("measure")) < target_measures:
            mi = len(p.findall("measure"))
            b, bt = global_ts[mi]
            expected_dur = int(round(div * int(b) * 4 / max(1, int(bt))))
            new_m = ET.Element("measure", number=str(mi + 1))
            if mi == 0 or global_ts[mi] != global_ts[mi - 1]:
                _set_single_time(new_m, b, bt)
            _replace_measure_notes_with_rest(new_m, expected_dur)
            p.append(new_m)
            padded_count += 1

    return updated_rest_measures, repaired_tuplets, normalized_overfull, padded_count, trimmed_count


def align_page_score(
    root: ET.Element,
    page_num: int,
    *,
    inherited_time_sig: Optional[tuple[str, str]] = None,
) -> tuple[ET.Element, tuple[str, str]]:
    """Harmonize measure counts and time signatures across all parts of a single page."""
    parts = root.findall("part")
    fallback_ts = inherited_time_sig or ("4", "4")
    if not parts:
        return root, fallback_ts

    part_measures_list = [p.findall("measure") for p in parts]
    counts = [len(ms) for ms in part_measures_list]
    count_freq = Counter(counts)
    target_measures = _select_target_measure_count(len(parts), part_measures_list, count_freq, counts, page_num)

    log.info("Aligning page %d: part_measures_dist=%s, target_measures=%d", page_num, dict(sorted(count_freq.items())), target_measures)
    if target_measures == 0:
        return root, fallback_ts

    part_divs = _collect_part_divisions(part_measures_list)
    global_ts = _resolve_global_time_signatures(
        len(parts), part_measures_list, part_divs, target_measures, page_num, fallback_ts, inherited_time_sig
    )
    (
        updated_rest_measures,
        repaired_tuplets,
        normalized_overfull,
        padded_count,
        trimmed_count,
    ) = _apply_page_alignment_and_repair(parts, target_measures, global_ts)
    harmonized_barlines = _harmonize_page_barlines(parts, target_measures, page_num)

    log.info(
        "Page %d alignment complete: updated_rest_measures=%d, repaired_tuplets=%d, normalized_overfull=%d, padded=%d, trimmed=%d, harmonized_barlines=%d",
        page_num,
        updated_rest_measures,
        repaired_tuplets,
        normalized_overfull,
        padded_count,
        trimmed_count,
        harmonized_barlines,
    )
    return root, global_ts[-1]
