"""Key-signature harmonization and transposition-mode detection."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence

from ...musicxml import strip_stale_accidentals
from ...xml_common import fifths_to_key_alters, wrap_fifths
from ..instruments import (
    InstrumentLabel,
    InstrumentPlaybackProfile,
    infer_instrument_profile,
    is_keyless_notation_instrument,
)

log = logging.getLogger(__name__)


def _fifths_equivalent(a: int, b: int) -> bool:
    """Return True if two key signatures represent enharmonic equivalents mod 12."""
    return (a - b) % 12 == 0


def _extract_initial_fifths(part: ET.Element) -> int | None:
    for attr in part.findall("./measure/attributes"):
        txt = attr.findtext("key/fifths")
        if txt is not None and txt.strip():
            try:
                return int(txt.strip())
            except ValueError:
                return None
    return None


def _extract_initial_clef(part: ET.Element) -> tuple[str, str] | None:
    for attr in part.findall("./measure/attributes"):
        for c_el in attr.findall("clef"):
            if c_el.get("number") in (None, "1"):
                sign = (c_el.findtext("sign") or "").strip()
                line = (c_el.findtext("line") or "").strip()
                if sign and line:
                    return (sign, line)
    return None


def detect_score_transposition_mode(
    roots: Sequence[ET.Element],
    labels: Sequence[InstrumentLabel],
) -> tuple[bool, int | None]:
    """Detect whether a full score is written as a Transposed Score or Concert-Pitch (C) Score."""
    if not roots:
        return False, None

    first_parts = roots[0].findall("part")
    part_clefs: list[tuple[str, str] | None] = []
    profiles: list[InstrumentPlaybackProfile] = []
    for idx in range(max(len(first_parts), len(labels))):
        lbl = labels[idx] if idx < len(labels) else InstrumentLabel(f"Part {idx + 1}", f"P{idx + 1}")
        clef = _extract_initial_clef(first_parts[idx]) if idx < len(first_parts) else None
        part_clefs.append(clef)
        profiles.append(infer_instrument_profile(lbl.full_name, clef=clef))

    concert_votes_all: list[int] = []
    transposed_matches = 0
    concert_matches = 0

    for page_idx, root in enumerate(roots, start=1):
        c_fifths: list[int] = []
        tr_obs: list[tuple[int, int]] = []
        for idx, part in enumerate(root.findall("part")):
            lbl = labels[idx] if idx < len(labels) else InstrumentLabel(f"Part {idx + 1}", f"P{idx + 1}")
            part_clef = _extract_initial_clef(part)
            eff_clef = part_clef or (part_clefs[idx] if idx < len(part_clefs) else None)
            if is_keyless_notation_instrument(lbl.full_name, clef=eff_clef):
                log.debug(
                    "Transposition-mode page %d %s (%s): skipping keyless-notation part (fifths=%s, clef=%s)",
                    page_idx,
                    part.get("id", f"P{idx + 1}"),
                    lbl.full_name,
                    _extract_initial_fifths(part),
                    eff_clef,
                )
                continue
            obs = _extract_initial_fifths(part)
            if obs is None:
                continue
            prof = (
                profiles[idx]
                if idx < len(profiles)
                else infer_instrument_profile(lbl.full_name, clef=eff_clef)
            )
            if prof.fifths_shift == 0:
                c_fifths.append(obs)
            else:
                tr_obs.append((obs, prof.fifths_shift))

        if c_fifths and tr_obs:
            c_freq = Counter(c_fifths)
            page_concert = max(c_freq.keys(), key=lambda f: (c_freq[f], -abs(f)))
            concert_votes_all.append(page_concert)
            for obs, sh in tr_obs:
                if _fifths_equivalent(obs, page_concert + sh):
                    transposed_matches += 1
                if _fifths_equivalent(obs, page_concert):
                    concert_matches += 1
        elif not c_fifths and len(tr_obs) >= 2 and len({sh for _, sh in tr_obs}) >= 2:
            tr_implied = Counter(wrap_fifths(obs - sh) for obs, sh in tr_obs)
            c_implied = Counter(wrap_fifths(obs) for obs, _ in tr_obs)
            top_tr_val, top_tr_cnt = tr_implied.most_common(1)[0]
            _top_c_val, top_c_cnt = c_implied.most_common(1)[0]
            transposed_matches += top_tr_cnt
            concert_matches += top_c_cnt
            if top_tr_cnt > top_c_cnt:
                concert_votes_all.append(top_tr_val)

    is_transposed = transposed_matches > concert_matches and transposed_matches >= 1
    concert_fifths = Counter(concert_votes_all).most_common(1)[0][0] if concert_votes_all else None
    if is_transposed:
        log.info(
            "Detected Transposed Full Score (concert fifths=%s; %d transposing match(es) vs %d concert match(es))",
            concert_fifths,
            transposed_matches,
            concert_matches,
        )
    else:
        log.info(
            "Detected Concert-Pitch (C) Full Score (concert fifths=%s; %d concert match(es) vs %d transposing match(es))",
            concert_fifths,
            concert_matches,
            transposed_matches,
        )
    return is_transposed, concert_fifths


def _reconcile_notes_for_key_change(part: ET.Element, old_fifths: int, new_fifths: int) -> int:
    old_alters = fifths_to_key_alters(old_fifths)
    new_alters = fifths_to_key_alters(new_fifths)
    updated = 0
    affected_measures: list[ET.Element] = []
    for mi, measure in enumerate(part.findall("measure")):
        if mi > 0 and measure.find("./attributes/key") is not None:
            break
        affected_measures.append(measure)
        for note in measure.findall("note"):
            if note.find("rest") is not None or note.find("unpitched") is not None or note.find("accidental") is not None:
                continue
            pitch = note.find("pitch")
            if pitch is None:
                continue
            step = (pitch.findtext("step") or "").strip().upper()
            if step not in old_alters or old_alters[step] == new_alters[step]:
                continue
            alter_el = pitch.find("alter")
            if alter_el is not None and (alter_el.text or "").strip():
                try:
                    cur_alter = int(alter_el.text.strip())
                except ValueError:
                    continue
            else:
                cur_alter = 0
            if cur_alter != old_alters[step]:
                continue

            new_val = new_alters[step]
            if new_val == 0:
                if alter_el is not None:
                    pitch.remove(alter_el)
            else:
                if alter_el is None:
                    step_el = pitch.find("step")
                    ins_idx = list(pitch).index(step_el) + 1 if step_el is not None else 1
                    alter_el = ET.Element("alter")
                    pitch.insert(ins_idx, alter_el)
                alter_el.text = str(new_val)
            updated += 1
    if affected_measures:
        strip_stale_accidentals(affected_measures)
    return updated


def harmonize_page_key_signatures(
    root: ET.Element,
    labels: Sequence[InstrumentLabel],
    *,
    is_transposed_score: bool,
    page_num: int,
) -> int:
    """Repair isolated single-staff OMR key-signature misreads using ensemble consensus."""
    parts = root.findall("part")
    entries: list[tuple[ET.Element, InstrumentLabel, int, int, int, ET.Element]] = []

    for idx, part in enumerate(parts):
        lbl = labels[idx] if idx < len(labels) else InstrumentLabel(f"Part {idx + 1}", f"P{idx + 1}")
        part_clef = _extract_initial_clef(part)
        if is_keyless_notation_instrument(lbl.full_name, clef=part_clef):
            log.debug(
                "Page %d %s (%s): skipping keyless-notation part in key-signature harmonization (fifths=%s, clef=%s)",
                page_num,
                part.get("id", f"P{idx + 1}"),
                lbl.full_name,
                _extract_initial_fifths(part),
                part_clef,
            )
            continue
        m1 = part.find("measure")
        if m1 is None:
            continue
        fifths_el = m1.find("./attributes/key/fifths")
        if fifths_el is None or not (fifths_el.text or "").strip():
            continue
        try:
            obs = int(fifths_el.text.strip())
        except ValueError:
            continue
        prof = infer_instrument_profile(lbl.full_name, clef=part_clef)
        shift = prof.fifths_shift if is_transposed_score else 0
        implied_concert = wrap_fifths(obs - shift)
        entries.append((part, lbl, obs, shift, implied_concert, fifths_el))

    if len(entries) < 3:
        return 0

    concert_counts = Counter(e[4] for e in entries)
    top_concert, top_count = concert_counts.most_common(1)[0]
    if top_count < 3 or top_count < 0.70 * len(entries):
        return 0

    repaired = 0
    for part, lbl, obs, shift, _implied, fifths_el in entries:
        if _fifths_equivalent(obs, top_concert + shift):
            continue
        target_fifths = wrap_fifths(top_concert + shift)
        fifths_el.text = str(target_fifths)
        notes_updated = _reconcile_notes_for_key_change(part, obs, target_fifths)
        repaired += 1
        log.info(
            "Page %d %s (%s): harmonized OMR key-signature outlier fifths %d -> %d (updated %d implied note alteration(s))",
            page_num,
            part.get("id", "?"),
            lbl.full_name,
            obs,
            target_fifths,
            notes_updated,
        )
    return repaired
