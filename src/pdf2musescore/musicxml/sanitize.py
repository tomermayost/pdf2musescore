"""MusicXML score sanitization passes (tremolos, dynamics, slurs, grace notes, non-dyadic forwards, and measure completeness)."""

from __future__ import annotations

import copy
import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from .tuplets import sanitize_part_tuplets
from .xml_utils import _insert_attr_child_in_order, _note_duration

log = logging.getLogger(__name__)

_STANDARD_DYNAMIC_TAGS = frozenset(
    {
        "p", "pp", "ppp", "pppp", "ppppp", "pppppp",
        "f", "ff", "fff", "ffff", "fffff", "ffffff",
        "mp", "mf",
        "sf", "sfp", "sfpp", "fp", "rf", "rfz", "sfz", "sffz", "fz", "n", "pf", "sfzp",
    }
)
_VALID_SINGLE_TREMOLO_MARKS: frozenset[str] = frozenset({"1", "2", "3", "4", "5", "6", "7", "8"})
_MAX_VOICES_PER_STAFF = 4
_MAX_BEAM_LEVEL_BY_TYPE: dict[str, int] = {
    "eighth": 1,
    "16th": 2,
    "32nd": 3,
    "64th": 4,
    "128th": 5,
    "256th": 6,
    "512th": 7,
    "1024th": 8,
}
_CROSS_VOICE_SLUR_NUMBER = "6"
_CROSS_VOICE_SLUR_SLOT = "__xvoice_6__"


@dataclass
class _AtomicEvent:
    doc_idx: int
    onset: int
    dur: int
    voice: str
    orig_voice: str
    staff: str
    seg_idx: int
    primary: ET.Element
    chords: list[ET.Element]
    graces: list[ET.Element]
    is_rest: bool
    has_tm: bool
    has_slur_or_tie: bool

    def all_notes(self) -> list[ET.Element]:
        return [*self.graces, self.primary, *self.chords]


def _events_overlap(a: _AtomicEvent, b: _AtomicEvent) -> bool:
    return a.dur > 0 and b.dur > 0 and a.onset < b.onset + b.dur and b.onset < a.onset + a.dur


def _set_note_voice(note: ET.Element, new_voice: str) -> None:
    v_el = note.find("voice")
    if v_el is None:
        v_el = ET.Element("voice")
        ins_idx = 0
        for idx, ch in enumerate(list(note)):
            if ch.tag in ("pitch", "rest", "unpitched", "duration", "tie", "instrument", "footnote", "level"):
                ins_idx = idx + 1
        note.insert(ins_idx, v_el)
    v_el.text = new_voice


def _voice_sort_key(voice: str) -> tuple[int, int, str]:
    return (0, int(voice), "") if voice.isdigit() else (1, 0, voice)


def _staff_sort_key(staff: str) -> tuple[int, int, str]:
    return (0, int(staff), "") if staff.isdigit() else (1, 0, staff)


def _has_same_voice_overlap(measures: list[ET.Element]) -> bool:
    """Fast-path check returning False immediately when no measure overlaps in any voice."""
    for measure in measures:
        cur = 0
        intervals: dict[str, list[tuple[int, int]]] = {}
        for el in measure:
            if el.tag == "note":
                if el.find("grace") is not None or el.find("chord") is not None:
                    continue
                onset = cur
                dur = _note_duration(el)
                cur += dur
                if dur <= 0:
                    continue
                voice = (el.findtext("voice") or "1").strip() or "1"
                end = onset + dur
                for s0, e0 in intervals.get(voice, ()):
                    if onset < e0 and s0 < end:
                        return True
                intervals.setdefault(voice, []).append((onset, end))
            elif el.tag == "backup":
                cur = max(0, cur - _note_duration(el))
            elif el.tag == "forward":
                cur += _note_duration(el)
    return False


def _collect_atomic_events(measure: ET.Element) -> list[_AtomicEvent]:
    """Parse ``measure`` into atomic ``(grace + primary + chord)`` events."""
    cur = 0
    seg_idx = 0
    pending_graces: list[ET.Element] = []
    events: list[_AtomicEvent] = []
    last_event: _AtomicEvent | None = None

    for el in measure:
        if el.tag == "backup":
            cur = max(0, cur - _note_duration(el))
            seg_idx += 1
            pending_graces.clear()
            last_event = None
        elif el.tag == "forward":
            cur += _note_duration(el)
            pending_graces.clear()
            last_event = None
        elif el.tag == "note":
            if el.find("grace") is not None:
                pending_graces.append(el)
                continue
            if el.find("chord") is not None and last_event is not None:
                last_event.chords.append(el)
                if (
                    el.find("tie") is not None
                    or el.find("./notations/tied") is not None
                    or el.find("./notations/slur") is not None
                ):
                    last_event.has_slur_or_tie = True
                continue
            voice = (el.findtext("voice") or "1").strip() or "1"
            staff = (el.findtext("staff") or "1").strip() or "1"
            dur = _note_duration(el)
            matched_graces = [
                g for g in pending_graces if ((g.findtext("voice") or "1").strip() or "1") == voice
            ]
            pending_graces = [g for g in pending_graces if g not in matched_graces]
            has_mark = any(
                n.find("tie") is not None
                or n.find("./notations/tied") is not None
                or n.find("./notations/slur") is not None
                for n in (el, *matched_graces)
            )
            ev = _AtomicEvent(
                doc_idx=len(events),
                onset=cur,
                dur=dur,
                voice=voice,
                orig_voice=voice,
                staff=staff,
                seg_idx=seg_idx,
                primary=el,
                chords=[],
                graces=matched_graces,
                is_rest=el.find("rest") is not None,
                has_tm=el.find("time-modification") is not None,
                has_slur_or_tie=has_mark,
            )
            events.append(ev)
            last_event = ev
            cur += dur
    return events


def _is_exempt_grand_staff_split(v_evs: list[_AtomicEvent]) -> bool:
    """Return True for legitimate third-party grand-staff voices split cleanly across staves."""
    staves = {ev.staff for ev in v_evs}
    if len(staves) <= 1:
        return False
    by_staff: dict[str, list[_AtomicEvent]] = {}
    by_seg: dict[int, list[_AtomicEvent]] = {}
    for ev in v_evs:
        by_staff.setdefault(ev.staff, []).append(ev)
        by_seg.setdefault(ev.seg_idx, []).append(ev)
    for s_evs in by_staff.values():
        pos = sorted((e for e in s_evs if e.dur > 0), key=lambda e: (e.onset, e.doc_idx))
        for i in range(1, len(pos)):
            if pos[i].onset < pos[i - 1].onset + pos[i - 1].dur:
                return False
    for seg_evs in by_seg.values():
        if len({e.staff for e in seg_evs}) > 1:
            return False
        if min(e.onset for e in seg_evs) != 0:
            return False
    return True


def _repair_measure_voice_beams(measure: ET.Element, touched_voices: set[str]) -> None:
    """Normalize beams on voices modified by overlap reassignment (zero ``fullscore.*`` imports).

    Groups touched-voice events by normalized ``<voice>`` only (sorted by ``(onset, doc_idx)``)
    so valid cross-staff beams stay intact, while flushing runs across onset discontinuities.
    """
    cur = 0
    doc_idx = 0
    by_voice: dict[str, list[tuple[int, int, int, ET.Element]]] = {}
    for el in measure:
        if el.tag == "backup":
            cur = max(0, cur - _note_duration(el))
        elif el.tag == "forward":
            cur += _note_duration(el)
        elif el.tag == "note":
            if el.find("grace") is not None or el.find("chord") is not None:
                continue
            onset = cur
            dur = _note_duration(el)
            cur += dur
            voice = (el.findtext("voice") or "1").strip() or "1"
            if voice in touched_voices:
                by_voice.setdefault(voice, []).append((onset, dur, doc_idx, el))
            doc_idx += 1

    for timed_notes in by_voice.values():
        timed_notes.sort(key=lambda item: (item[0], item[2]))
        levels_present: set[int] = set()
        for _onset, _dur, _didx, note in timed_notes:
            is_rest = note.find("rest") is not None
            n_type = (note.findtext("type") or "").strip()
            max_lvl = _MAX_BEAM_LEVEL_BY_TYPE.get(n_type)
            for beam_el in list(note.findall("beam")):
                num_txt = (beam_el.get("number") or "1").strip()
                lvl = int(num_txt) if num_txt.isdigit() and int(num_txt) >= 1 else 1
                val = (beam_el.text or "").strip().lower()
                if is_rest or max_lvl is None or lvl > max_lvl or (lvl == 1 and "hook" in val):
                    note.remove(beam_el)
                else:
                    levels_present.add(lvl)

        lvl1_beam_by_note: dict[int, str] = {}
        for lvl in sorted(levels_present):
            run: list[tuple[ET.Element, ET.Element]] = []
            prev_end: int | None = None

            def _flush_run(
                active_run: list[tuple[ET.Element, ET.Element]],
                cur_lvl: int = lvl,
                lvl1_map: dict[int, str] = lvl1_beam_by_note,
            ) -> None:
                if not active_run:
                    return
                if len(active_run) == 1:
                    active_run[0][0].remove(active_run[0][1])
                else:
                    for idx, (n_el, b_el) in enumerate(active_run):
                        b_text = "begin" if idx == 0 else ("end" if idx == len(active_run) - 1 else "continue")
                        b_el.text = b_text
                        if cur_lvl == 1:
                            lvl1_map[id(n_el)] = b_text
                active_run.clear()

            for onset, dur, _didx, note in timed_notes:
                if prev_end is not None and onset != prev_end:
                    _flush_run(run)
                lvl_beam: ET.Element | None = None
                for b in note.findall("beam"):
                    num_s = (b.get("number") or "1").strip()
                    if (int(num_s) if num_s.isdigit() else 1) == lvl:
                        lvl_beam = b
                        break
                if lvl_beam is None:
                    _flush_run(run)
                    prev_end = onset + dur
                    continue
                val = (lvl_beam.text or "").strip().lower()
                if val in ("forward hook", "backward hook"):
                    _flush_run(run)
                    prev_end = onset + dur
                    continue
                if val == "begin":
                    _flush_run(run)
                    run.append((note, lvl_beam))
                elif val == "continue":
                    run.append((note, lvl_beam))
                elif val == "end":
                    run.append((note, lvl_beam))
                    _flush_run(run)
                else:
                    note.remove(lvl_beam)
                    _flush_run(run)
                prev_end = onset + dur
            _flush_run(run)

        for _onset, _dur, _didx, note in timed_notes:
            lvl1_val = lvl1_beam_by_note.get(id(note))
            for beam_el in list(note.findall("beam")):
                num_txt = (beam_el.get("number") or "1").strip()
                lvl = int(num_txt) if num_txt.isdigit() and int(num_txt) >= 1 else 1
                if lvl < 2:
                    continue
                val = (beam_el.text or "").strip().lower()
                if (val == "forward hook" and (lvl1_val is None or lvl1_val == "end")) or (
                    val == "backward hook" and (lvl1_val is None or lvl1_val == "begin")
                ):
                    note.remove(beam_el)


def resolve_same_voice_overlaps(part: ET.Element) -> dict[int, str]:
    """Reassign colliding same-voice events in ``part`` before tuplet sanitization.

    Scoped local workaround for upstream ``homr 1.0.0`` ``_join_voice`` overlaps (tracked in
    #110 / #125). Returns ``{id(note): orig_voice}`` for reassigned notes without writing any
    custom XML attributes.
    """
    measures = part.findall("measure")
    if not measures and part.tag != "part":
        measures = part.findall(".//measure")
    if not measures or not _has_same_voice_overlap(measures):
        return {}

    part_id = part.get("id", "P1")
    measure_events = [_collect_atomic_events(m) for m in measures]

    # Part-wide voice dominance, usage, and legitimate split-grand-staff exemptions.
    staff_counts: dict[str, dict[str, int]] = {}
    used_by_staff: dict[str, set[str]] = {}
    exempt_by_measure: list[set[str]] = []
    exempt_staves_by_voice: dict[str, set[str]] = {}

    for m, evs in zip(measures, measure_events, strict=True):
        by_v: dict[str, list[_AtomicEvent]] = {}
        for ev in evs:
            by_v.setdefault(ev.voice, []).append(ev)
            sc = staff_counts.setdefault(ev.voice, {})
            sc[ev.staff] = sc.get(ev.staff, 0) + 1
            used_by_staff.setdefault(ev.staff, set()).add(ev.voice)
        for fwd in m.findall("forward"):
            f_voice = (fwd.findtext("voice") or "").strip()
            if f_voice:
                f_staff = (fwd.findtext("staff") or "1").strip() or "1"
                used_by_staff.setdefault(f_staff, set()).add(f_voice)

        ex: set[str] = set()
        for v, v_evs in by_v.items():
            if _is_exempt_grand_staff_split(v_evs):
                ex.add(v)
                exempt_staves_by_voice.setdefault(v, set()).update(e.staff for e in v_evs)
        exempt_by_measure.append(ex)

    dom_staff: dict[str, str] = {
        v: min(sc.keys(), key=lambda s: (-sc[s], _staff_sort_key(s)))
        for v, sc in staff_counts.items()
    }
    owned_by_staff: dict[str, set[str]] = {}
    for v, s in dom_staff.items():
        owned_by_staff.setdefault(s, set()).add(v)
    for v, staves in exempt_staves_by_voice.items():
        for s in staves:
            owned_by_staff.setdefault(s, set()).add(v)

    voice_origin_map: dict[int, str] = {}

    def _pick_target_voice(
        target: _AtomicEvent,
        intervals_by_voice: dict[str, list[_AtomicEvent]],
    ) -> str | None:
        s = target.staff
        owned = owned_by_staff.setdefault(s, set())
        used_s = used_by_staff.setdefault(s, set())
        other_staves_voices: set[str] = set()
        for st_id, st_vs in used_by_staff.items():
            if st_id != s:
                other_staves_voices.update(st_vs)
        busy = {
            cand_v
            for cand_v, c_evs in intervals_by_voice.items()
            if any(_events_overlap(target, other) for other in c_evs)
        }
        min_owned = min((int(x) for x in owned if x.isdigit()), default=0)

        reusable = [
            cand
            for cand in owned
            if cand != target.orig_voice and cand not in other_staves_voices and cand not in busy
        ]
        if reusable:
            return min(
                reusable,
                key=lambda c: (0 if c.isdigit() and int(c) > min_owned else 1, *_voice_sort_key(c)),
            )

        if len(owned) >= _MAX_VOICES_PER_STAFF:
            return None

        s_idx = int(s) if s.isdigit() and int(s) >= 1 else 1
        blocked = other_staves_voices | busy | owned
        pool = list(range((s_idx - 1) * _MAX_VOICES_PER_STAFF + 1, s_idx * _MAX_VOICES_PER_STAFF + 1))
        pool.extend(range(1, max(33, min_owned + 33) + 1))
        for cand_int in pool:
            if cand_int <= min_owned:
                continue
            cand_str = str(cand_int)
            if cand_str not in blocked:
                owned.add(cand_str)
                used_s.add(cand_str)
                return cand_str
        return None

    for m_idx, (measure, evs) in enumerate(zip(measures, measure_events, strict=True)):
        m_num = measure.get("number", str(m_idx + 1))
        intervals_by_voice: dict[str, list[_AtomicEvent]] = {}
        m_by_v: dict[str, list[_AtomicEvent]] = {}
        for ev in evs:
            intervals_by_voice.setdefault(ev.voice, []).append(ev)
            m_by_v.setdefault(ev.voice, []).append(ev)

        touched_voices: set[str] = set()
        exempt_v = exempt_by_measure[m_idx]

        for v in sorted(m_by_v.keys(), key=_voice_sort_key):
            if v in exempt_v:
                continue
            v_evs = m_by_v[v]
            if len(v_evs) < 2:
                continue
            placed: list[_AtomicEvent] = []
            for cur_ev in v_evs:
                conflicts = [p for p in placed if _events_overlap(p, cur_ev)]
                if not conflicts:
                    placed.append(cur_ev)
                    continue

                reassign_prev = False
                if len(conflicts) == 1:
                    prev_ev = conflicts[0]
                    prev_protected = prev_ev.has_tm or (prev_ev.has_slur_or_tie and not cur_ev.has_slur_or_tie)
                    if not prev_protected:
                        prefer_cur = (
                            (prev_ev.is_rest and not cur_ev.is_rest)
                            or (prev_ev.staff != dom_staff[v] and cur_ev.staff == dom_staff[v])
                        )
                        if prefer_cur:
                            reassign_prev = True

                target = conflicts[0] if reassign_prev else cur_ev
                new_v = _pick_target_voice(target, intervals_by_voice)
                if new_v is None:
                    log.warning(
                        "Part %s staff %s measure %s: 4-voice cap reached; leaving overlapping voice %s untouched",
                        part_id,
                        target.staff,
                        m_num,
                        v,
                    )
                    if not reassign_prev:
                        placed.append(cur_ev)
                    continue

                old_v = target.voice
                for n in target.all_notes():
                    _set_note_voice(n, new_v)
                    voice_origin_map[id(n)] = target.orig_voice
                if target.has_slur_or_tie:
                    log.debug(
                        "Part %s measure %s: reassigned slurred/tied event from voice %s to %s (staff %s)",
                        part_id,
                        m_num,
                        old_v,
                        new_v,
                        target.staff,
                    )
                else:
                    log.debug(
                        "Part %s measure %s: reassigned overlapping event from voice %s to %s (staff %s)",
                        part_id,
                        m_num,
                        old_v,
                        new_v,
                        target.staff,
                    )
                target.voice = new_v
                if target in intervals_by_voice.get(old_v, ()):
                    intervals_by_voice[old_v].remove(target)
                intervals_by_voice.setdefault(new_v, []).append(target)
                touched_voices.add(old_v)
                touched_voices.add(new_v)
                if reassign_prev:
                    placed.remove(target)
                    placed.append(cur_ev)

        if touched_voices:
            _repair_measure_voice_beams(measure, touched_voices)

    return voice_origin_map


def sanitize_tremolos(root: ET.Element) -> ET.Element:
    """Keep valid single-note ``<tremolo type="single">`` marks (1-8 slashes) and strip invalid ones.

    Preserving only exact ``type="single"`` with ASCII slash counts ``"1".."8"`` on non-rest,
    non-grace notes — and stripping ``"0"``, missing or non-canonical ``type``, two-note
    ``start``/``stop``/``unmeasured`` tremolos, and tremolos on ``<rest/>``/``<grace/>`` notes —
    is a deliberate policy aligned with ``homr 1.0.0`` output (``<tremolo type="single">3</tremolo>``)
    and safe MuseScore 4 import. Pre-existing empty ``<ornaments/>`` and ``<notations/>`` containers
    are left untouched.
    """
    preserved = 0
    removed = 0

    for note in root.findall(".//note"):
        is_rest_or_grace = note.find("rest") is not None or note.find("grace") is not None
        for nt in list(note.findall("notations")):
            nt_had_children = len(nt) > 0
            for orn in list(nt.findall("ornaments")):
                orn_had_children = len(orn) > 0
                for trem in list(orn.findall("tremolo")):
                    is_valid = (
                        not is_rest_or_grace
                        and trem.get("type") == "single"
                        and (trem.text or "").strip() in _VALID_SINGLE_TREMOLO_MARKS
                    )
                    if is_valid:
                        preserved += 1
                    else:
                        orn.remove(trem)
                        removed += 1
                if orn_had_children and len(orn) == 0:
                    nt.remove(orn)
            if nt_had_children and len(nt) == 0:
                note.remove(nt)

    if removed:
        log.info(
            "Sanitized invalid <tremolo> element(s): removed %d (preserved %d single-note tremolo(s))",
            removed,
            preserved,
        )
    elif preserved:
        log.debug("Preserved %d valid single-note <tremolo> element(s)", preserved)
    return root


def _prune_colliding_dynamics_children(dyn: ET.Element) -> int:
    """Keep at most one dynamic symbol inside ``<dynamics>``, preferring standard tags over ``<other-dynamics>``."""
    children = list(dyn)
    if len(children) <= 1:
        if len(children) == 1 and children[0].tag == "other-dynamics" and not (children[0].text or "").strip():
            dyn.remove(children[0])
            return 1
        return 0
    std_children = [ch for ch in children if ch.tag in _STANDARD_DYNAMIC_TAGS]
    if std_children:
        keep = std_children[0]
    else:
        non_empty = [ch for ch in children if ch.tag != "other-dynamics" or (ch.text or "").strip()]
        keep = non_empty[0] if non_empty else children[0]
    removed = 0
    for ch in children:
        if ch is not keep:
            dyn.remove(ch)
            removed += 1
    if keep.tag == "other-dynamics" and not (keep.text or "").strip():
        dyn.remove(keep)
        removed += 1
    return removed


def _is_pure_dynamics_direction(direction: ET.Element) -> tuple[bool, bool]:
    """Return ``(is_pure_dynamics, has_standard_tag)`` for a ``<direction>`` element."""
    dts = direction.findall("direction-type")
    if not dts:
        return False, False
    has_dyn = False
    has_std = False
    for dt in dts:
        if len(dt) == 0:
            continue
        for ch in dt:
            if ch.tag != "dynamics":
                return False, False
            has_dyn = True
            if any(d_ch.tag in _STANDARD_DYNAMIC_TAGS for d_ch in ch):
                has_std = True
    return has_dyn, has_std


def sanitize_dynamics(root: ET.Element) -> ET.Element:
    """Remove colliding children inside ``<dynamics>`` and same-beat duplicate dynamic directions."""
    removed_children = 0
    removed_dirs = 0

    for measure in root.findall(".//measure"):
        for direction in list(measure.findall("direction")):
            for dt in list(direction.findall("direction-type")):
                for dyn in list(dt.findall("dynamics")):
                    removed_children += _prune_colliding_dynamics_children(dyn)
                    if len(dyn) == 0:
                        dt.remove(dyn)
                if len(dt) == 0:
                    direction.remove(dt)
            if direction.find("direction-type") is None and direction.find("sound") is None:
                measure.remove(direction)
                removed_dirs += 1

        # Drop consecutive same-beat pure-dynamics directions on the same staff
        beat_dyn_by_staff: dict[str, tuple[ET.Element, bool]] = {}
        for child in list(measure):
            if child.tag in ("note", "forward", "backup"):
                if child.tag == "note" and child.find("grace") is not None:
                    continue
                beat_dyn_by_staff.clear()
            elif child.tag == "direction":
                is_pure, has_std = _is_pure_dynamics_direction(child)
                if not is_pure:
                    continue
                staff_id = (child.findtext("staff") or "1").strip() or "1"
                prev = beat_dyn_by_staff.get(staff_id)
                if prev is None:
                    beat_dyn_by_staff[staff_id] = (child, has_std)
                else:
                    prev_el, prev_std = prev
                    if has_std and not prev_std:
                        measure.remove(prev_el)
                        beat_dyn_by_staff[staff_id] = (child, has_std)
                    else:
                        measure.remove(child)
                    removed_dirs += 1

    if removed_children or removed_dirs:
        log.info(
            "Sanitized colliding dynamics: removed %d extra symbol(s) and %d duplicate/empty direction(s)",
            removed_children,
            removed_dirs,
        )
    return root


def _remove_slur_and_prune(note: ET.Element, nt: ET.Element, sl: ET.Element) -> None:
    """Remove ``sl`` from ``nt`` and prune ``nt`` from ``note`` if removal left it empty."""
    nt.remove(sl)
    if len(nt) == 0 and nt in list(note):
        note.remove(nt)


def sanitize_slurs(
    root: ET.Element,
    *,
    voice_origin_map: dict[int, str] | None = None,
) -> ET.Element:
    """Pair slurs cleanly per ``(staff, orig_voice)`` and drop orphan stops or unclosed starts.

    When overlap reassignment splits a slur across voices, the pair is stamped with MusicXML
    ``number="6"`` (collision-free with upstream ``homr 1.0.0``, which only emits ``{'1', '2'}``)
    so a second idempotence pass with ``voice_origin_map=None`` re-pairs it via the dedicated
    ``(staff, "__xvoice_6__")`` slot. Single-concurrent-slot limit: overlapping ``number="6"``
    starts on the same staff displace the earlier unclosed start (logged at ``DEBUG``).
    """
    for part in root.findall("part"):
        open_slur: dict[tuple[str, str], tuple[ET.Element, ET.Element, ET.Element, str]] = {}
        for measure in part.findall("measure"):
            m_num = measure.get("number", "?")
            for note in measure.findall("note"):
                staff = (note.findtext("staff") or "1").strip() or "1"
                actual_voice = (note.findtext("voice") or "1").strip() or "1"
                orig_voice = voice_origin_map.get(id(note), actual_voice) if voice_origin_map else actual_voice
                for nt in list(note.findall("notations")):
                    sls = list(nt.findall("slur"))
                    sls.sort(key=lambda s: 0 if s.get("type") == "stop" else 1)
                    if len(sls) > 1:
                        for idx, sl in zip(
                            [i for i, ch in enumerate(nt) if ch.tag == "slur"], sls, strict=False
                        ):
                            nt[idx] = sl
                    for sl in sls:
                        sl_type = sl.get("type")
                        if not voice_origin_map and sl.get("number") == _CROSS_VOICE_SLUR_NUMBER:
                            key = (staff, _CROSS_VOICE_SLUR_SLOT)
                        else:
                            key = (staff, orig_voice)
                        if sl_type == "stop":
                            if key in open_slur:
                                _prev_note, _prev_nt, prev_sl, start_av = open_slur.pop(key)
                                slur_num = _CROSS_VOICE_SLUR_NUMBER if start_av != actual_voice else "1"
                                prev_sl.set("number", slur_num)
                                sl.set("number", slur_num)
                            else:
                                _remove_slur_and_prune(note, nt, sl)
                        elif sl_type == "start":
                            if key in open_slur:
                                prev_note, prev_nt, prev_sl, _prev_av = open_slur.pop(key)
                                if (
                                    prev_sl.get("number") == _CROSS_VOICE_SLUR_NUMBER
                                    or key[1] == _CROSS_VOICE_SLUR_SLOT
                                ):
                                    log.debug(
                                        "Part %s measure %s staff %s: displaced unclosed cross-voice slur number=6 start",
                                        part.get("id", "P1"),
                                        m_num,
                                        staff,
                                    )
                                _remove_slur_and_prune(prev_note, prev_nt, prev_sl)
                            sl.set(
                                "number",
                                _CROSS_VOICE_SLUR_NUMBER if key[1] == _CROSS_VOICE_SLUR_SLOT else "1",
                            )
                            open_slur[key] = (note, nt, sl, actual_voice)
        for prev_note, prev_nt, prev_sl, _prev_av in open_slur.values():
            _remove_slur_and_prune(prev_note, prev_nt, prev_sl)
    return root


def _pitch_key(note: ET.Element) -> tuple[str, str, str]:
    """Return a hashable ``(step, alter, octave)`` key for a ``<note>`` element."""
    return (
        (note.findtext("pitch/step") or "").strip(),
        (note.findtext("pitch/alter") or "").strip(),
        (note.findtext("pitch/octave") or "").strip(),
    )


def _strip_tie(note: ET.Element, tie_type: str) -> None:
    """Remove ``<tie type=tie_type/>`` and ``<notations>/<tied type=tie_type/>`` from ``note``."""
    for tie_el in list(note.findall("tie")):
        if tie_el.get("type") == tie_type:
            note.remove(tie_el)
    for nt in list(note.findall("notations")):
        had_children = len(nt) > 0
        for tied_el in list(nt.findall("tied")):
            if tied_el.get("type") == tie_type:
                nt.remove(tied_el)
        if had_children and len(nt) == 0:
            note.remove(nt)


def _insert_whole_measure_rest(
    measure: ET.Element,
    expected_dur: int,
    *,
    staff_id: str = "1",
    voice_id: str | None = None,
) -> ET.Element:
    """Insert a whole-measure rest on ``staff_id`` before trailing right barlines, keeping cursor consistent."""
    staff_norm = (staff_id or "1").strip() or "1"
    dur_val = max(1, int(expected_dur))

    insert_idx = len(measure)
    while insert_idx > 0:
        ch = measure[insert_idx - 1]
        if ch.tag == "barline" and (ch.get("location") or "right").strip().lower() != "left":
            insert_idx -= 1
        else:
            break

    cursor = 0
    for el in list(measure)[:insert_idx]:
        if el.tag == "backup":
            cursor -= _note_duration(el)
        elif el.tag == "forward" or (el.tag == "note" and el.find("grace") is None and el.find("chord") is None):
            cursor += _note_duration(el)

    if cursor > 0:
        backup_el = ET.Element("backup")
        ET.SubElement(backup_el, "duration").text = str(cursor)
        measure.insert(insert_idx, backup_el)
        insert_idx += 1
    elif cursor < 0:
        forward_el = ET.Element("forward")
        ET.SubElement(forward_el, "duration").text = str(-cursor)
        measure.insert(insert_idx, forward_el)
        insert_idx += 1

    if voice_id is None:
        staff_num = int(staff_norm) if staff_norm.isdigit() and int(staff_norm) >= 1 else 1
        used_other_voices = {
            (n.findtext("voice") or "1").strip() or "1"
            for n in measure.findall("note")
            if ((n.findtext("staff") or "1").strip() or "1") != staff_norm
        }
        for fwd in measure.findall("forward"):
            f_voice = (fwd.findtext("voice") or "").strip()
            if f_voice and ((fwd.findtext("staff") or "1").strip() or "1") != staff_norm:
                used_other_voices.add(f_voice)
        cand = (staff_num - 1) * 4 + 1
        while str(cand) in used_other_voices:
            cand += 1
        chosen_voice = str(cand)
    else:
        chosen_voice = (voice_id or "1").strip() or "1"

    rest_note = ET.Element("note")
    ET.SubElement(rest_note, "rest", {"measure": "yes"})
    ET.SubElement(rest_note, "duration").text = str(dur_val)
    ET.SubElement(rest_note, "voice").text = chosen_voice
    ET.SubElement(rest_note, "staff").text = staff_norm
    measure.insert(insert_idx, rest_note)
    return rest_note


def _make_whole_rest_measure(
    number: str,
    expected_dur: int,
    *,
    staves: int = 1,
    divisions: int | None = None,
    time_sig: tuple[str, str] | None = None,
) -> ET.Element:
    """Create a whole-measure rest ``<measure>`` covering all ``1..max(1, staves)`` staves."""
    m = ET.Element("measure", {"number": str(number)})
    if divisions is not None or time_sig is not None:
        attrs = ET.SubElement(m, "attributes")
        if divisions is not None:
            d_el = ET.Element("divisions")
            d_el.text = str(max(1, int(divisions)))
            _insert_attr_child_in_order(attrs, d_el)
        if time_sig is not None:
            t_el = ET.Element("time")
            ET.SubElement(t_el, "beats").text = str(time_sig[0])
            ET.SubElement(t_el, "beat-type").text = str(time_sig[1])
            _insert_attr_child_in_order(attrs, t_el)
    for s in range(1, max(1, int(staves)) + 1):
        _insert_whole_measure_rest(m, expected_dur, staff_id=str(s))
    return m


def sanitize_orphan_grace_notes(root: ET.Element) -> ET.Element:
    """Remove unanchored ``<grace/>`` notes in voices/measures with no pitched principal note.

    When a ``(staff, voice)`` group within a measure contains only ``<grace/>`` notes
    (and no pitched principal notes), MuseScore 4 rejects or corrupts the measure
    (e.g. ``[2009] Incomplete measure``). This pass removes such unanchored grace notes,
    repairs any ties attached to them, and inserts a whole-measure rest if the affected
    staff becomes completely empty in that measure.
    """
    parts = root.findall("part") or [root]
    removed_graces = 0
    inserted_rests = 0
    affected_measures: set[int] = set()

    for part in parts:
        divisions: int = 1
        beats: int = 4
        beat_type: int = 4
        measures = part.findall("measure")
        if not measures and part is root:
            measures = root.findall(".//measure")

        dangling_tie_starts: dict[tuple[str, str], set[tuple[str, str, str]]] = {}
        last_pitched_event_by_sv: dict[tuple[str, str], list[ET.Element]] = {}

        for measure in measures:
            for attr in measure.findall("attributes"):
                d_txt = (attr.findtext("divisions") or "").strip()
                if d_txt.isdigit() and int(d_txt) > 0:
                    divisions = int(d_txt)
                for time_el in attr.findall("time"):
                    b_txt = (time_el.findtext("beats") or "").strip()
                    bt_txt = (time_el.findtext("beat-type") or "").strip()
                    if b_txt.isdigit() and int(b_txt) > 0:
                        beats = int(b_txt)
                    if bt_txt.isdigit() and int(bt_txt) > 0:
                        beat_type = int(bt_txt)

            sv_groups: dict[tuple[str, str], list[ET.Element]] = {}
            for note in measure.findall("note"):
                staff = (note.findtext("staff") or "1").strip() or "1"
                voice = (note.findtext("voice") or "1").strip() or "1"
                sv_groups.setdefault((staff, voice), []).append(note)

            affected_staves: set[str] = set()

            for sv_key, sv_notes in sv_groups.items():
                staff, _voice = sv_key
                graces = [n for n in sv_notes if n.find("grace") is not None]
                pitched_principals = [
                    n for n in sv_notes if n.find("grace") is None and n.find("rest") is None
                ]

                if pitched_principals:
                    pitched_events: list[list[ET.Element]] = []
                    for n in pitched_principals:
                        if n.find("chord") is not None and pitched_events:
                            pitched_events[-1].append(n)
                        else:
                            pitched_events.append([n])

                    pending_stops = dangling_tie_starts.pop(sv_key, None)
                    if pending_stops:
                        for n in pitched_events[0]:
                            if _pitch_key(n) in pending_stops:
                                _strip_tie(n, "stop")

                    last_pitched_event_by_sv[sv_key] = pitched_events[-1]
                elif graces:
                    for g in graces:
                        p_key = _pitch_key(g)
                        has_stop = any(t.get("type") == "stop" for t in g.findall("tie")) or any(
                            t.get("type") == "stop" for t in g.findall("./notations/tied")
                        )
                        if has_stop:
                            for prev_n in last_pitched_event_by_sv.get(sv_key, ()):
                                if _pitch_key(prev_n) == p_key:
                                    _strip_tie(prev_n, "start")

                        has_start = any(t.get("type") == "start" for t in g.findall("tie")) or any(
                            t.get("type") == "start" for t in g.findall("./notations/tied")
                        )
                        if has_start:
                            dangling_tie_starts.setdefault(sv_key, set()).add(p_key)

                        measure.remove(g)
                        removed_graces += 1

                    affected_staves.add(staff)
                    affected_measures.add(id(measure))
                else:
                    dangling_tie_starts.pop(sv_key, None)
                    last_pitched_event_by_sv.pop(sv_key, None)

            for staff_id in sorted(affected_staves, key=lambda s: int(s) if s.isdigit() else 1):
                has_staff_note = any(
                    ((n.findtext("staff") or "1").strip() or "1") == staff_id
                    for n in measure.findall("note")
                )
                if has_staff_note:
                    continue

                expected_dur = max(1, int(round(divisions * beats * 4 / max(1, beat_type))))
                _insert_whole_measure_rest(measure, expected_dur, staff_id=staff_id)
                inserted_rests += 1

    if removed_graces:
        log.info(
            "Sanitized %d unanchored <grace/> note(s) across %d measure(s) (inserted %d whole-measure rest(s))",
            removed_graces,
            len(affected_measures),
            inserted_rests,
        )
    return root



def _part_declared_staves(part: ET.Element) -> int:
    """Return the maximum staff count declared or referenced in ``part`` (minimum 1)."""
    max_staves = 1
    measures = part.findall("measure")
    if not measures and part.tag != "part":
        measures = part.findall(".//measure")
    for m in measures:
        for attrs in m.findall("attributes"):
            st_txt = (attrs.findtext("staves") or "").strip()
            if st_txt.isdigit() and int(st_txt) > max_staves:
                max_staves = int(st_txt)
            for clef in attrs.findall("clef"):
                num_txt = (clef.get("number") or "").strip()
                if num_txt.isdigit() and int(num_txt) > max_staves:
                    max_staves = int(num_txt)
        for note in m.findall("note"):
            s_txt = (note.findtext("staff") or "").strip()
            if s_txt.isdigit() and int(s_txt) > max_staves:
                max_staves = int(s_txt)
    return max_staves


def _normalize_part_staves(part: ET.Element) -> int:
    """Ensure multi-staff parts declare ``<staves>``, ``<part-symbol>``, and clefs on measure 1."""
    max_staves = _part_declared_staves(part)
    measures = part.findall("measure")
    if not measures and part.tag != "part":
        measures = part.findall(".//measure")
    if max_staves <= 1 or not measures:
        return max_staves

    m0 = measures[0]
    m0_attrs = m0.findall("attributes")
    if m0_attrs:
        first_attrs = m0_attrs[0]
    else:
        first_attrs = ET.Element("attributes")
        ins_idx = 1 if len(m0) > 0 and m0[0].tag == "print" else 0
        m0.insert(ins_idx, first_attrs)

    staves_els = [st for a in m0.findall("attributes") for st in a.findall("staves")]
    if staves_els:
        staves_els[0].text = str(max_staves)
        for extra_attr in m0.findall("attributes"):
            for extra_st in list(extra_attr.findall("staves")):
                if extra_st is not staves_els[0]:
                    extra_attr.remove(extra_st)
    else:
        st_el = ET.Element("staves")
        st_el.text = str(max_staves)
        _insert_attr_child_in_order(first_attrs, st_el)

    has_m0_ps = any(a.find("part-symbol") is not None for a in m0.findall("attributes"))
    if not has_m0_ps:
        for m in measures[1:]:
            ps = m.find("./attributes/part-symbol")
            if ps is not None:
                _insert_attr_child_in_order(first_attrs, copy.deepcopy(ps))
                break

    clef_target_attrs = next((a for a in m0.findall("attributes") if a.find("clef") is not None), first_attrs)
    present_clefs: set[str] = set()
    for a in m0.findall("attributes"):
        for c in a.findall("clef"):
            present_clefs.add((c.get("number") or "").strip() or "1")

    for s in range(1, max_staves + 1):
        s_str = str(s)
        if s_str in present_clefs:
            continue
        found_clef: ET.Element | None = None
        for m in measures[1:]:
            for a in m.findall("attributes"):
                for c in a.findall("clef"):
                    c_num = (c.get("number") or "").strip() or "1"
                    if c_num == s_str:
                        found_clef = copy.deepcopy(c)
                        found_clef.set("number", s_str)
                        break
                if found_clef is not None:
                    break
            if found_clef is not None:
                break
        if found_clef is None:
            found_clef = ET.Element("clef", {"number": s_str})
            sign_val, line_val = ("G", "2") if s == 1 else ("F", "4")
            ET.SubElement(found_clef, "sign").text = sign_val
            ET.SubElement(found_clef, "line").text = line_val
        _insert_attr_child_in_order(clef_target_attrs, found_clef)

    for a in list(m0.findall("attributes")):
        if len(a) == 0:
            m0.remove(a)

    for m in measures[1:]:
        for a in list(m.findall("attributes")):
            for tag in ("staves", "part-symbol"):
                for el in list(a.findall(tag)):
                    a.remove(el)
            if len(a) == 0:
                m.remove(a)

    return max_staves


def ensure_complete_measures(root: ET.Element) -> ET.Element:
    """Normalize part staff counts and fill any staff missing notes/rests with whole-measure rests."""
    parts = root.findall("part") or [root]
    filled_staves = 0
    filled_bars = 0

    for part in parts:
        measures = part.findall("measure")
        if not measures and part is root:
            measures = root.findall(".//measure")
        if not measures:
            continue

        part_staves = _normalize_part_staves(part)
        divisions = 1
        beats = 4
        beat_type = 4

        for measure in measures:
            for attr in measure.findall("attributes"):
                d_txt = (attr.findtext("divisions") or "").strip()
                if d_txt.isdigit() and int(d_txt) > 0:
                    divisions = int(d_txt)
                for time_el in attr.findall("time"):
                    b_txt = (time_el.findtext("beats") or "").strip()
                    bt_txt = (time_el.findtext("beat-type") or "").strip()
                    if b_txt.isdigit() and int(b_txt) > 0:
                        beats = int(b_txt)
                    if bt_txt.isdigit() and int(bt_txt) > 0:
                        beat_type = int(bt_txt)

            covered: set[str] = set()
            for note in measure.findall("note"):
                if note.find("grace") is None:
                    covered.add((note.findtext("staff") or "1").strip() or "1")
            for fwd in measure.findall("forward"):
                covered.add((fwd.findtext("staff") or "1").strip() or "1")

            expected_dur = max(1, int(round(divisions * beats * 4 / max(1, beat_type))))
            bar_filled = False
            for s in range(1, part_staves + 1):
                s_id = str(s)
                if s_id not in covered:
                    _insert_whole_measure_rest(measure, expected_dur, staff_id=s_id)
                    filled_staves += 1
                    bar_filled = True
            if bar_filled:
                filled_bars += 1

    if filled_staves:
        log.info(
            "Filled %d missing staff whole-measure rest(s) across %d incomplete measure(s)",
            filled_staves,
            filled_bars,
        )
    return root


def reconcile_part_measure_counts(root: ET.Element) -> ET.Element:
    """Pad shorter ``<part>`` elements with trailing whole-rest measures so all parts share the same measure count."""
    parts = root.findall("part")
    if len(parts) < 2:
        return root

    part_measures = [p.findall("measure") for p in parts]
    counts = [len(ms) for ms in part_measures]
    max_bars = max(counts)
    if min(counts) == max_bars:
        return root

    ref_idx = counts.index(max_bars)
    ref_ts_timeline: list[tuple[str, str]] = []
    ref_ts: tuple[str, str] = ("4", "4")
    for m in part_measures[ref_idx]:
        for t in m.findall("./attributes/time"):
            b = (t.findtext("beats") or "").strip()
            bt = (t.findtext("beat-type") or "").strip()
            if b.isdigit() and bt.isdigit() and int(b) > 0 and int(bt) > 0:
                ref_ts = (b, bt)
        ref_ts_timeline.append(ref_ts)

    for p, ms in zip(parts, part_measures, strict=False):
        if len(ms) >= max_bars:
            continue
        cur_div = 1
        cur_ts: tuple[str, str] = ("4", "4")
        part_staves = _part_declared_staves(p)
        for m in ms:
            for a in m.findall("attributes"):
                d_txt = (a.findtext("divisions") or "").strip()
                if d_txt.isdigit() and int(d_txt) > 0:
                    cur_div = int(d_txt)
                for t in a.findall("time"):
                    b = (t.findtext("beats") or "").strip()
                    bt = (t.findtext("beat-type") or "").strip()
                    if b.isdigit() and bt.isdigit() and int(b) > 0 and int(bt) > 0:
                        cur_ts = (b, bt)

        actual_count = len(ms)
        for mi in range(actual_count, max_bars):
            target_ts = ref_ts_timeline[mi]
            emit_ts = target_ts if (mi == 0 or target_ts != cur_ts) else None
            emit_div = cur_div if (actual_count == 0 and mi == 0) else None
            b_str, bt_str = target_ts
            expected_dur = max(1, int(round(cur_div * int(b_str) * 4 / max(1, int(bt_str)))))
            p.append(
                _make_whole_rest_measure(
                    str(mi + 1),
                    expected_dur,
                    staves=part_staves,
                    divisions=emit_div,
                    time_sig=emit_ts,
                )
            )
            cur_ts = target_ts

        padded = max_bars - actual_count
        log.warning(
            "Part %s has %d measure(s), expected %d — padded %d trailing whole-rest measure(s)",
            p.get("id", "?"),
            actual_count,
            max_bars,
            padded,
        )

    return root


def sanitize_non_dyadic_forwards(root: ET.Element) -> ET.Element:
    """Snap non-dyadic ``<forward>`` durations to the 1/128-whole-note grid while preserving anchor jumps."""
    snapped_count = 0
    removed_count = 0
    parts = root.findall("part") or [root]

    for part in parts:
        part_id = part.get("id", "?")
        divisions = 1
        measures = part.findall("measure")
        if not measures and part is root:
            measures = root.findall(".//measure")

        for measure in measures:
            if measure.find("forward") is None:
                for attrs in measure.findall("attributes"):
                    d_txt = (attrs.findtext("divisions") or "").strip()
                    if d_txt.isdigit() and int(d_txt) > 0:
                        divisions = int(d_txt)
                continue

            old_cursor = 0
            new_cursor = 0
            snap_map: dict[int, int] = {0: 0}
            post_backup = False
            had_anchor_el = False
            pre_backup_old = 0
            m_snapped = 0
            m_removed = 0
            m_num = measure.get("number", "?")

            for el in list(measure):
                if el.tag == "attributes":
                    d_txt = (el.findtext("divisions") or "").strip()
                    if d_txt.isdigit() and int(d_txt) > 0:
                        divisions = int(d_txt)
                    if post_backup:
                        had_anchor_el = True
                elif el.tag in ("direction", "harmony", "barline"):
                    if post_backup:
                        had_anchor_el = True
                elif el.tag == "note":
                    if el.find("grace") is not None or el.find("chord") is not None:
                        continue
                    d = _note_duration(el)
                    old_cursor += d
                    new_cursor += d
                    snap_map[old_cursor] = new_cursor
                    post_backup = False
                    had_anchor_el = False
                elif el.tag == "forward":
                    step = divisions // math.gcd(divisions, 32)
                    old_d = _note_duration(el)
                    old_target = old_cursor + old_d
                    new_target_raw = new_cursor + old_d

                    if step <= 1:
                        desired_target = new_target_raw
                    elif (
                        post_backup
                        and (had_anchor_el or old_target == pre_backup_old)
                        and old_target in snap_map
                        and snap_map[old_target] >= new_cursor
                    ):
                        desired_target = snap_map[old_target]
                    elif new_target_raw % step == 0 or (old_d % step == 0 and new_cursor == old_cursor):
                        desired_target = new_target_raw
                    else:
                        desired_target = max(new_cursor, int(round(new_target_raw / step)) * step)

                    new_d = desired_target - new_cursor
                    if old_d > 0 and new_d <= 0:
                        measure.remove(el)
                        old_cursor = old_target
                        snap_map[old_cursor] = new_cursor
                        m_removed += 1
                    else:
                        if new_d != old_d:
                            dur_el = el.find("duration")
                            if dur_el is not None:
                                dur_el.text = str(new_d)
                            m_snapped += 1
                        old_cursor = old_target
                        new_cursor = desired_target
                        snap_map[old_cursor] = new_cursor
                    post_backup = False
                    had_anchor_el = False
                elif el.tag == "backup":
                    pre_backup_old = old_cursor
                    old_b = _note_duration(el)
                    target_old = max(0, old_cursor - old_b)
                    target_new = snap_map.get(target_old, max(0, new_cursor - old_b))
                    new_b = max(0, new_cursor - target_new)
                    if new_b == 0 and old_b > 0:
                        measure.remove(el)
                    else:
                        dur_el = el.find("duration")
                        if dur_el is not None and new_b != old_b:
                            dur_el.text = str(new_b)
                    old_cursor = target_old
                    new_cursor = target_new
                    post_backup = True
                    had_anchor_el = False

            snapped_count += m_snapped
            removed_count += m_removed
            if m_snapped or m_removed:
                log.debug(
                    "Part %s measure %s (div=%d): snapped %d and removed %d non-dyadic <forward> element(s)",
                    part_id,
                    m_num,
                    divisions,
                    m_snapped,
                    m_removed,
                )

    if snapped_count or removed_count:
        log.info(
            "Sanitized non-dyadic <forward> durations: snapped %d, removed %d",
            snapped_count,
            removed_count,
        )
    return root


def sanitize_score(root: ET.Element) -> ET.Element:
    """Fix invalid tremolos, same-voice overlaps, unclosed tuplets, non-dyadic forwards, dynamics, grace notes, incomplete bars, and unpaired slurs for MuseScore 4."""
    sanitize_tremolos(root)

    origin_map: dict[int, str] = {}
    parts = root.findall("part") or [root]
    for part in parts:
        origin_map.update(resolve_same_voice_overlaps(part))
        sanitize_part_tuplets(part)
    sanitize_non_dyadic_forwards(root)
    sanitize_dynamics(root)
    sanitize_orphan_grace_notes(root)
    reconcile_part_measure_counts(root)
    ensure_complete_measures(root)
    return sanitize_slurs(root, voice_origin_map=origin_map)
