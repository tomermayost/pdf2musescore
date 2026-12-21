"""Integration: 22-score real-world rhythm & MuseScore 4 stress-test corpus (Issue #110).

Downloads pinned, SHA-256-verified public-domain assets (5 historical scans from
``liebharc/sheet-music-photos`` + 17 CC0 voice+piano scores from ``OpenScore/Lieder``)
into ``tmp/datasets/rhythm_stress_corpus/`` (zero binary PDFs in Git), renders
``.mscx`` sources to cached PDFs via MuseScore 4, and evaluates 5 strict quality stages:

  1. ``xml_defects``   — zero defects from ``inspect_musicxml_rhythm_defects``
  2. ``idempotency``   — ``sanitize_score`` is idempotent on a second pass
  3. ``export_mscz``   — MuseScore 4 CLI exports cleanly to a valid ``.mscz`` zip
  4. ``reload_mscz``   — MuseScore 4 CLI reloads ``.mscz -> .mscx`` cleanly
  5. ``garbage_rests`` — zero synthesized garbage rests absent from source XML

Usage (run single-process — never ``-n auto``, as MuseScore shares ``%LOCALAPPDATA%`` logs):
    pytest -o addopts="" tests/integration/test_rhythm_stress_corpus.py

Environment flags:
    PDF2MUSESCORE_FULL_RHYTHM_STRESS=1  Run all 22 scores (default: 10-score representative subset).
    PDF2MUSESCORE_REQUIRE_STRESS=1      Fail instead of skipping when offline or MuseScore 4 absent.
    PDF2MUSESCORE_STRICT_STRESS=1       Disable ``xfail_stages`` (require 22/22 hard PASS).
"""

from __future__ import annotations

import importlib.metadata
import logging
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter

import pytest

from pdf2musescore.config import AppConfig
from pdf2musescore.deps import MUSESCORE, find_tool
from pdf2musescore.exporters.musescore import MuseScoreExporter, _read_recent_musescore_error
from pdf2musescore.musicxml import merge as xml_merge
from pdf2musescore.musicxml import sanitize as xml_sanitize
from pdf2musescore.options import ConversionOptions
from pdf2musescore.pipeline import Pipeline
from tests.helpers.golden_corpus import CorpusUnavailableError
from tests.helpers.paths import ROOT, resolve_local_models_dir
from tests.helpers.rhythm_assertions import (
    check_sanitization_idempotent,
    inspect_musicxml_rhythm_defects,
    scan_mscx_garbage_rests,
)
from tests.helpers.rhythm_stress_corpus import (
    BaselineEnv,
    StressEntry,
    detect_musescore_version,
    env_flag_enabled,
    evaluate_stage_contract,
    load_stress_entries,
    prepare_stress_input_pdf,
)

log = logging.getLogger(__name__)
OUT = ROOT / "tmp" / "integration" / "rhythm_stress_corpus"

pytestmark = pytest.mark.integration

_DEFAULT_IDS: tuple[str, ...] = (
    # All 6 active homr 1.0.0 failure / garbage-rest scores
    "H01_ia-b10310472-p3",
    "L05_17_2_Harmonie_du_Soir",
    "L08_31_1_Gestillte_Sehnsucht",
    "L12_49_10_Deux_ancolies",
    "L15_06_3_Le_Jet_d_Eau_p3-5",
    "L17_12_2_Liebesglut_p3-5",
    # 1 latent-defect historical scan
    "H02_slub-322782554-p11",
    # 3 diverse clean controls (historical scan, quintuplets, multi-page Lieder)
    "H03_ia-allegretto-p50",
    "H05_slub-484487566-p59",
    "L01_02_3_Liebeszauber",
)


def _selected_entries() -> tuple[BaselineEnv, list[StressEntry]]:
    if env_flag_enabled("PDF2MUSESCORE_FULL_RHYTHM_STRESS"):
        return load_stress_entries()
    baseline_env, entries = load_stress_entries(ids=_DEFAULT_IDS)
    assert len(entries) == len(_DEFAULT_IDS), (
        f"Missing default rhythm stress IDs: expected {len(_DEFAULT_IDS)}, got {len(entries)}"
    )
    return baseline_env, entries


_BASELINE_ENV, _ENTRIES = _selected_entries()


def _subprocess_kwargs() -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            kwargs["creationflags"] = flags
    return kwargs


_STEP_SEMITONES: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_MSCX_GRACE_TAGS: frozenset[str] = frozenset(
    {
        "acciaccatura",
        "appoggiatura",
        "grace4",
        "grace8after",
        "grace16",
        "grace16after",
        "grace32",
        "grace32after",
    }
)


def _count_pitched_non_grace_notes(root: ET.Element) -> int:
    return sum(
        1 for n in root.findall(".//note") if n.find("rest") is None and n.find("grace") is None
    )


def _part_staff_counts(root: ET.Element) -> list[int]:
    counts: list[int] = []
    for part in root.findall("part"):
        st_txt = (part.findtext("./measure[1]/attributes/staves") or "").strip()
        n_st = int(st_txt) if st_txt.isdigit() and int(st_txt) > 0 else max(
            (int(el.text.strip()) for el in part.findall(".//note/staff") if el.text and el.text.strip().isdigit()),
            default=1,
        )
        counts.append(max(1, n_st))
    return counts


def _verify_overlap_touched_concert_pitches(
    entry_id: str,
    pred_root: ET.Element,
    reloaded_mscx: ET.Element,
    touched_measures: set[tuple[int, int]],
) -> None:
    """Assert zero pitched-note drops across overlap-touched measures by 0-based index (R2-7)."""
    if not touched_measures:
        return
    pred_parts = pred_root.findall("part")
    mscx_staves = reloaded_mscx.findall(".//Score/Staff")
    counts = _part_staff_counts(pred_root)
    offsets: list[int] = []
    cur_off = 0
    for n_st in counts:
        offsets.append(cur_off)
        cur_off += n_st

    for pi, part in enumerate(pred_parts):
        p_ms = part.findall("measure")
        st_slice = mscx_staves[offsets[pi] : offsets[pi] + counts[pi]]
        for si, st in enumerate(st_slice):
            mscx_m_count = len(st.findall("Measure"))
            assert mscx_m_count == len(p_ms), (
                f"{entry_id} P{pi + 1} S{si + 1}: measure count mismatch (mscx={mscx_m_count} != xml={len(p_ms)})"
            )

    for pi, mi in sorted(touched_measures):
        if pi >= len(pred_parts):
            continue
        p_ms = pred_parts[pi].findall("measure")
        if mi >= len(p_ms):
            continue
        tr_semi = 0
        for m in p_ms[: mi + 1]:
            for tr in m.findall("./attributes/transpose"):
                ch_txt = (tr.findtext("chromatic") or "0").strip()
                oc_txt = (tr.findtext("octave-change") or "0").strip()
                ch_val = int(ch_txt) if ch_txt.lstrip("-").isdigit() else 0
                oc_val = int(oc_txt) if oc_txt.lstrip("-").isdigit() else 0
                tr_semi = ch_val + 12 * oc_val

        pred_counter: Counter[int] = Counter()
        for n in p_ms[mi].findall("note"):
            if n.find("rest") is not None or n.find("unpitched") is not None or n.find("grace") is not None:
                continue
            p_el = n.find("pitch")
            if p_el is None:
                continue
            step = (p_el.findtext("step") or "").strip().upper()
            oct_txt = (p_el.findtext("octave") or "").strip()
            alt_txt = (p_el.findtext("alter") or "0").strip()
            if step in _STEP_SEMITONES and oct_txt.lstrip("-").isdigit():
                midi = _STEP_SEMITONES[step] + int(round(float(alt_txt))) + 12 * (int(oct_txt) + 1) + tr_semi
                pred_counter[midi] += 1

        mscx_counter: Counter[int] = Counter()
        for st in mscx_staves[offsets[pi] : offsets[pi] + counts[pi]]:
            m_el = st.findall("Measure")[mi]
            for chord in m_el.findall(".//Chord"):
                if any(ch.tag in _MSCX_GRACE_TAGS for ch in chord):
                    continue
                for note in chord.findall("Note"):
                    pt = (note.findtext("pitch") or "").strip()
                    if pt.lstrip("-").isdigit():
                        mscx_counter[int(pt)] += 1

        assert sum(mscx_counter.values()) >= sum(pred_counter.values()), (
            f"{entry_id} P{pi + 1} M{mi + 1}: mscx pitched count {sum(mscx_counter.values())} "
            f"< pred {sum(pred_counter.values())}"
        )
        missing = pred_counter - mscx_counter
        assert not missing, (
            f"{entry_id} P{pi + 1} M{mi + 1}: concert MIDI pitch(es) dropped after reload: {dict(missing)}"
        )


@pytest.mark.parametrize("entry", _ENTRIES, ids=[e.entry_id for e in _ENTRIES])
def test_rhythm_stress_corpus_entry(entry: StressEntry, monkeypatch: pytest.MonkeyPatch) -> None:
    require_stress = env_flag_enabled("PDF2MUSESCORE_REQUIRE_STRESS")
    strict_stress = env_flag_enabled("PDF2MUSESCORE_STRICT_STRESS")

    ms_exe = find_tool(MUSESCORE)
    if ms_exe is None:
        msg = "MuseScore 4 CLI not found; required for rhythm stress corpus"
        if require_stress:
            raise AssertionError(msg)
        pytest.skip(msg)

    ms_ver = detect_musescore_version(ms_exe, probe_dir=OUT / "_probe")
    if require_stress and ms_ver is None:
        raise AssertionError(
            "Could not detect MuseScore 4 version while PDF2MUSESCORE_REQUIRE_STRESS=1"
        )
    homr_ver = importlib.metadata.version("homr")
    env_matches = homr_ver == _BASELINE_ENV.homr and ms_ver == _BASELINE_ENV.musescore
    env_detail = (
        f"homr={homr_ver} (baseline {_BASELINE_ENV.homr}), "
        f"musescore={ms_ver} (baseline {_BASELINE_ENV.musescore})"
    )

    try:
        in_pdf = prepare_stress_input_pdf(
            entry,
            musescore_exe=ms_exe,
            musescore_version=ms_ver,
        )
    except CorpusUnavailableError as exc:
        if require_stress:
            raise
        pytest.skip(f"Stress corpus asset unavailable offline: {exc}")

    # Preconditions (NEVER masked by xfail_stages)
    safe_slug = entry.entry_id.replace("/", "__")
    work_dir = OUT / "work" / safe_slug
    shutil.rmtree(work_dir, ignore_errors=True)

    pred_xml = OUT / "outputs" / f"{safe_slug}.musicxml"
    out_mscz = OUT / "outputs" / f"{safe_slug}.mscz"
    reloaded_mscx = OUT / "reloaded" / f"{safe_slug}.mscx"
    pred_xml.parent.mkdir(parents=True, exist_ok=True)
    reloaded_mscx.parent.mkdir(parents=True, exist_ok=True)
    out_mscz.unlink(missing_ok=True)
    reloaded_mscx.unlink(missing_ok=True)

    local_touched_by_part_id: dict[int, set[int]] = {}
    overlap_touched_measures: set[tuple[int, int]] = set()
    collecting_overlaps = True
    real_resolve_overlaps = xml_sanitize.resolve_same_voice_overlaps
    real_merge_scores = xml_merge.merge_scores

    def _spy_resolve_overlaps(part: ET.Element) -> dict[int, str]:
        origin = real_resolve_overlaps(part)
        if collecting_overlaps and origin:
            touched_ids = set(origin.keys())
            m_indices = {
                mi
                for mi, m in enumerate(part.findall("measure"))
                if any(id(n) in touched_ids for n in m.findall("note"))
            }
            if m_indices:
                local_touched_by_part_id[id(part)] = m_indices
        return origin

    def _spy_merge_scores(roots, *args, **kwargs):
        if collecting_overlaps and roots:
            n_base = len(roots[0].findall("part"))
            part_offsets = [0] * n_base
            for r in roots:
                r_parts = r.findall("part")[:n_base]
                for pi, r_part in enumerate(r_parts):
                    for local_mi in local_touched_by_part_id.get(id(r_part), ()):
                        overlap_touched_measures.add((pi, part_offsets[pi] + local_mi))
                for pi, r_part in enumerate(r_parts):
                    part_offsets[pi] += len(r_part.findall("measure"))
        return real_merge_scores(roots, *args, **kwargs)

    monkeypatch.setattr(xml_sanitize, "resolve_same_voice_overlaps", _spy_resolve_overlaps)
    monkeypatch.setattr(xml_merge, "merge_scores", _spy_merge_scores)

    cfg = AppConfig(
        work_dir=work_dir,
        models_dir=resolve_local_models_dir(),
        render_dpi=entry.dpi,
        musescore_path=ms_exe,
    )
    opts = ConversionOptions(render_dpi=entry.dpi)
    result_path = Pipeline(cfg).convert(
        in_pdf,
        pred_xml,
        pages_spec=entry.pages_spec,
        options=opts,
    )
    collecting_overlaps = False
    assert result_path.is_file(), f"{entry.entry_id}: Pipeline did not write output XML"

    pred_root = ET.parse(pred_xml).getroot()
    parts = pred_root.findall("part")
    assert len(parts) >= 1, f"{entry.entry_id}: produced 0 parts"
    note_count = _count_pitched_non_grace_notes(pred_root)
    assert note_count >= entry.min_notes, (
        f"{entry.entry_id}: note_count {note_count} dropped below min_notes {entry.min_notes}"
    )

    # Evaluated stages with explicit blocked-stage tracking
    evaluated: list[str] = []
    failed: dict[str, str] = {}
    blocked: list[str] = []

    evaluated.append("xml_defects")
    defect_rep = inspect_musicxml_rhythm_defects(pred_root)
    if not defect_rep.is_clean:
        failed["xml_defects"] = defect_rep.summary()

    evaluated.append("idempotency")
    idem_ok, idem_diff = check_sanitization_idempotent(pred_root)
    if not idem_ok:
        failed["idempotency"] = idem_diff.splitlines()[0] if idem_diff else "non-idempotent"

    evaluated.append("export_mscz")
    try:
        MuseScoreExporter(ms_exe).export(pred_xml, out_mscz)
        if not zipfile.is_zipfile(out_mscz):
            failed["export_mscz"] = "output .mscz is not a valid zip archive"
    except Exception as exc:
        failed["export_mscz"] = f"{type(exc).__name__}: {exc}"

    if "export_mscz" in failed:
        blocked.extend(("reload_mscz", "garbage_rests"))
    else:
        evaluated.append("reload_mscz")
        t_rel = time.time()
        res = subprocess.run(
            [str(ms_exe), "-o", str(reloaded_mscx), str(out_mscz)],
            capture_output=True,
            text=True,
            timeout=300,
            **_subprocess_kwargs(),
        )
        if res.returncode != 0 or not reloaded_mscx.is_file():
            detail = _read_recent_musescore_error(t_rel) or f"rc={res.returncode}"
            failed["reload_mscz"] = detail
            blocked.append("garbage_rests")
        else:
            evaluated.append("garbage_rests")
            reloaded_root = ET.parse(reloaded_mscx).getroot()
            garb_rep = scan_mscx_garbage_rests(pred_root, reloaded_root)
            if not garb_rep.is_clean:
                failed["garbage_rests"] = f"synthesized={garb_rep.synthesized_rests[:5]}"
            _verify_overlap_touched_concert_pitches(
                entry.entry_id,
                pred_root,
                reloaded_root,
                overlap_touched_measures,
            )

    outcome = evaluate_stage_contract(
        entry,
        evaluated=evaluated,
        failed=failed,
        blocked=blocked,
        strict_stress=strict_stress,
        env_matches=env_matches,
        env_detail=env_detail,
    )
    if outcome.action == "pass":
        return
    if outcome.action == "skip":
        log.warning("%s", outcome.message)
        pytest.skip(outcome.message)
    if outcome.action == "xfail":
        pytest.xfail(outcome.message)
    pytest.fail(outcome.message)
