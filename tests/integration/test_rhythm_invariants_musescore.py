"""Integration: Fast direct MuseScore 4 rhythm & garbage-rest synthetic matrix (plus bundled Bach control).

Usage (run single-process — never ``-n auto``):
    pytest -o addopts="" tests/integration/test_rhythm_invariants_musescore.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from pdf2musescore.deps import MUSESCORE, find_tool
from pdf2musescore.exporters.musescore import MuseScoreExporter, _read_recent_musescore_error
from tests.helpers.paths import ROOT
from tests.helpers.rhythm_assertions import inspect_musicxml_rhythm_defects, scan_mscx_garbage_rests
from tests.helpers.rhythm_stress_corpus import detect_musescore_version, load_stress_manifest

OUT = ROOT / "tmp" / "integration" / "rhythm_invariants_musescore"
EXCERPTS_DIR = ROOT / "tests" / "fixtures" / "rhythm_stress_measures"
BACH_PDF = ROOT / "tests" / "fixtures" / "bach_cello_suite_2.pdf"

pytestmark = pytest.mark.integration


def _subprocess_kwargs() -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            kwargs["creationflags"] = flags
    return kwargs


def _require_musescore() -> Path:
    exe = find_tool(MUSESCORE)
    if exe is None:
        pytest.skip("MuseScore 4 CLI not installed")
    return exe


def _export_and_reload(ms_exe: Path, slug: str, xml_text: str | Path) -> tuple[Path, Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    if isinstance(xml_text, Path):
        src_xml = xml_text
    else:
        src_xml = OUT / f"{slug}.musicxml"
        src_xml.write_text(xml_text, encoding="utf-8")
    mscz = OUT / f"{slug}.mscz"
    mscx = OUT / f"{slug}.reloaded.mscx"
    mscz.unlink(missing_ok=True)
    mscx.unlink(missing_ok=True)

    MuseScoreExporter(ms_exe).export(src_xml, mscz)
    t0 = time.time()
    res = subprocess.run(
        [str(ms_exe), "-o", str(mscx), str(mscz)],
        capture_output=True,
        text=True,
        timeout=300,
        **_subprocess_kwargs(),
    )
    if res.returncode != 0 or not mscx.is_file():
        detail = _read_recent_musescore_error(t0) or f"rc={res.returncode}"
        raise AssertionError(f"MuseScore reload failed for {slug}: {detail}")
    return src_xml, mscx


def _note(
    dur: int,
    tp: str,
    *,
    voice: int = 1,
    staff: int = 1,
    rest: bool = False,
    tm: tuple[int, int] | None = None,
    tup: str | None = None,
    hidden: bool = False,
) -> str:
    attrs = ' print-object="no"' if hidden else ""
    body = "<rest/>" if rest else "<pitch><step>C</step><octave>4</octave></pitch>"
    tm_xml = (
        f"<time-modification><actual-notes>{tm[0]}</actual-notes>"
        f"<normal-notes>{tm[1]}</normal-notes></time-modification>"
        if tm
        else ""
    )
    not_xml = f'<notations><tuplet type="{tup}"/></notations>' if tup else ""
    return (
        f"<note{attrs}>{body}<duration>{dur}</duration><voice>{voice}</voice>"
        f"<type>{tp}</type>{tm_xml}<staff>{staff}</staff>{not_xml}</note>"
    )


def _wrap_two_parts(div: int, p1_body: str, p2_body: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="4.0">'
        "<part-list>"
        '<score-part id="P1"><part-name>P1</part-name></score-part>'
        '<score-part id="P2"><part-name>P2</part-name></score-part>'
        "</part-list>"
        '<part id="P1"><measure number="1">'
        f"<attributes><divisions>{div}</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        f"{p1_body}</measure></part>"
        '<part id="P2"><measure number="1">'
        f"<attributes><divisions>{div}</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        f"{p2_body}</measure></part>"
        "</score-partwise>"
    )


@pytest.mark.parametrize("div", [3, 6, 12, 24])
@pytest.mark.parametrize("variant", ["lead_rest_filled", "mid_rest_filled", "trail_rest_filled", "paired_incomp_over"])
def test_triplet_3_2_incomplete_matrix_exports_and_reloads_cleanly(div: int, variant: str) -> None:
    ms_exe = _require_musescore()
    h = 2 * div
    w = 4 * div
    u = (2 * div) // 3
    p1 = _note(w, "whole")

    if variant == "lead_rest_filled":
        p2 = (
            _note(h, "half")
            + _note(u, "quarter", rest=True, tm=(3, 2), tup="start", hidden=True)
            + _note(u, "quarter", tm=(3, 2))
            + _note(u, "quarter", tm=(3, 2), tup="stop")
        )
    elif variant == "mid_rest_filled":
        p2 = (
            _note(h, "half")
            + _note(u, "quarter", tm=(3, 2), tup="start")
            + _note(u, "quarter", rest=True, tm=(3, 2), hidden=True)
            + _note(u, "quarter", tm=(3, 2), tup="stop")
        )
    elif variant == "trail_rest_filled":
        p2 = (
            _note(h, "half")
            + _note(u, "quarter", tm=(3, 2), tup="start")
            + _note(u, "quarter", tm=(3, 2))
            + _note(u, "quarter", rest=True, tm=(3, 2), tup="stop", hidden=True)
        )
    else:
        p2 = (
            _note(w, "whole")
            + _note(u, "quarter", tm=(3, 2), tup="start")
            + _note(u, "quarter", tm=(3, 2), tup="stop")
        )

    src_xml, mscx = _export_and_reload(ms_exe, f"triplet_div{div}_{variant}", _wrap_two_parts(div, p1, p2))
    assert scan_mscx_garbage_rests(src_xml, mscx).is_clean


def test_homr250_leading_forward_fails_reload_while_hidden_tuplet_rest_passes() -> None:
    ms_exe = _require_musescore()
    baseline_env, _, _ = load_stress_manifest()
    ms_ver = detect_musescore_version(ms_exe, probe_dir=OUT / "_probe")

    # Replacement with hidden tuplet rest must always export + reload cleanly with 0 garbage rests.
    hidden_xml = _wrap_two_parts(
        6,
        _note(24, "whole"),
        _note(12, "half")
        + _note(4, "quarter", rest=True, tm=(3, 2), tup="start")
        + _note(4, "quarter", tm=(3, 2))
        + _note(4, "quarter", tm=(3, 2), tup="stop")
        + "<backup><duration>24</duration></backup>"
        + _note(12, "half", voice=2)
        + _note(4, "quarter", voice=2, rest=True, tm=(3, 2), tup="start", hidden=True)
        + _note(4, "quarter", voice=2, tm=(3, 2))
        + _note(4, "quarter", voice=2, tm=(3, 2), tup="stop"),
    )
    src_ok, mscx_ok = _export_and_reload(ms_exe, "homr250_hidden_rest_ok", hidden_xml)
    assert scan_mscx_garbage_rests(src_ok, mscx_ok).is_clean

    # Raw homr#250 leading <forward 4> reload-failure proof (version-gated to baseline MuseScore).
    if ms_ver != baseline_env.musescore:
        pytest.skip(f"Reload-failure assertion pinned to MuseScore {baseline_env.musescore} (got {ms_ver})")

    with pytest.raises(AssertionError, match=r"\[2009\]"):
        _export_and_reload(ms_exe, "homr250_leading_fwd_bad", EXCERPTS_DIR / "homr250_leading_fwd.musicxml")


@pytest.mark.parametrize(
    ("slug", "div", "body"),
    [
        (
            "high_div_672_septuplet",
            672,
            _note(96, "16th", tm=(7, 4), tup="start")
            + "".join(_note(96, "16th", tm=(7, 4)) for _ in range(5))
            + _note(96, "16th", tm=(7, 4), tup="stop")
            + _note(1344, "half")
            + _note(672, "quarter"),
        ),
        (
            "high_div_840_quint_sept",
            840,
            _note(168, "16th", tm=(5, 4), tup="start")
            + "".join(_note(168, "16th", tm=(5, 4)) for _ in range(3))
            + _note(168, "16th", tm=(5, 4), tup="stop")
            + _note(120, "16th", tm=(7, 4), tup="start")
            + "".join(_note(120, "16th", tm=(7, 4)) for _ in range(5))
            + _note(120, "16th", tm=(7, 4), tup="stop")
            + _note(1680, "half"),
        ),
    ],
)
def test_high_divisions_above_480_export_and_reload(slug: str, div: int, body: str) -> None:
    ms_exe = _require_musescore()
    src_xml, mscx = _export_and_reload(ms_exe, slug, _wrap_two_parts(div, _note(4 * div, "whole"), body))
    assert scan_mscx_garbage_rests(src_xml, mscx).is_clean


def test_mj3_garbage_rest_scanner_positive_proof() -> None:
    """Prove ``scan_mscx_garbage_rests`` detects MuseScore-synthesized 128th / triple-dotted rests."""
    ms_exe = _require_musescore()
    bad_xml = _wrap_two_parts(
        24,
        _note(96, "whole"),
        _note(6, "16th")
        + "<forward><duration>1</duration></forward>"
        + _note(6, "16th")
        + "<forward><duration>5</duration></forward>"
        + _note(6, "16th")
        + _note(24, "quarter")
        + _note(48, "half"),
    )
    src_xml, mscx = _export_and_reload(ms_exe, "mj3_interior_gap_pos", bad_xml)
    garb = scan_mscx_garbage_rests(src_xml, mscx)
    assert not garb.is_clean, f"Expected garbage rests on MJ-3 interior-gap fixture, got {garb}"
    assert len(garb.synthesized_rests) >= 2


def test_grand_staff_pickup_time_change_and_double_dotted_control() -> None:
    ms_exe = _require_musescore()
    grand_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="4.0">'
        '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
        '<part id="P1">'
        '<measure number="0" implicit="yes">'
        "<attributes><divisions>4</divisions><time><beats>3</beats><beat-type>4</beat-type></time>"
        '<staves>2</staves><clef number="1"><sign>G</sign><line>2</line></clef>'
        '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>'
        "<backup><duration>4</duration></backup>"
        '<note><rest/><duration>4</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>'
        "</measure>"
        '<measure number="1">'
        "<attributes><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        '<note><rest/><duration>14</duration><voice>1</voice><type>half</type><dot/><dot/><staff>1</staff></note>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff></note>'
        "<backup><duration>16</duration></backup>"
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><type>whole</type><staff>2</staff></note>'
        "</measure>"
        "</part></score-partwise>"
    )
    src_xml, mscx = _export_and_reload(ms_exe, "grand_staff_pickup_control", grand_xml)
    assert inspect_musicxml_rhythm_defects(ET.parse(src_xml).getroot()).is_clean
    assert scan_mscx_garbage_rests(src_xml, mscx).is_clean


def test_clean_cross_staff_beam_triplet_exports_and_reloads() -> None:
    ms_exe = _require_musescore()
    src_xml, mscx = _export_and_reload(
        ms_exe, "clean_cross_staff_triplet", EXCERPTS_DIR / "clean_cross_staff_triplet.musicxml"
    )
    assert inspect_musicxml_rhythm_defects(ET.parse(src_xml).getroot()).is_clean
    assert scan_mscx_garbage_rests(src_xml, mscx).is_clean


def test_bundled_bach_cello_suite_2_clean_control() -> None:
    ms_exe = _require_musescore()
    if not BACH_PDF.is_file():
        pytest.skip("Bundled bach_cello_suite_2.pdf missing")

    from pdf2musescore.config import AppConfig
    from pdf2musescore.pipeline import Pipeline
    from tests.helpers.paths import resolve_local_models_dir

    work_dir = OUT / "bach_work"
    shutil.rmtree(work_dir, ignore_errors=True)
    out_xml = OUT / "bach_p1.musicxml"
    out_mscz = OUT / "bach_p1.mscz"
    out_mscx = OUT / "bach_p1.reloaded.mscx"
    out_xml.parent.mkdir(parents=True, exist_ok=True)

    cfg = AppConfig(work_dir=work_dir, models_dir=resolve_local_models_dir(), musescore_path=ms_exe)
    Pipeline(cfg).convert(BACH_PDF, out_xml, pages_spec="1")
    root = ET.parse(out_xml).getroot()
    rep = inspect_musicxml_rhythm_defects(root)
    assert rep.is_clean, f"Bach BWV 1008 p.1 reported defects: {rep.summary()}"

    MuseScoreExporter(ms_exe).export(out_xml, out_mscz)
    res = subprocess.run(
        [str(ms_exe), "-o", str(out_mscx), str(out_mscz)],
        capture_output=True,
        text=True,
        timeout=300,
        **_subprocess_kwargs(),
    )
    assert res.returncode == 0 and out_mscx.is_file()
    assert scan_mscx_garbage_rests(root, out_mscx).is_clean
