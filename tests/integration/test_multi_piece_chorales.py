"""Integration: multi-piece pages (Baritone T.C. Chorales) -> homr AI + OCR + MuseScore 4."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from pdf2musescore.config import AppConfig
from pdf2musescore.deps import MUSESCORE, find_tool
from pdf2musescore.pipeline import Pipeline
from tests.helpers.paths import resolve_local_models_dir, resolve_test_pdf

ROOT = Path(__file__).resolve().parents[2]
CORALS_PDF = resolve_test_pdf("PDF2MUSESCORE_CORALS_PDF", "Baritone T.C Corals.pdf")
LOCAL_MODELS = resolve_local_models_dir()
OUT = ROOT / "tmp" / "integration" / "multi_piece_chorales"

pytestmark = pytest.mark.integration


def test_multi_piece_chorales_titles_and_section_breaks():
    if CORALS_PDF is None or not CORALS_PDF.is_file():
        pytest.skip("Test PDF missing (set PDF2MUSESCORE_CORALS_PDF or PDF2MUSESCORE_TEST_SCORES_DIR)")
    if not find_tool(MUSESCORE):
        pytest.skip("MuseScore required")

    work_dir = OUT / "work"
    shutil.rmtree(work_dir, ignore_errors=True)
    cfg = AppConfig(work_dir=work_dir, models_dir=LOCAL_MODELS, log_level="DEBUG")
    assert cfg.render_dpi == 400

    out_mscz = OUT / "baritone_corals_p1_2_13_14.mscz"
    out_mscz.parent.mkdir(parents=True, exist_ok=True)

    result = Pipeline(cfg).convert(CORALS_PDF, out_mscz, pages_spec="1-2, 13-14")
    assert result == out_mscz and zipfile.is_zipfile(out_mscz)

    staged_jobs = sorted(work_dir.glob("job-*/score.musicxml"), key=lambda p: p.stat().st_mtime)
    assert staged_jobs
    xml_root = ET.parse(staged_jobs[-1]).getroot()

    work_title = (xml_root.findtext("work/work-title") or "").strip().upper()
    assert "1. CHRIST" in work_title, f"Expected Page 1 title in <work-title>, got {work_title!r}"

    xml_words = [
        (w.text or "").strip()
        for w in xml_root.findall("./part/measure/direction/direction-type/words")
    ]
    joined_xml = " | ".join(xml_words).upper()

    # Pages 1 & 2 primary titles only (no German subtitles; piece 1 is preserved in <work-title> without M1 dup)
    for expected in (
        "2. I WILL NOT LEAVE THEE",
        "3. CHRIST THE LORD",
        "4. O LORD, MY GOD",
        "5. SURELY HIS TIME HAS COME",
        "6. THE NIGHT HAS COME",
    ):
        assert expected in joined_xml, f"Missing {expected!r} in MusicXML headings: {xml_words}"

    for subtitle in ("CHRISTUS, DER IST", "MEINEN JESUM", "HERR CHRIST", "ACH GOTT"):
        assert subtitle not in joined_xml, f"Unexpected subtitle {subtitle!r} in {xml_words}"

    # Page 13: clean top title (not garbled CHO  LR) + mid-page FINAL CHORUS
    assert "CHO  LR" not in joined_xml
    assert "CHORALE PRELUDE" in joined_xml
    assert "FINAL CHORUS" in joined_xml

    # Page 14: boxed [40] is NOT a heading, and mid-page WE ALL BELIEVE IN ONE GOD is detected
    assert "40" not in xml_words, f"Rehearsal mark '40' leaked into headings: {xml_words}"
    assert "WE ALL BELIEVE IN ONE GOD" in joined_xml

    # System breaks preserved on section starts in MusicXML
    new_sys_measures = [
        i + 1
        for i, m in enumerate(xml_root.findall("./part/measure"))
        if m.find("./print[@new-system='yes']") is not None
    ]
    assert len(new_sys_measures) >= 7, f"Expected >=7 section system breaks, got {new_sys_measures}"

    # MuseScore 4 (.mscx) verification
    with zipfile.ZipFile(out_mscz) as z:
        mscx_name = next(n for n in z.namelist() if n.endswith(".mscx"))
        mscx_root = ET.fromstring(z.read(mscx_name))

    mscx_staff_texts = [
        "".join(st.itertext()).strip()
        for st in mscx_root.findall(".//StaffText/text")
    ]
    joined_mscx = " | ".join(mscx_staff_texts).upper()
    assert "2. I WILL NOT LEAVE THEE" in joined_mscx
    assert "3. CHRIST THE LORD" in joined_mscx
    assert "5. SURELY HIS TIME HAS COME" in joined_mscx
    assert "6. THE NIGHT HAS COME" in joined_mscx
    assert "FINAL CHORUS" in joined_mscx
    assert "WE ALL BELIEVE IN ONE GOD" in joined_mscx
    assert "40" not in mscx_staff_texts
    assert "CHO  LR" not in joined_mscx

    mscx_reh = ["".join(r.itertext()).strip() for r in mscx_root.findall(".//RehearsalMark/text")]
    assert "40" in mscx_reh

    layout_breaks = mscx_root.findall(".//LayoutBreak/subtype")
    assert len(layout_breaks) >= 7
