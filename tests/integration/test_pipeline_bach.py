"""Integration: full Pipeline on the Bach PDF with homr AI + MuseScore."""

import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from pdf2musescore.config import AppConfig
from pdf2musescore.deps import MUSESCORE, find_tool
from pdf2musescore.pipeline import Pipeline
from tests.helpers.paths import resolve_local_models_dir

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "bach_cello_suite_2.pdf"
LOCAL_MODELS = resolve_local_models_dir()
OUT = ROOT / "tmp" / "integration" / "pipeline"

pytestmark = pytest.mark.integration


def test_pipeline_mscz():
    if not find_tool(MUSESCORE):
        pytest.skip("MuseScore required")
    steps = []
    heb_in = OUT / "תווים" / "בדיקה" / "bach cello suite 2.pdf"
    heb_in.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIXTURE, heb_in)
    heb_out = OUT / "תווים" / "בדיקה" / "bach cello suite 2.mscz"
    out = Pipeline(AppConfig(work_dir=OUT / "work", models_dir=LOCAL_MODELS, render_dpi=200),
                   progress=lambda p, m: steps.append(p)).convert(heb_in, heb_out)
    assert zipfile.is_zipfile(out)
    assert steps[-1] == 100
    with zipfile.ZipFile(out) as z:
        mscx_name = next(n for n in z.namelist() if n.endswith(".mscx"))
        mscx_txt = z.read(mscx_name).decode("utf-8", errors="replace")
        assert "<trackName>Piano</trackName>" in mscx_txt
        assert "<trackName>Voice</trackName>" not in mscx_txt
        assert "voice.vocals" not in mscx_txt


def _norm_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return " ".join("".join(elem.itertext()).split())


def test_pipeline_bach_p1_preserves_work_and_opening_movement_musicxml():
    """Issue #45: Page 1 MusicXML preserves work-title, opening movement-title, and clean credits."""
    work_dir = OUT / "work_title_p1_musicxml"
    shutil.rmtree(work_dir, ignore_errors=True)
    cfg = AppConfig(work_dir=work_dir, models_dir=LOCAL_MODELS, render_dpi=300, log_level="DEBUG")

    out_xml = OUT / "custom_stem.musicxml"
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.unlink(missing_ok=True)

    Pipeline(cfg).convert(FIXTURE, out_xml, pages_spec="1")
    xml_root = ET.parse(out_xml).getroot()

    work_title = xml_root.findtext("work/work-title")
    movement_title = xml_root.findtext("movement-title")
    assert work_title == "SUITE II."
    assert movement_title == "Prélude."

    credits_by_type: dict[str, list[ET.Element]] = {}
    for credit in xml_root.findall("credit"):
        ctype = (credit.findtext("credit-type") or "").strip()
        if ctype:
            credits_by_type.setdefault(ctype, []).append(credit)

    for ctype, expected_text in (("title", "SUITE II."), ("subtitle", "Prélude.")):
        matches = credits_by_type.get(ctype, [])
        assert matches, f"Expected <credit-type>{ctype}</credit-type>, got types {sorted(credits_by_type)}"
        cw = matches[0].find("credit-words")
        assert cw is not None, f"Missing <credit-words> in {ctype} credit"
        assert _norm_text(cw) == expected_text
        assert cw.attrib.get("justify") == "center"
        assert cw.attrib.get("valign") == "top"

    m1_words = [_norm_text(w) for w in xml_root.findall(".//measure[@number='1']//words")]
    for text in m1_words:
        assert "SUITE II." not in text, f"Unexpected duplicate work title in measure 1 <words>: {m1_words}"
        assert "Prélude." not in text, f"Unexpected duplicate movement title in measure 1 <words>: {m1_words}"

    checked_texts = [
        work_title or "",
        movement_title or "",
        *[_norm_text(cw) for cw in xml_root.findall(".//credit-words")],
        *[_norm_text(w) for w in xml_root.findall(".//words")],
    ]
    for bad in ("64", "B. W. XXVII.(1)"):
        for text in checked_texts:
            assert bad not in text, f"Unexpected {bad!r} leaked into MusicXML text: {text!r}"


def test_pipeline_bach_p1_preserves_detected_work_title_over_custom_stem():
    """Issues #44/#45: Page 1 .mscz/.mscx preserves SUITE II. & Prélude. with sane page dimensions."""
    musescore_exe = find_tool(MUSESCORE)
    if not musescore_exe:
        pytest.skip("MuseScore required")
    work_dir = OUT / "work_title_p1"
    shutil.rmtree(work_dir, ignore_errors=True)
    cfg = AppConfig(work_dir=work_dir, models_dir=LOCAL_MODELS, render_dpi=300, log_level="DEBUG")

    out_mscz = OUT / "custom_stem.mscz"
    out_mscz.parent.mkdir(parents=True, exist_ok=True)
    out_mscz.unlink(missing_ok=True)

    Pipeline(cfg).convert(FIXTURE, out_mscz, pages_spec="1")
    assert zipfile.is_zipfile(out_mscz)
    with zipfile.ZipFile(out_mscz) as z:
        mscx_name = next(n for n in z.namelist() if n.endswith(".mscx"))
        mscx_root = ET.fromstring(z.read(mscx_name))

    vbox_texts = [_norm_text(t) for t in mscx_root.findall(".//VBox/Text/text")]
    staff_texts = [_norm_text(t) for t in mscx_root.findall(".//StaffText/text")]
    assert "SUITE II." in vbox_texts, f"Expected 'SUITE II.' in VBox/Text, got {vbox_texts}"
    assert "Prélude." in vbox_texts, f"Expected 'Prélude.' in VBox/Text, got {vbox_texts}"

    for bad in ("custom_stem", "64", "B. W. XXVII.(1)"):
        for text in vbox_texts:
            assert bad not in text, f"Unexpected {bad!r} in VBox/Text: {vbox_texts}"
        for text in staff_texts:
            assert bad not in text, f"Unexpected {bad!r} in StaffText: {staff_texts}"

    meta_tags = {
        m.attrib["name"]: (m.text or "")
        for m in mscx_root.findall(".//metaTag")
        if "name" in m.attrib
    }
    assert meta_tags.get("workTitle") == "SUITE II.", f"Unexpected workTitle metaTag: {meta_tags.get('workTitle')!r}"
    assert meta_tags.get("movementTitle") == "Prélude.", (
        f"Unexpected movementTitle metaTag: {meta_tags.get('movementTitle')!r}"
    )

    render_dir = OUT / "work_title_p1_render"
    shutil.rmtree(render_dir, ignore_errors=True)
    render_dir.mkdir(parents=True, exist_ok=True)
    render_target = render_dir / "page.png"
    extra_kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            extra_kwargs["creationflags"] = flags
    res = subprocess.run(
        [str(musescore_exe), "-o", str(render_target), "-r", "72", str(out_mscz)],
        capture_output=True,
        text=True,
        timeout=120,
        **extra_kwargs,
    )
    assert res.returncode == 0, f"MuseScore PNG render failed ({res.returncode}): {res.stderr or res.stdout}"
    rendered_pngs = sorted(render_dir.glob("page*.png"))
    assert rendered_pngs, f"MuseScore did not produce any PNG in {render_dir}"
    for png_path in rendered_pngs:
        with Image.open(png_path) as img:
            w, h = img.size
        assert 580 <= w <= 650 and 760 <= h <= 860, (
            f"Unexpected rendered Letter page dimensions for {png_path.name}: {w}x{h}"
        )
