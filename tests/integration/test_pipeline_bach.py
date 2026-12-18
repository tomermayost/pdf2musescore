"""Integration: full Pipeline on the Bach PDF with homr AI + MuseScore."""

import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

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


def test_pipeline_bach_p1_preserves_detected_work_title_over_custom_stem():
    """Issue #44: converting Page 1 to an unrelated stem preserves detected SUITE II. in MusicXML & .mscx."""
    if not find_tool(MUSESCORE):
        pytest.skip("MuseScore required")
    work_dir = OUT / "work_title_p1"
    shutil.rmtree(work_dir, ignore_errors=True)
    cfg = AppConfig(work_dir=work_dir, models_dir=LOCAL_MODELS, render_dpi=300, log_level="DEBUG")

    out_xml = OUT / "custom_stem.musicxml"
    out_mscz = OUT / "custom_stem.mscz"
    out_xml.parent.mkdir(parents=True, exist_ok=True)

    Pipeline(cfg).convert(FIXTURE, out_xml, pages_spec="1")
    xml_root = ET.parse(out_xml).getroot()
    assert xml_root.findtext("work/work-title") == "SUITE II."

    Pipeline(cfg).convert(FIXTURE, out_mscz, pages_spec="1")
    assert zipfile.is_zipfile(out_mscz)
    with zipfile.ZipFile(out_mscz) as z:
        mscx_name = next(n for n in z.namelist() if n.endswith(".mscx"))
        mscx_root = ET.fromstring(z.read(mscx_name))
    vbox_texts = ["".join(t.itertext()).strip() for t in mscx_root.findall(".//VBox/Text/text")]
    assert "SUITE II." in vbox_texts, f"Expected 'SUITE II.' in VBox/Text, got {vbox_texts}"
    assert "custom_stem" not in vbox_texts
