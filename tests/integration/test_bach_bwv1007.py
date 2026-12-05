"""Integration: Bach Cello Suite No. 1 BWV 1007 Page 2 (dense Allemande) at default 400 DPI."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from pdf2musescore.config import AppConfig
from pdf2musescore.deps import MUSESCORE, find_tool
from pdf2musescore.options import ConversionOptions
from pdf2musescore.pipeline import Pipeline
from tests.helpers.paths import resolve_local_models_dir, resolve_test_pdf

ROOT = Path(__file__).resolve().parents[2]
BWV1007_PDF = resolve_test_pdf("PDF2MUSESCORE_BWV1007_PDF", "IMSLP01298-BWV1007.pdf")
LOCAL_MODELS = resolve_local_models_dir()
OUT = ROOT / "tmp" / "integration" / "bach_bwv1007"

pytestmark = pytest.mark.integration


def test_bach_bwv1007_allemande_pure_bass_clef_and_34_bars_at_default_400_dpi():
    if BWV1007_PDF is None or not BWV1007_PDF.is_file():
        pytest.skip("Test PDF missing (set PDF2MUSESCORE_BWV1007_PDF or PDF2MUSESCORE_TEST_SCORES_DIR)")
    if not find_tool(MUSESCORE):
        pytest.skip("MuseScore required")

    work_dir = OUT / "work"
    shutil.rmtree(work_dir, ignore_errors=True)
    models_dir = resolve_local_models_dir()
    cfg = AppConfig(work_dir=work_dir, models_dir=models_dir, log_level="DEBUG")
    assert cfg.render_dpi == 400

    out_mscz = OUT / "bwv1007_p2_allemande.mscz"
    out_mscz.parent.mkdir(parents=True, exist_ok=True)
    opts = ConversionOptions(instrument_name="Cello")
    assert opts.render_dpi == 400

    result = Pipeline(cfg).convert(BWV1007_PDF, out_mscz, pages_spec="2", options=opts)
    assert result == out_mscz and zipfile.is_zipfile(out_mscz)

    staged_jobs = sorted(work_dir.glob("job-*/score.musicxml"), key=lambda p: p.stat().st_mtime)
    assert staged_jobs
    xml_root = ET.parse(staged_jobs[-1]).getroot()

    measures = xml_root.findall("./part/measure")
    assert len(measures) == 34

    clef_signs = [c.text for c in xml_root.findall("./part/measure/attributes/clef/sign")]
    assert clef_signs and all(sign == "F" for sign in clef_signs), f"Unexpected clefs: {clef_signs}"
    assert xml_root.findtext("./part/measure[@number='1']/attributes/key/fifths") == "1"

    with zipfile.ZipFile(out_mscz) as z:
        mscx_name = next(n for n in z.namelist() if n.endswith(".mscx"))
        mscx_root = ET.fromstring(z.read(mscx_name))
    assert mscx_root.findtext("./Score/Part/Instrument/instrumentId") == "strings.cello"
    assert len(mscx_root.findall("./Score/Staff/Measure")) == 34
    assert [c.findtext("concertClefType") for c in mscx_root.findall(".//Clef")] == ["F"]
    assert [k.findtext("concertKey") for k in mscx_root.findall(".//KeySig")] == ["1"]
