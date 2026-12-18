"""Integration: OMR robustness across scan degradations + OMR-NED vs MuseScore ground truth.

Uses the bundled ``tests/fixtures/bach_cello_suite_2.pdf`` and
``tests/fixtures/bach_cello_suite_2.mscz`` so it runs reliably without external
score repositories.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import pypdfium2 as pdfium
import pytest

from pdf2musescore.config import AppConfig
from pdf2musescore.deps import MUSESCORE, find_tool
from pdf2musescore.pipeline import Pipeline
from scripts.omr_benchmark.staff_structure import (
    CORRECT,
    PageSpec,
    detect_staffs_in_page,
    format_report,
    run_staff_structure,
)
from tests.helpers.musicxml_eval import ScoreConfig, extract_mscz_musicxml, score_musicxml
from tests.helpers.paths import resolve_local_models_dir

ROOT = Path(__file__).resolve().parents[2]
BACH_PDF = ROOT / "tests" / "fixtures" / "bach_cello_suite_2.pdf"
BACH_MSCZ = ROOT / "tests" / "fixtures" / "bach_cello_suite_2.mscz"
OUT = ROOT / "tmp" / "integration" / "omr_robustness"

pytestmark = pytest.mark.integration


def _render_first_page(pdf_path: Path, out_png: Path, dpi: int = 200) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        pil_img = doc[0].render(scale=dpi / 72.0).to_pil()
        pil_img.save(out_png)
    finally:
        doc.close()
    assert cv2.imread(str(out_png)) is not None
    return out_png


def test_bach_staff_structure_survives_light_and_paper_degradations() -> None:
    """Fast staff-structure check (no TrOMR) verifies clean and degraded pages keep all staves."""
    models_dir = resolve_local_models_dir()
    clean_png = _render_first_page(BACH_PDF, OUT / "bach_p1_200dpi.png", dpi=200)

    # First detect expected systems on clean page to establish baseline, and verify >0 staves.
    clean_det = detect_staffs_in_page(clean_png, preprocess_mode="auto", models_dir=models_dir)
    assert not clean_det.get("error"), clean_det
    expected_systems = list(clean_det["systems"])
    assert len(expected_systems) >= 6, f"Unexpectedly few systems on Bach page 1: {expected_systems}"

    spec = PageSpec(page_id="bach_p1", image_path=clean_png, expected_systems=expected_systems)
    jsonl_out = OUT / "staff_structure.jsonl"
    results = run_staff_structure(
        [spec],
        ["clean", "faded_ink", "uneven_light", "jpeg"],
        jsonl_out,
        work_dir=OUT / "degraded",
        detector=lambda p: detect_staffs_in_page(p, preprocess_mode="auto", models_dir=models_dir),
    )
    report = format_report(results)
    assert results["clean"]["bach_p1"]["category"] == CORRECT, report
    # At least 2 of 3 degraded variants must preserve exact staff structure without dropping staves.
    degraded_ok = sum(
        results[v]["bach_p1"]["category"] == CORRECT for v in ("faded_ink", "uneven_light", "jpeg")
    )
    assert degraded_ok >= 2, f"Too many staff-structure failures on degraded Bach page:\n{report}"


def test_bach_pipeline_omr_ned_against_fixture_ground_truth() -> None:
    """End-to-end Pipeline MusicXML evaluated with OMR-NED against bundled Bach ground truth."""
    if not find_tool(MUSESCORE):
        pytest.skip("MuseScore 4 required to export .mscz ground truth")

    models_dir = resolve_local_models_dir()
    work_dir = OUT / "pipeline_work"
    shutil.rmtree(work_dir, ignore_errors=True)

    gt_xml = extract_mscz_musicxml(BACH_MSCZ, OUT / "gt")
    out_xml = OUT / "bach_pred.musicxml"
    Pipeline(AppConfig(work_dir=work_dir, models_dir=models_dir, render_dpi=200)).convert(
        BACH_PDF, out_xml, pages_spec="1"
    )
    assert out_xml.is_file()

    result, _events = score_musicxml(
        gt_xml,
        out_xml,
        ScoreConfig(notes_and_rests_only=True, ignore_unreliable_articulation=True),
    )
    assert result.actual_len > 50
    # Sanity upper bound catching catastrophic note drops or clef/pitch corruption regressions.
    assert result.ned < 0.35, f"OMR-NED regressed above 35%: {result}"
