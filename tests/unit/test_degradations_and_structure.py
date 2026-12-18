"""Unit tests for synthetic scan/photo degradations, preprocessing robustness, and staff structure."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from pdf2musescore.engines.homr_engine import deskew_image, preprocess_page_image
from scripts.omr_benchmark.staff_structure import (
    CORRECT,
    PageSpec,
    classify_structure,
    compare_runs,
    evaluate_page_variant,
    format_report,
    load_results,
    main as staff_struct_main,
    run_staff_structure,
)
from tests.helpers.degradations import (
    GROUPS,
    VARIANTS,
    apply_variant,
    degrade_with_points,
    resolve_variants,
    seed_for,
)


def _synthetic_score_page(width: int = 900, height: int = 1200) -> np.ndarray:
    """Create a crisp synthetic white page with 3 five-line staves and vertical barlines."""
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    for sys_idx in range(3):
        y0 = 180 + sys_idx * 320
        for line_i in range(5):
            y = y0 + line_i * 14
            cv2.line(img, (80, y), (width - 80, y), (0, 0, 0), 2)
        for bx in (80, 320, 560, width - 80):
            cv2.line(img, (bx, y0), (bx, y0 + 56), (0, 0, 0), 2)
        # Noteheads
        for nx in (150, 230, 400, 480, 640, 720):
            cv2.ellipse(img, (nx, y0 + 28), (9, 6), -20, 0, 360, (0, 0, 0), -1)
    return img


@pytest.mark.parametrize("variant", list(VARIANTS.keys()))
def test_every_degradation_is_deterministic_valid_bgr_uint8(variant: str) -> None:
    page = _synthetic_score_page()
    out1 = apply_variant(page, variant, page_id="demo_p1")
    out2 = apply_variant(page, variant, page_id="demo_p1")
    assert out1.dtype == np.uint8
    assert out1.ndim == 3 and out1.shape[2] == 3
    assert np.array_equal(out1, out2)
    if variant != "clean":
        assert out1.shape != page.shape or not np.array_equal(out1, page)


@pytest.mark.parametrize(
    "variant",
    ["perspective", "rotation", "page_curl", "wrinkles", "low_resolution", "on_desk", "book_spread"],
)
def test_degrade_with_points_moves_coordinates_for_geometry_variants(variant: str) -> None:
    page = _synthetic_score_page(width=1000, height=1300)
    pts = np.array([[200.0, 300.0], [700.0, 900.0]], dtype=np.float64)
    rng = np.random.default_rng(seed_for("pts_test", variant))
    degraded, moved = degrade_with_points(VARIANTS[variant], page, rng, pts)
    assert moved.shape == (2, 2)
    assert np.all(np.isfinite(moved))
    assert not np.allclose(moved, pts)
    # Coordinates remain within reasonable canvas bounds.
    h, w = degraded.shape[:2]
    assert np.all(moved[:, 0] >= -50) and np.all(moved[:, 0] <= w + 50)
    assert np.all(moved[:, 1] >= -50) and np.all(moved[:, 1] <= h + 50)


def test_resolve_variants_and_unknown_errors() -> None:
    all_v = resolve_variants(None)
    assert all_v[0] == "clean"
    assert len(all_v) == len(VARIANTS)

    subset = resolve_variants(["light", "jpeg", "light"])
    assert subset[0] == "clean"
    assert set(GROUPS["light"]).issubset(set(subset))
    assert subset[-1] == "jpeg"
    assert len(subset) == len(set(subset))

    with pytest.raises(ValueError, match="Unknown degradation"):
        resolve_variants(["does_not_exist"])
    with pytest.raises(ValueError, match="Unknown degradation"):
        apply_variant(_synthetic_score_page(), "does_not_exist")
    with pytest.raises(ValueError, match="3-channel uint8"):
        apply_variant(np.zeros((20, 20), dtype=np.uint8), "clean")


@pytest.mark.parametrize("variant", ["faded_ink", "uneven_light", "hard_shadow", "yellowed_paper", "jpeg"])
@pytest.mark.parametrize("mode", ["auto", "faded", "binarize", "none"])
def test_preprocess_page_image_survives_degradations_and_preserves_ink(
    variant: str, mode: str
) -> None:
    """Our preprocessing must preserve visible ink contrast across realistic scan degradations."""
    degraded = apply_variant(_synthetic_score_page(), variant, page_id="prep_test")
    out = preprocess_page_image(degraded, mode=mode, deskew=False)
    assert out.dtype == np.uint8
    assert out.shape == degraded.shape
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    # Ink and paper must remain clearly separated (never blanked out or saturated).
    low_p = float(np.percentile(gray, 1))
    high_p = float(np.percentile(gray, 95))
    assert high_p - low_p >= 60.0, (
        f"{variant}/{mode} lost contrast (p1={low_p:.1f}, p95={high_p:.1f})"
    )
    if mode == "binarize":
        assert float(np.mean(gray < 128)) > 0.005
        assert float(np.mean(gray > 128)) > 0.70


def test_deskew_image_recovers_rotated_synthetic_staff_page() -> None:
    """deskew_image must reduce tilt on a 5-degree rotated synthetic music page."""
    clean = _synthetic_score_page(width=1000, height=1200)
    h, w = clean.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 5.0, 1.0)
    tilted = cv2.warpAffine(clean, mat, (w, h), borderValue=(255, 255, 255))

    deskewed = deskew_image(tilted)
    assert deskewed.shape == tilted.shape
    # Horizontal projection variance is sharply higher when staff lines are horizontal.
    tilted_var = float(np.var(np.mean(cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY) < 128, axis=1)))
    deskewed_var = float(np.var(np.mean(cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY) < 128, axis=1)))
    assert deskewed_var > tilted_var * 1.5


def test_classify_structure_all_categories() -> None:
    assert classify_structure({"error": "boom"}, [2, 2]) == "error"
    assert classify_structure({"systems": []}, [2, 2]) == "no_staffs"
    assert classify_structure({"systems": [2], "detected_staffs": 4}, [2, 2]) == "staffs_dropped"
    assert classify_structure({"systems": [2, 2], "detected_staffs": 4}, [2, 2]) == CORRECT
    assert classify_structure({"systems": [2, 1], "detected_staffs": 3}, [2, 2]) == "missed_staffs"
    assert classify_structure({"systems": [2, 3], "detected_staffs": 5}, [2, 2]) == "extra_staffs"
    assert classify_structure({"systems": [1, 1, 2], "detected_staffs": 4}, [2, 2]) == "systems_split"
    assert classify_structure({"systems": [4], "detected_staffs": 4}, [2, 2]) == "systems_merged"
    assert classify_structure({"systems": [1, 3], "detected_staffs": 4}, [2, 2]) == "some_systems_wrong"


def test_staff_structure_run_continue_report_compare_and_cli(tmp_path: Path, capsys) -> None:
    img_path = tmp_path / "page1.png"
    cv2.imwrite(str(img_path), _synthetic_score_page())
    spec = PageSpec(
        page_id="p1",
        image_path=img_path,
        expected_systems=[2, 2],
        expected_layout=[[True], [True]],
    )

    calls: list[str] = []

    def _detector_before(path: Path) -> dict:
        calls.append(path.name)
        if "faded_ink" in path.name:
            return {"detected_staffs": 3, "systems": [2, 1], "layout": [[True], [False]]}
        return {"detected_staffs": 4, "systems": [2, 2], "layout": [[True], [True]]}

    before_jsonl = tmp_path / "before.jsonl"
    res1 = run_staff_structure(
        [spec],
        ["clean", "faded_ink"],
        before_jsonl,
        work_dir=tmp_path / "work",
        detector=_detector_before,
    )
    assert res1["clean"]["p1"]["category"] == CORRECT
    assert res1["faded_ink"]["p1"]["category"] == "missed_staffs"
    assert len(calls) == 2

    # Continue mode skips already-computed entries.
    run_staff_structure(
        [spec],
        ["clean", "faded_ink"],
        before_jsonl,
        work_dir=tmp_path / "work",
        detector=_detector_before,
        continue_run=True,
    )
    assert len(calls) == 2

    # Second run: faded_ink fixed, clean regressed to wrong grand-staff layout.
    def _detector_after(path: Path) -> dict:
        if "faded_ink" in path.name:
            return {"detected_staffs": 4, "systems": [2, 2], "layout": [[True], [True]]}
        return {"detected_staffs": 4, "systems": [2, 2], "layout": [[False, False], [True]]}

    after_jsonl = tmp_path / "after.jsonl"
    run_staff_structure(
        [spec],
        ["clean", "faded_ink"],
        after_jsonl,
        work_dir=tmp_path / "work2",
        detector=_detector_after,
    )

    report_txt = format_report(load_results(before_jsonl))
    assert "clean" in report_txt and "1/1" in report_txt
    assert "missed_staffs: 1" in report_txt
    assert format_report({}) == "No staff-structure results."

    cmp_txt, broken = compare_runs(before_jsonl, after_jsonl)
    assert broken == 1
    assert "1 fixed, 1 broken, 0 changed" in cmp_txt
    assert "grand_staffs_wrong" in cmp_txt

    # CLI entrypoints
    assert staff_struct_main(["report", str(before_jsonl)]) == 0
    assert "Failures by category:" in capsys.readouterr().out
    assert staff_struct_main(["compare", str(before_jsonl), str(after_jsonl), "--fail-on-broken"]) == 1
    assert staff_struct_main(["compare", str(before_jsonl), str(before_jsonl), "--fail-on-broken"]) == 0

    # Missing image handled gracefully
    bad_spec = PageSpec(page_id="missing", image_path=tmp_path / "nope.png", expected_systems=[1])
    bad_row = evaluate_page_variant(bad_spec, "faded_ink", work_dir=tmp_path / "work3", detector=_detector_before)
    assert bad_row["category"] == "error"
    assert load_results(tmp_path / "nonexistent.jsonl") == {}


def test_detect_staffs_in_page_with_mocked_homr(monkeypatch, tmp_path: Path) -> None:
    import contextlib
    import sys
    from types import ModuleType, SimpleNamespace

    from scripts.omr_benchmark.staff_structure import detect_staffs_in_page

    img_path = tmp_path / "score.png"
    cv2.imwrite(str(img_path), _synthetic_score_page())

    fake_ms = [SimpleNamespace(staffs=[SimpleNamespace(is_grandstaff=True)])]
    fake_homr = ModuleType("homr")
    fake_homr.__path__ = []  # type: ignore[attr-defined]
    fake_hmain = ModuleType("homr.main")
    fake_hmain.ProcessingConfig = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    fake_hmain.download_weights = lambda **kw: None  # type: ignore[attr-defined]
    fake_hmain.detect_staffs_in_image = lambda p, cfg: (fake_ms, None, SimpleNamespace())  # type: ignore[attr-defined]
    fake_hmain.color_adjust = SimpleNamespace(apply_clahe=lambda img: img)  # type: ignore[attr-defined]

    fake_repair = ModuleType("homr.system_repair")
    fake_repair.repair_systems = lambda _dbg, ms: ms  # type: ignore[attr-defined]
    fake_repair._ensure_same_number_of_staffs = lambda ms: ms  # type: ignore[attr-defined]

    fake_ort = ModuleType("onnxruntime")
    fake_ort.set_default_logger_severity = lambda lvl: None  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "homr", fake_homr)
    monkeypatch.setitem(sys.modules, "homr.main", fake_hmain)
    monkeypatch.setitem(sys.modules, "homr.system_repair", fake_repair)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(
        "pdf2musescore.model_store.patched_homr_download_timeout", contextlib.nullcontext
    )

    out = detect_staffs_in_page(img_path, preprocess_mode="none")
    assert out == {"detected_staffs": 2, "systems": [2], "layout": [[True]]}

    err_missing = detect_staffs_in_page(tmp_path / "missing.png")
    assert "error" in err_missing

    def _boom(_p, _cfg):
        raise RuntimeError("segnet boom")

    fake_hmain.detect_staffs_in_image = _boom  # type: ignore[attr-defined]
    err_boom = detect_staffs_in_page(img_path, preprocess_mode="auto")
    assert "segnet boom" in err_boom["error"]
