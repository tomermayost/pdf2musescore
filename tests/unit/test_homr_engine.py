import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from pdf2musescore.engines.base import OmrError
from pdf2musescore.engines.homr_engine import (
    CancelledError,
    HomrEngine,
    _default_render_pdf,
    _resolve_system_geometry,
    annotate_standard_page_instruments,
    capture_standard_homr_geometry,
    deskew_image,
    get_engine_version,
    get_pdf_page_count,
    parse_page_spec,
    preprocess_page_image,
    resolve_effective_standard_systems,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "bach_cello_suite_2.pdf"


@pytest.fixture
def pdf(tmp_path):
    p = tmp_path / "in.pdf"
    p.write_bytes(b"%PDF-1.4")
    return p


def test_get_pdf_page_count():
    assert get_pdf_page_count(FIXTURE) == 4


def test_get_engine_version(monkeypatch):
    import importlib.metadata
    ver = get_engine_version()
    assert ver != "unknown" and "." in ver

    def missing(_name):
        raise importlib.metadata.PackageNotFoundError("homr")

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert get_engine_version() == "unknown"


def test_parse_page_spec():
    assert parse_page_spec(None, 4) == [1, 2, 3, 4]
    assert parse_page_spec("", 4) == [1, 2, 3, 4]
    assert parse_page_spec("all", 4) == [1, 2, 3, 4]
    assert parse_page_spec("2-3", 4) == [2, 3]
    assert parse_page_spec("1, 3-4, 2", 4) == [1, 2, 3, 4]
    assert parse_page_spec("2, , 4", 4) == [2, 4]


@pytest.mark.parametrize("spec,total,match", [
    ("1", 0, "no pages"),
    ("abc", 4, "Invalid page range"),
    ("0-2", 4, "start at 1"),
    ("3-2", 4, "in order"),
    ("2-5", 4, "out of range"),
    (", ,", 4, "No pages selected"),
])
def test_parse_page_spec_errors(spec, total, match):
    with pytest.raises(OmrError, match=match):
        parse_page_spec(spec, total)


def test_deskew_and_preprocess_modes():
    blank = np.full((200, 300, 3), 255, dtype=np.uint8)
    # Blank image has no lines -> deskew returns unchanged
    assert deskew_image(blank).shape == blank.shape

    # Draw tilted horizontal lines (+3 degrees) and verify deskew rotates
    tilted = np.full((200, 400, 3), 255, dtype=np.uint8)
    for y in (50, 70, 90, 110, 130):
        cv2.line(tilted, (20, y), (380, y + 18), (0, 0, 0), 2)
    straight = deskew_image(tilted)
    assert straight.shape == tilted.shape

    # Vertical line only -> ignored by +/-10 deg filter
    vert = np.full((200, 400, 3), 255, dtype=np.uint8)
    cv2.line(vert, (100, 10), (100, 190), (0, 0, 0), 3)
    cv2.line(vert, (120, 10), (200, 190), (0, 0, 0), 3)
    assert deskew_image(vert).shape == vert.shape

    # Horizontal line with <0.05 deg tilt -> no rotation needed
    flat = np.full((200, 400, 3), 255, dtype=np.uint8)
    for y in (50, 70, 90):
        cv2.line(flat, (20, y), (380, y), (0, 0, 0), 2)
    assert deskew_image(flat) is flat

    for mode in ("auto", "faded", "binarize", "none", "unknown"):
        res = preprocess_page_image(tilted, mode=mode, deskew=(mode == "faded"))
        assert res.shape == tilted.shape


def test_default_render_pdf_subset_and_cancel(tmp_path):
    pages = _default_render_pdf(FIXTURE, tmp_path, dpi=72, pages_spec="2-3", preprocess_mode="faded", deskew=True)
    assert [p.name for p in pages] == ["page_002.png", "page_003.png"]

    with pytest.raises(CancelledError):
        _default_render_pdf(FIXTURE, tmp_path, dpi=72, is_cancelled=lambda: True)


def test_default_render_empty_pdf(monkeypatch, tmp_path):
    import pypdfium2 as pdfium
    monkeypatch.setattr(pdfium, "PdfDocument", lambda p: [])
    with pytest.raises(OmrError, match="no pages"):
        _default_render_pdf(FIXTURE, tmp_path, dpi=72)


def test_recognize_success(pdf, tmp_path):
    seen_cb = []

    def fake_render(p, out_dir, dpi, pages_spec=None, is_cancelled=None):
        assert pages_spec == "2-3"
        img = out_dir / "page_002.png"
        img.write_text("img")
        return [img]

    def fake_run(pages, cb, is_cancelled=None):
        if cb:
            cb(1, len(pages))
        xml = pages[0].with_suffix(".musicxml")
        xml.write_text("<score-partwise/>")
        return [xml]

    eng = HomrEngine(dpi=200, pages_spec="2-3", renderer=fake_render, runner=fake_run,
                     page_callback=lambda i, t: seen_cb.append((i, t)))
    outputs = eng.recognize(pdf, tmp_path / "out")
    assert [p.name for p in outputs] == ["page_002.musicxml"]
    assert seen_cb == [(1, 1)]


def test_recognize_with_default_render(tmp_path):
    def fake_run(pages, cb, is_cancelled=None):
        xml = pages[0].with_suffix(".musicxml")
        xml.write_text("<score-partwise/>")
        return [xml]

    eng = HomrEngine(dpi=72, pages_spec="1", runner=fake_run)
    outputs = eng.recognize(FIXTURE, tmp_path / "out")
    assert len(outputs) == 1


def test_recognize_cancelled_in_runner(pdf, tmp_path):
    def fake_render(p, out_dir, dpi, pages_spec=None, is_cancelled=None):
        return [out_dir / "page_001.png"]

    def cancel_run(pages, cb, is_cancelled=None):
        raise CancelledError("aborted")

    with pytest.raises(CancelledError):
        HomrEngine(renderer=fake_render, runner=cancel_run).recognize(pdf, tmp_path / "out")


def test_missing_pdf(tmp_path):
    with pytest.raises(OmrError, match="not found"):
        HomrEngine().recognize(tmp_path / "missing.pdf", tmp_path)


def test_render_failure(pdf, tmp_path):
    def bad_render(p, out_dir, dpi, *a):
        raise ValueError("corrupt pdf")

    with pytest.raises(OmrError, match="Failed to render"):
        HomrEngine(renderer=bad_render).recognize(pdf, tmp_path / "out")


def test_render_omr_error_passthrough(pdf, tmp_path):
    def empty_render(p, out_dir, dpi, *a):
        raise OmrError("PDF has no pages")

    with pytest.raises(OmrError, match="no pages"):
        HomrEngine(renderer=empty_render).recognize(pdf, tmp_path / "out")


def test_runner_exception(pdf, tmp_path):
    def fake_render(p, out_dir, dpi, *a):
        return [out_dir / "page_001.png"]

    def bad_run(pages, cb, *a):
        raise RuntimeError("onnx crash")

    with pytest.raises(OmrError, match="recognition failed"):
        HomrEngine(renderer=fake_render, runner=bad_run).recognize(pdf, tmp_path / "out")


def test_no_output(pdf, tmp_path):
    def fake_render(p, out_dir, dpi, *a):
        return [out_dir / "page_001.png"]

    with pytest.raises(OmrError, match="no MusicXML"):
        HomrEngine(renderer=fake_render, runner=lambda pages, cb, *a: []).recognize(pdf, tmp_path / "out")


def test_render_failure_modes(monkeypatch, tmp_path):
    from PIL import Image

    # imwrite returning False raises OmrError instead of silently continuing
    monkeypatch.setattr(cv2, "imwrite", lambda *_a, **_k: False)
    with pytest.raises(OmrError, match="Could not save rendered page 1"):
        _default_render_pdf(FIXTURE, tmp_path, dpi=72, pages_spec="1")

    # Image branch imwrite False
    img_in = tmp_path / "score.png"
    Image.new("RGB", (60, 80), (255, 255, 255)).save(img_in)
    with pytest.raises(OmrError, match="Could not save rendered page 1"):
        _default_render_pdf(img_in, tmp_path, dpi=72)
    monkeypatch.undo()

    # MemoryError during PDF page render gives lower-DPI hint
    import pypdfium2 as pdfium

    class _OomPage:
        def get_size(self):
            return (612.0, 792.0)

        def render(self, scale=1.0):
            raise MemoryError("oom")

    class _OomDoc:
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return _OomPage()

        def close(self):
            pass

    monkeypatch.setattr(pdfium, "PdfDocument", lambda _p: _OomDoc())
    with pytest.raises(OmrError, match="try a lower Render DPI"):
        _default_render_pdf(FIXTURE, tmp_path, dpi=300)

    # Generic exception during PDF page render includes exception type
    class _BrokenPage:
        def get_size(self):
            return (612.0, 792.0)

        def render(self, scale=1.0):
            raise RuntimeError("corrupt stream")

    class _BrokenDoc(_OomDoc):
        def __getitem__(self, idx):
            return _BrokenPage()

    monkeypatch.setattr(pdfium, "PdfDocument", lambda _p: _BrokenDoc())
    with pytest.raises(OmrError, match="RuntimeError: corrupt stream"):
        _default_render_pdf(FIXTURE, tmp_path, dpi=72)
    monkeypatch.undo()

    # Image branch MemoryError and generic exception
    import pdf2musescore.engines.homr_engine as he

    monkeypatch.setattr(he, "load_pil_image_rgb", lambda *_a, **_k: (_ for _ in ()).throw(MemoryError("img oom")))
    with pytest.raises(OmrError, match="Out of memory loading image page 1"):
        _default_render_pdf(img_in, tmp_path, dpi=72)

    monkeypatch.setattr(he, "load_pil_image_rgb", lambda *_a, **_k: (_ for _ in ()).throw(ValueError("bad img")))
    with pytest.raises(OmrError, match="ValueError: bad img"):
        _default_render_pdf(img_in, tmp_path, dpi=72)


def test_run_pages_success_partial_failure_all_fail_and_cancel(tmp_path, caplog):
    from PIL import Image
    from pdf2musescore.engines.homr_engine import run_pages

    p1 = tmp_path / "page_001.png"
    p2 = tmp_path / "page_002.png"
    Image.new("RGB", (40, 50), (255, 255, 255)).save(p1)
    # p2 intentionally missing so _image_dimensions exercises fallback safely
    seen_cb: list[tuple[int, int]] = []

    def ok_proc(img: Path) -> Path:
        out = img.with_suffix(".musicxml")
        out.write_text("<score-partwise/>")
        return out

    with caplog.at_level("INFO", logger="pdf2musescore.engines.homr_engine"):
        res = run_pages([p1, p2], ok_proc, page_cb=lambda i, t: seen_cb.append((i, t)))
    assert len(res) == 2
    assert seen_cb == [(1, 2), (2, 2)]
    assert "40x50 px" in caplog.text

    # Partial failure logs warning summary and returns surviving pages
    caplog.clear()

    def partial_proc(img: Path):
        if img == p1:
            raise ValueError("segnet crash")
        return img.with_suffix(".musicxml")

    with caplog.at_level("WARNING", logger="pdf2musescore.engines.homr_engine"):
        res_partial = run_pages([p1, p2], partial_proc)
    assert res_partial == [p2.with_suffix(".musicxml")]
    assert "1 of 2 page(s) could not be read" in caplog.text
    assert "ValueError: segnet crash" in caplog.text

    # All fail raises OmrError with every page's error details
    def all_fail_proc(img: Path):
        if img == p1:
            raise RuntimeError("segnet crash")
        return None  # NoOutput

    with pytest.raises(OmrError, match="segnet crash") as ei:
        run_pages([p1, p2], all_fail_proc)
    assert "NoOutput" in str(ei.value)

    # OmrError raised by runner passes through HomrEngine.recognize without double-wrapping
    eng = HomrEngine(
        renderer=lambda p, out_dir, dpi, *a: [p1, p2],
        runner=lambda pages, cb, *a: run_pages(pages, all_fail_proc),
    )
    with pytest.raises(OmrError, match=r"^homr could not read any"):
        eng.recognize(FIXTURE, tmp_path / "out")

    # Cancelled propagates immediately
    with pytest.raises(CancelledError):
        run_pages([p1], ok_proc, is_cancelled=lambda: True)

    def cancel_mid(_img: Path):
        raise CancelledError("stop")

    with pytest.raises(CancelledError):
        run_pages([p1], cancel_mid)


def test_homr_engine_full_score_routing_and_isolation(pdf, tmp_path):
    seen_fs: list[dict] = []
    seen_std: list[bool] = []

    def fake_render(p, out_dir, dpi, pages_spec=None, is_cancelled=None):
        img = out_dir / "page_001.png"
        img.write_text("img")
        return [img]

    def fake_std_run(pages, cb, is_cancelled=None):
        seen_std.append(True)
        xml = pages[0].with_suffix(".musicxml")
        xml.write_text("<score-partwise/>")
        return [xml]

    def fake_fs_run(pages, **kwargs):
        seen_fs.append(kwargs)
        xml = pages[0].with_suffix(".musicxml")
        xml.write_text("<score-partwise/>")
        return [xml]

    # Standard mode never calls fullscore_runner
    eng_std = HomrEngine(
        dpi=300,
        renderer=fake_render,
        runner=fake_std_run,
        full_score=False,
        fullscore_runner=fake_fs_run,
    )
    eng_std.recognize(pdf, tmp_path / "std")
    assert seen_std == [True] and seen_fs == []

    # Full Score mode routes exclusively to fullscore_runner with target_width and staff_callback
    staff_cb = lambda *a: None
    eng_fs = HomrEngine(
        dpi=500,
        renderer=fake_render,
        runner=fake_std_run,
        full_score=True,
        full_score_target_width=4096,
        staff_callback=staff_cb,
        fullscore_runner=fake_fs_run,
    )
    eng_fs.recognize(pdf, tmp_path / "fs")
    assert len(seen_fs) == 1
    assert seen_fs[0]["target_width"] == 4096
    assert seen_fs[0]["staff_cb"] is staff_cb


@dataclass
class _StdStaff:
    min_x: float
    max_x: float
    min_y: float
    max_y: float


def test_annotate_standard_page_instruments(tmp_path):
    assert annotate_standard_page_instruments(tmp_path / "p.png", tmp_path / "missing.xml", []) == []

    bad_xml = tmp_path / "bad.musicxml"
    bad_xml.write_text("<broken", encoding="utf-8")
    assert annotate_standard_page_instruments(tmp_path / "p.png", bad_xml, []) == []

    empty_xml = tmp_path / "empty.musicxml"
    empty_xml.write_text("<score-partwise/>", encoding="utf-8")
    assert annotate_standard_page_instruments(tmp_path / "p.png", empty_xml, []) == []

    png = tmp_path / "page_001.png"
    Image.new("RGB", (1000, 1200), (255, 255, 255)).save(png)

    def _homr_xml(part_count: int, staves_per_part: tuple[int, ...] = ()) -> str:
        sps = []
        pts = []
        for i in range(part_count):
            st = staves_per_part[i] if i < len(staves_per_part) else 1
            pname = "Piano" if st == 2 else "Voice"
            isound = "keyboard.piano" if st == 2 else "voice"
            mprog = "1" if st == 2 else "54"
            st_tag = f"<staves>{st}</staves>" if st == 2 else ""
            sps.append(
                f"<score-part id='P{i+1}'><part-name>{pname}</part-name>"
                f"<score-instrument id='P{i+1}-I1'><instrument-name>{pname}</instrument-name>"
                f"<instrument-sound>{isound}</instrument-sound></score-instrument>"
                f"<midi-instrument id='P{i+1}-I1'><midi-channel>{i+1}</midi-channel>"
                f"<midi-program>{mprog}</midi-program></midi-instrument></score-part>"
            )
            pts.append(
                f"<part id='P{i+1}'><measure number='1'><attributes>{st_tag}"
                f"<clef><sign>G</sign><line>2</line></clef></attributes><note/></measure></part>"
            )
        return f"<score-partwise><part-list>{''.join(sps)}</part-list>{''.join(pts)}</score-partwise>"

    # 1) Multi-part string orchestra score: left-margin OCR assigns Violin I + Violoncello
    # y_lo=200.0 -> clamped margin crop starts at crop_y0 = 200 - 24 = 176 (crop-local Y = page_y - 176)
    x1 = tmp_path / "strings.musicxml"
    x1.write_text(_homr_xml(2), encoding="utf-8")
    ms_strings = [SimpleNamespace(staffs=[_StdStaff(180, 950, 260, 320), _StdStaff(180, 950, 440, 500)])]
    names = annotate_standard_page_instruments(
        png,
        x1,
        ms_strings,
        margin_ocr_runner=lambda _m: (
            [[[20, 99], [140, 99], [140, 129], [20, 129]], [[20, 279], [140, 279], [140, 309], [20, 309]]],
            ["Violin I", "Violoncello"],
        ),
    )
    assert names == ["Violin I", "Violoncello"]
    r1 = ET.parse(x1).getroot()
    assert r1.findtext("./part-list/score-part[@id='P1']/score-instrument/instrument-sound") == "strings.violin"
    assert r1.findtext("./part-list/score-part[@id='P1']/midi-instrument/midi-program") == "41"
    assert r1.findtext("./part-list/score-part[@id='P2']/score-instrument/instrument-sound") == "strings.cello"
    assert r1.findtext("./part-list/score-part[@id='P2']/midi-instrument/midi-program") == "43"

    # 2) Single-part with no left-margin name -> detects written instrument in header + tempo marking
    x2 = tmp_path / "solo_header.musicxml"
    x2.write_text(_homr_xml(1), encoding="utf-8")
    ms_solo = [SimpleNamespace(staffs=[_StdStaff(80, 950, 240, 300)])]
    names2 = annotate_standard_page_instruments(
        png,
        x2,
        ms_solo,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _h: ([[[60, 150], [240, 150], [240, 180], [60, 180]]], ["Bb Clarinet"]),
        tempo_ocr_runner=lambda _h: ([[[100, 190], [310, 190], [310, 220], [100, 220]]], ["Andante = 88"]),
    )
    assert names2 == ["Bb Clarinet"]
    r2 = ET.parse(x2).getroot()
    assert r2.findtext("./part-list/score-part/score-instrument/instrument-sound") == "wind.reed.clarinet.bflat"
    assert r2.findtext("./part-list/score-part/midi-instrument/midi-program") == "72"
    assert r2.findtext("./part/measure/attributes/transpose/chromatic") == "-2"
    assert r2.findtext("./part/measure/direction/direction-type/words") == "Andante "
    assert r2.findtext("./part/measure/direction/direction-type/metronome/per-minute") == "88"

    # 3) Single-part with NO written instrument name anywhere -> falls back from Voice to Piano
    x3 = tmp_path / "solo_noname.musicxml"
    x3.write_text(_homr_xml(1), encoding="utf-8")
    names3 = annotate_standard_page_instruments(
        png,
        x3,
        ms_solo,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _h: ([[[350, 50], [600, 50], [600, 90], [350, 90]]], ["Prélude."]),
    )
    assert names3 == ["Piano"]
    r3 = ET.parse(x3).getroot()
    assert r3.findtext("./part-list/score-part/part-name") == "Piano"
    assert r3.findtext("./part-list/score-part/score-instrument/instrument-sound") == "keyboard.piano"
    assert r3.findtext("./part-list/score-part/midi-instrument/midi-program") == "1"

    # 4) Grand-staff (2 staves) + single staff preserves Piano and detects Percussion 1 (ch 10)
    # y_lo = 200 - 50 = 150 -> clamped margin crop starts at crop_y0 = 150 - 24 = 126 (page 470..500 -> local 344..374)
    x4 = tmp_path / "grand_plus_perc.musicxml"
    x4.write_text(_homr_xml(2, staves_per_part=(2, 1)), encoding="utf-8")
    ms_gp = [
        SimpleNamespace(
            staffs=[
                _StdStaff(200, 950, 200, 250),
                _StdStaff(200, 950, 310, 360),
                _StdStaff(200, 950, 460, 510),
            ]
        )
    ]
    names4 = annotate_standard_page_instruments(
        png,
        x4,
        ms_gp,
        margin_ocr_runner=lambda _m: ([[[20, 344], [160, 344], [160, 374], [20, 374]]], ["Snare Drum"]),
    )
    assert names4 == ["Piano", "Snare Drum"]
    r4 = ET.parse(x4).getroot()
    assert r4.findtext("./part-list/score-part[@id='P2']/midi-instrument/midi-channel") == "10"
    assert r4.find("./part-list/score-part[@id='P2']/midi-instrument/midi-program") is None

    # 5) Indented single staff with movement title "Prélude." above & plate "262" in margin -> Piano fallback
    # y_lo = 260 - 60 = 200 -> crop_y0 = 176 (page 200..230 -> local 24..54; page 275..300 -> local 99..124)
    x5_indented = tmp_path / "indented_title.musicxml"
    x5_indented.write_text(_homr_xml(1), encoding="utf-8")
    ms_indented = [SimpleNamespace(staffs=[_StdStaff(180, 950, 260, 320)])]
    names5 = annotate_standard_page_instruments(
        png,
        x5_indented,
        ms_indented,
        margin_ocr_runner=lambda _m: (
            [[[40, 24], [150, 24], [150, 54], [40, 54]], [[20, 99], [65, 99], [65, 124], [20, 124]]],
            ["Prélude.", "262"],
        ),
        header_ocr_runner=lambda _h: ([[[40, 200], [150, 200], [150, 230], [40, 230]]], ["Prélude."]),
    )
    assert names5 == ["Piano"]
    # Also test skipping non-instrument text sitting directly beside the staff (e.g. "Allegro")
    x5_noninst = tmp_path / "beside_noninst.musicxml"
    x5_noninst.write_text(_homr_xml(1), encoding="utf-8")
    assert (
        annotate_standard_page_instruments(
            png,
            x5_noninst,
            ms_indented,
            margin_ocr_runner=lambda _m: ([[[20, 99], [140, 99], [140, 124], [20, 124]]], ["Allegro"]),
            header_ocr_runner=lambda _h: ([], []),
        )
        == ["Piano"]
    )

    # 6) Mismatched staff count & empty multi_staffs still falls back dummy Voice -> Piano cleanly
    x5 = tmp_path / "mismatch.musicxml"
    x5.write_text(_homr_xml(1), encoding="utf-8")
    assert annotate_standard_page_instruments(png, x5, [SimpleNamespace(staffs=[])]) == ["Piano"]

    # 7) Multi-system tempo detection maps System 0 (left + right) and System 1 (right)
    x7 = tmp_path / "multi_sys.musicxml"
    x7.write_text(
        "<score-partwise><part-list><score-part id='P1'><part-name>Voice</part-name>"
        "<score-instrument id='P1-I1'><instrument-name>Voice</instrument-name><instrument-sound>voice</instrument-sound></score-instrument>"
        "<midi-instrument id='P1-I1'><midi-channel>1</midi-channel><midi-program>54</midi-program></midi-instrument>"
        "</score-part></part-list><part id='P1'>"
        "<measure number='1'><attributes><key><fifths>2</fifths></key><clef><sign>G</sign><line>2</line></clef></attributes><note/></measure>"
        "<measure number='2'><note/><barline location='right'><bar-style>light-light</bar-style></barline></measure>"
        "<measure number='3'><attributes><key><fifths>-2</fifths></key></attributes><note/></measure>"
        "<measure number='4'><print new-system='yes'/><note/></measure>"
        "<measure number='5'><note/></measure>"
        "<measure number='6'><note/></measure>"
        "</part></score-partwise>",
        encoding="utf-8",
    )
    ms_multi = [
        SimpleNamespace(staffs=[_StdStaff(120, 920, 200, 260)]),
        SimpleNamespace(staffs=[_StdStaff(80, 920, 420, 480)]),
    ]
    band_calls = {"n": 0}

    def _multi_tempo_ocr(_crop):
        band_calls["n"] += 1
        if band_calls["n"] == 1:
            return (
                [[[130, 120], [340, 120], [340, 150], [130, 150]], [[660, 120], [880, 120], [880, 150], [660, 150]]],
                ["Andante maestoso (J=72)", "Allegro (in t) alla Spagnola"],
            )
        return (
            [[[700, 20], [900, 20], [900, 50], [700, 50]], [[730, 55], [900, 55], [900, 80], [730, 80]]],
            ["Andante moderato (J=s4)", "trang. rit."],
        )

    annotate_standard_page_instruments(
        png,
        x7,
        ms_multi,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _h: ([[[40, 60], [180, 60], [180, 90], [40, 90]]], ["BARITONE"]),
        tempo_ocr_runner=_multi_tempo_ocr,
        rehearsal_ocr_runner=lambda _c: ([[[620, 115], [652, 115], [652, 152], [620, 152]]], ["A"]),
    )
    r7 = ET.parse(x7).getroot()
    ms7 = r7.findall("./part/measure")
    assert r7.findtext("./part/measure[@number='1']/attributes/transpose/chromatic") == "-2"
    assert r7.findtext("./part/measure[@number='1']/attributes/transpose/octave-change") == "-1"
    assert ms7[0].findtext("./direction/direction-type/words") == "Andante maestoso "
    assert ms7[2].findtext("./direction/direction-type/words") == "Allegro (in 1) alla Spagnola"
    assert ms7[2].findtext("./direction/direction-type/rehearsal") == "A"
    assert ms7[5].findtext("./direction/direction-type/words") == "Andante moderato "
    assert ms7[5].find("./direction/sound").get("tempo") == "84"
    expr_words = [w.text for w in r7.findall(".//direction/direction-type/words[@font-style='italic']")]
    assert "tranq." in expr_words and "rit." in expr_words

    # 8) Standard Mode excludes boxed rehearsal mark coordinates from tempo OCR so boxed 'A' never becomes 'A Tempo'
    x8 = tmp_path / "boxed_excl.musicxml"
    x8.write_text(_homr_xml(1), encoding="utf-8")
    png_boxed = tmp_path / "page_boxed.png"
    img_b = np.full((600, 1000, 3), 255, dtype=np.uint8)
    cv2.rectangle(img_b, (150, 90), (200, 140), (0, 0, 0), thickness=3)
    cv2.putText(img_b, "A", (162, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2)
    Image.fromarray(cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB)).save(png_boxed)
    ms_boxed = [SimpleNamespace(staffs=[_StdStaff(120, 920, 200, 260)])]
    annotate_standard_page_instruments(
        png_boxed,
        x8,
        ms_boxed,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _h: ([], []),
        rehearsal_ocr_runner=lambda _c: ([], ["A"]),
        tempo_ocr_runner=lambda _c: (
            [[[154, 94], [196, 94], [196, 136], [154, 136]], [[208, 96], [390, 96], [390, 132], [208, 132]]],
            ["A", "Tempo = 76"],
        ),
    )
    r8 = ET.parse(x8).getroot()
    assert r8.findtext("./part/measure/direction/direction-type/rehearsal") == "A"
    assert r8.findtext("./part/measure/direction/direction-type/words") == "Tempo "


def test_resolve_effective_standard_systems_and_capture_geometry():
    assert resolve_effective_standard_systems([]) == []

    class _Row:
        def __init__(self, staffs):
            self.staffs = staffs

        def break_apart(self):
            return [_Row([st]) for st in self.staffs]

    s1, s2, s3, g1 = (
        _StdStaff(100, 900, 100, 140),
        _StdStaff(100, 900, 200, 240),
        _StdStaff(100, 900, 300, 340),
        _StdStaff(100, 900, 420, 620),
    )
    pre_rows = [_Row([s1, s2, s3]), _Row([g1])]
    merged_rows = [_Row([s1, s2, s3, g1]), _Row([s1, s2, s3, g1])]

    # Uniform rows stay intact without needing _assign_parts
    assert resolve_effective_standard_systems(merged_rows) == merged_rows

    # Non-uniform rows with assign_parts_fn returning slot assignments stay intact
    non_uniform = [_Row([g1]), _Row([s1, g1])]
    assert resolve_effective_standard_systems(non_uniform, assign_parts_fn=lambda _r: [(1,), (0, 1)]) == non_uniform

    # Non-uniform rows where assign_parts_fn returns None mirror parse_staffs break_apart()
    broken = resolve_effective_standard_systems(non_uniform, assign_parts_fn=lambda _r: None)
    assert [len(r.staffs) for r in broken] == [1, 1, 1]

    # Fallback when row has no break_apart() method
    plain_non_uniform = [SimpleNamespace(staffs=[g1]), SimpleNamespace(staffs=[s1, g1])]
    broken_plain = resolve_effective_standard_systems(plain_non_uniform, assign_parts_fn=lambda _r: None)
    assert [len(r.staffs) for r in broken_plain] == [1, 1, 1]

    # capture_standard_homr_geometry captures post-repair_systems & restores hooks even on error
    def orig_detect(_img, _cfg):
        return (pre_rows, None, None, None, 5, lambda pt: (pt[0] * 2.0, pt[1] * 2.0))

    def orig_repair(_dbg, _staffs):
        return merged_rows

    fake_hmain = SimpleNamespace(detect_staffs_in_image=orig_detect, repair_systems=orig_repair)
    captured = {}
    with capture_standard_homr_geometry(fake_hmain, captured):
        fake_hmain.detect_staffs_in_image("p.png", None)
        assert len(captured["multi_staffs"]) == 2
        assert len(captured["multi_staffs"][0].staffs) == 3  # pre-repair before repair_systems runs
        fake_hmain.repair_systems(None, captured["multi_staffs"])
        assert len(captured["multi_staffs"]) == 2
        assert len(captured["multi_staffs"][0].staffs) == 4  # updated to post-repair_systems
        assert captured["to_input_image"]((3.0, 4.0)) == (6.0, 8.0)

    assert fake_hmain.detect_staffs_in_image is orig_detect
    assert fake_hmain.repair_systems is orig_repair

    # Restoration on exception
    with pytest.raises(RuntimeError, match="boom"):
        with capture_standard_homr_geometry(fake_hmain, captured):
            raise RuntimeError("boom")
    assert fake_hmain.detect_staffs_in_image is orig_detect
    assert fake_hmain.repair_systems is orig_repair

    # Works cleanly when hmain lacks repair_systems
    no_repair_hmain = SimpleNamespace(detect_staffs_in_image=orig_detect)
    captured2 = {}
    with capture_standard_homr_geometry(no_repair_hmain, captured2):
        no_repair_hmain.detect_staffs_in_image("p.png", None)
        assert len(captured2["multi_staffs"][0].staffs) == 3
    assert no_repair_hmain.detect_staffs_in_image is orig_detect


def test_quartet_post_repair_labels_avg_h_and_midpage_annotations(tmp_path):
    class _GrandStaff:
        def __init__(self, min_x, max_x, min_y, max_y, top_bot=None):
            self.min_x, self.max_x, self.min_y, self.max_y = min_x, max_x, min_y, max_y
            self.is_grandstaff = True
            self._top_bot = top_bot

        def split(self):
            if self._top_bot is None:
                return None
            return [
                _StdStaff(self.min_x, self.max_x, self._top_bot[0], self._top_bot[1]),
                _StdStaff(self.min_x, self.max_x, self._top_bot[2], self._top_bot[3]),
            ]

    # Build 4-part quartet MusicXML (3 single-staff strings + 2-staff Piano), 2 systems (m1-2, m3-4)
    sps, pts = [], []
    for i in range(4):
        st = 2 if i == 3 else 1
        pname = "Piano" if st == 2 else "Voice"
        isound = "keyboard.piano" if st == 2 else "voice"
        mprog = "1" if st == 2 else "54"
        st_tag = "<staves>2</staves>" if st == 2 else ""
        sps.append(
            f"<score-part id='P{i+1}'><part-name>{pname}</part-name>"
            f"<score-instrument id='P{i+1}-I1'><instrument-name>{pname}</instrument-name>"
            f"<instrument-sound>{isound}</instrument-sound></score-instrument>"
            f"<midi-instrument id='P{i+1}-I1'><midi-channel>{i+1}</midi-channel>"
            f"<midi-program>{mprog}</midi-program></midi-instrument></score-part>"
        )
        pts.append(
            f"<part id='P{i+1}'>"
            f"<measure number='1'><attributes>{st_tag}<clef><sign>G</sign><line>2</line></clef></attributes><note/></measure>"
            f"<measure number='2'><note/></measure>"
            f"<measure number='3'><print new-system='yes'/><note/></measure>"
            f"<measure number='4'><note/></measure>"
            f"</part>"
        )
    xml_path = tmp_path / "quartet.musicxml"
    xml_path.write_text(f"<score-partwise><part-list>{''.join(sps)}</part-list>{''.join(pts)}</score-partwise>", encoding="utf-8")

    # avg_h guard: stays ~60 px (not inflated by 240 px GrandStaff) whether split() is present or None
    sys0_with_split = [
        _StdStaff(220, 960, 140, 200),
        _StdStaff(220, 960, 260, 320),
        _StdStaff(220, 960, 380, 440),
        _GrandStaff(220, 960, 520, 760, top_bot=(520, 580, 700, 760)),
    ]
    sys1_with_split = [
        _StdStaff(220, 960, 940, 1000),
        _StdStaff(220, 960, 1060, 1120),
        _StdStaff(220, 960, 1180, 1240),
        _GrandStaff(220, 960, 1320, 1560, top_bot=(1320, 1380, 1500, 1560)),
    ]
    ms_split = [SimpleNamespace(staffs=sys0_with_split), SimpleNamespace(staffs=sys1_with_split)]
    parts = ET.parse(xml_path).getroot().findall("part")
    _cx, _slx, _tsy, part_cys_a, _pt, _pb, avg_h_a = _resolve_system_geometry(ms_split, parts, None)
    assert part_cys_a == [170.0, 290.0, 410.0, 640.0]
    assert 55.0 <= avg_h_a <= 65.0

    sys0_no_split = [
        _StdStaff(220, 960, 140, 200),
        _StdStaff(220, 960, 260, 320),
        _StdStaff(220, 960, 380, 440),
        _GrandStaff(220, 960, 520, 760, top_bot=None),
    ]
    _cx, _slx, _tsy, part_cys_b, _pt, _pb, avg_h_b = _resolve_system_geometry(
        [SimpleNamespace(staffs=sys0_no_split)], parts, None
    )
    assert part_cys_b == [170.0, 290.0, 410.0, 640.0]
    assert 60.0 <= avg_h_b <= 70.0

    png = tmp_path / "quartet.png"
    Image.new("RGB", (1050, 1700), (255, 255, 255)).save(png)

    tempo_calls = {"n": 0}
    reh_calls = {"n": 0}

    def _tempo_ocr(_crop):
        tempo_calls["n"] += 1
        if tempo_calls["n"] == 1:
            return ([[[225, 80], [430, 80], [430, 112], [225, 112]]], ["Allegro (J=120)"])
        # System 2 band crop starts at y = max(756, 940 - 156) = 784; local y=110 -> page y=894 (above sy0=940)
        return ([[[230, 110], [440, 110], [440, 138], [230, 138]]], ["espress."])

    def _reh_ocr(crop):
        reh_calls["n"] += 1
        # Blank PNG has 0 boxed contours, so System 1 unboxed is call #1 and System 2 unboxed is call #2
        if crop.shape[0] < 300 and reh_calls["n"] == 2:
            return ([[[240, 105], [272, 105], [272, 136], [240, 136]]], ["B"])
        return ([], [])

    # y_lo=80.0 -> clamped margin crop starts at crop_y0 = 80 - 24 = 56 (crop-local Y = page_y - 56)
    names = annotate_standard_page_instruments(
        png,
        xml_path,
        ms_split,
        margin_ocr_runner=lambda _m: (
            [
                [[30, 99], [160, 99], [160, 129], [30, 129]],
                [[30, 219], [160, 219], [160, 249], [30, 249]],
                [[30, 339], [160, 339], [160, 369], [30, 369]],
                [[30, 569], [160, 569], [160, 599], [30, 599]],
            ],
            ["Violino", "Viola", "Violoncello", "Piano"],
        ),
        tempo_ocr_runner=_tempo_ocr,
        rehearsal_ocr_runner=_reh_ocr,
    )
    assert names == ["Violino", "Viola", "Violoncello", "Piano"]

    root = ET.parse(xml_path).getroot()
    assert [sp.findtext("./score-instrument/instrument-sound") for sp in root.findall("./part-list/score-part")] == [
        "strings.violin",
        "strings.viola",
        "strings.cello",
        "keyboard.piano",
    ]
    assert [sp.findtext("./midi-instrument/midi-program") for sp in root.findall("./part-list/score-part")] == [
        "41",
        "42",
        "43",
        "1",
    ]
    p1_ms = root.findall("./part[@id='P1']/measure")
    assert p1_ms[0].findtext("./direction/direction-type/words") == "Allegro "
    assert p1_ms[0].find("./direction/sound").get("tempo") == "120"
    assert p1_ms[2].findtext("./direction/direction-type/words[@font-style='italic']") == "espress."
    assert p1_ms[2].findtext("./direction/direction-type/rehearsal") == "B"


def test_annotate_standard_page_instruments_detects_midpage_sections_and_resets_tempo(tmp_path):
    xml = """<score-partwise version="4.0">
      <work><work-title>1. CHRIST, THOU ART MY LIFE</work-title></work>
      <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1"><attributes><key><fifths>1</fifths></key><clef><sign>G</sign><line>2</line></clef></attributes><note/></measure>
        <measure number="2"><note/><barline location="right"><bar-style>light-heavy</bar-style></barline></measure>
        <measure number="3"><print new-system="yes"/><attributes><key><fifths>2</fifths></key></attributes><note/></measure>
      </part>
    </score-partwise>"""
    xml_path = tmp_path / "chorales.musicxml"
    xml_path.write_text(xml, encoding="utf-8")
    png = tmp_path / "chorales.png"
    Image.new("RGB", (1400, 1800), (255, 255, 255)).save(png)

    ms_rows = [
        SimpleNamespace(staffs=[_StdStaff(180, 1220, 220, 280)]),
        SimpleNamespace(staffs=[_StdStaff(180, 1220, 520, 580)]),
    ]

    tempo_calls = {"n": 0}

    def _tempo_ocr(_crop):
        tempo_calls["n"] += 1
        if tempo_calls["n"] == 1:
            return ([[[190, 170], [340, 170], [340, 200], [190, 200]]], ["Andante"])
        return ([[[190, 120], [340, 120], [340, 150], [190, 150]]], ["Andante"])

    def _section_ocr(_crop):
        return (
            [[[380, 60], [1020, 60], [1020, 102], [380, 102]]],
            ["2. I WILL NOT LEAVE THEE, JESUS"],
        )

    annotate_standard_page_instruments(
        png,
        xml_path,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([[[40, 110], [210, 110], [210, 140], [40, 140]]], ["Baritone T.C."]),
        tempo_ocr_runner=_tempo_ocr,
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=_section_ocr,
    )

    root = ET.parse(xml_path).getroot()
    ms = root.findall("./part/measure")
    # System 1 (M3) got mid-page section heading AND its own "Andante" tempo because TempoTracker reset
    m3_words = [w.text for w in ms[2].findall("./direction/direction-type/words")]
    assert "2. I WILL NOT LEAVE THEE, JESUS" in m3_words
    assert "Andante" in m3_words
    assert len(ms[2].findall("./direction/sound[@tempo]")) == 1


def test_annotate_standard_page_fallback_instruments_and_header_precedence(tmp_path):
    xml = """<score-partwise version="4.0">
      <part-list>
        <score-part id="P1">
          <part-name>Voice</part-name>
          <score-instrument id="P1-I1"><instrument-name>Voice</instrument-name></score-instrument>
        </score-part>
      </part-list>
      <part id="P1"><measure number="1"><attributes><clef><sign>F</sign><line>4</line></clef></attributes><note/></measure></part>
    </score-partwise>"""
    png = tmp_path / "page_fb.png"
    Image.new("RGB", (1000, 1200), (255, 255, 255)).save(png)
    ms_rows = [SimpleNamespace(staffs=[_StdStaff(120, 900, 220, 280)])]

    # Page with no running header carries over fallback_instruments=["Violoncello"]
    x_carry = tmp_path / "carry.musicxml"
    x_carry.write_text(xml, encoding="utf-8")
    names_carry = annotate_standard_page_instruments(
        png,
        x_carry,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([], []),
        tempo_ocr_runner=lambda _c: ([], []),
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=lambda _c: ([], []),
        fallback_instruments=["Violoncello"],
    )
    assert names_carry == ["Violoncello"]
    r_carry = ET.parse(x_carry).getroot()
    assert r_carry.findtext("./part-list/score-part[@id='P1']/score-instrument/instrument-sound") == "strings.cello"

    # Explicit detected header ("Violin I") must not be overridden by fallback_instruments
    x_explicit = tmp_path / "explicit.musicxml"
    x_explicit.write_text(xml, encoding="utf-8")
    names_explicit = annotate_standard_page_instruments(
        png,
        x_explicit,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([[[40, 120], [180, 120], [180, 150], [40, 150]]], ["Violin I"]),
        tempo_ocr_runner=lambda _c: ([], []),
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=lambda _c: ([], []),
        fallback_instruments=["Violoncello"],
    )
    assert names_explicit == ["Violin I"]
    r_explicit = ET.parse(x_explicit).getroot()
    assert r_explicit.findtext("./part-list/score-part[@id='P1']/score-instrument/instrument-sound") == "strings.violin"


def test_annotate_standard_page_detects_above_staff_pizz_and_arco(tmp_path):
    xml = """<score-partwise version="4.0">
      <part-list>
        <score-part id="P1"><part-name>Voice</part-name></score-part>
      </part-list>
      <part id="P1">
        <measure number="1"><attributes><clef><sign>G</sign><line>2</line></clef></attributes><note/></measure>
        <measure number="2"><print new-system="yes"/><note/></measure>
      </part>
    </score-partwise>"""
    xml_path = tmp_path / "above_tech.musicxml"
    xml_path.write_text(xml, encoding="utf-8")
    png = tmp_path / "above_tech.png"
    Image.new("RGB", (1200, 1400), (255, 255, 255)).save(png)
    ms_rows = [
        SimpleNamespace(staffs=[_StdStaff(120, 1080, 200, 260)]),
        SimpleNamespace(staffs=[_StdStaff(120, 1080, 620, 680)]),
    ]

    def _tempo_ocr(crop):
        # Sys 0 band has height ~208, Sys 1 above-band has height ~420
        if crop.shape[0] < 300:
            return ([[[150, 150], [230, 150], [230, 180], [150, 180]]], ["pizz."])
        return ([[[150, 320], [230, 320], [230, 350], [150, 350]]], ["arco"])

    annotate_standard_page_instruments(
        png,
        xml_path,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([[[40, 90], [180, 90], [180, 120], [40, 120]]], ["Violin"]),
        tempo_ocr_runner=_tempo_ocr,
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=lambda _c: ([], []),
    )

    ms = ET.parse(xml_path).getroot().findall("./part/measure")
    assert ms[0].findtext("./direction/direction-type/words") == "pizz."
    assert ms[0].find("./direction/sound").get("pizzicato") == "yes"
    assert ms[1].findtext("./direction/direction-type/words") == "arco"
    assert ms[1].find("./direction/sound").get("pizzicato") == "no"


def test_annotate_standard_page_below_staff_techniques_scoped_to_bowed_strings(tmp_path, monkeypatch):
    import pdf2musescore.tempo as tempo_mod

    xml = """<score-partwise version="4.0">
      <part-list>
        <score-part id="P1"><part-name>Voice</part-name></score-part>
      </part-list>
      <part id="P1">
        <measure number="1"><attributes><clef><sign>G</sign><line>2</line></clef></attributes><note/></measure>
        <measure number="2"><print new-system="yes"/><note/></measure>
      </part>
    </score-partwise>"""
    png = tmp_path / "below_tech.png"
    Image.new("RGB", (1200, 1400), (255, 255, 255)).save(png)
    # Far apart systems: sys0 y=150..210, sys1 y=550..610 (gap=340px)
    ms_rows = [
        SimpleNamespace(staffs=[_StdStaff(120, 1080, 150, 210)]),
        SimpleNamespace(staffs=[_StdStaff(120, 1080, 550, 610)]),
    ]

    band_calls: list[dict] = []
    below_calls: list[dict] = []
    orig_band = tempo_mod.extract_system_band_annotations
    orig_below = tempo_mod.extract_techniques_below_system

    def _spy_band(*args, **kwargs):
        band_calls.append({"y_top": args[1], "y_bot": args[2], **kwargs})
        return orig_band(*args, **kwargs)

    def _spy_below(*args, **kwargs):
        below_calls.append({"y_top": args[1], "y_bot": args[2], **kwargs})
        return orig_below(*args, **kwargs)

    monkeypatch.setattr(tempo_mod, "extract_system_band_annotations", _spy_band)
    monkeypatch.setattr(tempo_mod, "extract_techniques_below_system", _spy_below)

    def _tempo_ocr(crop):
        h = crop.shape[0]
        if h > 300:
            # Inter-system band [204, 556): place "pizz." just below Sys 0 (abs y=240..270 -> crop y=36..66)
            return ([[[160, 36], [240, 36], [240, 66], [160, 66]]], ["pizz."])
        if 145 <= h <= 154:
            # Below-last-system strip [604, 754) (h=150; Sys 0 above-band is [0, 158) h=158): place "arco"
            return ([[[160, 20], [240, 20], [240, 50], [160, 50]]], ["arco"])
        return ([], [])

    # 1) Bowed-string part (Violoncello): captures between-system pizz. on Sys 0 and below-last-system arco on Sys 1
    x_cello = tmp_path / "cello_below.musicxml"
    x_cello.write_text(xml, encoding="utf-8")
    annotate_standard_page_instruments(
        png,
        x_cello,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([[[40, 70], [200, 70], [200, 100], [40, 100]]], ["Violoncello"]),
        tempo_ocr_runner=_tempo_ocr,
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=lambda _c: ([], []),
    )
    assert len(below_calls) == 1
    assert band_calls[1]["y_top"] == 204  # prev_bot - 6
    assert band_calls[1]["prev_sys_bot_y"] == 210
    ms_cello = ET.parse(x_cello).getroot().findall("./part/measure")
    assert ms_cello[0].findtext("./direction/direction-type/words") == "pizz."
    assert ms_cello[0].find("./direction/sound").get("pizzicato") == "yes"
    assert ms_cello[1].findtext("./direction/direction-type/words") == "arco"
    assert ms_cello[1].find("./direction/sound").get("pizzicato") == "no"

    # 2) Non-bowed-string part (Trumpet): band_top stays scoped above Sys 1 and below-staff strip is NOT scanned
    band_calls.clear()
    below_calls.clear()
    x_tpt = tmp_path / "trumpet_below.musicxml"
    x_tpt.write_text(xml, encoding="utf-8")
    annotate_standard_page_instruments(
        png,
        x_tpt,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([[[40, 70], [200, 70], [200, 100], [40, 100]]], ["Trumpet in Bb"]),
        tempo_ocr_runner=_tempo_ocr,
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=lambda _c: ([], []),
    )
    assert below_calls == []
    assert band_calls[1]["y_top"] > 350
    assert "prev_sys_bot_y" not in band_calls[1]
    ms_tpt = ET.parse(x_tpt).getroot().findall("./part/measure")
    assert ms_tpt[0].findall("./direction") == []
    assert ms_tpt[1].findall("./direction") == []


def test_annotate_standard_page_allow_techniques_gating(tmp_path):
    xml = """<score-partwise version="4.0">
      <part-list>
        <score-part id="P1"><part-name>Voice</part-name></score-part>
      </part-list>
      <part id="P1">
        <measure number="1"><attributes><clef><sign>G</sign><line>2</line></clef></attributes><note/></measure>
      </part>
    </score-partwise>"""
    png = tmp_path / "allow_tech.png"
    Image.new("RGB", (1000, 600), (255, 255, 255)).save(png)
    ms_rows = [SimpleNamespace(staffs=[_StdStaff(120, 900, 200, 260)])]
    pizz_ocr = lambda _c: ([[[150, 150], [230, 150], [230, 180], [150, 180]]], ["pizz."])

    # 1) Explicit non-string part ("Trumpet") suppresses include_techniques
    x_tpt = tmp_path / "tpt_gate.musicxml"
    x_tpt.write_text(xml, encoding="utf-8")
    annotate_standard_page_instruments(
        png,
        x_tpt,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([[[40, 90], [190, 90], [190, 120], [40, 120]]], ["Trumpet"]),
        tempo_ocr_runner=pizz_ocr,
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=lambda _c: ([], []),
    )
    assert ET.parse(x_tpt).getroot().findall("./part/measure/direction") == []

    # 2) Unlabeled fallback part (detected[0] is None) allows above-staff pizz.
    x_fb = tmp_path / "fb_gate.musicxml"
    x_fb.write_text(xml, encoding="utf-8")
    annotate_standard_page_instruments(
        png,
        x_fb,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([], []),
        tempo_ocr_runner=pizz_ocr,
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=lambda _c: ([], []),
    )
    assert ET.parse(x_fb).getroot().findtext("./part/measure/direction/direction-type/words") == "pizz."

    # 3) Explicit bowed-string part ("Violin") allows above-staff pizz.
    x_vln = tmp_path / "vln_gate.musicxml"
    x_vln.write_text(xml, encoding="utf-8")
    annotate_standard_page_instruments(
        png,
        x_vln,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([[[40, 90], [180, 90], [180, 120], [40, 120]]], ["Violin"]),
        tempo_ocr_runner=pizz_ocr,
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=lambda _c: ([], []),
    )
    assert ET.parse(x_vln).getroot().findtext("./part/measure/direction/direction-type/words") == "pizz."


def test_annotate_standard_page_expr_min_y_midpoint_clamping(tmp_path):
    xml = """<score-partwise version="4.0">
      <part-list>
        <score-part id="P1"><part-name>Voice</part-name></score-part>
      </part-list>
      <part id="P1">
        <measure number="1"><attributes><clef><sign>G</sign><line>2</line></clef></attributes><note/></measure>
        <measure number="2"><print new-system="yes"/><note/></measure>
      </part>
    </score-partwise>"""
    xml_path = tmp_path / "midpoint_clamp.musicxml"
    xml_path.write_text(xml, encoding="utf-8")
    png = tmp_path / "midpoint_clamp.png"
    Image.new("RGB", (1200, 800), (255, 255, 255)).save(png)
    # Sys 0 y=150..210, Sys 1 y=350..410 -> midpoint = 280.
    # For Sys 1, band_top = 206 (default_band_top ~ 206), and expr_min_y is clamped to 280.
    ms_rows = [
        SimpleNamespace(staffs=[_StdStaff(120, 1080, 150, 210)]),
        SimpleNamespace(staffs=[_StdStaff(120, 1080, 350, 410)]),
    ]

    def _tempo_ocr(crop):
        # Sys 1 band starts near y=206; "espress." at crop y=39..64 -> abs y=245..270 (< midpoint 280)
        if crop.shape[0] < 180:
            return ([[[160, 39], [280, 39], [280, 64], [160, 64]]], ["espress."])
        return ([], [])

    annotate_standard_page_instruments(
        png,
        xml_path,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([[[40, 70], [180, 70], [180, 100], [40, 100]]], ["Trumpet"]),
        tempo_ocr_runner=_tempo_ocr,
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=lambda _c: ([], []),
    )
    ms = ET.parse(xml_path).getroot().findall("./part/measure")
    assert ms[1].findall("./direction") == []


def test_annotate_standard_page_system0_opening_movement_heading(tmp_path):
    xml = """<score-partwise version="4.0">
      <work><work-title>SUITE II.</work-title></work>
      <part-list>
        <score-part id="P1"><part-name>Custom Part</part-name></score-part>
      </part-list>
      <part id="P1">
        <measure number="1"><attributes><clef><sign>F</sign><line>4</line></clef></attributes><note/></measure>
      </part>
    </score-partwise>"""
    xml_path = tmp_path / "sys0_mvt.musicxml"
    xml_path.write_text(xml, encoding="utf-8")
    png = tmp_path / "sys0_mvt.png"
    Image.new("RGB", (1200, 800), (255, 255, 255)).save(png)
    ms_rows = [SimpleNamespace(staffs=[_StdStaff(120, 1080, 320, 380)])]

    # _run_band_title_ocr adds pad_y=20 above crop y=0..316
    def _section_ocr(_crop):
        return (
            [
                [[480, 80], [720, 80], [720, 150], [480, 150]],
                [[130, 190], [310, 190], [310, 235], [130, 235]],
                [[1000, 40], [1060, 40], [1060, 70], [1000, 70]],
            ],
            ["SUITE II.", "Prélude.", "64"],
        )

    annotate_standard_page_instruments(
        png,
        xml_path,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([], []),
        tempo_ocr_runner=lambda _c: ([], []),
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=_section_ocr,
    )
    root = ET.parse(xml_path).getroot()
    assert root.findtext("./work/work-title") == "SUITE II."
    assert root.findtext("movement-title") == "Prélude."


@pytest.mark.parametrize(("abbr", "header_text"), [("Vc.", "Vc."), ("Bar. T.C.", "Bar. T.C.")])
def test_annotate_standard_page_filters_part_abbreviation_headers(tmp_path, monkeypatch, abbr, header_text):
    import pdf2musescore.sections as sections_mod

    xml = f"""<score-partwise version="4.0">
      <part-list>
        <score-part id="P1">
          <part-name>Custom Part</part-name>
          <part-abbreviation>{abbr}</part-abbreviation>
        </score-part>
      </part-list>
      <part id="P1">
        <measure number="1">
          <attributes><clef><sign>F</sign><line>4</line></clef></attributes>
          <note/>
          <barline location="right"><bar-style>light-heavy</bar-style></barline>
        </measure>
        <measure number="2"><print new-system="yes"/><note/></measure>
      </part>
    </score-partwise>"""
    png = tmp_path / "abbr_filter.png"
    Image.new("RGB", (1200, 900), (255, 255, 255)).save(png)
    # Large inter-system gap (prev_bot=260, next_top=520) forces section scan on System 1
    ms_rows = [
        SimpleNamespace(staffs=[_StdStaff(120, 1080, 200, 260)]),
        SimpleNamespace(staffs=[_StdStaff(120, 1080, 520, 580)]),
    ]
    captured_names: list[str] = []
    real_detect = sections_mod.detect_and_apply_page_sections

    def _spy_detect(*args, **kwargs):
        captured_names.extend(str(n).lower() for n in kwargs.get("part_names_lower", ()))
        return real_detect(*args, **kwargs)

    monkeypatch.setattr(sections_mod, "detect_and_apply_page_sections", _spy_detect)

    def _make_section_ocr(text: str):
        def _runner(crop):
            # Inter-system band height is ~252 + 40 padding = 292; System-0 band is 196 + 40 = 236
            if crop.shape[0] > 260:
                return ([[[480, 110], [720, 110], [720, 165], [480, 165]]], [text])
            return ([], [])

        return _runner

    # Running header matching part-abbreviation is suppressed
    x_abbr = tmp_path / f"abbr_{abbr.replace(' ', '_').replace('.', '')}.musicxml"
    x_abbr.write_text(xml, encoding="utf-8")
    annotate_standard_page_instruments(
        png,
        x_abbr,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([], []),
        tempo_ocr_runner=lambda _c: ([], []),
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=_make_section_ocr(header_text),
    )
    assert abbr.lower() in captured_names
    ms_abbr = ET.parse(x_abbr).getroot().findall("./part/measure")
    assert ms_abbr[1].findall("./direction/direction-type/words") == []

    # Positive control: genuine heading on identical geometry IS injected
    x_ctrl = tmp_path / "abbr_ctrl.musicxml"
    x_ctrl.write_text(xml, encoding="utf-8")
    annotate_standard_page_instruments(
        png,
        x_ctrl,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([], []),
        tempo_ocr_runner=lambda _c: ([], []),
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=_make_section_ocr("Allemande."),
    )
    ms_ctrl = ET.parse(x_ctrl).getroot().findall("./part/measure")
    assert [w.text for w in ms_ctrl[1].findall("./direction/direction-type/words")] == ["Allemande."]


def test_annotate_standard_page_sys0_tempo_excludes_overlapping_numbered_heading(tmp_path):
    xml = """<score-partwise version="4.0">
      <work><work-title>SUITE II.</work-title></work>
      <part-list>
        <score-part id="P1"><part-name>Custom Part</part-name></score-part>
      </part-list>
      <part id="P1">
        <measure number="1"><attributes><clef><sign>G</sign><line>2</line></clef></attributes><note/></measure>
      </part>
    </score-partwise>"""
    png = tmp_path / "overlap_sys0.png"
    Image.new("RGB", (1200, 800), (255, 255, 255)).save(png)
    ms_rows = [SimpleNamespace(staffs=[_StdStaff(120, 1080, 320, 380)])]

    # Tempo box at page x=130..340, y=230..270 (no top padding on tempo_ocr_runner crop)
    def _tempo_ocr(_crop):
        return ([[[130, 230], [340, 230], [340, 270], [130, 270]]], ["Allegro"])

    # Section OCR crop has pad_y=20 above page y=0..316.
    # "I. Allegro" overlaps tempo box (page y=230..270 -> padded y=250..290) and would otherwise
    # outrank "Prélude." (page y=155..200 -> padded y=175..220) by vertical position.
    def _section_with_prelude(_crop):
        return (
            [
                [[480, 80], [720, 80], [720, 150], [480, 150]],
                [[130, 175], [310, 175], [310, 220], [130, 220]],
                [[130, 250], [350, 250], [350, 290], [130, 290]],
            ],
            ["SUITE II.", "Prélude.", "I. Allegro"],
        )

    x_both = tmp_path / "overlap_both.musicxml"
    x_both.write_text(xml, encoding="utf-8")
    annotate_standard_page_instruments(
        png,
        x_both,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([], []),
        tempo_ocr_runner=_tempo_ocr,
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=_section_with_prelude,
    )
    root_both = ET.parse(x_both).getroot()
    assert root_both.findtext("./work/work-title") == "SUITE II."
    assert root_both.findtext("movement-title") == "Prélude."
    m1_words = [w.text for w in root_both.findall("./part/measure/direction/direction-type/words")]
    assert "Allegro" in m1_words

    # Without a non-overlapping heading, excluded "I. Allegro" does NOT become <movement-title>
    x_only = tmp_path / "overlap_only.musicxml"
    x_only.write_text(xml, encoding="utf-8")
    annotate_standard_page_instruments(
        png,
        x_only,
        ms_rows,
        margin_ocr_runner=lambda _m: ([], []),
        header_ocr_runner=lambda _c: ([], []),
        tempo_ocr_runner=_tempo_ocr,
        rehearsal_ocr_runner=lambda _c: ([], []),
        section_ocr_runner=lambda _c: (
            [
                [[480, 80], [720, 80], [720, 150], [480, 150]],
                [[130, 250], [350, 250], [350, 290], [130, 290]],
            ],
            ["SUITE II.", "I. Allegro"],
        ),
    )
    root_only = ET.parse(x_only).getroot()
    assert root_only.findtext("./work/work-title") == "SUITE II."
    assert root_only.find("movement-title") is None
    assert "Allegro" in [w.text for w in root_only.findall("./part/measure/direction/direction-type/words")]


# ---------------------------------------------------------------------------
# Issue #84: bounded PDF render scale, structured errors, bitmap cleanup & OOM retry
# ---------------------------------------------------------------------------

def _make_cv2_error(msg: str, *, code: int | None = None) -> cv2.error:
    err = cv2.error(msg)
    if code is not None:
        err.code = code
    return err


def test_compute_pdf_render_scale_issue_84_and_m2_convergence():
    import math
    import random

    from pdf2musescore.engines.homr_engine import (
        MAX_RENDER_DIM,
        MAX_RENDER_PIXELS,
        MIN_CLAMPED_SLIVER_PX,
        compute_pdf_render_scale,
    )

    # Confirm naive sqrt(MAX_RENDER_PIXELS / area) overshoots after ceil on exact #84 page size
    w84, h84 = 6202.0, 8767.0
    naive_scale = math.sqrt(MAX_RENDER_PIXELS / (w84 * h84))
    assert math.ceil(w84 * naive_scale) == 6516
    assert math.ceil(h84 * naive_scale) == 9210
    assert math.ceil(w84 * naive_scale) * math.ceil(h84 * naive_scale) == 60_012_360 > MAX_RENDER_PIXELS

    # Exact #84 regression at 400 and 500 DPI stays strictly within both post-ceil bounds
    for dpi in (400, 500):
        scale, clamped = compute_pdf_render_scale(w84, h84, dpi)
        assert clamped is True
        w_px, h_px = math.ceil(w84 * scale), math.ceil(h84 * scale)
        assert 1 <= w_px <= MAX_RENDER_DIM
        assert 1 <= h_px <= MAX_RENDER_DIM
        assert w_px * h_px <= MAX_RENDER_PIXELS

    # Exact M2 convergence cases: A3 @ 600 DPI and 5000x5000 pt @ 300/400/600 DPI
    m2_cases = [
        (841.89, 1190.55, 600),
        (5000.0, 5000.0, 300),
        (5000.0, 5000.0, 400),
        (5000.0, 5000.0, 600),
    ]
    for w_pt, h_pt, dpi in m2_cases:
        scale, clamped = compute_pdf_render_scale(w_pt, h_pt, dpi)
        assert clamped is True
        w_px, h_px = math.ceil(w_pt * scale), math.ceil(h_pt * scale)
        assert 1 <= w_px <= MAX_RENDER_DIM
        assert 1 <= h_px <= MAX_RENDER_DIM
        assert w_px * h_px <= MAX_RENDER_PIXELS

    # Standard & Full Score page sizes remain completely unclamped
    unclamped_cases = [
        (612.0, 792.0, 600),      # Letter @ 600
        (595.28, 841.89, 600),    # A4 @ 600
        (612.0, 1008.0, 600),     # Legal @ 600
        (792.0, 1224.0, 500),     # 11x17 @ 500
        (841.89, 1190.55, 500),   # A3 @ 500
        (864.0, 1296.0, 500),     # 12x18 @ 500
    ]
    for w_pt, h_pt, dpi in unclamped_cases:
        scale, clamped = compute_pdf_render_scale(w_pt, h_pt, dpi)
        assert clamped is False
        assert scale == pytest.approx(dpi / 72.0)

    # Deterministic seeded random sweep across 100..20_000 pt (int & float) at 400 and 600 DPI
    rng = random.Random(84)
    checked = 0
    for is_float in (False, True):
        for _ in range(300):
            if is_float:
                w_pt = rng.uniform(100.0, 20_000.0)
                h_pt = rng.uniform(100.0, 20_000.0)
            else:
                w_pt = float(rng.randint(100, 20_000))
                h_pt = float(rng.randint(100, 20_000))
            for dpi in (400, 600):
                requested = dpi / 72.0
                raw_scale = min(requested, MAX_RENDER_DIM / max(w_pt, h_pt), math.sqrt(MAX_RENDER_PIXELS / (w_pt * h_pt)))
                if raw_scale < requested and min(w_pt, h_pt) * raw_scale < MIN_CLAMPED_SLIVER_PX:
                    continue
                scale, clamped = compute_pdf_render_scale(w_pt, h_pt, dpi)
                w_px, h_px = math.ceil(w_pt * scale), math.ceil(h_pt * scale)
                assert 1 <= w_px <= MAX_RENDER_DIM
                assert 1 <= h_px <= MAX_RENDER_DIM
                assert w_px * h_px <= MAX_RENDER_PIXELS
                assert clamped is (scale < requested)
                checked += 1
    assert checked >= 1_000


def test_compute_pdf_render_scale_post_loop_clamp_invalids_sliver_and_rotated():
    import math

    import pypdfium2 as pdfium

    from pdf2musescore.engines.base import OmrRenderError
    from pdf2musescore.engines.homr_engine import compute_pdf_render_scale

    # Post-loop clamped detection: initial raw float effective == requested (1.0),
    # yet ceil(100.1 * 1.0) * ceil(100.0 * 1.0) = 101 * 100 = 10_100 > max_pixels (10_010).
    w_pt, h_pt, dpi, max_dim, max_pixels = 100.1, 100.0, 72.0, 101, 10_010
    requested = dpi / 72.0
    raw_initial = min(requested, max_dim / max(w_pt, h_pt), math.sqrt(max_pixels / (w_pt * h_pt)))
    assert raw_initial == requested
    scale, clamped = compute_pdf_render_scale(w_pt, h_pt, dpi, max_dim=max_dim, max_pixels=max_pixels)
    assert clamped is True
    assert scale < requested
    assert math.ceil(w_pt * scale) <= max_dim
    assert math.ceil(h_pt * scale) <= max_dim
    assert math.ceil(w_pt * scale) * math.ceil(h_pt * scale) <= max_pixels

    # Invalid inputs raise OmrRenderError(is_user_error=True) with geometry user_message
    invalid_cases = [
        (0, 100, 300, 10_000, 60_000_000),
        (100, 0, 300, 10_000, 60_000_000),
        (-5, 100, 300, 10_000, 60_000_000),
        (100, -1, 300, 10_000, 60_000_000),
        (float("nan"), 100, 300, 10_000, 60_000_000),
        (100, float("inf"), 300, 10_000, 60_000_000),
        (float("-inf"), 100, 300, 10_000, 60_000_000),
        (True, 100, 300, 10_000, 60_000_000),
        (100, False, 300, 10_000, 60_000_000),
        ("bad", 100, 300, 10_000, 60_000_000),
        (100, 100, 0, 10_000, 60_000_000),
        (100, 100, -72, 10_000, 60_000_000),
        (100, 100, True, 10_000, 60_000_000),
        (100, 100, 300, 0, 60_000_000),
        (100, 100, 300, -10, 60_000_000),
        (100, 100, 300, 10_000, 0),
        (100, 100, 300, 10_000, -1),
        (1e200, 1e200, 300, 10_000, 60_000_000),  # area overflows to inf
    ]
    for w_i, h_i, d_i, md_i, mp_i in invalid_cases:
        with pytest.raises(OmrRenderError) as ei:
            compute_pdf_render_scale(w_i, h_i, d_i, max_dim=md_i, max_pixels=mp_i)
        assert ei.value.is_user_error is True
        assert "standard page size" in ei.value.user_message.lower()

    # Extreme aspect-ratio slivers when clamped advise standard page size (NOT lower DPI)
    for w_s, h_s in ((10.0, 10_000.0), (1.0, 50_000.0)):
        with pytest.raises(OmrRenderError) as ei:
            compute_pdf_render_scale(w_s, h_s, 400)
        assert ei.value.is_user_error is True
        assert "aspect ratio" in ei.value.user_message.lower()
        assert "standard page size" in ei.value.user_message.lower()
        assert "dpi" not in ei.value.user_message.lower()

    # Postcondition failure when limits are impossible to satisfy (e.g. max_pixels < 1)
    with pytest.raises(OmrRenderError) as ei_post:
        compute_pdf_render_scale(100.0, 100.0, 72.0, max_dim=10, max_pixels=0.5)
    assert ei_post.value.is_user_error is True
    assert "unsupported page dimensions" in ei_post.value.user_message.lower()

    # Rotated real pypdfium2 pages (90 and 270 deg) reflect swapped dimensions in get_size()
    doc = pdfium.PdfDocument.new()
    try:
        for rot in (90, 270):
            page = doc.new_page(612, 792)
            try:
                page.set_rotation(rot)
                w_rot, h_rot = page.get_size()
                assert w_rot == pytest.approx(792.0)
                assert h_rot == pytest.approx(612.0)
                scale, clamped = compute_pdf_render_scale(w_rot, h_rot, 400)
                assert clamped is False
                assert scale == pytest.approx(400 / 72.0)
            finally:
                page.close()
    finally:
        doc.close()


def test_is_cv2_oom_detection():
    from pdf2musescore.engines.homr_engine import _is_cv2_oom

    assert _is_cv2_oom(_make_cv2_error("generic", code=cv2.Error.StsNoMem)) is True
    assert _is_cv2_oom(_make_cv2_error("Insufficient memory in cv::Mat::create")) is True
    assert _is_cv2_oom(_make_cv2_error("failed to allocate 1024 bytes")) is True
    assert _is_cv2_oom(_make_cv2_error("cv::OutOfMemoryError")) is True
    assert _is_cv2_oom(_make_cv2_error("bad matrix argument", code=cv2.Error.StsBadArg)) is False
    assert _is_cv2_oom(RuntimeError("Insufficient memory")) is False


def test_render_page_bgr_formats_contiguous_copy_and_pil_fallback():
    from pdf2musescore.engines.base import OmrRenderError
    from pdf2musescore.engines.homr_engine import _render_page_bgr

    # 1) Odd-width 3-ch BGR with non-4-byte-aligned stride; backing buffer wiped on close()
    raw_buf = np.zeros((10, 17 * 3 + 3), dtype=np.uint8)
    strided = np.lib.stride_tricks.as_strided(raw_buf, shape=(10, 17, 3), strides=(raw_buf.strides[0], 3, 1))
    strided[:, :, 0] = 11
    strided[:, :, 1] = 22
    strided[:, :, 2] = 33
    assert not strided.flags["C_CONTIGUOUS"]
    closed = {"bitmap": 0}

    class _StridedBitmap:
        def to_numpy(self):
            return strided

        def close(self):
            closed["bitmap"] += 1
            raw_buf.fill(0)

    out3 = _render_page_bgr(SimpleNamespace(render=lambda scale: _StridedBitmap()), 1.0)
    assert closed["bitmap"] == 1
    assert out3.shape == (10, 17, 3)
    assert out3.flags["C_CONTIGUOUS"] is True
    assert np.all(out3[:, :, 0] == 11) and np.all(out3[:, :, 2] == 33)

    # 2) 2D grayscale, (H, W, 1), and (H, W, 4) BGRA -> 3-ch BGR; (H, W, 5) -> OmrRenderError
    class _ArrayBitmap:
        def __init__(self, arr):
            self._arr = arr
            self.closed = False

        def to_numpy(self):
            return self._arr

        def close(self):
            self.closed = True

    for arr in (
        np.full((6, 5), 128, dtype=np.uint8),
        np.full((6, 5, 1), 64, dtype=np.uint8),
        np.full((6, 5, 4), (10, 20, 30, 255), dtype=np.uint8),
    ):
        bm = _ArrayBitmap(arr)
        res = _render_page_bgr(SimpleNamespace(render=lambda scale, _b=bm: _b), 1.0)
        assert res.shape == (6, 5, 3)
        assert bm.closed is True

    bm_bad = _ArrayBitmap(np.zeros((6, 5, 5), dtype=np.uint8))
    with pytest.raises(OmrRenderError, match="Unexpected rendered bitmap shape"):
        _render_page_bgr(SimpleNamespace(render=lambda scale: bm_bad), 1.0)
    assert bm_bad.closed is True

    # 3) Fallback to to_pil() closes both pil and bitmap on success and on exception
    pil_events: list[str] = []

    class _TrackedPil:
        def __init__(self, arr):
            self._arr = arr

        def __array__(self, dtype=None, copy=None):
            return np.asarray(self._arr, dtype=dtype)

        def close(self):
            pil_events.append("pil.close")

    class _PilBitmap:
        def __init__(self, fail_pil=False, fail_array=False):
            self._fail_pil = fail_pil
            self._fail_array = fail_array

        def to_pil(self):
            if self._fail_pil:
                raise RuntimeError("to_pil failed")
            if self._fail_array:
                class _BoomPil(_TrackedPil):
                    def __array__(self, dtype=None, copy=None):
                        raise RuntimeError("array failed")
                return _BoomPil(np.zeros((4, 4, 3), dtype=np.uint8))
            return _TrackedPil(np.full((4, 4, 3), 200, dtype=np.uint8))

        def close(self):
            pil_events.append("bitmap.close")

    out_pil = _render_page_bgr(SimpleNamespace(render=lambda scale: _PilBitmap()), 1.0)
    assert out_pil.shape == (4, 4, 3)
    assert pil_events == ["pil.close", "bitmap.close"]

    pil_events.clear()
    with pytest.raises(RuntimeError, match="array failed"):
        _render_page_bgr(SimpleNamespace(render=lambda scale: _PilBitmap(fail_array=True)), 1.0)
    assert pil_events == ["pil.close", "bitmap.close"]

    pil_events.clear()
    with pytest.raises(RuntimeError, match="to_pil failed"):
        _render_page_bgr(SimpleNamespace(render=lambda scale: _PilBitmap(fail_pil=True)), 1.0)
    assert pil_events == ["bitmap.close"]


def test_default_render_pdf_real_issue_84_huge_page(tmp_path, caplog):
    import pypdfium2 as pdfium

    from pdf2musescore.engines.homr_engine import MAX_RENDER_DIM, MAX_RENDER_PIXELS

    secret_pdf = tmp_path / "secret_private_score_name.pdf"
    doc = pdfium.PdfDocument.new()
    try:
        doc.new_page(6202, 8767)
        doc.save(str(secret_pdf))
    finally:
        doc.close()

    out_dir = tmp_path / "out_84"
    out_dir.mkdir()
    with caplog.at_level("WARNING", logger="pdf2musescore.engines.homr_engine"):
        pages = _default_render_pdf(secret_pdf, out_dir, dpi=400)

    assert len(pages) == 1 and pages[0].is_file()
    with Image.open(pages[0]) as im:
        assert 1 <= im.width <= MAX_RENDER_DIM
        assert 1 <= im.height <= MAX_RENDER_DIM
        assert im.width * im.height <= MAX_RENDER_PIXELS

    warn_msgs = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("clamping to" in m and "effective DPI" in m for m in warn_msgs)
    for msg in warn_msgs:
        assert secret_pdf.name not in msg
        assert str(secret_pdf) not in msg


def test_default_render_pdf_oom_retry_cleanup_and_error_paths(monkeypatch, tmp_path, caplog):
    import gc
    import sys

    import pypdfium2 as pdfium

    import pdf2musescore.engines.homr_engine as he
    from pdf2musescore.engines.base import OmrMemoryError, OmrRenderError

    class _FakeBitmap:
        def __init__(self, shape=(20, 20, 3), closed_log=None):
            self._arr = np.full(shape, 255, dtype=np.uint8)
            self._closed_log = closed_log

        def to_numpy(self):
            return self._arr

        def close(self):
            if self._closed_log is not None:
                self._closed_log.append("bitmap.close")

    class _ScriptedPage:
        def __init__(self, size, actions, events, scales):
            self._size = size
            self._actions = list(actions)
            self._events = events
            self._scales = scales

        def get_size(self):
            return self._size

        def render(self, scale=1.0):
            self._scales.append(scale)
            act = self._actions.pop(0)
            if isinstance(act, BaseException):
                raise act
            if callable(act):
                return act(scale)
            return act

        def close(self):
            self._events.append("page.close")

    class _ScriptedDoc:
        def __init__(self, page):
            self._page = page

        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return self._page

        def close(self):
            pass

    def _fake_imwrite(path, _img):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target.write_bytes(b"png") > 0

    monkeypatch.setattr(cv2, "imwrite", _fake_imwrite)

    # 1) OOM retry succeeds on MemoryError and cv2.error(StsNoMem), calling gc.collect() outside except
    for first_exc in (MemoryError("oom"), _make_cv2_error("no mem", code=cv2.Error.StsNoMem)):
        events: list[str] = []
        scales: list[float] = []
        gc_exc_info: list[object] = []

        def _fake_gc(_ev=events, _info=gc_exc_info):
            _info.append(sys.exc_info())
            _ev.append("gc.collect")

        monkeypatch.setattr(gc, "collect", _fake_gc)
        page = _ScriptedPage((612.0, 792.0), [first_exc, _FakeBitmap(closed_log=events)], events, scales)
        monkeypatch.setattr(pdfium, "PdfDocument", lambda _p, _pg=page: _ScriptedDoc(_pg))
        caplog.clear()
        with caplog.at_level("WARNING", logger="pdf2musescore.engines.homr_engine"):
            out = _default_render_pdf(FIXTURE, tmp_path / "r1", dpi=300)
        assert len(out) == 1
        assert len(scales) == 2 and scales[1] == pytest.approx(0.5 * scales[0])
        assert gc_exc_info == [(None, None, None)]
        assert "gc.collect" in events and "bitmap.close" in events and events[-1] == "page.close"
        assert "retrying once" in caplog.text

    gc_calls: list[int] = []
    monkeypatch.setattr(gc, "collect", lambda: gc_calls.append(1) or 0)

    # 2) OOM retry skipped when halved short side < MIN_OOM_RETRY_SHORT_PX (single attempt)
    events = []
    scales = []
    gc_calls.clear()
    page_small = _ScriptedPage((180.0, 240.0), [MemoryError("oom")], events, scales)
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _p: _ScriptedDoc(page_small))
    with pytest.raises(OmrMemoryError, match="try a lower Render DPI"):
        _default_render_pdf(FIXTURE, tmp_path / "r2", dpi=300)
    assert len(scales) == 1 and events == ["page.close"] and gc_calls == []

    # 3) Exhausted OOM retry: unclamped advises lower DPI; clamped gives large-page message (no DPI promise)
    events = []
    scales = []
    gc_calls.clear()
    page_unclamped = _ScriptedPage((612.0, 792.0), [MemoryError("a"), MemoryError("b")], events, scales)
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _p: _ScriptedDoc(page_unclamped))
    with pytest.raises(OmrMemoryError, match="try a lower Render DPI"):
        _default_render_pdf(FIXTURE, tmp_path / "r3", dpi=300)
    assert len(scales) == 2 and events == ["page.close"] and gc_calls == [1]

    events = []
    scales = []
    gc_calls.clear()
    page_clamped = _ScriptedPage((2000.0, 2000.0), [MemoryError("a"), MemoryError("b")], events, scales)
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _p: _ScriptedDoc(page_clamped))
    with pytest.raises(OmrMemoryError) as ei_clamped:
        _default_render_pdf(FIXTURE, tmp_path / "r4", dpi=300, max_dim=3000, max_pixels=9_000_000)
    assert len(scales) == 2 and events == ["page.close"] and gc_calls == [1]
    assert "close other memory-heavy apps" in ei_clamped.value.user_message.lower()
    assert "lower render dpi" not in ei_clamped.value.user_message.lower()
    assert "lower scan quality" not in ei_clamped.value.user_message.lower()

    # 4) Cancellation between attempt 0 OOM and attempt 1 retry raises CancelledError
    cancel_state = {"calls": 0}

    def _cancel_on_retry():
        cancel_state["calls"] += 1
        return cancel_state["calls"] >= 2

    events = []
    scales = []
    gc_calls.clear()
    page_cancel = _ScriptedPage((612.0, 792.0), [MemoryError("oom"), _FakeBitmap()], events, scales)
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _p: _ScriptedDoc(page_cancel))
    with pytest.raises(CancelledError):
        _default_render_pdf(FIXTURE, tmp_path / "r5", dpi=300, is_cancelled=_cancel_on_retry)
    assert len(scales) == 1 and events == ["page.close"] and gc_calls == [1]

    # 5) Non-OOM cv2.error and PdfiumError raise OmrRenderError with zero retry
    for non_oom in (_make_cv2_error("bad arg", code=cv2.Error.StsBadArg), pdfium.PdfiumError("pdfium boom")):
        events = []
        scales = []
        page_err = _ScriptedPage((612.0, 792.0), [non_oom], events, scales)
        monkeypatch.setattr(pdfium, "PdfDocument", lambda _p, _pg=page_err: _ScriptedDoc(_pg))
        with pytest.raises(OmrRenderError) as ei_no_retry:
            _default_render_pdf(FIXTURE, tmp_path / "r6", dpi=300)
        assert not isinstance(ei_no_retry.value, OmrMemoryError)
        assert len(scales) == 1 and events == ["page.close"]

    # 6) PdfDocument open failure -> OmrRenderError; MemoryError on open -> OmrMemoryError
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _p: (_ for _ in ()).throw(pdfium.PdfiumError("corrupt")))
    with pytest.raises(OmrRenderError, match="Failed to open PDF"):
        _default_render_pdf(FIXTURE, tmp_path / "r7", dpi=72)

    monkeypatch.setattr(pdfium, "PdfDocument", lambda _p: (_ for _ in ()).throw(MemoryError("no ram")))
    with pytest.raises(OmrMemoryError, match="Out of memory opening PDF"):
        _default_render_pdf(FIXTURE, tmp_path / "r8", dpi=72)

    # 7) Image branch: get_pdf_page_count errors & load_pil_image_rgb cv2 OOM / non-OOM
    img_in = tmp_path / "score.png"
    img_in.write_bytes(b"png")

    monkeypatch.setattr(he, "get_pdf_page_count", lambda _p: (_ for _ in ()).throw(MemoryError("hdr oom")))
    with pytest.raises(OmrMemoryError, match="Out of memory inspecting image"):
        _default_render_pdf(img_in, tmp_path / "ri1", dpi=72)

    monkeypatch.setattr(he, "get_pdf_page_count", lambda _p: (_ for _ in ()).throw(OSError("bad hdr")))
    with pytest.raises(OmrRenderError, match="Failed to inspect image"):
        _default_render_pdf(img_in, tmp_path / "ri2", dpi=72)

    monkeypatch.setattr(he, "get_pdf_page_count", lambda _p: 1)
    monkeypatch.setattr(
        he,
        "load_pil_image_rgb",
        lambda *_a, **_k: (_ for _ in ()).throw(_make_cv2_error("failed to allocate", code=cv2.Error.StsNoMem)),
    )
    with pytest.raises(OmrMemoryError, match="Out of memory loading image page 1"):
        _default_render_pdf(img_in, tmp_path / "ri3", dpi=72)

    monkeypatch.setattr(
        he,
        "load_pil_image_rgb",
        lambda *_a, **_k: (_ for _ in ()).throw(_make_cv2_error("bad arg", code=cv2.Error.StsBadArg)),
    )
    with pytest.raises(OmrRenderError) as ei_img_cv2:
        _default_render_pdf(img_in, tmp_path / "ri4", dpi=72)
    assert not isinstance(ei_img_cv2.value, OmrMemoryError)


def test_homr_engine_recognize_structured_error_wrapping(pdf, tmp_path):
    from pdf2musescore.engines.base import OmrMemoryError, OmrRenderError

    # OmrRenderError and OmrMemoryError pass through unwrapped
    render_err = OmrRenderError("boom", is_user_error=True, user_message="custom")
    with pytest.raises(OmrRenderError) as ei1:
        HomrEngine(renderer=lambda *_a: (_ for _ in ()).throw(render_err)).recognize(pdf, tmp_path / "o1")
    assert ei1.value is render_err

    mem_err = OmrMemoryError("oom", user_message="custom oom")
    with pytest.raises(OmrMemoryError) as ei2:
        HomrEngine(renderer=lambda *_a: (_ for _ in ()).throw(mem_err)).recognize(pdf, tmp_path / "o2")
    assert ei2.value is mem_err

    # Custom renderer raising MemoryError / cv2-OOM -> OmrMemoryError; other -> OmrRenderError
    for exc in (MemoryError("ram"), _make_cv2_error("insufficient memory")):
        with pytest.raises(OmrMemoryError, match="Failed to render PDF pages"):
            HomrEngine(renderer=lambda *_a, _e=exc: (_ for _ in ()).throw(_e)).recognize(pdf, tmp_path / "o3")

    with pytest.raises(OmrRenderError, match="Failed to render PDF pages") as ei_ren:
        HomrEngine(renderer=lambda *_a: (_ for _ in ()).throw(ValueError("bad"))).recognize(pdf, tmp_path / "o4")
    assert not isinstance(ei_ren.value, OmrMemoryError)

    # Runner raising MemoryError / cv2-OOM -> OmrMemoryError
    for exc in (MemoryError("ram"), _make_cv2_error("no mem", code=cv2.Error.StsNoMem)):
        with pytest.raises(OmrMemoryError, match="homr recognition ran out of memory"):
            HomrEngine(
                renderer=lambda _p, out_dir, *_a: [out_dir / "page_001.png"],
                runner=lambda *_a, _e=exc: (_ for _ in ()).throw(_e),
            ).recognize(pdf, tmp_path / "o5")


def test_apply_homr_model_paths_import_fallback_and_bundled_cache(tmp_path: Path, monkeypatch) -> None:
    import sys
    import pdf2musescore.engines.homr_engine as he
    from pdf2musescore import model_store

    fake_seg = SimpleNamespace(segnet_path_onnx="C:/ro/seg.onnx", segnet_path_onnx_fp16="C:/ro/seg_fp16.onnx")
    fake_main = SimpleNamespace(segnet_path_onnx="C:/ro/seg.onnx", segnet_path_onnx_fp16="C:/ro/seg_fp16.onnx")
    fake_inf = SimpleNamespace(segnet_path_onnx="C:/ro/seg.onnx", segnet_path_onnx_fp16="C:/ro/seg_fp16.onnx")
    fake_tr = SimpleNamespace(
        default_config=SimpleNamespace(filepaths=SimpleNamespace(encoder_path="C:/ro/e.onnx", decoder_path="C:/ro/d.onnx"))
    )

    # 1. Bundled homr dir branch in configure_model_cache uses create_dirs=False (zero writable dirs created)
    bundled_dir = tmp_path / "bundled_homr"
    monkeypatch.setattr(
        model_store,
        "resolve_bundled_engine_dir",
        lambda eng, _ver, **_kw: bundled_dir if eng == "homr" else None,
    )
    writable_models = tmp_path / "writable_models"
    hdir, odir = he.configure_model_cache(
        writable_models,
        homr_version="1.0.0",
        rapidocr_version="3.10.0",
        homr_main=fake_main,
        homr_seg_cfg=fake_seg,
        homr_seg_inf=fake_inf,
        homr_tr_cfg=fake_tr,
    )
    assert hdir == bundled_dir
    assert not (writable_models / "homr").exists()
    assert odir == writable_models / "rapidocr" / "3.10.0"

    # 2. ImportError fallback when homr.staff_relations / homr.number_recognition are unavailable
    import homr
    import homr.main  # noqa: F401
    import homr.segmentation
    import homr.segmentation.config  # noqa: F401
    import homr.segmentation.inference_segnet  # noqa: F401
    import homr.transformer
    import homr.transformer.configs  # noqa: F401

    monkeypatch.setitem(sys.modules, "homr.staff_relations", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "homr.number_recognition", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "homr.main", fake_main)
    monkeypatch.setitem(sys.modules, "homr.segmentation.config", fake_seg)
    monkeypatch.setitem(sys.modules, "homr.segmentation.inference_segnet", fake_inf)
    monkeypatch.setitem(sys.modules, "homr.transformer.configs", fake_tr)
    monkeypatch.setattr(homr, "main", fake_main, raising=False)
    monkeypatch.setattr(homr.segmentation, "config", fake_seg, raising=False)
    monkeypatch.setattr(homr.segmentation, "inference_segnet", fake_inf, raising=False)
    monkeypatch.setattr(homr.transformer, "configs", fake_tr, raising=False)
    he.apply_homr_model_paths(tmp_path / "s", tmp_path / "t", create_dirs=False)
    assert Path(fake_seg.segnet_path_onnx) == tmp_path / "s" / "seg.onnx"


def test_default_run_homr_frozen_requires_models_dir(monkeypatch) -> None:
    import pdf2musescore.config as cfg_mod
    import pdf2musescore.engines.homr_engine as he

    monkeypatch.setattr(he, "ensure_inference_runtime_configured", lambda: None)
    monkeypatch.setattr(cfg_mod, "is_frozen", lambda: True)
    with pytest.raises(OmrError, match="Packaged build requires an explicit writable models_dir"):
        he._default_run_homr([], models_dir=None)


def test_run_pages_skips_non_music_pages_and_raises_when_all_skipped(tmp_path, caplog) -> None:
    import logging
    from pdf2musescore.engines.homr_engine import run_pages

    class NoStaffDetectedError(Exception):
        pass

    p1 = tmp_path / "page_001.png"
    p2 = tmp_path / "page_002.png"
    p1.write_bytes(b"png")
    p2.write_bytes(b"png")

    def mixed_proc(img: Path) -> Path:
        if img == p1:
            raise NoStaffDetectedError("blank cover")
        out = img.with_suffix(".musicxml")
        out.write_text("<score-partwise/>", encoding="utf-8")
        return out

    with caplog.at_level("WARNING", logger="pdf2musescore.engines.homr_engine"):
        res = run_pages([p1, p2], mixed_proc)
    assert res == [p2.with_suffix(".musicxml")]
    assert "Skipping page 1/2 (page_001.png) with no music staves detected" in caplog.text
    assert "Skipped 1 of 2 page(s) with no music staves detected: [1]" in caplog.text
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)

    def all_skipped_proc(img: Path) -> Path:
        if img == p1:
            raise NoStaffDetectedError("title page")
        raise RuntimeError("No staves found")

    with pytest.raises(OmrError, match="No music staves found across 2 selected page\\(s\\)\\."):
        run_pages([p1, p2], all_skipped_proc)


def test_default_run_homr_inherited_times_and_missing_number_model_warning(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    import sys
    import pdf2musescore.engines.homr_engine as he
    from pdf2musescore import model_store

    class NoStaffDetectedError(Exception):
        pass

    p1 = tmp_path / "page_001.png"
    p2 = tmp_path / "page_002.png"
    p3 = tmp_path / "page_003.png"
    p4 = tmp_path / "page_004.png"
    for p in (p1, p2, p3, p4):
        p.write_bytes(b"png")

    calls: list[tuple[str, tuple[object, ...]]] = []

    def fake_process_image(img_str: str, *args: object) -> None:
        img_p = Path(img_str)
        calls.append((img_p.name, args))
        if img_p == p2:
            raise NoStaffDetectedError("blank interlude")
        bar_xml = (
            '<barline location="right"><bar-style>light-heavy</bar-style></barline>'
            if img_p == p3
            else ""
        )
        img_p.with_suffix(".musicxml").write_text(
            f"<score-partwise><part id='P1'><measure number='1'>{bar_xml}</measure></part></score-partwise>",
            encoding="utf-8",
        )

    fake_hmain = SimpleNamespace(
        ProcessingConfig=lambda **_kw: SimpleNamespace(),
        XmlGeneratorArguments=lambda **_kw: SimpleNamespace(),
        download_weights=lambda **_kw: None,
        process_image=fake_process_image,
        extract=lambda *a, **kw: None,
        create_bounding_ellipses=lambda *a, **kw: None,
        color_adjust=SimpleNamespace(apply_clahe=lambda x: x),
        detect_staffs_in_image=lambda *a, **kw: ([], None, None, None, 0, None),
        last_time_signatures=lambda _root: [("3", "4")],
    )
    fake_htitle = SimpleNamespace(_reader=object())
    fake_hnum = SimpleNamespace(model_path=str(tmp_path / "missing_numbers_v1.onnx"))

    import homr
    import homr.main  # noqa: F401
    import homr.number_recognition  # noqa: F401
    import homr.title_detection  # noqa: F401

    monkeypatch.setattr(he, "ensure_inference_runtime_configured", lambda: None)
    monkeypatch.setitem(sys.modules, "homr.main", fake_hmain)
    monkeypatch.setitem(sys.modules, "homr.title_detection", fake_htitle)
    monkeypatch.setitem(sys.modules, "homr.number_recognition", fake_hnum)
    monkeypatch.setattr(homr, "main", fake_hmain, raising=False)
    monkeypatch.setattr(homr, "title_detection", fake_htitle, raising=False)
    monkeypatch.setattr(homr, "number_recognition", fake_hnum, raising=False)

    monkeypatch.setattr(
        model_store,
        "ModelManager",
        lambda _d: SimpleNamespace(status=lambda: SimpleNamespace(ready=True)),
    )
    monkeypatch.setattr(he, "configure_model_cache", lambda d: (d / "homr", d / "ocr"))
    monkeypatch.setattr(he, "assert_required_homr_models_present", lambda **_kw: None)
    monkeypatch.setattr(he, "annotate_standard_page_instruments", lambda *a, **kw: ["Piano"])

    with caplog.at_level("INFO", logger="pdf2musescore.engines.homr_engine"):
        outs = he._default_run_homr([p1, p2, p3, p4], models_dir=tmp_path / "models")

    assert outs == [p1.with_suffix(".musicxml"), p3.with_suffix(".musicxml"), p4.with_suffix(".musicxml")]
    # p1: no inherited_times (2 args after img); p2: skipped blank with inherited [('3', '4')];
    # p3: inherited [('3', '4')] preserved across blank p2; p4: reset to None after final barline on p3!
    assert len(calls[0][1]) == 2
    assert len(calls[1][1]) == 3 and calls[1][1][2] == [("3", "4")]
    assert len(calls[2][1]) == 3 and calls[2][1][2] == [("3", "4")]
    assert len(calls[3][1]) == 2
    assert "homr number_recognition model missing" in caplog.text
    assert "Page page_003.png inheriting active time signature(s) from previous page: [('3', '4')]" in caplog.text


def test_find_and_assert_required_homr_models_present(tmp_path: Path, caplog) -> None:
    import pdf2musescore.engines.homr_engine as he

    seg = tmp_path / "segnet.onnx"
    enc = tmp_path / "encoder.onnx"
    dec = tmp_path / "decoder.onnx"
    sr_v = tmp_path / "staff_relations.onnx"
    sr_h = tmp_path / "staff_pieces.onnx"
    for f in (seg, enc, dec, sr_v, sr_h):
        f.write_bytes(b"ok")

    fake_seg_inf = SimpleNamespace(segnet_path_onnx=str(seg))
    fake_tr_cfg = SimpleNamespace(
        Config=lambda: SimpleNamespace(filepaths=SimpleNamespace(encoder_path=str(enc), decoder_path=str(dec)))
    )
    fake_sr = SimpleNamespace(model_path=str(sr_v), horizontal_model_path=str(sr_h))

    # All present -> empty list and no error
    assert he.find_missing_required_homr_models(
        homr_seg_inf=fake_seg_inf, homr_tr_cfg=fake_tr_cfg, homr_staff_rel=fake_sr
    ) == []
    he.assert_required_homr_models_present(
        homr_seg_inf=fake_seg_inf, homr_tr_cfg=fake_tr_cfg, homr_staff_rel=fake_sr
    )

    # Missing file, 0-byte file, and unset attribute are reported cleanly and fail fast
    sr_v.unlink()
    enc.write_bytes(b"")
    fake_sr_unset = SimpleNamespace(model_path="", horizontal_model_path=str(sr_h))
    missing = he.find_missing_required_homr_models(
        homr_seg_inf=fake_seg_inf, homr_tr_cfg=fake_tr_cfg, homr_staff_rel=fake_sr
    )
    assert enc in missing and sr_v in missing

    with caplog.at_level("ERROR", logger="pdf2musescore.engines.homr_engine"):
        with pytest.raises(OmrError, match="Required homr AI model file\\(s\\) missing or empty"):
            he.assert_required_homr_models_present(
                homr_seg_inf=fake_seg_inf, homr_tr_cfg=fake_tr_cfg, homr_staff_rel=fake_sr_unset
            )
    assert "Required homr AI model file(s) missing or empty" in caplog.text

    # No staff_relations module (legacy fake test mode) ignores staff_relations
    enc.write_bytes(b"ok")
    assert he.find_missing_required_homr_models(
        homr_seg_inf=fake_seg_inf, homr_tr_cfg=fake_tr_cfg
    ) == []


def test_default_run_homr_fails_fast_before_process_image_when_model_missing(
    tmp_path: Path, monkeypatch
) -> None:
    import sys
    import pdf2musescore.engines.homr_engine as he
    from pdf2musescore import model_store

    page = tmp_path / "page_001.png"
    page.write_bytes(b"png")
    called: list[str] = []

    fake_hmain = SimpleNamespace(
        ProcessingConfig=lambda **_kw: SimpleNamespace(),
        XmlGeneratorArguments=lambda **_kw: SimpleNamespace(),
        download_weights=lambda **_kw: None,
        process_image=lambda img, *_a: called.append(str(img)),
    )
    import homr
    import homr.main  # noqa: F401
    import homr.title_detection  # noqa: F401

    monkeypatch.setattr(he, "ensure_inference_runtime_configured", lambda: None)
    monkeypatch.setitem(sys.modules, "homr.main", fake_hmain)
    monkeypatch.setitem(sys.modules, "homr.title_detection", SimpleNamespace(_reader=object()))
    monkeypatch.setattr(homr, "main", fake_hmain, raising=False)
    monkeypatch.setattr(
        model_store,
        "ModelManager",
        lambda _d: SimpleNamespace(status=lambda: SimpleNamespace(ready=True)),
    )
    monkeypatch.setattr(he, "configure_model_cache", lambda d: (d / "homr", d / "ocr"))
    monkeypatch.setattr(
        he,
        "assert_required_homr_models_present",
        lambda **_kw: (_ for _ in ()).throw(OmrError("missing staff_relations model")),
    )

    with pytest.raises(OmrError, match="missing staff_relations model"):
        he._default_run_homr([page], models_dir=tmp_path / "models")
    assert called == []
