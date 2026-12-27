"""Unit tests for ``tests/integration/conftest.py`` multi-page raw-OMR cache parity."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

from tests.integration import conftest as int_conftest


def _write_dummy_png(path: Path, payload: bytes = b"fake-png-1") -> Path:
    path.write_bytes(payload)
    return path


def _sample_xml(beats: str, beat_type: str, *, final_barline: bool = False) -> str:
    barline = '<barline location="right"><bar-style>light-heavy</bar-style></barline>' if final_barline else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="4.0">'
        '<part-list><score-part id="P1"><part-name>Music</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        f'<attributes><divisions>1</divisions><time><beats>{beats}</beats>'
        f'<beat-type>{beat_type}</beat-type></time></attributes>'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
        f"{barline}"
        "</measure></part></score-partwise>"
    )


def test_std_page_cache_key_backward_compatible_and_sensitive_to_inherited_times(tmp_path: Path) -> None:
    img = _write_dummy_png(tmp_path / "page_001.png")
    base = int_conftest._std_page_cache_key(
        img,
        segnet_step_size=320,
        min_notehead_size=4,
        preprocess_mode="auto",
    )
    explicit_none = int_conftest._std_page_cache_key(
        img,
        segnet_step_size=320,
        min_notehead_size=4,
        preprocess_mode="auto",
        inherited_times=None,
    )
    k_3_4 = int_conftest._std_page_cache_key(
        img,
        segnet_step_size=320,
        min_notehead_size=4,
        preprocess_mode="auto",
        inherited_times=[("3", "4")],
    )
    k_6_8 = int_conftest._std_page_cache_key(
        img,
        segnet_step_size=320,
        min_notehead_size=4,
        preprocess_mode="auto",
        inherited_times=[("6", "8")],
    )

    assert base == explicit_none
    assert len({base, k_3_4, k_6_8}) == 3


def test_cached_process_image_hit_miss_and_geometry_roundtrip(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PDF2MUSESCORE_NO_OMR_CACHE", raising=False)
    cache_root = tmp_path / "cache"
    img = _write_dummy_png(tmp_path / "page_002.png")
    captured: dict = {}
    state = {
        "segnet_step_size": 320,
        "min_notehead_size": 4,
        "preprocess_mode": "auto",
        "captured": captured,
    }
    calls: list[tuple[str, object]] = []

    def _fake_process(img_path, cfg, xargs, inherited_times=None):
        calls.append((str(img_path), inherited_times))
        Path(img_path).with_suffix(".musicxml").write_text(_sample_xml("3", "4"), encoding="utf-8")
        captured["multi_staffs"] = [
            SimpleNamespace(
                staffs=[
                    SimpleNamespace(
                        min_x=10.0, min_y=20.0, max_x=300.0, max_y=80.0, is_grandstaff=False
                    )
                ]
            )
        ]
        captured["to_input_image"] = lambda pt: (pt[0] + 1.0, pt[1] + 2.0)

    wrapped = int_conftest._make_cached_process_image(_fake_process, state, cache_root=cache_root)

    # First call: miss -> delegates to real process_image and populates cache.
    wrapped(str(img), None, None, [("3", "4")])
    assert len(calls) == 1
    assert calls[0][1] == [("3", "4")]

    # Remove output XML and clear captured dict to prove second call hits cache.
    img.with_suffix(".musicxml").unlink()
    captured.clear()
    hit_res = wrapped(str(img), None, None, [("3", "4")])
    assert hit_res == str(img.with_suffix(".musicxml"))
    assert len(calls) == 1
    assert img.with_suffix(".musicxml").is_file()
    assert captured["to_input_image"] is None
    st = captured["multi_staffs"][0].staffs[0]
    assert (st.min_x, st.min_y, st.max_x, st.max_y) == (11.0, 22.0, 301.0, 82.0)

    # Different inherited_times -> cache miss.
    wrapped(str(img), None, None, [("6", "8")])
    assert len(calls) == 2
    assert calls[1][1] == [("6", "8")]


def test_cached_process_image_bypass_when_env_set(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PDF2MUSESCORE_NO_OMR_CACHE", "1")
    img = _write_dummy_png(tmp_path / "page_001.png")
    calls: list[object] = []

    def _fake_process(img_path, cfg, xargs, inherited_times=None):
        calls.append(inherited_times)

    wrapped = int_conftest._make_cached_process_image(
        _fake_process, {"captured": None}, cache_root=tmp_path / "cache"
    )
    wrapped(str(img), None, None)
    wrapped(str(img), None, None, [("2", "4")])
    assert calls == [None, [("2", "4")]]
    assert not (tmp_path / "cache").exists()


def test_default_run_homr_multipage_inherited_times_reset_and_error(monkeypatch, tmp_path: Path) -> None:
    """Verify production ``_default_run_homr`` carries, resets on final barline, and keeps on error."""
    from contextlib import contextmanager
    from pdf2musescore.engines import homr_engine

    monkeypatch.delenv("PDF2MUSESCORE_NO_OMR_CACHE", raising=False)
    pages = [
        _write_dummy_png(tmp_path / f"p{i}.png", f"png-{i}".encode())
        for i in range(1, 5)
    ]
    seen_inherited: list[tuple[str, object]] = []
    cache_root = tmp_path / "cache"

    fake_homr = types.ModuleType("homr")
    fake_main = types.ModuleType("homr.main")
    fake_title = types.ModuleType("homr.title_detection")
    fake_title._reader = object()

    class _Cfg:
        def __init__(self, **_kw):
            pass

    fake_main.ProcessingConfig = _Cfg
    fake_main.XmlGeneratorArguments = _Cfg
    fake_main.download_weights = lambda **_kw: None
    fake_main.extract = lambda *a, **kw: None
    fake_main.create_bounding_ellipses = lambda *a, **kw: None
    fake_main.color_adjust = SimpleNamespace(apply_clahe=lambda x: x)
    fake_main.last_time_signatures = lambda root: [
        (t.findtext("beats"), t.findtext("beat-type")) for t in root.findall(".//time")
    ] or [None]

    def _fake_process(img_path, cfg, xargs, inherited_times=None):
        name = Path(img_path).name
        seen_inherited.append((name, inherited_times))
        if name == "p1.png":
            Path(img_path).with_suffix(".musicxml").write_text(_sample_xml("3", "4"), encoding="utf-8")
        elif name == "p2.png":
            raise RuntimeError("transient blank page")
        elif name == "p3.png":
            Path(img_path).with_suffix(".musicxml").write_text(
                _sample_xml("3", "4", final_barline=True), encoding="utf-8"
            )
        elif name == "p4.png":
            Path(img_path).with_suffix(".musicxml").write_text(_sample_xml("4", "4"), encoding="utf-8")

    state: dict = {"segnet_step_size": 320, "min_notehead_size": 4, "preprocess_mode": "auto", "captured": None}

    @contextmanager
    def _fake_capture(_hmain, captured, **_kw):
        state["captured"] = captured
        try:
            yield
        finally:
            state["captured"] = None

    fake_main.process_image = int_conftest._make_cached_process_image(
        _fake_process, state, cache_root=cache_root
    )
    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.set_default_logger_severity = lambda _lvl: None

    monkeypatch.setitem(sys.modules, "homr", fake_homr)
    monkeypatch.setitem(sys.modules, "homr.main", fake_main)
    monkeypatch.setitem(sys.modules, "homr.title_detection", fake_title)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(homr_engine, "capture_standard_homr_geometry", _fake_capture)
    monkeypatch.setattr(homr_engine, "assert_required_homr_models_present", lambda **_kw: None)
    monkeypatch.setattr(homr_engine, "annotate_standard_page_instruments", lambda *_a, **_kw: [])
    monkeypatch.setattr(homr_engine, "ensure_inference_runtime_configured", lambda: None)
    monkeypatch.setattr(
        "pdf2musescore.model_store.patched_homr_download_timeout",
        contextmanager(lambda: (yield)),
    )

    # Mock run_pages so non-music/error skipping matches production error-unchanged semantics
    def _skip_errors_run(image_paths, fn, page_cb=None, is_cancelled=lambda: False):
        out = []
        for idx, img in enumerate(image_paths, 1):
            if page_cb:
                page_cb(idx, len(image_paths))
            try:
                res = fn(img)
                if res is not None:
                    out.append(res)
            except RuntimeError:
                continue
        return out

    monkeypatch.setattr(homr_engine, "run_pages", _skip_errors_run)

    out = homr_engine._default_run_homr(pages)
    assert [p.name for p in out] == ["p1.musicxml", "p3.musicxml", "p4.musicxml"]
    assert seen_inherited == [
        ("p1.png", None),
        ("p2.png", [("3", "4")]),
        ("p3.png", [("3", "4")]),  # error on p2 left inherited_times unchanged
        ("p4.png", None),          # final barline on p3 reset inherited_times
    ]
    # Verify cache files exist for p1, p3, p4 (not failed p2)
    cached_dirs = list((cache_root / "std").iterdir())
    assert len(cached_dirs) == 3
    for cdir in cached_dirs:
        payload = json.loads((cdir / "geometry.json").read_text(encoding="utf-8"))
        assert "systems" in payload
