"""Shared Raw-OMR caching fixtures for integration tests.

Caches ONLY the heavy neural-network OMR output (``homr`` SegNet + TrOmr raw XML and
staff bounding geometry) under ``tmp/integration/_raw_omr_cache/`` at the
``homr.main.process_image`` boundary so ``homr_engine._default_run_homr`` executes
100% unchanged (preserving ``run_pages`` non-music-page skipping, multi-page
``inherited_times`` propagation and error semantics, final-barline resets,
``carry_instruments``, and live ``annotate_standard_page_instruments``).

Set ``PDF2MUSESCORE_NO_OMR_CACHE=1`` to bypass cache and run raw neural-net OMR live.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pdf2musescore.engines import homr_engine
from tests.helpers.paths import resolve_local_models_dir

RAW_OMR_CACHE_ROOT = ROOT / "tmp" / "integration" / "_raw_omr_cache"
LOCAL_MODELS = resolve_local_models_dir()


@pytest.fixture(scope="session")
def shared_rapidocr_reader():
    """Load RapidOCR ONNX models once per integration test session."""
    from rapidocr import RapidOCR

    models_dir = resolve_local_models_dir()
    _, ocr_ver_dir = homr_engine.configure_model_cache(models_dir)
    reader = RapidOCR(params={"Global.model_root_dir": str(ocr_ver_dir)})
    return reader, ocr_ver_dir


def _std_page_cache_key(
    img_path: Path,
    *,
    segnet_step_size: int,
    min_notehead_size: int,
    preprocess_mode: str,
    inherited_times: Any = None,
) -> str:
    h = hashlib.sha256()
    h.update(img_path.read_bytes())
    h.update(f"\0homr:{importlib.metadata.version('homr')}".encode())
    h.update(
        f"\0step={segnet_step_size}:mn={min_notehead_size}:pre={preprocess_mode}".encode()
    )
    if inherited_times is not None:
        h.update(f"\0ts={json.dumps(inherited_times)}".encode())
    return h.hexdigest()[:20]


def _serialize_multi_staffs(
    multi_staffs: Any,
    to_input_image: Callable[[tuple[float, float]], tuple[float, float]] | None,
) -> dict[str, Any]:
    map_pt = to_input_image if to_input_image is not None else (lambda pt: (float(pt[0]), float(pt[1])))
    systems: list[list[dict[str, float]]] = []
    for ms in multi_staffs or ():
        st_list: list[dict[str, float]] = []
        for st in getattr(ms, "staffs", ()):
            x0, y0 = map_pt((float(st.min_x), float(st.min_y)))
            x1, y1 = map_pt((float(st.max_x), float(st.max_y)))
            st_list.append(
                {
                    "min_x": float(x0),
                    "min_y": float(y0),
                    "max_x": float(x1),
                    "max_y": float(y1),
                    "is_grandstaff": bool(getattr(st, "is_grandstaff", False)),
                }
            )
        systems.append(st_list)
    return {"systems": systems}


def _deserialize_multi_staffs(payload: dict[str, Any]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(staffs=[SimpleNamespace(**st) for st in sys_staves])
        for sys_staves in payload.get("systems", [])
    ]


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_bytes(data)
        tmp_path.replace(dst)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(src, tmp_path)
        tmp_path.replace(dst)
    finally:
        tmp_path.unlink(missing_ok=True)


def _cache_disabled() -> bool:
    return os.environ.get("PDF2MUSESCORE_NO_OMR_CACHE", "").strip().lower() in ("1", "true", "yes")


def _make_cached_process_image(
    real_process_image: Callable[..., Any],
    state: dict[str, Any],
    *,
    cache_root: Path = RAW_OMR_CACHE_ROOT,
) -> Callable[..., Any]:
    """Wrap ``homr.main.process_image`` to cache raw XML + geometry per page & ``inherited_times``."""

    def _cached_process_image(
        img_path: str | Path,
        cfg: Any,
        xargs: Any,
        inherited_times: Any = None,
    ) -> Any:
        if _cache_disabled():
            if inherited_times is not None:
                return real_process_image(img_path, cfg, xargs, inherited_times)
            return real_process_image(img_path, cfg, xargs)

        img = Path(img_path)
        key = _std_page_cache_key(
            img,
            segnet_step_size=int(state.get("segnet_step_size", 320)),
            min_notehead_size=int(state.get("min_notehead_size", 4)),
            preprocess_mode=str(state.get("preprocess_mode", "auto")),
            inherited_times=inherited_times,
        )
        cdir = cache_root / "std" / key
        raw_xml = cdir / "raw.musicxml"
        geom_json = cdir / "geometry.json"
        dst_xml = img.with_suffix(".musicxml")
        captured = state.get("captured")

        if raw_xml.is_file() and geom_json.is_file():
            shutil.copy2(raw_xml, dst_xml)
            if isinstance(captured, dict):
                payload = json.loads(geom_json.read_text(encoding="utf-8"))
                captured["multi_staffs"] = _deserialize_multi_staffs(payload)
                captured["to_input_image"] = None
            return str(dst_xml)

        if inherited_times is not None:
            result = real_process_image(img_path, cfg, xargs, inherited_times)
        else:
            result = real_process_image(img_path, cfg, xargs)

        if dst_xml.is_file():
            geom = _serialize_multi_staffs(
                captured.get("multi_staffs", ()) if isinstance(captured, dict) else (),
                captured.get("to_input_image") if isinstance(captured, dict) else None,
            )
            _atomic_copy_file(dst_xml, raw_xml)
            _atomic_write_bytes(geom_json, (json.dumps(geom, indent=2) + "\n").encode("utf-8"))
        return result

    return _cached_process_image


@pytest.fixture(autouse=True)
def _cached_standard_raw_omr(monkeypatch, shared_rapidocr_reader):
    """Cache Standard Mode raw homr output at the ``process_image`` boundary."""
    import homr.main as hmain
    import homr.title_detection as htitle

    ocr_reader, _ocr_ver_dir = shared_rapidocr_reader
    real_default_run = homr_engine._default_run_homr
    real_capture_geom = homr_engine.capture_standard_homr_geometry
    real_process_image = hmain.process_image

    state: dict[str, Any] = {
        "segnet_step_size": 320,
        "min_notehead_size": 4,
        "preprocess_mode": "auto",
        "captured": None,
    }

    def _recording_default_run(
        image_paths,
        page_cb=None,
        is_cancelled=lambda: False,
        segnet_step_size=320,
        min_notehead_size=4,
        preprocess_mode="auto",
        models_dir=None,
    ):
        state["segnet_step_size"] = int(segnet_step_size)
        state["min_notehead_size"] = int(min_notehead_size)
        state["preprocess_mode"] = str(preprocess_mode)
        return real_default_run(
            image_paths,
            page_cb=page_cb,
            is_cancelled=is_cancelled,
            segnet_step_size=segnet_step_size,
            min_notehead_size=min_notehead_size,
            preprocess_mode=preprocess_mode,
            models_dir=models_dir,
        )

    @contextlib.contextmanager
    def _tracking_capture_geom(
        hmain_mod: Any,
        captured: dict[str, Any],
        *,
        assign_parts_fn: Callable[[list[Any]], Any] | None = None,
    ) -> Iterator[None]:
        state["captured"] = captured
        try:
            with real_capture_geom(hmain_mod, captured, assign_parts_fn=assign_parts_fn):
                yield
        finally:
            state["captured"] = None

    orig_recognize = homr_engine.HomrEngine.recognize

    def _patched_recognize(self, pdf, out_dir):
        if not self.full_score and self._run is real_default_run:
            self._run = _recording_default_run
        return orig_recognize(self, pdf, out_dir)

    monkeypatch.setattr(htitle, "_reader", ocr_reader)
    monkeypatch.setattr(
        hmain,
        "process_image",
        _make_cached_process_image(real_process_image, state),
    )
    monkeypatch.setattr(homr_engine, "capture_standard_homr_geometry", _tracking_capture_geom)
    monkeypatch.setattr(homr_engine, "_default_run_homr", _recording_default_run)
    monkeypatch.setattr(homr_engine.HomrEngine, "recognize", _patched_recognize)
