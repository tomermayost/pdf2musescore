"""Integration: real RapidOCR on empty image band with app logging and stdio capture."""

from __future__ import annotations

import io
import logging
import queue
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from rapidocr import RapidOCR

from pdf2musescore.diagnostics import install_stdio_capture
from pdf2musescore.fullscore.instruments import _run_rapidocr_on_crop
from pdf2musescore.gui import QueueLogHandler
from pdf2musescore.logging_setup import (
    RAPIDOCR_LOGGER_NAME,
    RAPIDOCR_TARGET_LOGGER_NAME,
    _HANDLER_TAG,
    RapidOCRBridgeHandler,
    setup_logging,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "integration" / "rapidocr_logging"

pytestmark = pytest.mark.integration


def _cleanup_logging() -> None:
    for target in (logging.getLogger("pdf2musescore"), logging.getLogger()):
        for h in list(target.handlers):
            if getattr(h, _HANDLER_TAG, False):
                target.removeHandler(h)
                h.close()
    rapid_logger = logging.getLogger(RAPIDOCR_LOGGER_NAME)
    for h in list(rapid_logger.handlers):
        if isinstance(h, RapidOCRBridgeHandler):
            rapid_logger.removeHandler(h)


def _drain_gui_queue(q: queue.Queue) -> list[tuple[int, str]]:
    items: list[tuple[int, str]] = []
    while not q.empty():
        kind, payload = q.get_nowait()
        if kind == "log":
            items.append(payload)
    return items


def test_real_rapidocr_empty_band_produces_no_warnings_or_ansi_and_logs_debug(shared_rapidocr_reader) -> None:
    ocr_reader, ocr_ver_dir = shared_rapidocr_reader
    shutil.rmtree(OUT, ignore_errors=True)
    log_dir = OUT / "logs"

    orig_out, orig_err = sys.stdout, sys.stderr
    console_sink = io.StringIO()
    sys.stderr = console_sink

    app_logger = logging.getLogger("pdf2musescore")
    orig_app_level = app_logger.level
    orig_app_propagate = app_logger.propagate

    rapid_logger = logging.getLogger(RAPIDOCR_LOGGER_NAME)
    orig_rapid_handlers = list(rapid_logger.handlers)
    orig_rapid_level = rapid_logger.level
    orig_rapid_propagate = rapid_logger.propagate

    q: queue.Queue = queue.Queue()
    gui_handler = QueueLogHandler(q)
    app_logger.addHandler(gui_handler)
    restore_stdio = lambda: None
    try:
        setup_logging("INFO", log_dir)
        restore_stdio = install_stdio_capture()

        blank_band = np.full((120, 480, 3), 255, dtype=np.uint8)
        boxes, texts = _run_rapidocr_on_crop(blank_band, ocr_reader=ocr_reader, ocr_dir=ocr_ver_dir)
        assert list(boxes) == []
        assert list(texts) == []

        for h in app_logger.handlers:
            h.flush()

        info_gui_items = _drain_gui_queue(q)
        info_log_text = (log_dir / "pdf2musescore.log").read_text(encoding="utf-8")

        assert not any(lvl >= logging.WARNING for lvl, _ in info_gui_items), (
            f"Expected zero WARNING/ERROR records on empty OCR band at INFO, got: {info_gui_items}"
        )
        assert all("The text detection result is empty" not in line for _, line in info_gui_items)
        assert "The text detection result is empty" not in info_log_text
        assert all("\x1b" not in line for _, line in info_gui_items)
        assert "\x1b" not in info_log_text
        assert "\x1b" not in console_sink.getvalue()

        # Switch to DEBUG and instantiate a fresh RapidOCR after setup_logging("DEBUG")
        setup_logging("DEBUG", log_dir)
        _drain_gui_queue(q)
        fresh_reader = RapidOCR(params={"Global.model_root_dir": str(ocr_ver_dir)})
        boxes_dbg, texts_dbg = _run_rapidocr_on_crop(
            blank_band, ocr_reader=fresh_reader, ocr_dir=ocr_ver_dir
        )
        assert list(boxes_dbg) == []
        assert list(texts_dbg) == []

        for h in app_logger.handlers:
            h.flush()

        debug_gui_items = _drain_gui_queue(q)
        debug_log_text = (log_dir / "pdf2musescore.log").read_text(encoding="utf-8")

        assert not any(lvl >= logging.WARNING for lvl, _ in debug_gui_items), (
            f"Expected zero WARNING/ERROR records on empty OCR band at DEBUG, got: {debug_gui_items}"
        )
        assert any(
            lvl == logging.DEBUG and "The text detection result is empty" in line
            for lvl, line in debug_gui_items
        ), f"Expected downgraded DEBUG record in GUI queue, got: {debug_gui_items}"
        assert f"DEBUG    | {RAPIDOCR_TARGET_LOGGER_NAME}:" in debug_log_text
        assert "The text detection result is empty" in debug_log_text
        assert all("\x1b" not in line for _, line in debug_gui_items)
        assert "\x1b" not in debug_log_text
        assert "\x1b" not in console_sink.getvalue()
    finally:
        restore_stdio()
        app_logger.removeHandler(gui_handler)
        _cleanup_logging()
        app_logger.setLevel(orig_app_level)
        app_logger.propagate = orig_app_propagate
        rapid_logger.handlers = orig_rapid_handlers
        rapid_logger.setLevel(orig_rapid_level)
        rapid_logger.propagate = orig_rapid_propagate
        sys.stdout = orig_out
        sys.stderr = orig_err
