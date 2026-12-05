import io
import logging
import queue
import sys

from pdf2musescore import diagnostics
from pdf2musescore.gui import QueueLogHandler
from pdf2musescore.logging_setup import (
    RAPIDOCR_LOGGER_NAME,
    RAPIDOCR_TARGET_LOGGER_NAME,
    _HANDLER_TAG,
    RapidOCRBridgeHandler,
    configure_rapidocr_logging,
    install_rapidocr_log_bridge,
    refresh_rapidocr_logger_level,
    setup_logging,
)


def _cleanup_tagged_handlers():
    app_logger = logging.getLogger("pdf2musescore")
    for target in (app_logger, logging.getLogger()):
        for h in list(target.handlers):
            if getattr(h, _HANDLER_TAG, False):
                target.removeHandler(h)
                h.close()
    app_logger.propagate = True
    app_logger.setLevel(logging.NOTSET)
    rapid_logger = logging.getLogger(RAPIDOCR_LOGGER_NAME)
    for h in list(rapid_logger.handlers):
        if isinstance(h, RapidOCRBridgeHandler):
            rapid_logger.removeHandler(h)


def test_console_only():
    try:
        logger = setup_logging("WARNING")
        assert logger.level == logging.WARNING
        assert len(logger.handlers) == 1
    finally:
        _cleanup_tagged_handlers()


def test_file_handler_writes_package_and_third_party(tmp_path):
    try:
        logger = setup_logging("debug", tmp_path / "logs", third_party_level="INFO")
        logger.debug("hello-file")
        logging.getLogger("homr.fake").info("third-party-info")
        logging.getLogger("homr.fake").debug("third-party-debug-hidden")
        for h in logger.handlers:
            h.flush()
        content = (tmp_path / "logs" / "pdf2musescore.log").read_text(encoding="utf-8")
        assert "hello-file" in content
        assert "third-party-info" in content
        assert "third-party-debug-hidden" not in content
    finally:
        _cleanup_tagged_handlers()


def test_idempotent_and_stdio_passthrough(tmp_path):
    orig_out, orig_err = sys.stdout, sys.stderr
    restore = diagnostics.install_stdio_capture()
    try:
        setup_logging("INFO", tmp_path)
        logger = setup_logging("INFO", tmp_path)
        own = [h for h in logger.handlers if getattr(h, _HANDLER_TAG, False)]
        assert len(own) == 2
        root_own = [h for h in logging.getLogger().handlers if getattr(h, _HANDLER_TAG, False)]
        assert len(root_own) == 2
        stream_handlers = [h for h in own if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)]
        if orig_err is not None:
            assert stream_handlers[0].stream is orig_err
        # Setup-owned RapidOCR bridge stays attached even after restore() unwraps stdio
        restore()
        rapid_handlers = logging.getLogger(RAPIDOCR_LOGGER_NAME).handlers
        assert any(isinstance(h, RapidOCRBridgeHandler) for h in rapid_handlers)
    finally:
        restore()
        sys.stdout = orig_out
        sys.stderr = orig_err
        _cleanup_tagged_handlers()


def test_rapidocr_bridge_downgrades_empty_warnings_and_preserves_real_levels(tmp_path):
    rapid_logger = logging.getLogger(RAPIDOCR_LOGGER_NAME)
    orig_handlers = list(rapid_logger.handlers)
    orig_level = rapid_logger.level
    orig_propagate = rapid_logger.propagate

    # Simulate RapidOCR's default private colorlog StreamHandler writing ANSI to stderr
    raw_colorlog_buf = io.StringIO()
    fake_colorlog_handler = logging.StreamHandler(raw_colorlog_buf)
    rapid_logger.handlers = [fake_colorlog_handler]
    rapid_logger.setLevel(logging.INFO)
    rapid_logger.propagate = False

    q: queue.Queue = queue.Queue()
    gui_handler = QueueLogHandler(q)
    app_logger = logging.getLogger("pdf2musescore")
    app_logger.addHandler(gui_handler)
    try:
        # 1. At INFO level: routine empty-band RapidOCRError warnings are invisible (downgraded to DEBUG)
        setup_logging("INFO", tmp_path / "logs")
        assert fake_colorlog_handler not in rapid_logger.handlers

        rapid_logger.warning(RuntimeError("The text detection result is empty"))
        rapid_logger.warning("The text classifier is empty.")
        rapid_logger.warning("\x1b[33mThe text recognize result is empty\x1b[0m")
        rapid_logger.warning("\x1b[0m   ")  # empty ANSI-only message ignored
        rapid_logger.info("Using engine_name: onnxruntime")
        rapid_logger.warning("\x1b[33mFile exists but is invalid, redownloading: det.onnx\x1b[0m")
        rapid_logger.error("\x1b[31mDownload failed: https://example.com/det.onnx\x1b[0m")

        # Simulate RapidOCR.__init__() resetting logger level to INFO, then refresh
        rapid_logger.setLevel(logging.INFO)
        rapid_logger.addHandler(fake_colorlog_handler)
        refresh_rapidocr_logger_level()
        assert rapid_logger.level == logging.DEBUG
        assert fake_colorlog_handler not in rapid_logger.handlers

        # Zero output went to RapidOCR's replaced colorlog StreamHandler
        assert raw_colorlog_buf.getvalue() == ""

        gui_items: list[tuple[int, str]] = []
        while not q.empty():
            kind, payload = q.get_nowait()
            if kind == "log":
                gui_items.append(payload)

        assert all("The text detection result is empty" not in line for _, line in gui_items)
        assert all("The text classifier is empty" not in line for _, line in gui_items)
        assert all("The text recognize result is empty" not in line for _, line in gui_items)
        assert all("\x1b" not in line for _, line in gui_items)
        assert any(lvl == logging.INFO and "Using engine_name: onnxruntime" in line for lvl, line in gui_items)
        assert any(
            lvl == logging.WARNING and "File exists but is invalid, redownloading: det.onnx" in line
            for lvl, line in gui_items
        )
        assert any(
            lvl == logging.ERROR and "Download failed: https://example.com/det.onnx" in line
            for lvl, line in gui_items
        )

        # 2. At DEBUG level: downgraded empty-band notices and native DEBUG records appear as DEBUG
        setup_logging("DEBUG", tmp_path / "logs")
        configure_rapidocr_logging()  # idempotent
        rapid_logger.warning(RuntimeError("The text detection result is empty"))
        rapid_logger.debug("Using the provided InferenceSession for inference.")

        debug_items: list[tuple[int, str]] = []
        while not q.empty():
            kind, payload = q.get_nowait()
            if kind == "log":
                debug_items.append(payload)

        assert any(
            lvl == logging.DEBUG and "The text detection result is empty" in line
            for lvl, line in debug_items
        )
        assert any(
            lvl == logging.DEBUG and "Using the provided InferenceSession for inference." in line
            for lvl, line in debug_items
        )
        assert not any(lvl >= logging.WARNING for lvl, _ in debug_items)

        for h in app_logger.handlers:
            h.flush()
        log_file_text = (tmp_path / "logs" / "pdf2musescore.log").read_text(encoding="utf-8")
        assert "\x1b" not in log_file_text
        assert f"{RAPIDOCR_TARGET_LOGGER_NAME}:" in log_file_text
        assert "DEBUG    | pdf2musescore.rapidocr:" in log_file_text
    finally:
        app_logger.removeHandler(gui_handler)
        _cleanup_tagged_handlers()
        rapid_logger.handlers = orig_handlers
        rapid_logger.setLevel(orig_level)
        rapid_logger.propagate = orig_propagate


def test_install_rapidocr_log_bridge_restore_nesting_and_edge_cases(monkeypatch, caplog):
    rapid_logger = logging.getLogger(RAPIDOCR_LOGGER_NAME)
    orig_handlers = list(rapid_logger.handlers)
    orig_level = rapid_logger.level
    orig_propagate = rapid_logger.propagate

    sentinel_stream = io.StringIO()
    sentinel_handler = logging.StreamHandler(sentinel_stream)
    rapid_logger.handlers = [sentinel_handler]
    rapid_logger.setLevel(logging.WARNING)
    rapid_logger.propagate = True

    try:
        # Unbridged refresh is a strict no-op
        refresh_rapidocr_logger_level()
        assert rapid_logger.handlers == [sentinel_handler]
        assert rapid_logger.level == logging.WARNING

        restore1 = install_rapidocr_log_bridge()
        try:
            assert sentinel_handler not in rapid_logger.handlers
            assert rapid_logger.propagate is False
            assert rapid_logger.level == logging.DEBUG

            # Nested install leaves outer bridge intact when inner restore() runs
            restore2 = install_rapidocr_log_bridge()
            restore2()
            restore2()  # idempotent
            assert any(isinstance(h, RapidOCRBridgeHandler) for h in rapid_logger.handlers)

            with caplog.at_level("DEBUG", logger=RAPIDOCR_TARGET_LOGGER_NAME):
                rapid_logger.warning("The text detection result is empty")
                rapid_logger.critical("Fatal ONNX failure", stack_info=True)
            assert any(
                r.levelno == logging.DEBUG
                and r.name == RAPIDOCR_TARGET_LOGGER_NAME
                and r.message == "The text detection result is empty"
                for r in caplog.records
            )
            assert any(
                r.levelno == logging.CRITICAL
                and r.name == RAPIDOCR_TARGET_LOGGER_NAME
                and r.message == "Fatal ONNX failure"
                for r in caplog.records
            )
            assert sentinel_stream.getvalue() == ""
        finally:
            restore1()
            restore1()  # idempotent

        assert rapid_logger.handlers == [sentinel_handler]
        assert rapid_logger.level == logging.WARNING
        assert rapid_logger.propagate is True

        # Setup-owned bridge is preserved across install_rapidocr_log_bridge() / restore()
        setup_bridge = configure_rapidocr_logging()
        restore_scoped = install_rapidocr_log_bridge()
        restore_scoped()
        assert rapid_logger.handlers == [setup_bridge]

        # Reentrancy guard and handleError fallback on RapidOCRBridgeHandler
        custom_bridge = RapidOCRBridgeHandler(target_logger_name="pdf2musescore.reentrant_ocr")
        reentrant_target = logging.getLogger("pdf2musescore.reentrant_ocr")
        reentrant_target.setLevel(logging.DEBUG)

        class _LoopHandler(logging.Handler):
            def emit(self, record):
                custom_bridge.emit(record)

        loop_h = _LoopHandler()
        reentrant_target.addHandler(loop_h)
        try:
            rec = logging.LogRecord("RapidOCR", logging.ERROR, "main.py", 10, "loop safe", (), None)
            custom_bridge.emit(rec)
        finally:
            reentrant_target.removeHandler(loop_h)

        errors: list[logging.LogRecord] = []
        monkeypatch.setattr(custom_bridge, "handleError", lambda r: errors.append(r))
        bad_rec = logging.LogRecord(
            "RapidOCR", logging.ERROR, "main.py", 10, "bad %d", ("not-an-int",), None
        )
        custom_bridge.emit(bad_rec)
        assert errors == [bad_rec]
    finally:
        rapid_logger.handlers = orig_handlers
        rapid_logger.setLevel(orig_level)
        rapid_logger.propagate = orig_propagate
