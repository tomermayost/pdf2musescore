"""Logging configuration: console + rotating file, configurable level, and third-party bridges."""

from __future__ import annotations

import logging
import logging.handlers
import re
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from . import APP_NAME

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
_HANDLER_TAG = "_pdf2musescore_handler"
_SETUP_OWNED_TAG = "_pdf2musescore_setup_owned"

RAPIDOCR_LOGGER_NAME = "RapidOCR"
RAPIDOCR_TARGET_LOGGER_NAME = f"{APP_NAME}.rapidocr"

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:"
    r"\[[0-?]*[ -/]*[@-~]"
    r"|\][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|[@-Z\\-_]"
    r")"
)

_RAPIDOCR_EMPTY_RESULT_MESSAGES: frozenset[str] = frozenset(
    {
        "The text detection result is empty",
        "The text classifier is empty",
        "The text recognize result is empty",
    }
)


def strip_ansi(text: str) -> str:
    """Remove ANSI CSI, OSC, and 7-bit C1 terminal escape sequences from ``text``."""
    if "\x1b" not in text:
        return text
    return _ANSI_ESCAPE_RE.sub("", text)


class RapidOCRBridgeHandler(logging.Handler):
    """Bridges ``RapidOCR``'s private logger into ``pdf2musescore.rapidocr``.

    Downgrades RapidOCR's routine empty-crop ``WARNING`` notices (such as
    ``"The text detection result is empty"``) to ``DEBUG`` while preserving
    genuine ``DEBUG``/``INFO``/``WARNING``/``ERROR``/``CRITICAL`` records.
    """

    def __init__(self, target_logger_name: str = RAPIDOCR_TARGET_LOGGER_NAME) -> None:
        super().__init__(level=logging.NOTSET)
        self.target_logger_name = target_logger_name
        self._local = threading.local()

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(self._local, "active", False):
            return
        self._local.active = True
        try:
            clean_msg = strip_ansi(record.getMessage()).rstrip()
            if not clean_msg.strip() and not record.exc_info:
                return
            normalized = clean_msg.strip().rstrip(".")
            if record.levelno == logging.WARNING and normalized in _RAPIDOCR_EMPTY_RESULT_MESSAGES:
                effective_level = logging.DEBUG
            else:
                effective_level = record.levelno

            target_logger = logging.getLogger(self.target_logger_name)
            if not target_logger.isEnabledFor(effective_level):
                return

            forwarded = target_logger.makeRecord(
                name=target_logger.name,
                level=effective_level,
                fn=record.pathname,
                lno=record.lineno,
                msg="%s",
                args=(clean_msg,),
                exc_info=record.exc_info,
                func=record.funcName,
                sinfo=strip_ansi(record.stack_info) if record.stack_info else None,
            )
            forwarded.created = record.created
            forwarded.msecs = record.msecs
            forwarded.relativeCreated = record.relativeCreated
            target_logger.handle(forwarded)
        except Exception:
            self.handleError(record)
        finally:
            self._local.active = False


def configure_rapidocr_logging() -> RapidOCRBridgeHandler:
    """Idempotently replace RapidOCR's private console handler with :class:`RapidOCRBridgeHandler`."""
    rapidocr_logger = logging.getLogger(RAPIDOCR_LOGGER_NAME)
    rapidocr_logger.propagate = False
    rapidocr_logger.setLevel(logging.DEBUG)

    bridge: RapidOCRBridgeHandler | None = None
    for h in list(rapidocr_logger.handlers):
        if isinstance(h, RapidOCRBridgeHandler) and bridge is None:
            bridge = h
        else:
            rapidocr_logger.removeHandler(h)

    if bridge is None:
        bridge = RapidOCRBridgeHandler()
        rapidocr_logger.addHandler(bridge)
    setattr(bridge, _SETUP_OWNED_TAG, True)
    return bridge


def install_rapidocr_log_bridge() -> Callable[[], None]:
    """Install a scoped :class:`RapidOCRBridgeHandler` on ``RapidOCR`` and return an idempotent ``restore()``."""
    rapidocr_logger = logging.getLogger(RAPIDOCR_LOGGER_NAME)
    orig_level = rapidocr_logger.level
    orig_propagate = rapidocr_logger.propagate
    orig_handlers = list(rapidocr_logger.handlers)

    existing_setup_bridge = next(
        (h for h in orig_handlers if isinstance(h, RapidOCRBridgeHandler) and getattr(h, _SETUP_OWNED_TAG, False)),
        None,
    )
    rapidocr_logger.propagate = False
    rapidocr_logger.setLevel(logging.DEBUG)

    if existing_setup_bridge is not None:
        for h in list(rapidocr_logger.handlers):
            if h is not existing_setup_bridge:
                rapidocr_logger.removeHandler(h)
        bridge = existing_setup_bridge
        owns_bridge = False
    else:
        existing_bridge = next((h for h in orig_handlers if isinstance(h, RapidOCRBridgeHandler)), None)
        for h in list(rapidocr_logger.handlers):
            if h is not existing_bridge:
                rapidocr_logger.removeHandler(h)
        if existing_bridge is not None:
            bridge = existing_bridge
            owns_bridge = False
        else:
            bridge = RapidOCRBridgeHandler()
            rapidocr_logger.addHandler(bridge)
            owns_bridge = True

    restored = False

    def restore() -> None:
        nonlocal restored
        if restored:
            return
        restored = True
        if not owns_bridge or getattr(bridge, _SETUP_OWNED_TAG, False):
            return
        for h in list(rapidocr_logger.handlers):
            rapidocr_logger.removeHandler(h)
        for h in orig_handlers:
            rapidocr_logger.addHandler(h)
        rapidocr_logger.setLevel(orig_level)
        rapidocr_logger.propagate = orig_propagate

    return restore


def refresh_rapidocr_logger_level() -> None:
    """Keep ``RapidOCR`` at ``DEBUG`` (with non-bridge handlers removed) when a bridge is active."""
    rapidocr_logger = logging.getLogger(RAPIDOCR_LOGGER_NAME)
    bridge = next((h for h in rapidocr_logger.handlers if isinstance(h, RapidOCRBridgeHandler)), None)
    if bridge is None:
        return
    rapidocr_logger.propagate = False
    rapidocr_logger.setLevel(logging.DEBUG)
    for h in list(rapidocr_logger.handlers):
        if h is not bridge:
            rapidocr_logger.removeHandler(h)


def setup_logging(
    level: str = "INFO",
    log_dir: Path | None = None,
    third_party_level: str = "INFO",
) -> logging.Logger:
    """Configure package and root loggers (plus Python warnings and RapidOCR bridge). Idempotent."""
    logger = logging.getLogger(APP_NAME)
    logger.setLevel(level.upper())
    logger.propagate = False

    root_logger = logging.getLogger()
    root_logger.setLevel(third_party_level.upper())

    removed: list[logging.Handler] = []
    for target in (logger, root_logger):
        for h in list(target.handlers):
            if getattr(h, _HANDLER_TAG, False):
                target.removeHandler(h)
                if h not in removed:
                    removed.append(h)
    for h in removed:
        h.close()

    formatter = logging.Formatter(LOG_FORMAT)
    new_handlers: list[logging.Handler] = []

    console_stream = getattr(sys.stderr, "passthrough", sys.stderr)
    if console_stream is not None:
        console = logging.StreamHandler(console_stream)
        console.setFormatter(formatter)
        setattr(console, _HANDLER_TAG, True)
        new_handlers.append(console)

    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_dir / f"{APP_NAME}.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8"
        )
        fh.setFormatter(formatter)
        setattr(fh, _HANDLER_TAG, True)
        new_handlers.append(fh)

    for h in new_handlers:
        logger.addHandler(h)
        root_logger.addHandler(h)

    configure_rapidocr_logging()
    logging.captureWarnings(True)
    logger.debug(
        "Logging initialised (level=%s, third_party_level=%s, log_dir=%s)",
        level,
        third_party_level,
        log_dir,
    )
    return logger
