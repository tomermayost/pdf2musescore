"""Verbose environment diagnostics, stdio capture for third-party libs, and crash hooks."""

from __future__ import annotations

import ctypes
import faulthandler
import importlib.metadata
import io
import logging
import os
import platform
import re
import sys
import threading
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from . import APP_NAME, __version__
from .config import is_msix_package
from .install_detect import detect_other_edition
from .logging_setup import install_rapidocr_log_bridge, strip_ansi
from .options import DEFAULT_RENDER_DPI


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def get_memory_status() -> tuple[int, int, int] | None:
    """Return ``(total_bytes, avail_bytes, memory_load_pct)`` on Windows, or ``None`` if unavailable."""
    if sys.platform != "win32":
        return None
    try:
        kernel32 = ctypes.windll.kernel32
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return int(stat.ullTotalPhys), int(stat.ullAvailPhys), int(stat.dwMemoryLoad)
    except Exception:
        return None


LOW_RAM_THRESHOLD_BYTES = int(2.5 * (1024**3))
LOW_RAM_FULLSCORE_THRESHOLD_BYTES = int(3.5 * (1024**3))


def memory_snapshot() -> str:
    """Return a concise single-line summary of physical memory availability."""
    status = get_memory_status()
    if status is None:
        return "RAM status unavailable"
    total_b, avail_b, load_pct = status
    gb = float(1024**3)
    return f"RAM available {avail_b / gb:.1f} GB of {total_b / gb:.1f} GB ({load_pct}% in use)"


def check_low_memory_warning(
    logger: logging.Logger,
    *,
    render_dpi: int = DEFAULT_RENDER_DPI,
    threshold_bytes: int | None = None,
    full_score: bool = False,
) -> bool:
    """Log an actionable warning if free physical RAM is below ``threshold_bytes``."""
    status = get_memory_status()
    if status is None:
        return False
    effective_threshold = (
        threshold_bytes
        if threshold_bytes is not None
        else (LOW_RAM_FULLSCORE_THRESHOLD_BYTES if full_score else LOW_RAM_THRESHOLD_BYTES)
    )
    total_b, avail_b, load_pct = status
    if avail_b < effective_threshold:
        gb = float(1024**3)
        if full_score:
            logger.warning(
                "Low available memory for Full Score Mode: %.1f GB free of %.1f GB (%d%% in use). "
                "Full orchestral scores typically need ~3.5 GB of free memory — close other applications "
                "or lower Full Score Width / Scan Quality (DPI) if conversion fails.",
                avail_b / gb,
                total_b / gb,
                load_pct,
            )
        else:
            dpi_hint = " or lower Scan Quality (DPI) to 200" if render_dpi > 200 else ""
            logger.warning(
                "Low available memory: %.1f GB free of %.1f GB (%d%% in use). "
                "AI sheet-music recognition typically needs ~2.5 GB of free memory — close other applications%s if conversion fails.",
                avail_b / gb,
                total_b / gb,
                load_pct,
                dpi_hint,
            )
        return True
    return False


_PEP440_RE = re.compile(
    r"^\s*v?(?:(?P<epoch>\d+)!)?"
    r"(?P<release>\d+(?:\.\d+)*)"
    r"(?:[._-]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[._-]?(?P<pre_n>\d*))?"
    r"(?:(?:-(?P<post_n1>\d+))|(?:[._-]?(?P<post_l>post|rev|r)[._-]?(?P<post_n2>\d*)))?"
    r"(?:[._-]?(?P<dev_l>dev)[._-]?(?P<dev_n>\d*))?"
    r"(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?\s*$",
    re.IGNORECASE,
)
_PRE_PHASE_RANK: dict[str, int] = {
    "a": -3,
    "alpha": -3,
    "b": -2,
    "beta": -2,
    "c": -1,
    "rc": -1,
    "pre": -1,
    "preview": -1,
}
_PKG_VERSION_WARN_LOCK = threading.Lock()
_PKG_VERSION_WARNED: set[tuple[str, ...]] = set()
_DIAG_LOG = logging.getLogger(__name__)


def clear_package_version_warning_cache() -> None:
    """Reset deduplicated duplicate-metadata warnings (intended for tests)."""
    with _PKG_VERSION_WARN_LOCK:
        _PKG_VERSION_WARNED.clear()


def _version_sort_key(ver: str) -> tuple[int, int, tuple[int, ...], int, int, int, int, int, int]:
    """Return a stdlib PEP 440-aware sort key; unparseable strings sort lowest and never raise."""
    match = _PEP440_RE.match(ver or "")
    if match is None:
        return (0, 0, (), 0, 0, 0, 0, 0, 0)
    epoch = int(match.group("epoch") or 0)
    release = [int(seg) for seg in match.group("release").split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()

    pre_l = (match.group("pre_l") or "").lower()
    pre_n = int(match.group("pre_n") or 0)
    post_l = match.group("post_l")
    post_n_raw = match.group("post_n1") if match.group("post_n1") is not None else match.group("post_n2")
    has_post = post_l is not None or match.group("post_n1") is not None
    post_n = int(post_n_raw or 0)
    has_dev = match.group("dev_l") is not None
    dev_n = int(match.group("dev_n") or 0)

    if pre_l:
        phase_rank = _PRE_PHASE_RANK[pre_l]
        phase_num = pre_n
        post_rank, post_num = (1, post_n) if has_post else (0, 0)
        dev_rank, dev_num = (-1, dev_n) if has_dev else (0, 0)
    elif has_post:
        phase_rank = 1
        phase_num = post_n
        post_rank, post_num = 0, 0
        dev_rank, dev_num = (-1, dev_n) if has_dev else (0, 0)
    elif has_dev:
        phase_rank = -4
        phase_num = dev_n
        post_rank, post_num = 0, 0
        dev_rank, dev_num = 0, 0
    else:
        phase_rank = 0
        phase_num = 0
        post_rank, post_num = 0, 0
        dev_rank, dev_num = 0, 0

    return (1, epoch, tuple(release), phase_rank, phase_num, post_rank, post_num, dev_rank, dev_num)


def _warn_once(key: tuple[str, ...], message: str, *args: object) -> None:
    """Emit a ``WARNING`` once per unique ``key`` across threads."""
    with _PKG_VERSION_WARN_LOCK:
        if key in _PKG_VERSION_WARNED:
            return
        _PKG_VERSION_WARNED.add(key)
    _DIAG_LOG.warning(message, *args)


def resolve_package_version(name: str) -> str | None:
    """Resolve an installed package version, guarding against duplicate/empty ``.dist-info`` dirs.

    When multiple valid distributions share the primary distribution's parent directory
    (e.g., after an unclean PyInstaller in-place upgrade), returns the highest PEP 440
    version and logs a deduplicated warning naming only ``.dist-info`` basenames.
    """
    primary: str | None
    try:
        raw_primary = importlib.metadata.version(name)
        primary = raw_primary.strip() if isinstance(raw_primary, str) and raw_primary.strip() else None
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception as exc:
        _DIAG_LOG.debug("importlib.metadata.version(%r) failed (%s); scanning distributions", name, exc)
        primary = None

    primary_parent: Path | None = None
    try:
        prim_dist = importlib.metadata.distribution(name)
        prim_path = getattr(prim_dist, "_path", None)
        if prim_path is not None:
            primary_parent = Path(prim_path).parent
    except Exception:
        primary_parent = None

    valid_entries: list[tuple[str, str]] = []
    try:
        dists = list(importlib.metadata.distributions(name=name))
    except Exception as exc:
        _DIAG_LOG.debug("importlib.metadata.distributions(name=%r) failed: %s", name, exc)
        return primary

    for dist in dists:
        try:
            dist_path = getattr(dist, "_path", None)
            if primary_parent is not None and dist_path is not None and Path(dist_path).parent != primary_parent:
                continue
            label = Path(dist_path).name if dist_path is not None else "<unknown>"
            raw_ver = dist.version
        except Exception as exc:
            _DIAG_LOG.debug("Skipping unreadable distribution metadata for %r: %s", name, exc)
            continue
        if isinstance(raw_ver, str):
            cleaned = raw_ver.strip()
            if cleaned:
                valid_entries.append((cleaned, label))

    norm_name = re.sub(r"[-_.]+", "-", name).lower()
    distinct_versions = sorted({ver for ver, _ in valid_entries}, key=lambda v: (_version_sort_key(v), v))

    if len(distinct_versions) > 1:
        chosen = distinct_versions[-1]
        details = ", ".join(
            f"{ver} ({label})"
            for ver, label in sorted(set(valid_entries), key=lambda e: (_version_sort_key(e[0]), e[0], e[1]))
        )
        _warn_once(
            ("dup", norm_name, *distinct_versions),
            "Multiple distributions found for %r in the same directory: %s; using highest version %s",
            name,
            details,
            chosen,
        )
        return chosen

    if not primary and len(distinct_versions) == 1:
        chosen = distinct_versions[0]
        label = next(lbl for ver, lbl in valid_entries if ver == chosen)
        _warn_once(
            ("shadow", norm_name, chosen),
            "Empty or unreadable metadata shadowed %r; falling back to valid distribution %s (%s)",
            name,
            chosen,
            label,
        )
        return chosen

    return primary


def _pkg_version(*names: str, module_attr: Callable[[], str] | None = None) -> str:
    for name in names:
        try:
            ver = resolve_package_version(name)
            if ver is not None:
                return ver
        except Exception:
            continue
    if module_attr is not None:
        try:
            return str(module_attr())
        except Exception:
            pass
    return "unknown"


def _cv2_version() -> str:
    import cv2

    return str(getattr(cv2, "__version__", "unknown"))


def _ort_providers() -> str:
    import onnxruntime as ort

    providers = ort.get_available_providers()
    return ", ".join(str(p) for p in providers) if providers else "none"


def collect_environment_info() -> dict[str, str]:
    """Collect versions, hardware, runtime mode, and RAM status for diagnostic logs."""
    try:
        ort_prov = _ort_providers()
    except Exception as exc:
        ort_prov = f"unavailable ({type(exc).__name__}: {exc})"

    msix = is_msix_package()
    try:
        sibling = detect_other_edition(store_mode=msix)
        other_install = f"{sibling.kind} v{sibling.version}" if sibling is not None else "none"
    except Exception:
        other_install = "unknown"

    try:
        from .runtime_perf import get_cpu_topology_summary

        cpu_topology = get_cpu_topology_summary()
    except Exception as exc:
        cpu_topology = f"unavailable ({type(exc).__name__}: {exc})"

    try:
        from .runtime_perf import get_runtime_perf_summary

        runtime_perf = get_runtime_perf_summary()
    except Exception as exc:
        runtime_perf = f"unavailable ({type(exc).__name__}: {exc})"

    return {
        "app": __version__,
        "homr": _pkg_version("homr"),
        "rapidocr": _pkg_version("rapidocr"),
        "onnxruntime": _pkg_version("onnxruntime"),
        "onnxruntime_providers": ort_prov,
        "numpy": _pkg_version("numpy"),
        "opencv": _pkg_version("opencv-python-headless", "opencv-python", module_attr=_cv2_version),
        "pypdfium2": _pkg_version("pypdfium2"),
        "pillow": _pkg_version("Pillow"),
        "python": platform.python_version(),
        "os": platform.platform(),
        "machine": platform.machine() or "unknown",
        "cpu_count": str(os.cpu_count() or "unknown"),
        "cpu_topology": cpu_topology,
        "runtime_perf": runtime_perf,
        "frozen": str(bool(getattr(sys, "frozen", False))),
        "msix": str(msix),
        "edition": "store" if msix else "standalone",
        "other_install": other_install,
        "memory": memory_snapshot(),
    }


def log_environment(logger: logging.Logger, level: int = logging.INFO) -> dict[str, str]:
    """Log every key from :func:`collect_environment_info` to ``logger``."""
    info = collect_environment_info()
    logger.log(level, "Environment diagnostic info:")
    for key, val in info.items():
        logger.log(level, "  env[%s] = %s", key, val)
    return info


class LoggerWriter(io.TextIOBase):
    """Line-buffered writable text stream that forwards lines to a Python logger."""

    def __init__(
        self,
        logger: logging.Logger,
        level: int = logging.INFO,
        passthrough: TextIO | None = None,
    ) -> None:
        super().__init__()
        self.logger = logger
        self.level = int(level)
        self.passthrough = passthrough
        self._buffer = ""
        self._local = threading.local()

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return "utf-8"

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        raise io.UnsupportedOperation("LoggerWriter does not have an OS file descriptor")

    def write(self, s: str) -> int:
        if not s:
            return 0
        text = str(s)
        if self.passthrough is not None:
            try:
                self.passthrough.write(text)
            except Exception:
                pass
        if getattr(self._local, "active", False):
            return len(text)
        self._local.active = True
        try:
            self._buffer += text.replace("\r\n", "\n").replace("\r", "\n")
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                cleaned = strip_ansi(line).rstrip()
                if cleaned:
                    self.logger.log(self.level, "%s", cleaned)
        finally:
            self._local.active = False
        return len(text)

    def flush(self) -> None:
        if not getattr(self._local, "active", False) and self._buffer:
            self._local.active = True
            try:
                cleaned = strip_ansi(self._buffer).rstrip()
                self._buffer = ""
                if cleaned:
                    self.logger.log(self.level, "%s", cleaned)
            finally:
                self._local.active = False
        if self.passthrough is not None:
            try:
                self.passthrough.flush()
            except Exception:
                pass


def install_stdio_capture() -> Callable[[], None]:
    """Redirect ``sys.stdout`` and ``sys.stderr`` through :class:`LoggerWriter` and bridge ``RapidOCR`` logs."""
    orig_out = sys.stdout
    orig_err = sys.stderr
    base_out = getattr(orig_out, "passthrough", orig_out)
    base_err = getattr(orig_err, "passthrough", orig_err)

    restore_rapidocr = install_rapidocr_log_bridge()
    out_writer = LoggerWriter(logging.getLogger(f"{APP_NAME}.thirdparty.stdout"), logging.INFO, passthrough=base_out)
    err_writer = LoggerWriter(logging.getLogger(f"{APP_NAME}.thirdparty.stderr"), logging.INFO, passthrough=base_err)
    sys.stdout = out_writer
    sys.stderr = err_writer
    restored = False

    def restore() -> None:
        nonlocal restored
        if restored:
            return
        restored = True
        try:
            out_writer.flush()
            err_writer.flush()
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err
            restore_rapidocr()

    return restore


class CrashHandlers:
    """Handle for installed ``faulthandler`` and Python exception hooks; call :meth:`uninstall` to restore."""

    def __init__(
        self,
        log_path: Path,
        crash_file: TextIO,
        orig_excepthook: Any,
        orig_threading_hook: Any,
        orig_unraisable_hook: Any,
    ) -> None:
        self.log_path = Path(log_path)
        self._file = crash_file
        self._orig_excepthook = orig_excepthook
        self._orig_threading_hook = orig_threading_hook
        self._orig_unraisable_hook = orig_unraisable_hook
        self._uninstalled = False

    def uninstall(self) -> None:
        """Restore previous exception hooks, disable ``faulthandler``, and close ``crash.log`` (idempotent)."""
        if self._uninstalled:
            return
        self._uninstalled = True
        try:
            faulthandler.disable()
        except Exception:
            pass
        sys.excepthook = self._orig_excepthook
        threading.excepthook = self._orig_threading_hook
        sys.unraisablehook = self._orig_unraisable_hook
        try:
            self._file.close()
        except Exception:
            pass


def install_crash_handlers(log_dir: Path) -> CrashHandlers:
    """Enable native ``faulthandler`` to ``crash.log`` and log unhandled sys/thread/unraisable exceptions."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    crash_path = log_dir / "crash.log"
    fh = crash_path.open("a", encoding="utf-8", buffering=1)
    fh.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} pdf2musescore {__version__} pid={os.getpid()} ===\n")
    fh.flush()
    faulthandler.enable(file=fh, all_threads=True)

    crash_log = logging.getLogger(f"{APP_NAME}.crash")
    crash_lock = threading.Lock()
    orig_excepthook = sys.excepthook
    orig_threading_hook = threading.excepthook
    orig_unraisable_hook = sys.unraisablehook

    def _append_crash_log(
        title: str,
        exc_type: type[BaseException],
        exc_value: BaseException | None,
        exc_tb: Any,
    ) -> None:
        try:
            formatted = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            with crash_lock:
                if not fh.closed:
                    fh.write(f"\n{title}\n{formatted}")
                    fh.flush()
        except Exception:
            pass

    def _excepthook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
        if not issubclass(exc_type, KeyboardInterrupt):
            crash_log.critical("Unhandled exception", exc_info=(exc_type, exc_value, exc_tb))
            _append_crash_log("Unhandled exception:", exc_type, exc_value, exc_tb)
        try:
            orig_excepthook(exc_type, exc_value, exc_tb)
        except Exception:
            pass

    def _threading_hook(args: threading.ExceptHookArgs) -> None:
        tname = getattr(args.thread, "name", "unknown")
        crash_log.critical(
            "Unhandled exception in thread %s",
            tname,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),  # type: ignore[arg-type]
        )
        _append_crash_log(
            f"Unhandled exception in thread {tname}:",
            args.exc_type,
            args.exc_value,
            args.exc_traceback,
        )
        try:
            orig_threading_hook(args)
        except Exception:
            pass

    def _unraisable_hook(unraisable: sys.UnraisableHookArgs) -> None:
        try:
            obj_repr = repr(unraisable.object)
        except Exception:
            obj_repr = "<unprintable>"
        err_msg = unraisable.err_msg or "Exception ignored in"
        crash_log.error(
            "%s %s",
            err_msg,
            obj_repr,
            exc_info=(unraisable.exc_type, unraisable.exc_value, unraisable.exc_traceback),  # type: ignore[arg-type]
        )
        try:
            orig_unraisable_hook(unraisable)
        except Exception:
            pass

    sys.excepthook = _excepthook
    threading.excepthook = _threading_hook
    sys.unraisablehook = _unraisable_hook
    logging.getLogger(APP_NAME).debug("Crash handlers installed (crash_log=%s)", crash_path)
    return CrashHandlers(crash_path, fh, orig_excepthook, orig_threading_hook, orig_unraisable_hook)
