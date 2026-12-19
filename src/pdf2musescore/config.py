"""Application configuration.

Precedence (highest first):
    1. Environment variables (``PDF2MSCZ_*``)
    2. ``config.toml`` (path given explicitly, or ``%APPDATA%/pdf2musescore/config.toml``)
    3. Built-in defaults
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import tomllib
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from . import APP_NAME
from .options import DEFAULT_RENDER_DPI

log = logging.getLogger(__name__)

ENV_PREFIX = "PDF2MSCZ_"
STORE_MODE_ENV = "PDF2MSCZ_STORE_MODE"
VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
DEFAULT_BUG_REPORT_URL = "https://pdf2musescore-bug-report.tomermayost.workers.dev"


class ConfigError(ValueError):
    """Raised when configuration is invalid."""


def is_frozen() -> bool:
    """True when running as a packaged (PyInstaller) executable."""
    return bool(getattr(sys, "frozen", False))


def is_msix_package(environ: Mapping[str, str] | None = None) -> bool:
    """Return True when running inside a Windows MSIX/Store package (or forced via PDF2MSCZ_STORE_MODE)."""
    env = os.environ if environ is None else environ
    override = env.get(STORE_MODE_ENV)
    if override is not None and str(override).strip() != "":
        text = str(override).strip().lower()
        if text in ("true", "1", "yes", "on"):
            log.debug("Store mode forced ON via %s=%r", STORE_MODE_ENV, override)
            return True
        if text in ("false", "0", "no", "off"):
            log.debug("Store mode forced OFF via %s=%r", STORE_MODE_ENV, override)
            return False
        log.warning("Invalid %s=%r - ignoring override", STORE_MODE_ENV, override)

    if sys.platform != "win32":
        return False
    try:
        length = ctypes.c_uint32(0)
        rc = ctypes.windll.kernel32.GetCurrentPackageFullName(ctypes.byref(length), None)
        # 0 = ERROR_SUCCESS, 122 = ERROR_INSUFFICIENT_BUFFER -> process has package identity
        in_pkg = rc in (0, 122)
        if in_pkg:
            log.debug("Detected MSIX Store package identity (rc=%s)", rc)
        return in_pkg
    except (OSError, AttributeError):
        return False


def ascii_safe_base_dir(preferred: Path) -> Path:
    """Return ``preferred`` if ASCII-only, otherwise an ASCII-safe fallback directory."""
    if str(preferred).isascii():
        return preferred
    fallback = Path(os.environ.get("PROGRAMDATA") or r"C:\Users\Public") / APP_NAME
    log.info("Path %s contains non-ASCII characters; using ASCII-safe %s", preferred, fallback)
    return fallback


def default_data_dir() -> Path:
    """Writable base dir: ``tmp/`` in development, ``%LOCALAPPDATA%/pdf2musescore`` when packaged."""
    if is_frozen():
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        # Decide the ASCII-safe location first (stable across runs), then normalize
        # that single base so models/work/logs share one resolved path.
        chosen = ascii_safe_base_dir(Path(base) / APP_NAME)
        try:
            return chosen.resolve()
        except OSError:
            return chosen
    return Path("tmp")


def default_config_path() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home())
    return Path(base) / APP_NAME / "config.toml"


@dataclass(frozen=True)
class AppConfig:
    log_level: str = "INFO"
    third_party_log_level: str = "INFO"
    log_dir: Path = field(default_factory=lambda: default_data_dir() / "logs")
    work_dir: Path = field(default_factory=lambda: default_data_dir() / "work")
    models_dir: Path = field(default_factory=lambda: default_data_dir() / "models")
    musescore_path: Path | None = None
    render_dpi: int = DEFAULT_RENDER_DPI
    cpu_threads: int = 0
    background_priority: bool = False
    check_updates: bool = True
    bug_report_url: str = DEFAULT_BUG_REPORT_URL

    def __post_init__(self) -> None:
        level = str(self.log_level).upper()
        if level not in VALID_LOG_LEVELS:
            raise ConfigError(f"Invalid log_level {self.log_level!r}; expected one of {VALID_LOG_LEVELS}")
        object.__setattr__(self, "log_level", level)
        tp_level = str(self.third_party_log_level).upper()
        if tp_level not in VALID_LOG_LEVELS:
            raise ConfigError(
                f"Invalid third_party_log_level {self.third_party_log_level!r}; expected one of {VALID_LOG_LEVELS}"
            )
        object.__setattr__(self, "third_party_log_level", tp_level)
        if isinstance(self.render_dpi, bool) or not isinstance(self.render_dpi, int):
            raise ConfigError(f"render_dpi must be an integer, got {self.render_dpi!r}")
        if self.render_dpi < 72:
            raise ConfigError("render_dpi must be >= 72")
        if isinstance(self.cpu_threads, bool) or not isinstance(self.cpu_threads, int):
            raise ConfigError(f"cpu_threads must be an integer, got {self.cpu_threads!r}")
        if self.cpu_threads < -1:
            raise ConfigError(f"cpu_threads must be >= -1, got {self.cpu_threads!r}")
        if not isinstance(self.background_priority, bool):
            raise ConfigError(f"background_priority must be a boolean, got {self.background_priority!r}")
        url = str(self.bug_report_url or "").strip()
        if url:
            parsed = urllib.parse.urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ConfigError(f"Invalid bug_report_url {self.bug_report_url!r}; expected http(s) URL")
        object.__setattr__(self, "bug_report_url", url)


_PATH_FIELDS = {"log_dir", "work_dir", "models_dir", "musescore_path"}
_INT_FIELDS = {"render_dpi", "cpu_threads"}
_BOOL_FIELDS = {"check_updates", "background_priority"}
_DEFAULT_ON_EMPTY: dict[str, Any] = {
    "cpu_threads": 0,
    "background_priority": False,
}


def _coerce(name: str, value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str) and value.strip() == "":
        if name in _DEFAULT_ON_EMPTY:
            return _DEFAULT_ON_EMPTY[name]
        if value == "":
            return None
    if name in _PATH_FIELDS:
        return Path(value)
    if name in _INT_FIELDS:
        if isinstance(value, (bool, float)):
            raise ConfigError(f"{name} must be an integer, got {value!r}")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name} must be an integer, got {value!r}") from exc
    if name in _BOOL_FIELDS:
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ("true", "1", "yes", "on"):
            return True
        if text in ("false", "0", "no", "off"):
            return False
        raise ConfigError(f"{name} must be a boolean, got {value!r}")
    return str(value)


def _from_mapping(base: AppConfig, data: Mapping[str, Any], source: str) -> AppConfig:
    known = {f.name for f in fields(AppConfig)}
    updates: dict[str, Any] = {}
    for key, value in data.items():
        if key not in known:
            log.warning("Unknown config key %r in %r - ignored", key, source)
            continue
        updates[key] = _coerce(key, value)
        log.debug("Config %s=%r (from %s)", key, updates[key], source)
    return replace(base, **updates)


def load_config(path: Path | None = None, environ: Mapping[str, str] | None = None) -> AppConfig:
    """Load configuration from defaults, file and environment."""
    environ = os.environ if environ is None else environ
    cfg = AppConfig()

    cfg_path = Path(path) if path else default_config_path()
    if cfg_path.is_file():
        log.info("Loading config file %s", cfg_path)
        try:
            with cfg_path.open("rb") as fh:
                data = tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Invalid TOML in {cfg_path}: {exc}") from exc
        cfg = _from_mapping(cfg, data, str(cfg_path))
    else:
        log.debug("No config file at %s - using defaults", cfg_path)

    env_data = {
        k[len(ENV_PREFIX):].lower(): v for k, v in environ.items() if k.startswith(ENV_PREFIX)
    }
    if env_data:
        cfg = _from_mapping(cfg, env_data, "environment")
    return cfg
