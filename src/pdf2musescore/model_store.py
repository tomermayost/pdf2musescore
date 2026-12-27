"""Verified, staged, thread-safe AI model provisioning and integrity tracking."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import hmac
import http.client
import json
import logging
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .engines.homr_engine import (
    CancelledError,
    apply_homr_model_paths,
    configure_model_cache,
    get_engine_version,
    get_rapidocr_version,
    prune_stale_version_dirs,
    sanitize_version,
)
from .fs_utils import safe_replace
from .logging_setup import refresh_rapidocr_logger_level
from .net_ssl import is_ssl_cert_error, open_https_with_fallback

log = logging.getLogger(__name__)


EXPECTED_DOWNLOAD_BYTES = 207_000_000
MODEL_DOWNLOAD_TIMEOUT_SECONDS = 60.0
MANIFEST_NAME = ".pdf2musescore-models.json"
_DOWNLOAD_CHUNK_BYTES = 262_144  # 256 KiB
_CANCEL_POLL_SLICE_SECONDS = 0.05
_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_UNSET: Any = object()

ALLOWED_MODEL_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
_LOCAL_TEST_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost"})
MODEL_MIRROR_RELEASE_BASE = "https://github.com/tomermayost/pdf2musescore/releases/download/models-v1"
HOMR_MIRROR_V2_RELEASE_BASE = "https://github.com/tomermayost/pdf2musescore/releases/download/models-v2"
_HOMR_UPSTREAM_RELEASE_BASE = "https://github.com/liebharc/homr/releases/download/onnx_checkpoints"

_MODEL_DOWNLOAD_LOCK = threading.Lock()
_PROGRESS_LISTENERS_LOCK = threading.Lock()
_ACTIVE_PROGRESS_LISTENERS: list[ModelProgressFn] = []
_FROZEN_FALLBACK_WARN_LOCK = threading.Lock()
_FROZEN_FALLBACK_WARNED: set[tuple[str, str, str]] = set()

ModelProgressFn = Callable[[int, int], None]
CancelFn = Callable[[], bool]


class ModelDownloadError(RuntimeError):
    """Raised when downloading or verifying AI model weights fails."""

    def __init__(
        self,
        message: str,
        *,
        errno_code: int | None = None,
        is_ssl_error: bool = False,
    ) -> None:
        super().__init__(message)
        self.errno_code = errno_code
        self.is_ssl_error = bool(is_ssl_error)


@dataclass(frozen=True)
class ModelAsset:
    """Pinned AI model artifact with verified byte size, SHA-256 digest, and trusted mirror URLs."""

    rel_path: str
    size_bytes: int
    sha256: str
    urls: tuple[str, ...]
    zip_member: str | None = None


@dataclass(frozen=True)
class ModelStatus:
    """Read-only availability report for the local AI model cache."""

    ready: bool
    missing: tuple[str, ...]
    homr_dir: Path
    ocr_dir: Path


_SEGNET_100_STEM = "segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f"
_ENCODER_100_STEM = "encoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497"
_DECODER_100_STEM = "decoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497"
_STAFF_REL_100_STEM = "staff_relations_pdmx2-cc40992a36690003f7ed2bebe197016f19242fa6"
_STAFF_PIECES_100_STEM = "staff_pieces_h1-165e413e0edb2d8d2486e2bface8f345e6641ec9"
_NUMBERS_100_STEM = "numbers_v1"

PINNED_HOMR_ASSETS: dict[str, tuple[ModelAsset, ...]] = {
    "1.0.0": (
        ModelAsset(
            rel_path=f"segmentation/{_SEGNET_100_STEM}.onnx",
            size_bytes=57311361,
            sha256="6ed36640db4ef5d223098b6d5efe4eda97c66b24a2c72faab8a018c749003a8d",
            urls=(
                f"{_HOMR_UPSTREAM_RELEASE_BASE}/{_SEGNET_100_STEM}.zip",
                f"{HOMR_MIRROR_V2_RELEASE_BASE}/{_SEGNET_100_STEM}.zip",
            ),
            zip_member=f"{_SEGNET_100_STEM}.onnx",
        ),
        ModelAsset(
            rel_path=f"transformer/{_ENCODER_100_STEM}.onnx",
            size_bytes=52827838,
            sha256="5d3e126bf82659119f043d02e175049fb6caee258d10722655baa2e5dbbc0101",
            urls=(
                f"{_HOMR_UPSTREAM_RELEASE_BASE}/{_ENCODER_100_STEM}.zip",
                f"{HOMR_MIRROR_V2_RELEASE_BASE}/{_ENCODER_100_STEM}.zip",
            ),
            zip_member=f"{_ENCODER_100_STEM}.onnx",
        ),
        ModelAsset(
            rel_path=f"transformer/{_DECODER_100_STEM}.onnx",
            size_bytes=47357593,
            sha256="a9ec701ded132e720807b1d0910bc6ee0677cba1c2807a4d4c82cdf5ba48c691",
            urls=(
                f"{_HOMR_UPSTREAM_RELEASE_BASE}/{_DECODER_100_STEM}.zip",
                f"{HOMR_MIRROR_V2_RELEASE_BASE}/{_DECODER_100_STEM}.zip",
            ),
            zip_member=f"{_DECODER_100_STEM}.onnx",
        ),
        ModelAsset(
            rel_path=f"staff_relations/{_STAFF_REL_100_STEM}.onnx",
            size_bytes=1573197,
            sha256="893336b40287303b335b3c9ff9c678316e6f00d95e87973fe12cd0e4d0b2a582",
            urls=(
                f"{_HOMR_UPSTREAM_RELEASE_BASE}/{_STAFF_REL_100_STEM}.zip",
                f"{HOMR_MIRROR_V2_RELEASE_BASE}/{_STAFF_REL_100_STEM}.zip",
            ),
            zip_member=f"{_STAFF_REL_100_STEM}.onnx",
        ),
        ModelAsset(
            rel_path=f"staff_relations/{_STAFF_PIECES_100_STEM}.onnx",
            size_bytes=1378747,
            sha256="24c77f647cb0f8f01480089c2f43648c7aead76e75d0ab26667445f3e2fd3f65",
            urls=(
                f"{_HOMR_UPSTREAM_RELEASE_BASE}/{_STAFF_PIECES_100_STEM}.zip",
                f"{HOMR_MIRROR_V2_RELEASE_BASE}/{_STAFF_PIECES_100_STEM}.zip",
            ),
            zip_member=f"{_STAFF_PIECES_100_STEM}.onnx",
        ),
        ModelAsset(
            rel_path=f"number_recognition/{_NUMBERS_100_STEM}.onnx",
            size_bytes=14226192,
            sha256="9631b7de3c1300f1388d1580d1ed455a9bf19bf4c65be68c16da93ee5b4f8f48",
            urls=(
                f"{_HOMR_UPSTREAM_RELEASE_BASE}/{_NUMBERS_100_STEM}.zip",
                f"{HOMR_MIRROR_V2_RELEASE_BASE}/{_NUMBERS_100_STEM}.zip",
            ),
            zip_member=f"{_NUMBERS_100_STEM}.onnx",
        ),
    ),
}

PINNED_RAPIDOCR_ASSETS: dict[str, tuple[ModelAsset, ...]] = {
    "3.10.0": (
        ModelAsset(
            rel_path="PP-OCRv6_det_small.onnx",
            size_bytes=9929594,
            sha256="090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
            urls=(f"{MODEL_MIRROR_RELEASE_BASE}/PP-OCRv6_det_small.onnx",),
        ),
        ModelAsset(
            rel_path="PP-OCRv6_rec_small.onnx",
            size_bytes=21234383,
            sha256="6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
            urls=(f"{MODEL_MIRROR_RELEASE_BASE}/PP-OCRv6_rec_small.onnx",),
        ),
        ModelAsset(
            rel_path="ch_ppocr_mobile_v2.0_cls_mobile.onnx",
            size_bytes=585532,
            sha256="e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
            urls=(f"{MODEL_MIRROR_RELEASE_BASE}/ch_ppocr_mobile_v2.0_cls_mobile.onnx",),
        ),
    ),
}


def _extract_fatal_os_errno(exc: BaseException) -> int | None:
    """Return ``ENOSPC`` or ``EACCES`` when an OSError represents disk-full or permission failure."""
    if isinstance(exc, PermissionError):
        return exc.errno if exc.errno is not None else errno.EACCES
    if isinstance(exc, OSError):
        winerr = getattr(exc, "winerror", None)
        if exc.errno == errno.ENOSPC or winerr == 112:
            return errno.ENOSPC
        if exc.errno in (errno.EACCES, errno.EPERM):
            return errno.EACCES
    return None


def validate_model_url(
    url: str,
    *,
    allowed_hosts: frozenset[str] = ALLOWED_MODEL_DOWNLOAD_HOSTS,
    allow_local_http: bool = False,
) -> str:
    """Validate that ``url`` uses HTTPS on an allowlisted host (or local HTTP in test mode)."""
    parts = urllib.parse.urlsplit(url)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if scheme == "https":
        if host not in allowed_hosts:
            raise ModelDownloadError(f"Untrusted model download host: {host or '<empty>'}")
        return url
    if scheme == "http" and allow_local_http and host in _LOCAL_TEST_HOSTS:
        return url
    raise ModelDownloadError(f"Untrusted model download URL scheme or host: {url}")


class _TrustedModelRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce host allowlist and forbid HTTPS-to-HTTP downgrades on every redirect hop."""

    def __init__(
        self,
        *,
        allowed_hosts: frozenset[str] = ALLOWED_MODEL_DOWNLOAD_HOSTS,
        allow_local_http: bool = False,
    ) -> None:
        super().__init__()
        self._allowed_hosts = allowed_hosts
        self._allow_local_http = allow_local_http

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        orig_scheme = urllib.parse.urlsplit(req.full_url).scheme.lower()
        new_scheme = urllib.parse.urlsplit(resolved).scheme.lower()
        if orig_scheme == "https" and new_scheme != "https":
            raise ModelDownloadError(f"Refusing HTTPS-to-HTTP redirect for model download: {resolved}")
        validate_model_url(
            resolved,
            allowed_hosts=self._allowed_hosts,
            allow_local_http=self._allow_local_http,
        )
        log.debug("Following trusted model redirect (%s): %s -> %s", code, req.full_url, resolved)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _resolve_asset_urls(
    asset: ModelAsset,
    *,
    environ: Mapping[str, str] | None = None,
    allowed_hosts: frozenset[str] = ALLOWED_MODEL_DOWNLOAD_HOSTS,
) -> tuple[tuple[str, ...], bool]:
    """Return ``(urls, is_local_http)`` honoring optional ``PDF2MSCZ_MODEL_MIRROR_BASE_URL``."""
    env = os.environ if environ is None else environ
    override = (env.get("PDF2MSCZ_MODEL_MIRROR_BASE_URL") or "").strip()
    if not override:
        return asset.urls, False
    validate_model_url(override, allowed_hosts=allowed_hosts, allow_local_http=True)
    is_local_http = urllib.parse.urlsplit(override).scheme.lower() == "http"
    fname = Path(urllib.parse.urlsplit(asset.urls[0]).path).name
    rewritten = (f"{override.rstrip('/')}/{fname}",)
    log.debug("Using PDF2MSCZ_MODEL_MIRROR_BASE_URL override for %s -> %s", asset.rel_path, rewritten[0])
    return rewritten, is_local_http


def sha256_file(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of ``path`` in 256 KiB streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(_DOWNLOAD_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file_cancellable(src: Path, dst: Path, is_cancelled: CancelFn) -> None:
    """Copy ``src`` to ``dst`` in 256 KiB chunks, aborting promptly on cancellation."""
    with src.open("rb") as in_fh, dst.open("wb") as out_fh:
        while True:
            if is_cancelled():
                raise CancelledError("Model download aborted by user.")
            chunk = in_fh.read(_DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            out_fh.write(chunk)


def _cancellable_sleep(seconds: float, is_cancelled: CancelFn) -> None:
    """Sleep up to ``seconds`` in 50 ms slices, raising ``CancelledError`` immediately on abort."""
    deadline = time.monotonic() + max(0.0, float(seconds))
    while True:
        if is_cancelled():
            raise CancelledError("Model download aborted by user.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(_CANCEL_POLL_SLICE_SECONDS, remaining))


def _validate_zip_member_name(member: str) -> str:
    """Ensure ``member`` is a safe relative archive member with no path traversal."""
    norm = member.replace("\\", "/")
    parts = Path(norm).parts
    if not norm or norm.startswith("/") or ".." in parts or (len(parts) > 0 and ":" in parts[0]):
        raise ModelDownloadError(f"Unsafe zip member path: {member!r}")
    return norm


def _extract_verified_zip_member(
    zip_path: Path,
    member_name: str,
    dest_part: Path,
    is_cancelled: CancelFn,
) -> tuple[int, str]:
    """Extract only ``member_name`` from ``zip_path`` into ``dest_part``, returning ``(size, sha256)``."""
    safe_member = _validate_zip_member_name(member_name)
    digest = hashlib.sha256()
    actual_size = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        try:
            info = zf.getinfo(safe_member)
        except KeyError as exc:
            raise ModelDownloadError(f"Expected zip member {safe_member!r} not found in archive") from exc
        if info.is_dir():
            raise ModelDownloadError(f"Expected zip member {safe_member!r} is a directory")
        with zf.open(info, "r") as src, dest_part.open("wb") as dst:
            while True:
                if is_cancelled():
                    raise CancelledError("Model download aborted by user.")
                chunk = src.read(_DOWNLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                dst.write(chunk)
                digest.update(chunk)
                actual_size += len(chunk)
    return actual_size, digest.hexdigest()


def download_and_verify_asset(
    asset: ModelAsset,
    staging_dir: Path,
    *,
    progress_chunk: Callable[[int], None] | None = None,
    is_cancelled: CancelFn = lambda: False,
    opener: Callable[..., Any] | None = None,
    timeout: float = MODEL_DOWNLOAD_TIMEOUT_SECONDS,
    max_attempts: int = 3,
    retry_backoff: float = 0.5,
    allowed_hosts: frozenset[str] = ALLOWED_MODEL_DOWNLOAD_HOSTS,
    allow_local_http: bool = False,
) -> Path:
    """Download ``asset`` into ``staging_dir`` via trusted HTTPS mirrors and verify size + SHA-256."""
    if is_cancelled():
        raise CancelledError("Model download aborted by user.")

    staging_root = Path(staging_dir)
    final_staged = staging_root / asset.rel_path
    try:
        final_staged.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        fatal = _extract_fatal_os_errno(exc)
        raise ModelDownloadError(f"Failed to prepare staging directory for {asset.rel_path}: {exc}", errno_code=fatal) from exc

    urls, env_local_http = _resolve_asset_urls(asset, allowed_hosts=allowed_hosts)
    effective_local_http = bool(allow_local_http or env_local_http)

    if opener is None:
        redirect_handler = _TrustedModelRedirectHandler(
            allowed_hosts=allowed_hosts,
            allow_local_http=effective_local_http,
        )

        def open_fn(req_obj: urllib.request.Request, *, timeout: float = timeout) -> Any:
            return open_https_with_fallback(
                req_obj,
                timeout=timeout,
                handlers=(redirect_handler,),
            )
    else:
        open_fn = opener

    attempts_per_url = max(1, int(max_attempts))
    reported_for_asset = 0
    last_exc: BaseException | None = None
    last_err = "no download URLs configured"

    for url in urls:
        try:
            validate_model_url(
                url,
                allowed_hosts=allowed_hosts,
                allow_local_http=effective_local_http,
            )
        except ModelDownloadError as exc:
            last_exc = exc
            last_err = str(exc)
            log.warning("Skipping untrusted model URL for %s: %s", asset.rel_path, exc)
            continue

        for attempt in range(1, attempts_per_url + 1):
            if is_cancelled():
                raise CancelledError("Model download aborted by user.")

            part_path = final_staged.with_name(
                final_staged.name + (".zip.part" if asset.zip_member else ".part")
            )
            extract_part = final_staged.with_name(final_staged.name + ".part")
            attempt_bytes = 0
            try:
                log.debug(
                    "Downloading %s (attempt %d/%d) from %s",
                    asset.rel_path,
                    attempt,
                    attempts_per_url,
                    url,
                )
                req = urllib.request.Request(url, headers={"User-Agent": "pdf2musescore"})
                digest = hashlib.sha256()
                with open_fn(req, timeout=timeout) as resp:
                    raw_cl = resp.headers.get("Content-Length") if getattr(resp, "headers", None) is not None else None
                    expected_content_len: int | None = None
                    if raw_cl is not None:
                        try:
                            expected_content_len = int(raw_cl)
                        except (TypeError, ValueError):
                            expected_content_len = None

                    with part_path.open("wb") as out_fh:
                        while True:
                            if is_cancelled():
                                raise CancelledError("Model download aborted by user.")
                            chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                            if not chunk:
                                break
                            out_fh.write(chunk)
                            if not asset.zip_member:
                                digest.update(chunk)
                            attempt_bytes += len(chunk)
                            if progress_chunk is not None and attempt_bytes > reported_for_asset:
                                delta = attempt_bytes - reported_for_asset
                                reported_for_asset = attempt_bytes
                                try:
                                    progress_chunk(delta)
                                except Exception:
                                    log.debug("progress_chunk callback failed", exc_info=True)

                if expected_content_len is not None and attempt_bytes < expected_content_len:
                    raise http.client.IncompleteRead(b"", expected_content_len - attempt_bytes)

                if asset.zip_member:
                    actual_size, actual_sha256 = _extract_verified_zip_member(
                        part_path,
                        asset.zip_member,
                        extract_part,
                        is_cancelled,
                    )
                    part_path.unlink(missing_ok=True)
                    verified_part = extract_part
                else:
                    actual_size = attempt_bytes
                    actual_sha256 = digest.hexdigest()
                    verified_part = part_path

                if actual_size != asset.size_bytes or not hmac.compare_digest(actual_sha256, asset.sha256):
                    verified_part.unlink(missing_ok=True)
                    raise ModelDownloadError(
                        f"Integrity check failed for {asset.rel_path}: "
                        f"expected size={asset.size_bytes} sha256={asset.sha256[:12]}..., "
                        f"got size={actual_size} sha256={actual_sha256[:12]}..."
                    )

                safe_replace(verified_part, final_staged)
                log.info(
                    "Downloaded and verified %s (%d bytes, sha256=%s...)",
                    asset.rel_path,
                    actual_size,
                    actual_sha256[:12],
                )
                return final_staged

            except CancelledError:
                part_path.unlink(missing_ok=True)
                if extract_part != part_path:
                    extract_part.unlink(missing_ok=True)
                raise
            except ModelDownloadError as exc:
                part_path.unlink(missing_ok=True)
                if extract_part != part_path:
                    extract_part.unlink(missing_ok=True)
                if exc.errno_code is not None or exc.is_ssl_error:
                    raise
                last_exc = exc
                last_err = str(exc)
                log.warning("Model download from %s failed (%s); failing over to next mirror", url, exc)
                break
            except urllib.error.HTTPError as exc:
                part_path.unlink(missing_ok=True)
                if extract_part != part_path:
                    extract_part.unlink(missing_ok=True)
                last_exc = exc
                last_err = f"HTTP {exc.code}: {exc.reason}"
                if exc.code in _RETRYABLE_HTTP_CODES and attempt < attempts_per_url:
                    delay = float(retry_backoff) * (2 ** (attempt - 1))
                    log.warning(
                        "Transient HTTP %s downloading %s from %s (attempt %d/%d); retrying in %.2fs",
                        exc.code,
                        asset.rel_path,
                        url,
                        attempt,
                        attempts_per_url,
                        delay,
                    )
                    _cancellable_sleep(delay, is_cancelled)
                    continue
                if exc.code not in _RETRYABLE_HTTP_CODES:
                    log.warning(
                        "Non-retryable HTTP %s downloading %s from %s; failing over to next mirror",
                        exc.code,
                        asset.rel_path,
                        url,
                    )
                break
            except OSError as exc:
                part_path.unlink(missing_ok=True)
                if extract_part != part_path:
                    extract_part.unlink(missing_ok=True)
                fatal = _extract_fatal_os_errno(exc)
                if fatal is not None:
                    raise ModelDownloadError(
                        f"Failed to write {asset.rel_path}: {exc}",
                        errno_code=fatal,
                    ) from exc
                if is_ssl_cert_error(exc):
                    log.warning("SSL certificate verification failed downloading %s from %s: %s", asset.rel_path, url, exc)
                    raise ModelDownloadError(
                        f"SSL certificate verification failed for {asset.rel_path}: {exc}",
                        is_ssl_error=True,
                    ) from exc
                last_exc = exc
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < attempts_per_url:
                    delay = float(retry_backoff) * (2 ** (attempt - 1))
                    log.warning(
                        "Transient error downloading %s from %s (attempt %d/%d): %s; retrying in %.2fs",
                        asset.rel_path,
                        url,
                        attempt,
                        attempts_per_url,
                        exc,
                        delay,
                    )
                    _cancellable_sleep(delay, is_cancelled)
                    continue
                log.warning("Exhausted retries downloading %s from %s: %s", asset.rel_path, url, exc)
            except (http.client.HTTPException, zipfile.BadZipFile) as exc:
                part_path.unlink(missing_ok=True)
                if extract_part != part_path:
                    extract_part.unlink(missing_ok=True)
                last_exc = exc
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < attempts_per_url:
                    delay = float(retry_backoff) * (2 ** (attempt - 1))
                    log.warning(
                        "Transient transfer error downloading %s from %s (attempt %d/%d): %s; retrying in %.2fs",
                        asset.rel_path,
                        url,
                        attempt,
                        attempts_per_url,
                        exc,
                        delay,
                    )
                    _cancellable_sleep(delay, is_cancelled)
                    continue
                log.warning("Exhausted retries downloading %s from %s: %s", asset.rel_path, url, exc)

    raise ModelDownloadError(f"Failed to download {asset.rel_path}: {last_err}") from last_exc


def get_bundled_models_dir(*, environ: Mapping[str, str] | None = None) -> Path | None:
    """Return the read-only bundled models directory if present, or ``None``."""
    env = os.environ if environ is None else environ
    if "PDF2MSCZ_BUNDLED_MODELS_DIR" in env:
        val = (env.get("PDF2MSCZ_BUNDLED_MODELS_DIR") or "").strip()
        if not val or val.lower() in {"none", "0", "false"}:
            return None
        return Path(val)
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "bundled_models"
    return None


def _is_pinned_dir_ready(engine_dir: Path, assets: tuple[ModelAsset, ...] | None) -> bool:
    """Return True if ``engine_dir`` contains every pinned asset matching its exact byte size."""
    if not assets or not engine_dir.is_dir():
        return False
    for asset in assets:
        target = engine_dir / asset.rel_path
        try:
            if not target.is_file() or target.stat().st_size != asset.size_bytes:
                return False
        except OSError:
            return False
    return True


def resolve_bundled_engine_dir(
    engine: str,
    version: str,
    *,
    bundled_models_dir: Any = _UNSET,
) -> Path | None:
    """Return the read-only Tier 1 bundled directory for ``engine``/``version`` if complete."""
    if bundled_models_dir is _UNSET:
        root = get_bundled_models_dir()
    elif bundled_models_dir is None:
        root = None
    else:
        root = Path(bundled_models_dir)
    if root is None:
        return None
    safe_ver = sanitize_version(version)
    assets = PINNED_HOMR_ASSETS.get(safe_ver) if engine == "homr" else PINNED_RAPIDOCR_ASSETS.get(safe_ver)
    cand = root / engine / safe_ver
    if _is_pinned_dir_ready(cand, assets):
        log.debug("Resolved read-only bundled %s %s models at %s", engine, safe_ver, cand)
        return cand
    return None


def clear_frozen_version_warning_cache() -> None:
    """Reset deduplicated frozen-version fallback warnings (intended for tests)."""
    with _FROZEN_FALLBACK_WARN_LOCK:
        _FROZEN_FALLBACK_WARNED.clear()


def resolve_effective_engine_version(
    engine: str,
    raw_version: str | None = None,
    *,
    frozen: bool | None = None,
) -> str:
    """Return the version directory key for ``engine``, pinning unpinned frozen builds.

    Shared by ``ModelManager``, ``configure_model_cache``, and RapidOCR resolution so
    cache directories never diverge. When a frozen build resolves an unpinned version
    (e.g., stale package metadata) and exactly one pinned version exists, logs a
    deduplicated warning and returns that pinned version.
    """
    from .config import is_frozen

    raw = raw_version if raw_version else (get_engine_version() if engine == "homr" else get_rapidocr_version())
    safe_ver = sanitize_version(raw)
    pinned_map = PINNED_HOMR_ASSETS if engine == "homr" else PINNED_RAPIDOCR_ASSETS
    effective_frozen = is_frozen() if frozen is None else bool(frozen)
    if effective_frozen and safe_ver not in pinned_map and len(pinned_map) == 1:
        pinned_ver = next(iter(pinned_map))
        warn_key = (engine, safe_ver, pinned_ver)
        emit = False
        with _FROZEN_FALLBACK_WARN_LOCK:
            if warn_key not in _FROZEN_FALLBACK_WARNED:
                _FROZEN_FALLBACK_WARNED.add(warn_key)
                emit = True
        if emit:
            log.warning(
                "Frozen build resolved unpinned %s version %r; using pinned version %r",
                engine,
                safe_ver,
                pinned_ver,
            )
        return pinned_ver
    return safe_ver


def resolve_rapidocr_dir(
    models_dir: Path | None = None,
    *,
    rapidocr_version: str | None = None,
    bundled_models_dir: Any = _UNSET,
) -> Path | None:
    """Resolve the RapidOCR model directory (Tier 1 read-only bundled first, else Tier 2 writable)."""
    safe_ver = resolve_effective_engine_version("rapidocr", rapidocr_version)
    bundled = resolve_bundled_engine_dir("rapidocr", safe_ver, bundled_models_dir=bundled_models_dir)
    if bundled is not None:
        return bundled
    if models_dir is not None:
        return Path(models_dir) / "rapidocr" / safe_ver
    return None


def create_rapidocr_reader(
    ocr_dir: Path | None = None,
    *,
    models_dir: Path | None = None,
) -> Any:
    """Create a ``RapidOCR`` reader bound exclusively to explicit local ONNX paths (no network calls)."""
    safe_ver = resolve_effective_engine_version("rapidocr")
    pinned = PINNED_RAPIDOCR_ASSETS.get(safe_ver)
    target_dir = resolve_bundled_engine_dir("rapidocr", safe_ver)
    if target_dir is None and ocr_dir is not None:
        target_dir = Path(ocr_dir)

    effective_models_dir = Path(models_dir) if models_dir is not None else None
    if target_dir is None:
        if effective_models_dir is None:
            from .config import load_config

            effective_models_dir = Path(load_config().models_dir)
        cand = effective_models_dir / "rapidocr" / safe_ver
        if pinned and _is_pinned_dir_ready(cand, pinned):
            target_dir = cand
        else:
            mgr = ModelManager(effective_models_dir)
            if mgr._ocr_missing():
                mgr.ensure()
            target_dir = mgr.ocr_dir
    elif pinned and not _is_pinned_dir_ready(target_dir, pinned) and effective_models_dir is not None:
        mgr = ModelManager(effective_models_dir)
        if mgr._ocr_missing():
            mgr.ensure()
        target_dir = mgr.ocr_dir

    from rapidocr import OCRVersion, RapidOCR

    # Keep EngineConfig.onnxruntime.*_num_threads unset so runtime_perf.py
    # remains the single process-wide ONNX Runtime threading governor.
    # Det.limit_type="max" prevents RapidOCR from upscaling thin strips to 736x11,000+ px;
    # note that RapidOCR's default Global.max_side_len=2000 also caps inputs at 2000 px prior
    # to detection, so Det.limit_side_len=2048 acts as a matching upper bound.
    params = {
        "Det.model_path": str(target_dir / "PP-OCRv6_det_small.onnx"),
        "Det.limit_type": "max",
        "Det.limit_side_len": 2048,
        "Cls.model_path": str(target_dir / "ch_ppocr_mobile_v2.0_cls_mobile.onnx"),
        "Cls.ocr_version": OCRVersion.PPOCRV4,
        "Rec.model_path": str(target_dir / "PP-OCRv6_rec_small.onnx"),
    }
    log.debug(
        "Initializing RapidOCR from explicit model paths in %s (Det.limit_type=%s, Det.limit_side_len=%d)",
        target_dir,
        params["Det.limit_type"],
        params["Det.limit_side_len"],
    )
    reader = RapidOCR(params=params)
    refresh_rapidocr_logger_level()
    return reader


def _default_required_homr_files() -> dict[str, str]:  # pragma: no cover - imports homr configs
    import homr.number_recognition as homr_num_rec
    import homr.segmentation.config as homr_seg_cfg
    import homr.staff_relations as homr_staff_rel
    import homr.transformer.configs as homr_tr_cfg

    fp = homr_tr_cfg.default_config.filepaths
    return {
        Path(homr_seg_cfg.segnet_path_onnx).name: "segmentation",
        Path(fp.encoder_path).name: "transformer",
        Path(fp.decoder_path).name: "transformer",
        Path(homr_staff_rel.model_path).name: "staff_relations",
        Path(homr_staff_rel.horizontal_model_path).name: "staff_relations",
        Path(homr_num_rec.model_path).name: "number_recognition",
    }


@contextlib.contextmanager
def patched_homr_download_timeout(
    timeout_seconds: float = MODEL_DOWNLOAD_TIMEOUT_SECONDS,
    *,
    download_utils_mod: Any = None,
) -> Iterator[None]:
    """Temporarily raise homr's 5-second socket timeout during AI model downloads."""
    if download_utils_mod is None:  # pragma: no cover - thin default import
        import homr.download_utils as _homr_download_utils

        download_utils_mod = _homr_download_utils

    req_mod = getattr(download_utils_mod, "requests", None)
    orig_get = getattr(req_mod, "get", None)
    if req_mod is None or orig_get is None:
        yield
        return

    def _get_with_timeout(*args: Any, **kwargs: Any) -> Any:
        cur = kwargs.get("timeout")
        if cur is None or (isinstance(cur, (int, float)) and cur < timeout_seconds):
            kwargs["timeout"] = timeout_seconds
        return orig_get(*args, **kwargs)

    req_mod.get = _get_with_timeout
    log.debug("Raised homr download socket timeout to %.0fs", timeout_seconds)
    try:
        yield
    finally:
        req_mod.get = orig_get


def _default_download_homr(
    seg_staging: Path,
    tr_staging: Path,
    final_models_dir: Path,
    *,
    staff_rel_staging: Path | None = None,
    num_rec_staging: Path | None = None,
) -> None:  # pragma: no cover
    import homr.main as homr_main
    import homr.number_recognition as homr_num_rec
    import homr.staff_relations as homr_staff_rel

    apply_homr_model_paths(
        seg_staging,
        tr_staging,
        staff_rel_dir=staff_rel_staging,
        num_rec_dir=num_rec_staging,
        homr_main=homr_main,
        homr_staff_rel=homr_staff_rel,
        homr_num_rec=homr_num_rec,
    )
    try:
        with patched_homr_download_timeout():
            homr_main.download_weights(segnet_use_gpu=False, transformer_use_gpu=False, coreml_encoder=False)
    finally:
        configure_model_cache(final_models_dir)


def _default_init_ocr(ocr_dir: Path) -> None:  # pragma: no cover
    reader = create_rapidocr_reader(ocr_dir)
    if getattr(reader, "use_det", True) and hasattr(reader, "_load_det_model"):
        reader._load_det_model()
    if getattr(reader, "use_cls", True) and hasattr(reader, "_load_cls_model"):
        reader._load_cls_model()
    if getattr(reader, "use_rec", True) and hasattr(reader, "_load_rec_model"):
        reader._load_rec_model()


def _read_manifest_full(ver_dir: Path) -> tuple[dict[str, int], dict[str, str]] | None:
    mpath = ver_dir / MANIFEST_NAME
    if not mpath.is_file():
        return None
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
        files = data.get("files") if isinstance(data, dict) else None
        if not isinstance(files, dict) or not files:
            return None
        parsed_files = {str(k): int(v) for k, v in files.items()}
        raw_sha = data.get("sha256")
        parsed_sha = (
            {str(k): str(v) for k, v in raw_sha.items()}
            if isinstance(raw_sha, dict)
            else {}
        )
        return parsed_files, parsed_sha
    except Exception:
        return None


def _read_manifest(ver_dir: Path) -> dict[str, int] | None:
    full = _read_manifest_full(ver_dir)
    return full[0] if full is not None else None


def _verify_manifest(
    ver_dir: Path,
    label: str,
    required_assets: Sequence[ModelAsset] | None = None,
) -> list[str]:
    manifest = _read_manifest(ver_dir)
    if manifest is None:
        return [label]
    problems: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        if item not in seen:
            seen.add(item)
            problems.append(item)

    for rel, expected_size in manifest.items():
        target = ver_dir / rel
        if not target.is_file():
            _add(f"{label}/{rel}")
            continue
        try:
            actual_size = target.stat().st_size
        except OSError:
            _add(f"{label}/{rel}")
            continue
        if expected_size <= 0 or actual_size != expected_size:
            _add(f"{label}/{rel}")

    if required_assets:
        for asset in required_assets:
            rel = asset.rel_path
            if manifest.get(rel) != asset.size_bytes:
                _add(f"{label}/{rel}")
                continue
            target = ver_dir / rel
            if not target.is_file():
                _add(f"{label}/{rel}")
                continue
            try:
                if target.stat().st_size != asset.size_bytes:
                    _add(f"{label}/{rel}")
            except OSError:
                _add(f"{label}/{rel}")

    return problems


def _write_manifest(
    ver_dir: Path,
    version: str,
    files: dict[str, int],
    *,
    sha256: dict[str, str] | None = None,
) -> None:
    ver_dir.mkdir(parents=True, exist_ok=True)
    mpath = ver_dir / MANIFEST_NAME
    tmp_path = ver_dir / f"{MANIFEST_NAME}.tmp"
    payload: dict[str, Any] = {
        "version": version,
        "created": datetime.now().isoformat(timespec="seconds"),
        "files": files,
    }
    if sha256:
        payload["sha256"] = sha256
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    safe_replace(tmp_path, mpath)


def _dir_bytes(paths: Sequence[Path]) -> int:
    total = 0
    for root in paths:
        if not root.is_dir():
            continue
        for entry in root.rglob("*"):
            if entry.is_file() and entry.name != MANIFEST_NAME and not entry.name.endswith(".tmp"):
                try:
                    total += entry.stat().st_size
                except OSError:
                    pass
    return total


def _broadcast_progress(done_bytes: int, total_bytes: int) -> None:
    """Deliver ``(done_bytes, total_bytes)`` to all active ensure() callers."""
    with _PROGRESS_LISTENERS_LOCK:
        listeners = list(_ACTIVE_PROGRESS_LISTENERS)
    for cb in listeners:
        try:
            cb(done_bytes, total_bytes)
        except Exception:
            log.debug("Model progress listener failed", exc_info=True)


def _run_with_progress(
    work: Callable[[], None],
    watch_dirs: Sequence[Path],
    base_bytes: int,
    progress: ModelProgressFn | None,
    poll_interval: float,
) -> None:
    stop = threading.Event()
    interval = max(0.005, float(poll_interval))

    def _emit(cur: int) -> None:
        total = max(EXPECTED_DOWNLOAD_BYTES, cur)
        if progress is not None:
            _broadcast_progress(cur, total)
        else:
            with _PROGRESS_LISTENERS_LOCK:
                has_listeners = bool(_ACTIVE_PROGRESS_LISTENERS)
            if has_listeners:
                _broadcast_progress(cur, total)

    def monitor() -> None:
        while not stop.wait(interval):
            cur = base_bytes + _dir_bytes(watch_dirs)
            _emit(cur)

    t = threading.Thread(target=monitor, daemon=True, name="model-progress")
    t.start()
    try:
        work()
    finally:
        stop.set()
        t.join(timeout=2.0)

    cur = base_bytes + _dir_bytes(watch_dirs)
    _emit(cur)


class ModelManager:
    """Manages version-scoped downloading, staging, and verification of homr & RapidOCR weights."""

    def __init__(
        self,
        models_dir: Path,
        *,
        homr_version: str | None = None,
        ocr_version: str | None = None,
        required_homr_files: Callable[[], dict[str, str]] | None = None,
        download_homr: Callable[[Path, Path], None] | None = None,
        init_ocr: Callable[[Path], None] | None = None,
        poll_interval: float = 0.5,
        bundled_models_dir: Any = _UNSET,
    ) -> None:
        self.models_dir = Path(models_dir)
        self._has_custom_homr = download_homr is not None or required_homr_files is not None
        self._has_custom_ocr = init_ocr is not None
        self.homr_version = (
            sanitize_version(homr_version or get_engine_version())
            if self._has_custom_homr
            else resolve_effective_engine_version("homr", homr_version)
        )
        self.ocr_version = (
            sanitize_version(ocr_version or get_rapidocr_version())
            if self._has_custom_ocr
            else resolve_effective_engine_version("rapidocr", ocr_version)
        )
        self._bundled_models_dir = bundled_models_dir
        self._bundled_homr_dir = resolve_bundled_engine_dir(
            "homr", self.homr_version, bundled_models_dir=bundled_models_dir
        )
        self._bundled_ocr_dir = resolve_bundled_engine_dir(
            "rapidocr", self.ocr_version, bundled_models_dir=bundled_models_dir
        )
        self._homr_is_bundled = self._bundled_homr_dir is not None
        self._ocr_is_bundled = self._bundled_ocr_dir is not None

        self.homr_dir = (
            self._bundled_homr_dir
            if self._bundled_homr_dir is not None
            else self.models_dir / "homr" / self.homr_version
        )
        self.ocr_dir = (
            self._bundled_ocr_dir
            if self._bundled_ocr_dir is not None
            else self.models_dir / "rapidocr" / self.ocr_version
        )
        self._required_homr_files = required_homr_files or _default_required_homr_files
        self._download_homr = download_homr or (
            lambda seg, tr: _default_download_homr(
                seg,
                tr,
                self.models_dir,
                staff_rel_staging=seg.parent / "staff_relations",
                num_rec_staging=seg.parent / "number_recognition",
            )
        )
        self._init_ocr = init_ocr or _default_init_ocr
        self._poll_interval = float(poll_interval)

    @staticmethod
    def is_downloading() -> bool:
        """Return True if another thread currently holds the model download lock."""
        return _MODEL_DOWNLOAD_LOCK.locked()

    def _homr_missing(self) -> list[str]:
        if self._homr_is_bundled and _is_pinned_dir_ready(
            self.homr_dir, PINNED_HOMR_ASSETS.get(self.homr_version)
        ):
            return []
        required = None if self._has_custom_homr else PINNED_HOMR_ASSETS.get(self.homr_version)
        return _verify_manifest(self.homr_dir, "homr", required_assets=required)

    def _ocr_missing(self) -> list[str]:
        if self._ocr_is_bundled and _is_pinned_dir_ready(
            self.ocr_dir, PINNED_RAPIDOCR_ASSETS.get(self.ocr_version)
        ):
            return []
        required = None if self._has_custom_ocr else PINNED_RAPIDOCR_ASSETS.get(self.ocr_version)
        return _verify_manifest(self.ocr_dir, "rapidocr", required_assets=required)

    def status(self) -> ModelStatus:
        """Fast local manifest check (no network, no heavy AI library imports, zero writes on bundled dirs)."""
        missing = self._homr_missing() + self._ocr_missing()
        return ModelStatus(
            ready=len(missing) == 0,
            missing=tuple(missing),
            homr_dir=self.homr_dir,
            ocr_dir=self.ocr_dir,
        )

    def _try_reuse_from_sibling(
        self,
        *,
        engine: str,
        ver_dir: Path,
        asset: ModelAsset,
        staging_root: Path,
        is_cancelled: CancelFn,
    ) -> tuple[Path, str] | None:
        """Stage a SHA-256-verified copy of ``asset`` from a sibling version cache, if present."""
        engine_root = self.models_dir / engine
        if not engine_root.is_dir():
            return None
        ver_resolved = ver_dir.resolve()
        for cand_dir in sorted(engine_root.iterdir()):
            if not cand_dir.is_dir() or cand_dir.name.startswith("."):
                continue
            try:
                if cand_dir.resolve() == ver_resolved:
                    continue
            except OSError:
                continue
            cand_file = cand_dir / asset.rel_path
            try:
                if not cand_file.is_file() or cand_file.stat().st_size != asset.size_bytes:
                    continue
                if not hmac.compare_digest(sha256_file(cand_file), asset.sha256):
                    continue
            except OSError:
                continue
            if is_cancelled():
                raise CancelledError("Model download aborted by user.")
            staged = staging_root / asset.rel_path
            try:
                staged.parent.mkdir(parents=True, exist_ok=True)
                _copy_file_cancellable(cand_file, staged, is_cancelled)
                # Re-verify the staged copy to guard against TOCTOU changes during copy.
                if staged.stat().st_size != asset.size_bytes or not hmac.compare_digest(
                    sha256_file(staged), asset.sha256
                ):
                    log.warning(
                        "Staged copy of %s from prior version cache %s failed verification; falling back to download",
                        asset.rel_path,
                        cand_dir.name,
                    )
                    staged.unlink(missing_ok=True)
                    continue
            except CancelledError:
                staged.unlink(missing_ok=True)
                raise
            except OSError as exc:
                staged.unlink(missing_ok=True)
                fatal = _extract_fatal_os_errno(exc)
                if fatal == errno.ENOSPC:
                    raise ModelDownloadError(
                        f"Failed to stage {asset.rel_path} from prior version cache: {exc}",
                        errno_code=fatal,
                    ) from exc
                log.warning(
                    "Failed copying %s from prior version cache %s (%s); falling back to download",
                    asset.rel_path,
                    cand_dir.name,
                    exc,
                )
                continue
            return staged, cand_dir.name
        return None

    def _ensure_pinned_assets(
        self,
        *,
        engine: str,
        version: str,
        ver_dir: Path,
        assets: tuple[ModelAsset, ...],
        base_bytes: int,
        total_expected: int,
        is_cancelled: CancelFn,
        post_verify: Callable[[Path], None] | None = None,
    ) -> dict[str, int]:
        existing_sizes: dict[str, int] = {}
        existing_sha: dict[str, str] = {}
        to_download: list[ModelAsset] = []

        for asset in assets:
            final_file = ver_dir / asset.rel_path
            if final_file.is_file():
                try:
                    sz = final_file.stat().st_size
                except OSError:
                    sz = -1
                if sz == asset.size_bytes and hmac.compare_digest(sha256_file(final_file), asset.sha256):
                    existing_sizes[asset.rel_path] = sz
                    existing_sha[asset.rel_path] = asset.sha256
                    continue
            to_download.append(asset)

        staging_root = ver_dir / ".staging"
        if not to_download:
            shutil.rmtree(staging_root, ignore_errors=True)
            log.info(
                "Adopting verified %s %s model files (%d file(s)) in %s",
                engine,
                version,
                len(existing_sizes),
                ver_dir,
            )
            if post_verify is not None:
                post_verify(ver_dir)
            _write_manifest(ver_dir, version, existing_sizes, sha256=existing_sha)
            prune_stale_version_dirs(self.models_dir / engine, version)
            return existing_sizes

        log.info(
            "Missing or invalid %s %s model file(s): %s",
            engine,
            version,
            [a.rel_path for a in to_download],
        )
        shutil.rmtree(staging_root, ignore_errors=True)
        staging_root.mkdir(parents=True, exist_ok=True)

        downloaded_so_far = base_bytes + sum(existing_sizes.values())
        started = time.monotonic()
        try:
            def _on_chunk(nbytes: int) -> None:
                nonlocal downloaded_so_far
                downloaded_so_far += nbytes
                _broadcast_progress(downloaded_so_far, max(total_expected, downloaded_so_far))

            for asset in to_download:
                if is_cancelled():
                    raise CancelledError("Model download aborted by user.")
                reused = self._try_reuse_from_sibling(
                    engine=engine,
                    ver_dir=ver_dir,
                    asset=asset,
                    staging_root=staging_root,
                    is_cancelled=is_cancelled,
                )
                if reused is not None:
                    staged, source_version = reused
                else:
                    source_version = ""
                    staged = download_and_verify_asset(
                        asset,
                        staging_root,
                        progress_chunk=_on_chunk,
                        is_cancelled=is_cancelled,
                    )
                final = ver_dir / asset.rel_path
                final.parent.mkdir(parents=True, exist_ok=True)
                safe_replace(staged, final)
                existing_sizes[asset.rel_path] = asset.size_bytes
                existing_sha[asset.rel_path] = asset.sha256
                if reused is not None:
                    _on_chunk(asset.size_bytes)
                    log.info(
                        "Reused verified %s model from prior version cache (%s -> %s)",
                        asset.rel_path,
                        source_version,
                        version,
                    )

            if is_cancelled():
                raise CancelledError("Model download aborted by user.")

            if post_verify is not None:
                post_verify(ver_dir)

            _write_manifest(ver_dir, version, existing_sizes, sha256=existing_sha)
            prune_stale_version_dirs(self.models_dir / engine, version)
            log.info(
                "Provisioned %s %s models in %.2fs (%d bytes -> %s)",
                engine,
                version,
                time.monotonic() - started,
                sum(existing_sizes.values()),
                ver_dir,
            )
            return existing_sizes
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)

    def _ensure_homr(
        self,
        progress: ModelProgressFn | None,
        is_cancelled: CancelFn,
        *,
        allow_adopt: bool = True,
        bad_files: Sequence[str] = (),
        total_expected: int = EXPECTED_DOWNLOAD_BYTES,
    ) -> dict[str, int]:
        pinned = PINNED_HOMR_ASSETS.get(self.homr_version)
        if not self._has_custom_homr and pinned is not None:
            return self._ensure_pinned_assets(
                engine="homr",
                version=self.homr_version,
                ver_dir=self.homr_dir,
                assets=pinned,
                base_bytes=0,
                total_expected=total_expected,
                is_cancelled=is_cancelled,
            )

        req = self._required_homr_files()
        bad_set = set(bad_files)
        force_all = "homr" in bad_set
        existing: dict[str, int] = {}
        missing_files: list[str] = []
        for fname, subdir in req.items():
            rel = f"{subdir}/{fname}"
            final_file = self.homr_dir / subdir / fname
            is_bad = not allow_adopt and (force_all or f"homr/{rel}" in bad_set)
            if not is_bad and final_file.is_file() and final_file.stat().st_size > 0:
                existing[rel] = final_file.stat().st_size
            else:
                missing_files.append(rel)

        if allow_adopt and not missing_files:
            log.info(
                "Adopting existing homr %s model files (%d file(s)) in %s",
                self.homr_version,
                len(existing),
                self.homr_dir,
            )
            _write_manifest(self.homr_dir, self.homr_version, existing)
            return existing

        log.info("Missing or invalid homr %s model file(s): %s", self.homr_version, missing_files)
        staging_root = self.homr_dir / ".staging"
        shutil.rmtree(staging_root, ignore_errors=True)
        seg_staging = staging_root / "segmentation"
        tr_staging = staging_root / "transformer"
        subdirs = {"segmentation", "transformer"} | set(req.values())
        for subdir in sorted(subdirs):
            (staging_root / subdir).mkdir(parents=True, exist_ok=True)

        started = time.monotonic()
        try:
            _run_with_progress(
                lambda: self._download_homr(seg_staging, tr_staging),
                [staging_root],
                0,
                progress,
                self._poll_interval,
            )
            if is_cancelled():
                raise CancelledError("Model download aborted by user.")

            manifest_files: dict[str, int] = {}
            for fname, subdir in req.items():
                rel = f"{subdir}/{fname}"
                staged = staging_root / subdir / fname
                final = self.homr_dir / subdir / fname
                must_replace = not allow_adopt and (force_all or f"homr/{rel}" in bad_set)
                if staged.is_file() and staged.stat().st_size > 0:
                    final.parent.mkdir(parents=True, exist_ok=True)
                    safe_replace(staged, final)
                elif must_replace or not (final.is_file() and final.stat().st_size > 0):
                    raise ModelDownloadError(f"Expected homr model file missing after download: {rel}")
                manifest_files[rel] = final.stat().st_size

            _write_manifest(self.homr_dir, self.homr_version, manifest_files)
            prune_stale_version_dirs(self.models_dir / "homr", self.homr_version)
            log.info(
                "Provisioned homr %s models in %.2fs (%d bytes -> %s)",
                self.homr_version,
                time.monotonic() - started,
                sum(manifest_files.values()),
                self.homr_dir,
            )
            return manifest_files
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)

    def _ensure_ocr(
        self,
        base_bytes: int,
        progress: ModelProgressFn | None,
        is_cancelled: CancelFn,
        *,
        allow_adopt: bool = True,
        bad_files: Sequence[str] = (),
        total_expected: int = EXPECTED_DOWNLOAD_BYTES,
    ) -> dict[str, int]:
        pinned = PINNED_RAPIDOCR_ASSETS.get(self.ocr_version)
        if not self._has_custom_ocr and pinned is not None:
            return self._ensure_pinned_assets(
                engine="rapidocr",
                version=self.ocr_version,
                ver_dir=self.ocr_dir,
                assets=pinned,
                base_bytes=base_bytes,
                total_expected=total_expected,
                is_cancelled=is_cancelled,
                post_verify=lambda d: _default_init_ocr(d),
            )

        self.ocr_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        _run_with_progress(
            lambda: self._init_ocr(self.ocr_dir),
            [self.ocr_dir],
            base_bytes,
            progress,
            self._poll_interval,
        )
        if is_cancelled():
            raise CancelledError("Model download aborted by user.")

        ocr_files: dict[str, int] = {}
        for entry in sorted(self.ocr_dir.rglob("*")):
            if entry.is_file() and entry.name != MANIFEST_NAME and not entry.name.endswith(".tmp"):
                rel = entry.relative_to(self.ocr_dir).as_posix()
                sz = entry.stat().st_size
                if sz > 0:
                    ocr_files[rel] = sz

        if not ocr_files:
            raise ModelDownloadError(f"RapidOCR produced no model files in {self.ocr_dir}")

        _write_manifest(self.ocr_dir, self.ocr_version, ocr_files)
        prune_stale_version_dirs(self.models_dir / "rapidocr", self.ocr_version)
        log.info(
            "Provisioned rapidocr %s models in %.2fs (%d bytes -> %s)",
            self.ocr_version,
            time.monotonic() - started,
            sum(ocr_files.values()),
            self.ocr_dir,
        )
        return ocr_files

    def _expected_download_bytes(self) -> int:
        total = 0
        if not self._homr_is_bundled:
            homr_assets = PINNED_HOMR_ASSETS.get(self.homr_version)
            total += sum(a.size_bytes for a in homr_assets) if homr_assets else 175_000_000
        if not self._ocr_is_bundled:
            ocr_assets = PINNED_RAPIDOCR_ASSETS.get(self.ocr_version)
            total += sum(a.size_bytes for a in ocr_assets) if ocr_assets else 32_000_000
        return total or EXPECTED_DOWNLOAD_BYTES

    def ensure(
        self,
        progress: ModelProgressFn | None = None,
        is_cancelled: CancelFn = lambda: False,
    ) -> ModelStatus:
        """Download and verify any missing or incomplete AI models under a thread lock."""
        if progress is not None:
            with _PROGRESS_LISTENERS_LOCK:
                _ACTIVE_PROGRESS_LISTENERS.append(progress)

        acquired = False
        try:
            while not acquired:
                if is_cancelled():
                    raise CancelledError("Model download aborted by user.")
                acquired = _MODEL_DOWNLOAD_LOCK.acquire(timeout=_CANCEL_POLL_SLICE_SECONDS)

            st = self.status()
            if st.ready:
                log.debug("AI models already verified (%s, %s)", st.homr_dir, st.ocr_dir)
                return st

            if is_cancelled():
                raise CancelledError("Model download aborted by user.")

            log.info("Ensuring AI models (missing=%s, dir=%s)", list(st.missing), self.models_dir)
            total_expected = self._expected_download_bytes()
            try:
                homr_problem = self._homr_missing()
                if homr_problem:
                    had_homr_manifest = (self.homr_dir / MANIFEST_NAME).is_file()
                    had_homr_sha = bool((_read_manifest_full(self.homr_dir) or ({}, {}))[1])
                    (self.homr_dir / MANIFEST_NAME).unlink(missing_ok=True)
                    homr_files = self._ensure_homr(
                        progress,
                        is_cancelled,
                        allow_adopt=(not had_homr_manifest) or (not had_homr_sha and not self._has_custom_homr),
                        bad_files=homr_problem,
                        total_expected=total_expected,
                    )
                elif self._homr_is_bundled:
                    homr_files = {}
                else:
                    homr_files = _read_manifest(self.homr_dir) or {}
                homr_bytes = sum(homr_files.values())

                if is_cancelled():
                    raise CancelledError("Model download aborted by user.")

                ocr_problem = self._ocr_missing()
                if ocr_problem:
                    had_ocr_manifest = (self.ocr_dir / MANIFEST_NAME).is_file()
                    had_ocr_sha = bool((_read_manifest_full(self.ocr_dir) or ({}, {}))[1])
                    (self.ocr_dir / MANIFEST_NAME).unlink(missing_ok=True)
                    ocr_files = self._ensure_ocr(
                        homr_bytes,
                        progress,
                        is_cancelled,
                        allow_adopt=(not had_ocr_manifest) or (not had_ocr_sha and not self._has_custom_ocr),
                        bad_files=ocr_problem,
                        total_expected=total_expected,
                    )
                elif self._ocr_is_bundled:
                    ocr_files = {}
                else:
                    ocr_files = _read_manifest(self.ocr_dir) or {}
                total_bytes = homr_bytes + sum(ocr_files.values())

                _broadcast_progress(total_bytes, max(total_bytes, total_expected))
                return self.status()
            except CancelledError:
                raise
            except ModelDownloadError as exc:
                log.error(
                    "AI model download failed: %s: %s",
                    type(exc).__name__,
                    exc,
                    exc_info=log.isEnabledFor(logging.DEBUG),
                )
                raise
            except Exception as exc:
                fatal_errno = _extract_fatal_os_errno(exc)
                log.error(
                    "AI model download failed: %s: %s",
                    type(exc).__name__,
                    exc,
                    exc_info=log.isEnabledFor(logging.DEBUG),
                )
                raise ModelDownloadError(f"{type(exc).__name__}: {exc}", errno_code=fatal_errno) from exc
        finally:
            if progress is not None:
                with _PROGRESS_LISTENERS_LOCK:
                    try:
                        _ACTIVE_PROGRESS_LISTENERS.remove(progress)
                    except ValueError:
                        pass
            if acquired:
                _MODEL_DOWNLOAD_LOCK.release()
