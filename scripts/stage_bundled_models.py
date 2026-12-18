"""Stage and SHA-256-verify RapidOCR ONNX models for read-only bundling in installers/MSIX."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib.metadata
import logging
import os
import shutil
import ssl
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RAPIDOCR_VERSION = "3.10.0"
MODEL_MIRROR_RELEASE_BASE = "https://github.com/tomermayost/pdf2musescore/releases/download/models-v1"
ALLOWED_MODEL_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
DOWNLOAD_TIMEOUT_SECONDS = 60.0

DEFAULT_MODEL_LICENSES_NOTICE = """# Bundled RapidOCR Model Weights License Notice

The RapidOCR ONNX weights bundled in this directory (`PP-OCRv6_det_small.onnx`,
`PP-OCRv6_rec_small.onnx`, and `ch_ppocr_mobile_v2.0_cls_mobile.onnx`) are
derived from PaddleOCR / RapidOCR and distributed under the Apache License,
Version 2.0:

  https://www.apache.org/licenses/LICENSE-2.0

Upstream projects:
- RapidOCR: https://github.com/RapidAI/RapidOCR (Apache-2.0)
- PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR (Apache-2.0)
"""


@dataclass(frozen=True)
class BundledAsset:
    """Pinned ONNX weight file with exact byte size and SHA-256 digest."""

    filename: str
    size_bytes: int
    sha256: str
    url: str


PINNED_RAPIDOCR_3_10_0: tuple[BundledAsset, ...] = (
    BundledAsset(
        filename="PP-OCRv6_det_small.onnx",
        size_bytes=9_929_594,
        sha256="090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
        url=f"{MODEL_MIRROR_RELEASE_BASE}/PP-OCRv6_det_small.onnx",
    ),
    BundledAsset(
        filename="PP-OCRv6_rec_small.onnx",
        size_bytes=21_234_383,
        sha256="6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
        url=f"{MODEL_MIRROR_RELEASE_BASE}/PP-OCRv6_rec_small.onnx",
    ),
    BundledAsset(
        filename="ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        size_bytes=585_532,
        sha256="e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
        url=f"{MODEL_MIRROR_RELEASE_BASE}/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    ),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _verify_asset(path: Path, asset: BundledAsset) -> bool:
    if not path.is_file():
        return False
    try:
        if path.stat().st_size != asset.size_bytes:
            return False
        return hmac.compare_digest(_sha256_file(path), asset.sha256.lower())
    except OSError:
        return False


def _validate_https_host(url: str, allowed_hosts: frozenset[str] = ALLOWED_MODEL_HOSTS) -> str:
    cleaned = (url or "").strip()
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise RuntimeError(f"Refusing non-HTTPS model download URL: {cleaned}")
    if parsed.hostname.lower() not in allowed_hosts:
        raise RuntimeError(f"Refusing model download from untrusted host: {parsed.hostname}")
    return cleaned


class _TrustedModelRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Ensure every redirect hop remains HTTPS on an allowlisted GitHub host."""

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
        _validate_https_host(resolved)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".stage.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _is_ssl_cert_error(exc: BaseException) -> bool:
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLCertVerificationError):
            return True
        reason = getattr(cur, "reason", None)
        if isinstance(reason, ssl.SSLCertVerificationError):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _open_verified_https(req: urllib.request.Request, timeout: float) -> Any:
    redirect_handler = _TrustedModelRedirectHandler()
    ctx: ssl.SSLContext | None = None
    try:
        import truststore

        ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.check_hostname = True
        try:
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        except (AttributeError, NotImplementedError):
            pass
    except Exception as exc:
        log.warning("truststore unavailable during model staging (%s); using OS+certifi CA store", exc)

    if ctx is not None:
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx), redirect_handler)
        try:
            return opener.open(req, timeout=timeout)
        except Exception as exc:
            if not _is_ssl_cert_error(exc):
                raise
            log.warning("Primary truststore TLS check failed (%s); retrying with OS+certifi CA store", exc)

    ctx_merged = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    ctx_merged.verify_mode = ssl.CERT_REQUIRED
    ctx_merged.check_hostname = True
    ctx_merged.minimum_version = ssl.TLSVersion.TLSv1_2
    try:
        import certifi

        cafile = Path(certifi.where())
        if cafile.is_file():
            ctx_merged.load_verify_locations(cafile=str(cafile))
    except Exception as exc:
        log.warning("Could not load certifi CA bundle during model staging: %s", exc)
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx_merged), redirect_handler)
    return opener.open(req, timeout=timeout)


def _download_asset(asset: BundledAsset, dst: Path) -> None:
    url = _validate_https_host(asset.url)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".dl.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    req = urllib.request.Request(url, headers={"User-Agent": "pdf2musescore-build/stage-models"})
    log.info("Downloading %s (%d bytes) from %s...", asset.filename, asset.size_bytes, url)
    try:
        hasher = hashlib.sha256()
        total = 0
        with _open_verified_https(req, timeout=DOWNLOAD_TIMEOUT_SECONDS) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                hasher.update(chunk)
                total += len(chunk)
        if total != asset.size_bytes:
            raise RuntimeError(
                f"Size mismatch for {asset.filename}: expected {asset.size_bytes} bytes, got {total}."
            )
        digest = hasher.hexdigest().lower()
        if not hmac.compare_digest(digest, asset.sha256.lower()):
            raise RuntimeError(
                f"SHA-256 mismatch for {asset.filename}: expected {asset.sha256}, got {digest}."
            )
        os.replace(tmp_path, dst)
        log.info("Verified %s (sha256=%s...)", asset.filename, digest[:16])
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _find_rapidocr_license_file() -> Path | None:
    try:
        dist = importlib.metadata.distribution("rapidocr")
        for rel in ("licenses/MODEL_LICENSES.md", "MODEL_LICENSES.md"):
            candidate = Path(dist.locate_file(f"rapidocr-{dist.version}.dist-info/{rel}"))
            if candidate.is_file():
                return candidate
        if hasattr(dist, "_path"):
            dist_dir = Path(dist._path)  # type: ignore[attr-defined]
            for rel in ("licenses/MODEL_LICENSES.md", "MODEL_LICENSES.md"):
                candidate = dist_dir / rel
                if candidate.is_file():
                    return candidate
    except Exception as exc:
        log.debug("Could not inspect rapidocr dist-info for MODEL_LICENSES.md: %s", exc)
    return None


def _stage_license_notice(target_dir: Path) -> None:
    dst = target_dir / "MODEL_LICENSES.md"
    src = _find_rapidocr_license_file()
    if src is not None:
        _atomic_copy(src, dst)
        log.info("Copied MODEL_LICENSES.md from installed rapidocr metadata -> %s", dst)
    else:
        fd, tmp_name = tempfile.mkstemp(prefix=".lic.", suffix=".tmp", dir=str(target_dir))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.write_text(DEFAULT_MODEL_LICENSES_NOTICE, encoding="utf-8")
            os.replace(tmp_path, dst)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        log.info("Wrote fallback Apache-2.0 MODEL_LICENSES.md -> %s", dst)


def _local_cache_dirs() -> list[Path]:
    dirs: list[Path] = [ROOT / "tmp" / "models" / "rapidocr" / RAPIDOCR_VERSION]
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        dirs.append(Path(local_app_data) / "pdf2musescore" / "models" / "rapidocr" / RAPIDOCR_VERSION)
    return dirs


def stage_bundled_rapidocr(output_root: Path = ROOT / "tmp" / "bundled_models") -> Path:
    """Ensure all pinned RapidOCR 3.10.0 ONNX weights + license notice are staged and SHA-256 verified."""
    target_dir = Path(output_root) / "rapidocr" / RAPIDOCR_VERSION
    target_dir.mkdir(parents=True, exist_ok=True)
    cache_dirs = _local_cache_dirs()

    for asset in PINNED_RAPIDOCR_3_10_0:
        dst = target_dir / asset.filename
        if _verify_asset(dst, asset):
            log.info("Bundled model already verified: %s", dst)
            continue

        copied = False
        for cache_dir in cache_dirs:
            candidate = cache_dir / asset.filename
            if _verify_asset(candidate, asset):
                log.info("Copying verified %s from local cache %s", asset.filename, cache_dir)
                _atomic_copy(candidate, dst)
                copied = True
                break
        if copied:
            continue

        _download_asset(asset, dst)

    _stage_license_notice(target_dir)
    return target_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage and SHA-256-verify bundled RapidOCR weights.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "tmp" / "bundled_models",
        help="Destination root directory (default: tmp/bundled_models)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    staged = stage_bundled_rapidocr(args.output_root)
    log.info("Staged bundled RapidOCR %s models in %s", RAPIDOCR_VERSION, staged)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
