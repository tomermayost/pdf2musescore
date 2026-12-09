"""Silent GitHub Releases update check and installer downloader."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .net_ssl import open_https_with_fallback

log = logging.getLogger(__name__)

GITHUB_LATEST_RELEASE_API = "https://api.github.com/repos/tomermayost/pdf2musescore/releases/latest"
RELEASES_FALLBACK_URL = "https://github.com/tomermayost/pdf2musescore/releases/latest"
INSTALLER_ASSET_NAME = "pdf2musescore-setup.exe"
CHECKSUMS_ASSET_NAME = "sha256sums.txt"
ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
MAX_CHECKSUMS_BYTES = 65_536


class UpdateError(RuntimeError):
    """Raised when downloading an update installer fails."""


@dataclass(frozen=True)
class UpdateInfo:
    version: str
    download_url: str
    release_url: str
    notes: str = ""
    asset_name: str = ""
    checksums_url: str = ""


def validate_download_url(
    url: str,
    *,
    allowed_hosts: Optional[frozenset[str]] = ALLOWED_DOWNLOAD_HOSTS,
) -> str:
    """Validate that ``url`` uses HTTPS and (when configured) a trusted release host."""
    cleaned = (url or "").strip()
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise UpdateError("Refusing non-HTTPS update URL.")
    host = parsed.hostname.lower()
    if allowed_hosts is not None and host not in allowed_hosts:
        raise UpdateError(f"Refusing update download from untrusted host: {parsed.hostname}")
    return cleaned


class _TrustedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect hop against HTTPS and ``allowed_hosts``."""

    def __init__(self, allowed_hosts: Optional[frozenset[str]]) -> None:
        super().__init__()
        self._allowed_hosts = allowed_hosts

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Optional[urllib.request.Request]:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validate_download_url(resolved, allowed_hosts=self._allowed_hosts)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _open_trusted_url(
    req: urllib.request.Request,
    *,
    timeout: float,
    opener: Callable[..., Any],
    allowed_hosts: Optional[frozenset[str]],
) -> Any:
    """Open ``req`` enforcing redirect-hop host validation and verified OS+certifi TLS when using default ``urlopen``."""
    if opener is urllib.request.urlopen:
        return open_https_with_fallback(
            req,
            timeout=timeout,
            handlers=(_TrustedRedirectHandler(allowed_hosts),),
        )
    return opener(req, timeout=timeout)


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse ``sha256sum`` output lines into ``{lowercase_filename: lowercase_hex_digest}``."""
    digests: dict[str, str] = {}
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$", line)
        if match:
            digest, filename = match.group(1).lower(), Path(match.group(2).strip()).name.lower()
            if filename:
                digests[filename] = digest
    return digests


def parse_version(tag: str) -> tuple[int, ...]:
    """Parse a release tag like ``'v0.3.1'`` or ``'0.3.1-beta'`` into an integer tuple."""
    cleaned = (tag or "").strip().lstrip("vV")
    nums: list[int] = []
    for seg in cleaned.split("."):
        m = re.match(r"^(\d+)", seg.strip())
        if not m:
            break
        nums.append(int(m.group(1)))
    return tuple(nums) if nums else (0,)


def is_newer_version(latest: str, current: str) -> bool:
    """Return True if ``latest`` represents a strictly newer version than ``current``."""
    a = parse_version(latest)
    b = parse_version(current)
    width = max(len(a), len(b))
    a_pad = a + (0,) * (width - len(a))
    b_pad = b + (0,) * (width - len(b))
    return a_pad > b_pad


def _is_https_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit((url or "").strip())
    return parsed.scheme.lower() == "https" and bool(parsed.hostname)


def _select_installer_asset(assets: Any, version_clean: str, release_url: str) -> tuple[str, str]:
    """Pick the best HTTPS Windows Setup .exe ``(asset_name, url)`` from GitHub Release ``assets``."""
    preferred_names = {
        f"pdf2musescore-{version_clean}-setup-x64.exe".lower(),
        INSTALLER_ASSET_NAME,
    }
    exe_assets: list[tuple[str, str, str]] = []
    for asset in assets or ():
        name = str(asset.get("name") or "").strip()
        url = str(asset.get("browser_download_url") or "").strip()
        lower = name.lower()
        if not _is_https_url(url):
            continue
        if lower in preferred_names:
            return name, url
        if lower.endswith(".exe"):
            exe_assets.append((name, lower, url))
    for name, lower, url in exe_assets:
        if "setup" in lower:
            return name, url
    if exe_assets:
        return exe_assets[0][0], exe_assets[0][2]
    return "", release_url


def _select_checksums_url(assets: Any) -> str:
    """Return the HTTPS download URL for ``SHA256SUMS.txt`` if attached to the release."""
    for asset in assets or ():
        name = str(asset.get("name") or "").strip().lower()
        url = str(asset.get("browser_download_url") or "").strip()
        if name == CHECKSUMS_ASSET_NAME and _is_https_url(url):
            return url
    return ""


def check_for_update(
    current_version: str,
    api_url: str = GITHUB_LATEST_RELEASE_API,
    timeout: float = 5.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> Optional[UpdateInfo]:
    """Check GitHub Releases silently; log warning and return ``None`` on error or when up to date."""
    req = urllib.request.Request(
        api_url,
        headers={
            "User-Agent": f"pdf2musescore/{current_version}",
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        ctx_mgr = (
            open_https_with_fallback(req, timeout=timeout)
            if opener is urllib.request.urlopen
            else opener(req, timeout=timeout)
        )
        with ctx_mgr as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        log.warning("Update check failed (continuing offline): %s", exc)
        return None

    tag = str(data.get("tag_name") or "").strip()
    if not tag or not is_newer_version(tag, current_version):
        log.debug("Update check: current v%s is up to date (latest tag=%r)", current_version, tag)
        return None

    version_clean = tag.lstrip("vV")
    release_url = str(data.get("html_url") or RELEASES_FALLBACK_URL)
    assets = data.get("assets")
    asset_name, download_url = _select_installer_asset(assets, version_clean, release_url)
    checksums_url = _select_checksums_url(assets)

    log.info("Update available: v%s (current v%s) -> %s", version_clean, current_version, download_url)
    return UpdateInfo(
        version=version_clean,
        download_url=download_url,
        release_url=release_url,
        notes=str(data.get("body") or ""),
        asset_name=asset_name,
        checksums_url=checksums_url,
    )


def _verify_installer_sha256(
    *,
    actual_hex: str,
    update: UpdateInfo,
    resolved_url: str,
    safe_ver: str,
    opener: Callable[..., Any],
    timeout: float,
    allowed_hosts: Optional[frozenset[str]],
    target_name: str,
) -> None:
    if not update.checksums_url:
        raise UpdateError("Release is missing SHA256SUMS.txt; refusing unverified installer download.")

    cs_url = validate_download_url(update.checksums_url, allowed_hosts=allowed_hosts)
    cs_req = urllib.request.Request(
        cs_url,
        headers={"User-Agent": f"pdf2musescore/{safe_ver}"},
    )
    try:
        with _open_trusted_url(
            cs_req,
            timeout=min(timeout, 15.0),
            opener=opener,
            allowed_hosts=allowed_hosts,
        ) as cs_resp:
            raw_cs = cs_resp.read(MAX_CHECKSUMS_BYTES + 1)
    except UpdateError:
        raise
    except Exception as exc:
        raise UpdateError(f"Failed to fetch SHA-256 checksums: {exc}") from exc

    if len(raw_cs) > MAX_CHECKSUMS_BYTES:
        raise UpdateError("SHA256SUMS.txt exceeded maximum allowed size.")

    sums = parse_sha256sums(raw_cs.decode("utf-8", errors="replace"))
    expected_name = (update.asset_name or Path(urllib.parse.urlsplit(resolved_url).path).name).strip()
    expected = sums.get(expected_name.lower())
    if not expected:
        raise UpdateError(f"SHA-256 checksum entry missing for {expected_name}.")
    if not hmac.compare_digest(actual_hex.lower(), expected):
        raise UpdateError("Downloaded installer failed SHA-256 integrity verification.")
    log.info("Verified SHA-256 checksum for %s (%s...)", target_name, actual_hex[:16])


def download_installer(
    update: UpdateInfo,
    dest_dir: Path,
    progress: Optional[Callable[[int, str], None]] = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
    timeout: float = 60.0,
    allowed_hosts: Optional[frozenset[str]] = ALLOWED_DOWNLOAD_HOSTS,
) -> Path:
    """Download ``update.download_url`` to ``dest_dir`` cleanly via a ``.part`` temp file."""
    resolved_url = validate_download_url(update.download_url, allowed_hosts=allowed_hosts)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_ver = re.sub(r"[^0-9A-Za-z._-]", "_", update.version or "latest")
    target = dest_dir / f"pdf2musescore-setup-{safe_ver}.exe"
    part = dest_dir / f"pdf2musescore-setup-{safe_ver}.exe.part"

    req = urllib.request.Request(
        resolved_url,
        headers={"User-Agent": f"pdf2musescore/{safe_ver}"},
    )
    try:
        downloaded = 0
        hasher = hashlib.sha256()
        with _open_trusted_url(
            req,
            timeout=timeout,
            opener=opener,
            allowed_hosts=allowed_hosts,
        ) as resp:
            total = int(resp.headers.get("Content-Length") or 0) if getattr(resp, "headers", None) else 0
            with part.open("wb") as fh:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if progress is not None:
                        pct = (
                            min(99, int(downloaded * 100 / total))
                            if total > 0
                            else min(95, 10 + downloaded // (2 * 1048576))
                        )
                        progress(
                            pct,
                            f"Downloading update v{update.version} ({downloaded / 1048576:.1f} MB)...",
                        )
        if downloaded == 0:
            raise UpdateError("Downloaded installer was empty.")
        _verify_installer_sha256(
            actual_hex=hasher.hexdigest(),
            update=update,
            resolved_url=resolved_url,
            safe_ver=safe_ver,
            opener=opener,
            timeout=timeout,
            allowed_hosts=allowed_hosts,
            target_name=target.name,
        )
        part.replace(target)
        log.info("Downloaded update installer to %s (%d bytes)", target, downloaded)
        return target
    except UpdateError:
        part.unlink(missing_ok=True)
        raise
    except Exception as exc:
        part.unlink(missing_ok=True)
        raise UpdateError(f"Failed to download installer: {exc}") from exc
