"""Silent GitHub Releases update check and installer downloader."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    allowed_hosts: frozenset[str] | None = ALLOWED_DOWNLOAD_HOSTS,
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

    def __init__(self, allowed_hosts: frozenset[str] | None) -> None:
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
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validate_download_url(resolved, allowed_hosts=self._allowed_hosts)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _open_trusted_url(
    req: urllib.request.Request,
    *,
    timeout: float,
    opener: Callable[..., Any],
    allowed_hosts: frozenset[str] | None,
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


def is_https_url(url: str | None) -> bool:
    """Return True iff ``url`` is an HTTPS URL with a hostname and no control chars or whitespace."""
    cleaned = (url or "").strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return False
    try:
        parsed = urllib.parse.urlsplit(cleaned)
    except ValueError:
        return False
    return parsed.scheme.lower() == "https" and bool(parsed.hostname)


def _is_https_url(url: str) -> bool:
    return is_https_url(url)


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


_RELEASE_TAG_PATH_RE = re.compile(r"^/tomermayost/pdf2musescore/releases/tag/([^/?#]+)/?$", re.IGNORECASE)
_SAFE_RELEASE_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RATE_LIMIT_HTTP_CODES: frozenset[int] = frozenset({403, 429})


def _extract_release_tag_from_url(url: str, *, base_url: str = RELEASES_FALLBACK_URL) -> str:
    """Extract and validate a safe release tag from a trusted GitHub ``/releases/tag/<tag>`` URL."""
    raw = (url or "").strip()
    if not raw:
        return ""
    resolved = urllib.parse.urljoin(base_url, raw)
    try:
        validate_download_url(resolved, allowed_hosts=ALLOWED_DOWNLOAD_HOSTS)
    except UpdateError:
        log.debug("Ignoring untrusted redirect target URL: %r", raw)
        return ""
    path = urllib.parse.urlsplit(resolved).path
    match = _RELEASE_TAG_PATH_RE.match(path)
    if not match:
        return ""
    tag = urllib.parse.unquote(match.group(1)).strip()
    if not _SAFE_RELEASE_TAG_RE.fullmatch(tag) or ".." in tag or not tag.lstrip("vV"):
        log.debug("Ignoring unsafe release tag extracted from %r: %r", resolved, tag)
        return ""
    return tag


def _build_redirect_update_info(tag: str) -> UpdateInfo:
    """Build deterministic ``UpdateInfo`` from a verified release tag when the REST API is unavailable."""
    cleaned_tag = tag.strip()
    version_clean = cleaned_tag.lstrip("vV")
    asset_name = f"pdf2musescore-{version_clean}-setup-x64.exe"
    base_dl = f"https://github.com/tomermayost/pdf2musescore/releases/download/{cleaned_tag}"
    release_url = f"https://github.com/tomermayost/pdf2musescore/releases/tag/{cleaned_tag}"
    return UpdateInfo(
        version=version_clean,
        download_url=f"{base_dl}/{asset_name}",
        release_url=release_url,
        notes="",
        asset_name=asset_name,
        checksums_url=f"{base_dl}/SHA256SUMS.txt",
    )


def _update_info_from_redirect_tag(
    tag: str,
    current_version: str,
    *,
    reason: str,
) -> UpdateInfo | None:
    """Return ``UpdateInfo`` if ``tag`` is newer than ``current_version``, else ``None``."""
    if not is_newer_version(tag, current_version):
        log.debug(
            "Update check (%s): current v%s is up to date (latest tag=%r)",
            reason,
            current_version,
            tag,
        )
        return None
    info = _build_redirect_update_info(tag)
    log.info(
        "Update available (%s): v%s (current v%s) -> %s",
        reason,
        info.version,
        current_version,
        info.download_url,
    )
    return info


def fetch_latest_tag_via_redirect(
    current_version: str,
    fallback_url: str = RELEASES_FALLBACK_URL,
    *,
    timeout: float = 5.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> str:
    """Resolve the latest GitHub release tag via ``/releases/latest`` redirect (no REST API quota)."""
    safe_url = validate_download_url(fallback_url, allowed_hosts=ALLOWED_DOWNLOAD_HOSTS)
    req = urllib.request.Request(
        safe_url,
        method="HEAD",
        headers={"User-Agent": f"pdf2musescore/{current_version}"},
    )
    with _open_trusted_url(
        req,
        timeout=timeout,
        opener=opener,
        allowed_hosts=ALLOWED_DOWNLOAD_HOSTS,
    ) as resp:
        final_url = resp.geturl() if callable(getattr(resp, "geturl", None)) else ""
        tag = _extract_release_tag_from_url(str(final_url or ""), base_url=safe_url)
        if not tag and getattr(resp, "headers", None) is not None:
            loc = resp.headers.get("Location") or ""
            tag = _extract_release_tag_from_url(str(loc), base_url=safe_url)
    log.debug("Resolved latest release tag via redirect %s -> %r", safe_url, tag)
    return tag


def check_for_update(
    current_version: str,
    api_url: str = GITHUB_LATEST_RELEASE_API,
    timeout: float = 5.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
    *,
    fallback_url: str = RELEASES_FALLBACK_URL,
) -> UpdateInfo | None:
    """Check GitHub Releases silently; log warning and return ``None`` on error or when up to date.

    In default production mode (``opener is urllib.request.urlopen`` and ``api_url`` is the
    GitHub REST API), resolves the latest tag via ``/releases/latest`` redirect first so
    up-to-date launches consume zero unauthenticated GitHub REST API quota. When the REST API
    returns HTTP 403/429 (rate limit), falls back cleanly to the redirect-derived release info.
    """
    redirect_tag = ""
    if opener is urllib.request.urlopen and api_url == GITHUB_LATEST_RELEASE_API and fallback_url:
        try:
            redirect_tag = fetch_latest_tag_via_redirect(
                current_version,
                fallback_url,
                timeout=timeout,
                opener=opener,
            )
            if redirect_tag and not is_newer_version(redirect_tag, current_version):
                return _update_info_from_redirect_tag(redirect_tag, current_version, reason="releases redirect")
        except Exception as exc:
            log.debug("Releases redirect pre-check skipped (%s); querying API", exc)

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
        if redirect_tag and is_newer_version(redirect_tag, current_version):
            return _update_info_from_redirect_tag(
                redirect_tag,
                current_version,
                reason=f"redirect fallback after {type(exc).__name__}",
            )
        if isinstance(exc, urllib.error.HTTPError) and exc.code in _RATE_LIMIT_HTTP_CODES and fallback_url:
            log.info("GitHub API rate-limited (HTTP %s); falling back to %s", exc.code, fallback_url)
            try:
                fb_tag = fetch_latest_tag_via_redirect(
                    current_version,
                    fallback_url,
                    timeout=timeout,
                    opener=opener,
                )
            except Exception as fb_exc:
                log.warning("Update check failed (continuing offline): %s (fallback failed: %s)", exc, fb_exc)
                return None
            if fb_tag:
                return _update_info_from_redirect_tag(fb_tag, current_version, reason="redirect fallback")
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
    allowed_hosts: frozenset[str] | None,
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
    progress: Callable[[int, str], None] | None = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
    timeout: float = 60.0,
    allowed_hosts: frozenset[str] | None = ALLOWED_DOWNLOAD_HOSTS,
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
