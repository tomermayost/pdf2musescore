import hashlib
import io
import json

import pytest

from pdf2musescore.updater import (
    GITHUB_LATEST_RELEASE_API,
    MAX_CHECKSUMS_BYTES,
    RELEASES_FALLBACK_URL,
    UpdateError,
    UpdateInfo,
    check_for_update,
    download_installer,
    fetch_latest_tag_via_redirect,
    is_https_url,
    is_newer_version,
    parse_sha256sums,
    parse_version,
    validate_download_url,
)


class FakeResponse:
    def __init__(
        self,
        payload: bytes,
        headers: dict[str, str] | None = None,
        url: str = "",
    ) -> None:
        self._stream = io.BytesIO(payload)
        self.headers = headers or {}
        self._url = url

    def geturl(self) -> str:
        return self._url

    def read(self, n: int = -1) -> bytes:
        return self._stream.read(n)

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args) -> None:
        return None


def test_parse_and_compare_versions():
    assert parse_version("v0.3.0") == (0, 3, 0)
    assert parse_version("0.3.10-beta") == (0, 3, 10)
    assert parse_version("invalid") == (0,)
    assert is_newer_version("v0.3.1", "0.3.0") is True
    assert is_newer_version("v0.3.10", "0.3.2") is True
    assert is_newer_version("v0.3.0", "0.3.0") is False
    assert is_newer_version("v0.3", "0.3.0") is False
    assert is_newer_version("v0.2.9", "0.3.0") is False


def test_check_for_update_variants(caplog):
    def make_opener(payload_obj):
        raw = json.dumps(payload_obj).encode("utf-8")
        return lambda req, timeout=5.0: FakeResponse(raw)

    # Exact pdf2musescore-setup.exe match
    info = check_for_update(
        "0.3.0",
        opener=make_opener({
            "tag_name": "v0.4.0",
            "html_url": "https://example.com/rel",
            "body": "Release notes",
            "assets": [
                {"name": "other.zip", "browser_download_url": "https://example.com/other.zip"},
                {"name": "pdf2musescore-setup.exe", "browser_download_url": "https://example.com/setup.exe"},
            ],
        }),
    )
    assert info == UpdateInfo(
        version="0.4.0",
        download_url="https://example.com/setup.exe",
        release_url="https://example.com/rel",
        notes="Release notes",
        asset_name="pdf2musescore-setup.exe",
        checksums_url="",
    )

    # Captures asset_name and SHA256SUMS.txt URL and ignores non-HTTPS asset URLs
    info_sums = check_for_update(
        "0.4.7",
        opener=make_opener({
            "tag_name": "v0.6.0",
            "html_url": "https://github.com/tomermayost/pdf2musescore/releases/tag/v0.6.0",
            "assets": [
                {
                    "name": "pdf2musescore-0.6.0-setup-x64.exe",
                    "browser_download_url": "http://insecure.example.com/setup.exe",
                },
                {
                    "name": "pdf2musescore-0.6.0-setup-x64.exe",
                    "browser_download_url": "https://github.com/tomermayost/pdf2musescore/releases/download/v0.6.0/pdf2musescore-0.6.0-setup-x64.exe",
                },
                {
                    "name": "SHA256SUMS.txt",
                    "browser_download_url": "https://github.com/tomermayost/pdf2musescore/releases/download/v0.6.0/SHA256SUMS.txt",
                },
            ],
        }),
    )
    assert info_sums is not None
    assert info_sums.asset_name == "pdf2musescore-0.6.0-setup-x64.exe"
    assert info_sums.download_url.startswith("https://github.com/")
    assert info_sums.checksums_url.endswith("/SHA256SUMS.txt")

    # Versioned setup installer name preferred over other .exe assets
    info_ver = check_for_update(
        "0.4.7",
        opener=make_opener({
            "tag_name": "v0.4.8",
            "html_url": "https://example.com/rel48",
            "assets": [
                {"name": "helper.exe", "browser_download_url": "https://example.com/helper.exe"},
                {
                    "name": "pdf2musescore-0.4.8-setup-x64.exe",
                    "browser_download_url": "https://example.com/v048-setup.exe",
                },
            ],
        }),
    )
    assert info_ver is not None and info_ver.download_url == "https://example.com/v048-setup.exe"

    # Generic *setup*.exe preferred over unrelated .exe assets
    info_setup = check_for_update(
        "0.4.7",
        opener=make_opener({
            "tag_name": "v0.5.0",
            "html_url": "https://example.com/rel50",
            "assets": [
                {"name": "helper.exe", "browser_download_url": "https://example.com/helper.exe"},
                {"name": "pdf2musescore-v0.5.0-setup.exe", "browser_download_url": "https://example.com/setup50.exe"},
            ],
        }),
    )
    assert info_setup is not None and info_setup.download_url == "https://example.com/setup50.exe"

    # Fallback to any .exe asset
    info2 = check_for_update(
        "0.3.0",
        opener=make_opener({
            "tag_name": "v0.4.0",
            "html_url": "https://example.com/rel",
            "assets": [{"name": "installer-win64.exe", "browser_download_url": "https://example.com/w64.exe"}],
        }),
    )
    assert info2.download_url == "https://example.com/w64.exe"

    # Fallback to release page URL when no .exe asset exists
    info3 = check_for_update(
        "0.3.0",
        opener=make_opener({
            "tag_name": "v0.4.0",
            "html_url": "https://example.com/rel",
            "assets": [],
        }),
    )
    assert info3.download_url == "https://example.com/rel"

    # Same / older version returns None
    assert check_for_update("0.3.0", opener=make_opener({"tag_name": "v0.3.0"})) is None
    assert check_for_update("0.3.0", opener=make_opener({"tag_name": ""})) is None

    # Offline / network failure logs warning and returns None
    def offline(req, timeout=5.0):
        raise OSError("network unreachable")

    with caplog.at_level("WARNING"):
        assert check_for_update("0.3.0", opener=offline) is None
    assert "continuing offline" in caplog.text


def test_validate_download_url_and_parse_sha256sums():
    for ok_url in (
        "https://github.com/tomermayost/pdf2musescore/releases/download/v0.6.0/setup.exe",
        "https://objects.githubusercontent.com/github-production-release-asset/123",
        "https://release-assets.githubusercontent.com/github-production-release-asset/123",
    ):
        assert validate_download_url(ok_url) == ok_url

    for bad_url in (
        "",
        "http://github.com/tomermayost/pdf2musescore/releases/download/v0.6.0/setup.exe",
        "file:///C:/temp/setup.exe",
    ):
        with pytest.raises(UpdateError, match="non-HTTPS"):
            validate_download_url(bad_url)

    with pytest.raises(UpdateError, match="untrusted host"):
        validate_download_url("https://evil.example/setup.exe")

    digest_a = "a" * 64
    digest_b = "B" * 64
    parsed = parse_sha256sums(
        f"# comment\n\n{digest_a}  pdf2musescore-0.6.0-setup-x64.exe\n{digest_b} *tmp/dist/Other.msix\n"
    )
    assert parsed == {
        "pdf2musescore-0.6.0-setup-x64.exe": digest_a,
        "other.msix": "b" * 64,
    }


def test_download_installer(tmp_path):
    gh_base = "https://github.com/tomermayost/pdf2musescore/releases/download/v0.4.0"
    payload_200 = b"MZ" * 100
    payload_100 = b"MZ" * 50
    info = UpdateInfo(
        "0.4.0",
        f"{gh_base}/pdf2musescore-setup.exe",
        "https://github.com/tomermayost/pdf2musescore/releases/tag/v0.4.0",
        asset_name="pdf2musescore-setup.exe",
        checksums_url=f"{gh_base}/SHA256SUMS.txt",
    )

    def make_opener(body: bytes, headers: dict[str, str] | None = None):
        digest = hashlib.sha256(body).hexdigest()
        sums_bytes = f"{digest}  pdf2musescore-setup.exe\n".encode("utf-8")

        def _open(req, timeout=60.0):
            if req.full_url.endswith("SHA256SUMS.txt"):
                return FakeResponse(sums_bytes)
            return FakeResponse(body, headers)

        return _open

    steps = []
    out = download_installer(
        info,
        tmp_path / "updates",
        progress=lambda p, m: steps.append(p),
        opener=make_opener(payload_200, {"Content-Length": "200"}),
    )
    assert out == tmp_path / "updates" / "pdf2musescore-setup-0.4.0.exe"
    assert out.read_bytes() == payload_200
    assert steps and steps[-1] <= 100

    # Without Content-Length still works cleanly
    out2 = download_installer(
        info,
        tmp_path / "updates2",
        progress=lambda p, m: None,
        opener=make_opener(payload_100),
    )
    assert out2.is_file()
    assert out2.read_bytes() == payload_100

    # Missing checksums_url fails closed and leaves no partial file
    info_no_sums = UpdateInfo(
        "0.4.0",
        f"{gh_base}/pdf2musescore-setup.exe",
        "https://github.com/tomermayost/pdf2musescore/releases/tag/v0.4.0",
        asset_name="pdf2musescore-setup.exe",
        checksums_url="",
    )
    no_sums_dir = tmp_path / "no_sums"
    with pytest.raises(UpdateError, match="missing SHA256SUMS.txt"):
        download_installer(
            info_no_sums,
            no_sums_dir,
            opener=lambda req, timeout=60.0: FakeResponse(payload_200, {"Content-Length": "200"}),
        )
    assert not list(no_sums_dir.glob("*"))

    # Empty response raises UpdateError and leaves no .part file
    with pytest.raises(UpdateError, match="empty"):
        download_installer(info, tmp_path / "empty", opener=lambda req, timeout=60.0: FakeResponse(b""))
    assert not list((tmp_path / "empty").glob("*.part"))

    # Network error cleans .part and raises UpdateError
    def fail(req, timeout=60.0):
        raise TimeoutError("timed out")

    with pytest.raises(UpdateError, match="Failed to download"):
        download_installer(info, tmp_path / "fail", opener=fail)
    assert not list((tmp_path / "fail").glob("*.part"))

    # Untrusted host / non-HTTPS fails before downloading
    with pytest.raises(UpdateError, match="untrusted host"):
        download_installer(UpdateInfo("0.4.0", "https://evil.example/setup.exe", "https://example.com/rel"), tmp_path / "badhost")


def test_trusted_redirect_handler_validates_every_hop():
    import urllib.request
    from pdf2musescore.updater import ALLOWED_DOWNLOAD_HOSTS, _TrustedRedirectHandler

    handler = _TrustedRedirectHandler(ALLOWED_DOWNLOAD_HOSTS)
    req = urllib.request.Request(
        "https://github.com/tomermayost/pdf2musescore/releases/download/v0.7.1/pdf2musescore-setup.exe"
    )

    # Trusted HTTPS redirect hop is permitted
    next_req = handler.redirect_request(
        req,
        None,
        302,
        "Found",
        {},
        "https://objects.githubusercontent.com/github-production-release-asset/12345",
    )
    assert next_req is not None
    assert next_req.full_url == "https://objects.githubusercontent.com/github-production-release-asset/12345"

    # Untrusted host redirect hop is rejected
    with pytest.raises(UpdateError, match="untrusted host"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.com/setup.exe")

    # HTTPS -> HTTP downgrade redirect hop is rejected
    with pytest.raises(UpdateError, match="non-HTTPS"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://github.com/setup.exe")


def test_download_installer_sha256_verification(tmp_path, caplog):
    payload = b"MZ_VERIFIED_INSTALLER_BYTES"
    good_digest = hashlib.sha256(payload).hexdigest()
    asset_name = "pdf2musescore-0.6.0-setup-x64.exe"
    gh_base = "https://github.com/tomermayost/pdf2musescore/releases/download/v0.6.0"
    info = UpdateInfo(
        version="0.6.0",
        download_url=f"{gh_base}/{asset_name}",
        release_url="https://github.com/tomermayost/pdf2musescore/releases/tag/v0.6.0",
        asset_name=asset_name,
        checksums_url=f"{gh_base}/SHA256SUMS.txt",
    )

    def make_opener(cs_body: bytes):
        def _open(req, timeout=60.0):
            if req.full_url.endswith("SHA256SUMS.txt"):
                return FakeResponse(cs_body)
            return FakeResponse(payload, {"Content-Length": str(len(payload))})
        return _open

    with caplog.at_level("INFO"):
        verified = download_installer(
            info,
            tmp_path / "verified",
            opener=make_opener(f"{good_digest}  {asset_name}\n".encode("utf-8")),
        )
    assert verified.read_bytes() == payload
    assert "Verified SHA-256 checksum" in caplog.text
    assert not list((tmp_path / "verified").glob("*.part"))

    # Digest mismatch deletes .part and refuses to write target
    bad_dir = tmp_path / "mismatch"
    with pytest.raises(UpdateError, match="SHA-256 integrity verification"):
        download_installer(info, bad_dir, opener=make_opener(f"{'0' * 64}  {asset_name}\n".encode("utf-8")))
    assert not list(bad_dir.glob("*"))

    # Missing checksum entry fails closed
    missing_dir = tmp_path / "missing_entry"
    with pytest.raises(UpdateError, match="checksum entry missing"):
        download_installer(info, missing_dir, opener=make_opener(f"{good_digest}  other.exe\n".encode("utf-8")))
    assert not list(missing_dir.glob("*"))

    # Oversized checksums file fails closed
    oversized_dir = tmp_path / "oversized"
    with pytest.raises(UpdateError, match="maximum allowed size"):
        download_installer(info, oversized_dir, opener=make_opener(b"x" * (MAX_CHECKSUMS_BYTES + 10)))
    assert not list(oversized_dir.glob("*"))

    # Network failure fetching checksums fails closed
    def fail_checksums(req, timeout=60.0):
        if req.full_url.endswith("SHA256SUMS.txt"):
            raise OSError("checksum fetch failed")
        return FakeResponse(payload)

    cs_err_dir = tmp_path / "cs_err"
    with pytest.raises(UpdateError, match="Failed to fetch SHA-256 checksums"):
        download_installer(info, cs_err_dir, opener=fail_checksums)
    assert not list(cs_err_dir.glob("*"))


def test_fetch_latest_tag_via_redirect_geturl_location_and_non_tag():
    tag1 = fetch_latest_tag_via_redirect(
        "0.7.2",
        opener=lambda req, timeout=5.0: FakeResponse(
            b"",
            url="https://github.com/tomermayost/pdf2musescore/releases/tag/v0.7.3",
        ),
    )
    assert tag1 == "v0.7.3"

    tag2 = fetch_latest_tag_via_redirect(
        "0.7.2",
        opener=lambda req, timeout=5.0: FakeResponse(
            b"",
            headers={"Location": "https://github.com/tomermayost/pdf2musescore/releases/tag/v0.8.0"},
        ),
    )
    assert tag2 == "v0.8.0"

    tag_none = fetch_latest_tag_via_redirect(
        "0.7.2",
        opener=lambda req, timeout=5.0: FakeResponse(
            b"",
            url="https://github.com/tomermayost/pdf2musescore/releases",
        ),
    )
    assert tag_none == ""

    # Untrusted fallback_url is rejected upfront before opening network
    with pytest.raises(UpdateError, match="untrusted host"):
        fetch_latest_tag_via_redirect("0.7.2", "https://evil.example/releases/latest")

    # Untrusted Location host, wrong repo path, and encoded traversal/special chars are rejected
    for bad_target in (
        "https://evil.example/tomermayost/pdf2musescore/releases/tag/v0.9.0",
        "https://github.com/otheruser/otherrepo/releases/tag/v0.9.0",
        "https://github.com/tomermayost/pdf2musescore/releases/tag/v0.9%2F..%2Fevil",
        "https://github.com/tomermayost/pdf2musescore/releases/tag/v0.9%20space",
    ):
        assert (
            fetch_latest_tag_via_redirect(
                "0.7.2",
                opener=lambda req, timeout=5.0, u=bad_target: FakeResponse(b"", headers={"Location": u}),
            )
            == ""
        )


def test_check_for_update_403_and_429_fallback_to_redirect(caplog):
    import urllib.error

    def make_rate_limited_opener(code: int, redirect_tag: str | None, redirect_url: str | None = None):
        def _open(req, timeout=5.0):
            if req.full_url == GITHUB_LATEST_RELEASE_API:
                raise urllib.error.HTTPError(req.full_url, code, "rate limit exceeded", {}, None)
            if redirect_url is not None:
                return FakeResponse(b"", url=redirect_url)
            if redirect_tag is None:
                raise OSError("redirect unreachable")
            return FakeResponse(
                b"",
                url=f"https://github.com/tomermayost/pdf2musescore/releases/tag/{redirect_tag}",
            )

        return _open

    # 1. HTTP 403 + up-to-date redirect tag -> returns None quietly without WARNING
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert check_for_update("0.7.2", opener=make_rate_limited_opener(403, "v0.7.2")) is None
    assert "403" not in caplog.text

    # 2. HTTP 429 + newer redirect tag -> returns deterministic UpdateInfo with SHA256SUMS
    info = check_for_update("0.7.2", opener=make_rate_limited_opener(429, "v0.8.1"))
    assert info == UpdateInfo(
        version="0.8.1",
        download_url="https://github.com/tomermayost/pdf2musescore/releases/download/v0.8.1/pdf2musescore-0.8.1-setup-x64.exe",
        release_url="https://github.com/tomermayost/pdf2musescore/releases/tag/v0.8.1",
        notes="",
        asset_name="pdf2musescore-0.8.1-setup-x64.exe",
        checksums_url="https://github.com/tomermayost/pdf2musescore/releases/download/v0.8.1/SHA256SUMS.txt",
    )

    # 3. HTTP 403 + redirect failure -> logs warning and returns None
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert check_for_update("0.7.2", opener=make_rate_limited_opener(403, None)) is None
    assert "continuing offline" in caplog.text

    # 4. HTTP 403 + redirect landing on /releases without /tag/... -> logs warning and returns None
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert (
            check_for_update(
                "0.7.2",
                opener=make_rate_limited_opener(
                    403,
                    None,
                    redirect_url="https://github.com/tomermayost/pdf2musescore/releases",
                ),
            )
            is None
        )
    assert "continuing offline" in caplog.text


def test_check_for_update_production_redirect_first_skips_api_when_up_to_date(monkeypatch):
    import pdf2musescore.updater as upd_mod

    seen: list[tuple[str, str]] = []

    def fake_https_up_to_date(req, timeout=5.0, handlers=()):
        seen.append((req.get_method(), req.full_url))
        return FakeResponse(
            b"",
            url="https://github.com/tomermayost/pdf2musescore/releases/tag/v0.7.2",
        )

    monkeypatch.setattr(upd_mod, "open_https_with_fallback", fake_https_up_to_date)
    assert check_for_update("0.7.2") is None
    assert seen == [("HEAD", RELEASES_FALLBACK_URL)]

    # Newer tag via redirect -> queries API JSON, and falls back to redirect info on HTTP 403 or OSError
    seen.clear()

    def fake_https_newer_api_err(req, timeout=5.0, handlers=()):
        seen.append((req.get_method(), req.full_url))
        if req.full_url == RELEASES_FALLBACK_URL:
            return FakeResponse(
                b"",
                url="https://github.com/tomermayost/pdf2musescore/releases/tag/v0.9.0",
            )
        raise OSError("api connection reset")

    monkeypatch.setattr(upd_mod, "open_https_with_fallback", fake_https_newer_api_err)
    info = check_for_update("0.7.2")
    assert info is not None and info.version == "0.9.0"
    assert info.asset_name == "pdf2musescore-0.9.0-setup-x64.exe"
    assert seen == [("HEAD", RELEASES_FALLBACK_URL), ("GET", GITHUB_LATEST_RELEASE_API)]

    # Pre-check HEAD raises -> skips pre-check and succeeds via REST API
    seen.clear()

    def fake_https_head_fails_api_ok(req, timeout=5.0, handlers=()):
        seen.append((req.get_method(), req.full_url))
        if req.full_url == RELEASES_FALLBACK_URL:
            raise OSError("head blocked")
        return FakeResponse(
            json.dumps({
                "tag_name": "v0.9.2",
                "html_url": "https://github.com/tomermayost/pdf2musescore/releases/tag/v0.9.2",
                "body": "API fallback ok",
                "assets": [],
            }).encode("utf-8")
        )

    monkeypatch.setattr(upd_mod, "open_https_with_fallback", fake_https_head_fails_api_ok)
    info_api = check_for_update("0.7.2")
    assert info_api is not None and info_api.version == "0.9.2"
    assert seen == [("HEAD", RELEASES_FALLBACK_URL), ("GET", GITHUB_LATEST_RELEASE_API)]

    # Newer tag via redirect -> API returns full release JSON -> uses rich API metadata
    seen.clear()

    def fake_https_newer_api_ok(req, timeout=5.0, handlers=()):
        seen.append((req.get_method(), req.full_url))
        if req.full_url == RELEASES_FALLBACK_URL:
            return FakeResponse(
                b"",
                url="https://github.com/tomermayost/pdf2musescore/releases/tag/v0.9.1",
            )
        return FakeResponse(
            json.dumps({
                "tag_name": "v0.9.1",
                "html_url": "https://github.com/tomermayost/pdf2musescore/releases/tag/v0.9.1",
                "body": "Full release notes",
                "assets": [
                    {
                        "name": "pdf2musescore-0.9.1-setup-x64.exe",
                        "browser_download_url": "https://github.com/tomermayost/pdf2musescore/releases/download/v0.9.1/pdf2musescore-0.9.1-setup-x64.exe",
                    },
                ],
            }).encode("utf-8")
        )

    monkeypatch.setattr(upd_mod, "open_https_with_fallback", fake_https_newer_api_ok)
    info_rich = check_for_update("0.7.2")
    assert info_rich is not None
    assert info_rich.version == "0.9.1"
    assert info_rich.notes == "Full release notes"
    assert seen == [("HEAD", RELEASES_FALLBACK_URL), ("GET", GITHUB_LATEST_RELEASE_API)]


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://github.com/tomermayost/pdf2musescore/releases/tag/v0.7.3", True),
        ("https://example.com/path?a=1#frag", True),
        ("  https://example.com/trimmed  ", True),
        (None, False),
        ("", False),
        ("   ", False),
        ("http://github.com/tomermayost/pdf2musescore/releases/tag/v0.7.3", False),
        ("javascript:alert(1)", False),
        ("file:///C:/Windows/System32/cmd.exe", False),
        ("https://example.com/has space", False),
        ("https://example.com/line\nbreak", False),
        ("https://example.com/tab\there", False),
        ("https://example.com/ctrl\x07char", False),
        ("https://example.com/del\x7fchar", False),
        ("https://", False),
        ("https:///only-path", False),
        ("https://[invalid-ipv6", False),
    ],
)
def test_is_https_url(url, expected):
    assert is_https_url(url) is expected

