"""Unit tests for unified Windows truststore + merged OS/certifi TLS helpers."""

from __future__ import annotations

import builtins
import io
import socket
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import certifi
import pytest

from pdf2musescore.net_ssl import (
    build_https_opener,
    create_merged_ssl_context,
    create_primary_ssl_context,
    is_ssl_cert_error,
    open_https_with_fallback,
)


def test_is_ssl_cert_error_walks_reason_cause_and_context() -> None:
    cert_err = ssl.SSLCertVerificationError(1, "unable to get issuer certificate")
    assert is_ssl_cert_error(cert_err) is True
    assert is_ssl_cert_error(urllib.error.URLError(cert_err)) is True

    chained = RuntimeError("outer")
    chained.__cause__ = urllib.error.URLError(cert_err)
    assert is_ssl_cert_error(chained) is True

    ctx_chained = RuntimeError("ctx")
    ctx_chained.__context__ = cert_err
    assert is_ssl_cert_error(ctx_chained) is True

    # Non-SSL errors return False
    assert is_ssl_cert_error(urllib.error.URLError(socket.gaierror(11004, "getaddrinfo failed"))) is False
    assert is_ssl_cert_error(OSError("plain error")) is False


def test_create_merged_ssl_context_enforces_tls12_and_loads_certifi_and_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ca_copy = tmp_path / "custom_ca.pem"
    ca_copy.write_bytes(Path(certifi.where()).read_bytes())
    bad_ca = tmp_path / "bad_ca.pem"
    bad_ca.write_text("not a certificate", encoding="utf-8")

    monkeypatch.setenv("SSL_CERT_FILE", str(ca_copy))
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(bad_ca))

    ctx = create_merged_ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True
    assert ctx.minimum_version >= ssl.TLSVersion.TLSv1_2
    assert ctx.cert_store_stats()["x509_ca"] >= 100


def test_create_primary_ssl_context_uses_truststore_and_falls_back_on_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import truststore

    ctx = create_primary_ssl_context()
    assert isinstance(ctx, truststore.SSLContext)
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True
    assert ctx.minimum_version >= ssl.TLSVersion.TLSv1_2

    real_import = builtins.__import__

    def _no_truststore(name, *args, **kwargs):
        if name == "truststore":
            raise ImportError("simulated missing truststore")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_truststore)
    fallback_ctx = create_primary_ssl_context()
    assert isinstance(fallback_ctx, ssl.SSLContext)
    assert not isinstance(fallback_ctx, truststore.SSLContext)
    assert fallback_ctx.verify_mode == ssl.CERT_REQUIRED
    assert fallback_ctx.check_hostname is True


def test_open_https_with_fallback_retries_once_only_on_ssl_cert_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    req = urllib.request.Request("https://github.com/example")
    calls: list[object] = []

    class _FakeOpener:
        def __init__(self, ctx_tag: object, outcome: object) -> None:
            self._tag = ctx_tag
            self._outcome = outcome

        def open(self, r, timeout=10.0):
            calls.append((self._tag, r.full_url, timeout))
            if isinstance(self._outcome, BaseException):
                raise self._outcome
            return self._outcome

    outcomes: dict[str, object] = {
        "primary": io.BytesIO(b"ok-primary"),
        "fallback": io.BytesIO(b"ok-fallback"),
    }

    seen_handlers: list[tuple[object, tuple[object, ...]]] = []

    def fake_build(*handlers, ssl_context=None):
        seen_handlers.append((ssl_context, handlers))
        return _FakeOpener(ssl_context, outcomes[str(ssl_context)])

    monkeypatch.setattr("pdf2musescore.net_ssl.build_https_opener", fake_build)
    sentinel_handler = object()

    # 1. Primary succeeds -> fallback never called, custom handler forwarded
    resp = open_https_with_fallback(
        req,
        timeout=12.0,
        handlers=(sentinel_handler,),
        primary_context_factory=lambda: "primary",  # type: ignore[return-value]
        fallback_context_factory=lambda: "fallback",  # type: ignore[return-value]
    )
    assert resp.read() == b"ok-primary"
    assert calls == [("primary", "https://github.com/example", 12.0)]
    assert seen_handlers == [("primary", (sentinel_handler,))]

    # 2. Primary raises SSLCertVerificationError -> retries once with fallback, forwarding handler to both
    calls.clear()
    seen_handlers.clear()
    outcomes["primary"] = urllib.error.URLError(ssl.SSLCertVerificationError(1, "unable to get issuer certificate"))
    outcomes["fallback"] = io.BytesIO(b"ok-fallback")
    resp2 = open_https_with_fallback(
        req,
        timeout=15.0,
        handlers=(sentinel_handler,),
        primary_context_factory=lambda: "primary",  # type: ignore[return-value]
        fallback_context_factory=lambda: "fallback",  # type: ignore[return-value]
    )
    assert resp2.read() == b"ok-fallback"
    assert calls == [
        ("primary", "https://github.com/example", 15.0),
        ("fallback", "https://github.com/example", 15.0),
    ]
    assert seen_handlers == [
        ("primary", (sentinel_handler,)),
        ("fallback", (sentinel_handler,)),
    ]

    # 3. Non-SSL URLError (e.g. DNS failure) -> does NOT retry with fallback
    calls.clear()
    outcomes["primary"] = urllib.error.URLError(socket.gaierror(11004, "getaddrinfo failed"))
    with pytest.raises(urllib.error.URLError):
        open_https_with_fallback(
            req,
            timeout=15.0,
            primary_context_factory=lambda: "primary",  # type: ignore[return-value]
            fallback_context_factory=lambda: "fallback",  # type: ignore[return-value]
        )
    assert calls == [("primary", "https://github.com/example", 15.0)]


def test_build_https_opener_attaches_https_handler() -> None:
    opener = build_https_opener()
    assert any(isinstance(h, urllib.request.HTTPSHandler) for h in opener.handlers)
