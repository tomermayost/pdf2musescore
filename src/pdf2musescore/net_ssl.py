"""Unified HTTPS/TLS verification helpers using native OS truststore with OS+certifi fallback."""

from __future__ import annotations

import logging
import os
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def is_ssl_cert_error(exc: BaseException) -> bool:
    """Return True if ``exc`` or any chained cause/reason is an ``ssl.SSLCertVerificationError``."""
    visited: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in visited:
            continue
        visited.add(id(cur))
        if isinstance(cur, ssl.SSLCertVerificationError):
            return True
        reason = getattr(cur, "reason", None)
        if isinstance(reason, BaseException):
            stack.append(reason)
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None:
            stack.append(cur.__context__)
    return False


def create_merged_ssl_context() -> ssl.SSLContext:
    """Create a TLS 1.2+ context combining the Windows/OS CA store with ``certifi`` and admin CA env vars."""
    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2

    loaded_sources = ["os-default"]
    try:
        import certifi

        cafile = Path(certifi.where())
        if cafile.is_file():
            ctx.load_verify_locations(cafile=str(cafile))
            loaded_sources.append("certifi")
    except Exception as exc:
        log.debug("Could not load certifi CA bundle into merged SSL context: %s", exc)

    for env_key in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        raw = (os.environ.get(env_key) or "").strip()
        if raw:
            env_path = Path(raw)
            if env_path.is_file():
                try:
                    ctx.load_verify_locations(cafile=str(env_path))
                    loaded_sources.append(env_key)
                except Exception as exc:
                    log.warning("Ignoring invalid CA bundle in %s: %s", env_key, exc)

    log.debug(
        "Built merged SSL context (sources=%s, stats=%s)",
        "+".join(loaded_sources),
        ctx.cert_store_stats(),
    )
    return ctx


def create_primary_ssl_context() -> ssl.SSLContext:
    """Create the primary TLS 1.2+ context via native OS ``truststore`` (Windows CryptoAPI), falling back to merged."""
    try:
        import truststore

        ctx: ssl.SSLContext = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.check_hostname = True
        try:
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        except (AttributeError, NotImplementedError):
            pass
        log.debug("Using native OS truststore SSLContext (TLS 1.2+)")
        return ctx
    except Exception as exc:
        log.warning("Native OS truststore unavailable (%s); falling back to merged OS + certifi CA store", exc)
        return create_merged_ssl_context()


def build_https_opener(
    *handlers: Any,
    ssl_context: ssl.SSLContext | None = None,
) -> urllib.request.OpenerDirector:
    """Build a ``urllib.request.OpenerDirector`` with an explicit verified ``HTTPSHandler``."""
    ctx = create_primary_ssl_context() if ssl_context is None else ssl_context
    return urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx), *handlers)


def open_https_with_fallback(
    req: urllib.request.Request,
    *,
    timeout: float,
    handlers: Sequence[Any] = (),
    primary_context_factory: Callable[[], ssl.SSLContext] = create_primary_ssl_context,
    fallback_context_factory: Callable[[], ssl.SSLContext] = create_merged_ssl_context,
) -> Any:
    """Open ``req`` with native OS ``truststore`` and retry once with merged OS+``certifi`` on cert error."""
    primary_ctx = primary_context_factory()
    primary_opener = build_https_opener(*handlers, ssl_context=primary_ctx)
    try:
        return primary_opener.open(req, timeout=timeout)
    except Exception as exc:
        if not is_ssl_cert_error(exc):
            raise
        log.warning(
            "Primary OS TLS verification failed (%s); retrying once with merged OS + certifi CA store",
            exc,
        )
        fallback_ctx = fallback_context_factory()
        fallback_opener = build_https_opener(*handlers, ssl_context=fallback_ctx)
        return fallback_opener.open(req, timeout=timeout)
