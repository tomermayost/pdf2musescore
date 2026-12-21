"""Integration E2E tests for verified model mirror availability and offline RapidOCR inference."""

from __future__ import annotations

import socket
import urllib.parse
import urllib.request
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf2musescore.engines.homr_engine import get_engine_version, get_rapidocr_version, sanitize_version
from pdf2musescore.model_store import (
    _HOMR_UPSTREAM_RELEASE_BASE,
    HOMR_MIRROR_V2_RELEASE_BASE,
    MODEL_MIRROR_RELEASE_BASE,
    PINNED_HOMR_ASSETS,
    PINNED_RAPIDOCR_ASSETS,
    _TrustedModelRedirectHandler,
    create_rapidocr_reader,
)

ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = ROOT / "tmp" / "integration" / "model_provisioning"

pytestmark = pytest.mark.integration


def _block_modelscope_dns(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    blocked_hosts: list[str] = []
    real_getaddrinfo = socket.getaddrinfo

    def guarded_getaddrinfo(host, *args, **kwargs):
        host_str = str(host or "").lower()
        if host_str.endswith("modelscope.cn") or host_str.endswith("kunlunaq.com"):
            blocked_hosts.append(host_str)
            raise socket.gaierror(11004, "getaddrinfo failed")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    return blocked_hosts


def test_models_v1_mirror_head_200_for_all_pinned_assets_without_modelscope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all 9 pinned assets (6 homr upstream + models-v2, 3 RapidOCR models-v1) return HTTP 200 with zero modelscope hops."""
    blocked_hosts = _block_modelscope_dns(monkeypatch)
    seen_hops: list[str] = []

    class _RecordingRedirectHandler(_TrustedModelRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            resolved = urllib.parse.urljoin(req.full_url, newurl)
            seen_hops.append(resolved)
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    opener = urllib.request.build_opener(_RecordingRedirectHandler())
    homr_ver = sanitize_version(get_engine_version())
    ocr_ver = sanitize_version(get_rapidocr_version())
    pinned_homr = PINNED_HOMR_ASSETS[homr_ver]
    pinned_ocr = PINNED_RAPIDOCR_ASSETS[ocr_ver]
    assert len(pinned_homr) == 6
    assert len(pinned_ocr) == 3

    expected_urls: list[str] = []
    for asset in pinned_homr:
        upstream_url = next(u for u in asset.urls if u.startswith(_HOMR_UPSTREAM_RELEASE_BASE))
        mirror_url = next(u for u in asset.urls if u.startswith(HOMR_MIRROR_V2_RELEASE_BASE))
        expected_urls.extend((upstream_url, mirror_url))
    for asset in pinned_ocr:
        mirror_url = next(u for u in asset.urls if u.startswith(MODEL_MIRROR_RELEASE_BASE))
        expected_urls.append(mirror_url)

    assert len(expected_urls) == 15
    for url in expected_urls:
        assert "modelscope.cn" not in url.lower() and "kunlunaq.com" not in url.lower()
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "pdf2musescore-e2e"})
        with opener.open(req, timeout=20.0) as resp:
            assert resp.status == 200, f"Expected HTTP 200 for {url}, got {resp.status}"

    assert blocked_hosts == []
    assert all("modelscope.cn" not in hop.lower() and "kunlunaq.com" not in hop.lower() for hop in seen_hops)


def test_rapidocr_offline_bundled_real_inference_with_modelscope_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Initialize real RapidOCR from bundled_models offline and recognize 'Allegro moderato'."""
    bundled_root = ROOT / "tmp" / "bundled_models"
    bundled_ocr = bundled_root / "rapidocr" / "3.10.0"
    if not bundled_ocr.is_dir():
        pytest.skip(f"Bundled RapidOCR models not prepared at {bundled_ocr}")

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    blocked_hosts = _block_modelscope_dns(monkeypatch)
    monkeypatch.setenv("PDF2MSCZ_BUNDLED_MODELS_DIR", str(bundled_root))

    reader = create_rapidocr_reader()

    # Render synthetic score tempo text image under tmp/integration/model_provisioning/
    img = Image.new("RGB", (520, 120), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 44)
    except OSError:
        font = ImageFont.load_default()
    draw.text((24, 34), "Allegro moderato", fill=(0, 0, 0), font=font)
    img_path = WORK_DIR / "allegro_moderato.png"
    img.save(img_path)

    result = reader(str(img_path))
    texts = list(getattr(result, "txts", None) or ())
    joined = " ".join(str(t) for t in texts).lower()
    assert "allegro" in joined, f"Expected 'Allegro' in OCR output, got: {texts!r}"
    assert "moderato" in joined, f"Expected 'moderato' in OCR output, got: {texts!r}"
    assert blocked_hosts == []


def test_github_models_v1_tls_verified_via_both_truststore_and_merged_certifi() -> None:
    """Verify live GitHub Releases + redirect TLS succeeds via both native truststore and merged OS+certifi."""
    from pdf2musescore.net_ssl import (
        build_https_opener,
        create_merged_ssl_context,
        create_primary_ssl_context,
    )

    url = f"{MODEL_MIRROR_RELEASE_BASE}/PP-OCRv6_det_small.onnx"
    for label, ctx in (
        ("truststore-primary", create_primary_ssl_context()),
        ("merged-os-certifi", create_merged_ssl_context()),
    ):
        opener = build_https_opener(_TrustedModelRedirectHandler(), ssl_context=ctx)
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "pdf2musescore-ssl-e2e"})
        with opener.open(req, timeout=20.0) as resp:
            assert resp.status == 200, f"TLS check ({label}) failed for {url}: HTTP {resp.status}"

