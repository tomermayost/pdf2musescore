"""Unit tests for ModelManager verification, staged downloads, adoption, locking, and installer config."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from pdf2musescore.engines.homr_engine import CancelledError
from pdf2musescore.model_store import MANIFEST_NAME, ModelDownloadError, ModelManager

ROOT = Path(__file__).resolve().parents[2]


def _make_fake_manager(tmp_path: Path, *, homr_dl=None, ocr_dl=None, poll_interval: float = 0.02):
    req = lambda: {
        "segnet.onnx": "segmentation",
        "encoder.onnx": "transformer",
        "decoder.onnx": "transformer",
    }

    def default_homr_dl(seg_dir: Path, tr_dir: Path) -> None:
        (seg_dir / "segnet.onnx").write_bytes(b"S" * 100)
        (tr_dir / "encoder.onnx").write_bytes(b"E" * 200)
        (tr_dir / "decoder.onnx").write_bytes(b"D" * 300)

    def default_ocr_dl(ocr_dir: Path) -> None:
        (ocr_dir / "det.onnx").write_bytes(b"O" * 150)

    return ModelManager(
        tmp_path / "models",
        homr_version="0.7.1",
        ocr_version="3.10.0",
        required_homr_files=req,
        download_homr=homr_dl or default_homr_dl,
        init_ocr=ocr_dl or default_ocr_dl,
        poll_interval=poll_interval,
    )


def test_model_manager_status_download_verify_and_repair(tmp_path: Path) -> None:
    mgr = _make_fake_manager(tmp_path)

    st_before = mgr.status()
    assert st_before.ready is False
    assert set(st_before.missing) == {"homr", "rapidocr"}

    # Ensure downloads via staging -> final, creates manifests, cleans staging
    st_after = mgr.ensure()
    assert st_after.ready is True
    assert not (mgr.homr_dir / ".staging").exists()
    assert (mgr.homr_dir / MANIFEST_NAME).is_file()
    assert (mgr.ocr_dir / MANIFEST_NAME).is_file()
    assert (mgr.homr_dir / "segmentation" / "segnet.onnx").read_bytes() == b"S" * 100

    # Calling ensure again when ready is a fast no-op
    called = []
    mgr._download_homr = lambda *_a: called.append("homr")
    mgr._init_ocr = lambda *_a: called.append("ocr")
    assert mgr.ensure().ready is True
    assert called == []

    # Truncating/corrupting a cached file invalidates status and triggers repair
    (mgr.homr_dir / "segmentation" / "segnet.onnx").write_bytes(b"X")
    st_corrupt = mgr.status()
    assert st_corrupt.ready is False
    assert any("segnet.onnx" in item for item in st_corrupt.missing)

    # Delete a file -> also detected as missing
    (mgr.ocr_dir / "det.onnx").unlink()
    st_missing = mgr.status()
    assert st_missing.ready is False
    assert any("det.onnx" in item for item in st_missing.missing)

    # Invalid/corrupt manifest JSON also marks not ready
    (mgr.ocr_dir / MANIFEST_NAME).write_text("{bad json")
    assert mgr.status().ready is False

    # Restore download hooks -> repairs cleanly (truncated file IS replaced, not adopted!)
    mgr2 = _make_fake_manager(tmp_path)
    assert mgr2.ensure().ready is True
    assert (mgr2.homr_dir / "segmentation" / "segnet.onnx").read_bytes() == b"S" * 100

    # When only OCR fails verification, homr is NOT re-downloaded
    (mgr2.ocr_dir / MANIFEST_NAME).unlink()
    homr_re_calls = []
    mgr3 = _make_fake_manager(tmp_path, homr_dl=lambda *_a: homr_re_calls.append("homr"))
    assert mgr3.ensure().ready is True
    assert homr_re_calls == []

    # Corrupt homr manifest JSON also forces full homr verification/download
    (mgr3.homr_dir / MANIFEST_NAME).write_text("[]")
    (mgr3.homr_dir / "segmentation" / "segnet.onnx").write_bytes(b"stale")
    mgr4 = _make_fake_manager(tmp_path)
    assert mgr4.ensure().ready is True
    assert (mgr4.homr_dir / "segmentation" / "segnet.onnx").read_bytes() == b"S" * 100


def test_model_manager_adopts_legacy_cache_without_redownload(tmp_path: Path) -> None:
    mgr = _make_fake_manager(tmp_path)
    (mgr.homr_dir / "segmentation").mkdir(parents=True)
    (mgr.homr_dir / "transformer").mkdir(parents=True)
    (mgr.homr_dir / "segmentation" / "segnet.onnx").write_bytes(b"existing-seg")
    (mgr.homr_dir / "transformer" / "encoder.onnx").write_bytes(b"existing-enc")
    (mgr.homr_dir / "transformer" / "decoder.onnx").write_bytes(b"existing-dec")

    downloads: list[str] = []
    mgr._download_homr = lambda *_a: downloads.append("homr")
    st = mgr.ensure()
    assert st.ready is True
    assert downloads == []
    assert (mgr.homr_dir / "segmentation" / "segnet.onnx").read_bytes() == b"existing-seg"


def test_model_manager_progress_cancel_errors_and_locking(tmp_path: Path) -> None:
    progress_events: list[tuple[int, int]] = []

    def slow_homr(seg_dir: Path, tr_dir: Path) -> None:
        (seg_dir / "segnet.onnx").write_bytes(b"S" * 400)
        time.sleep(0.06)
        (tr_dir / "encoder.onnx").write_bytes(b"E" * 500)
        (tr_dir / "decoder.onnx").write_bytes(b"D" * 600)

    def slow_ocr(ocr_dir: Path) -> None:
        time.sleep(0.06)
        (ocr_dir / "det.onnx").write_bytes(b"O" * 300)

    # Concurrent ensure calls are serialized by lock so download runs only once
    homr_runs = 0
    started = threading.Event()
    saw_locked: list[bool] = []

    def tracked_homr(seg_dir: Path, tr_dir: Path) -> None:
        nonlocal homr_runs
        homr_runs += 1
        saw_locked.append(ModelManager.is_downloading())
        started.set()
        slow_homr(seg_dir, tr_dir)

    mgr1 = _make_fake_manager(tmp_path, homr_dl=tracked_homr, ocr_dl=slow_ocr, poll_interval=0.01)
    mgr2 = _make_fake_manager(tmp_path, homr_dl=tracked_homr, ocr_dl=slow_ocr, poll_interval=0.01)

    t1 = threading.Thread(target=lambda: mgr1.ensure(progress=lambda d, t: progress_events.append((d, t))))
    t2 = threading.Thread(target=lambda: mgr2.ensure())
    t1.start()
    assert started.wait(timeout=2)
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert homr_runs == 1
    assert saw_locked == [True]
    assert ModelManager.is_downloading() is False
    assert mgr1.status().ready is True
    assert len(progress_events) >= 2
    assert progress_events[-1][0] == 1800

    # Cancel before start and mid-download
    mgr_c = _make_fake_manager(tmp_path / "c1")
    with pytest.raises(CancelledError):
        mgr_c.ensure(is_cancelled=lambda: True)
    assert not (mgr_c.homr_dir / MANIFEST_NAME).exists()

    calls = 0

    def cancel_after_homr() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 2

    with pytest.raises(CancelledError):
        mgr_c.ensure(is_cancelled=cancel_after_homr)
    assert not (mgr_c.ocr_dir / MANIFEST_NAME).exists()

    # Missing file after homr download -> ModelDownloadError
    mgr_bad_h = _make_fake_manager(tmp_path / "e1", homr_dl=lambda seg, tr: None)
    with pytest.raises(ModelDownloadError, match="missing after download"):
        mgr_bad_h.ensure()

    # RapidOCR produces no files -> ModelDownloadError
    mgr_bad_o = _make_fake_manager(tmp_path / "e2", ocr_dl=lambda ocr: None)
    with pytest.raises(ModelDownloadError, match="produced no model files"):
        mgr_bad_o.ensure()

    # Unexpected exception in downloader -> wrapped in ModelDownloadError
    mgr_exc = _make_fake_manager(
        tmp_path / "e3",
        homr_dl=lambda _s, _t: (_ for _ in ()).throw(OSError("connection reset")),
    )
    with pytest.raises(ModelDownloadError, match="OSError: connection reset"):
        mgr_exc.ensure()


def test_installer_iss_has_model_download_and_uninstall_cleanup() -> None:
    iss = (ROOT / "packaging" / "installer.iss").read_text(encoding="utf-8")
    idx_ui = iss.find("--download-models")
    idx_silent = iss.find("--download-models --no-ui")
    idx_launch = iss.find("Flags: nowait postinstall")
    assert 0 <= idx_ui < idx_silent < idx_launch
    assert "[UninstallDelete]" in iss
    assert r"{localappdata}\pdf2musescore\models" in iss
    assert r"{commonappdata}\pdf2musescore\models" in iss


def test_patched_homr_download_timeout_behavior_and_restore() -> None:
    from types import SimpleNamespace
    from pdf2musescore.model_store import patched_homr_download_timeout

    seen: list[object] = []

    def orig_get(url, **kwargs):
        seen.append((url, kwargs.get("timeout")))
        return "ok"

    fake_requests = SimpleNamespace(get=orig_get)
    fake_dl = SimpleNamespace(requests=fake_requests)

    # Raises short/missing timeouts to 60.0 and preserves larger explicit timeouts
    with patched_homr_download_timeout(60.0, download_utils_mod=fake_dl):
        assert fake_requests.get("https://example.com/a", timeout=5) == "ok"
        assert fake_requests.get("https://example.com/b") == "ok"
        assert fake_requests.get("https://example.com/c", timeout=120) == "ok"
    assert seen == [
        ("https://example.com/a", 60.0),
        ("https://example.com/b", 60.0),
        ("https://example.com/c", 120),
    ]
    assert fake_requests.get is orig_get

    # Exception inside context still restores original requests.get
    with pytest.raises(RuntimeError, match="boom"):
        with patched_homr_download_timeout(60.0, download_utils_mod=fake_dl):
            raise RuntimeError("boom")
    assert fake_requests.get is orig_get

    # Missing requests attribute degrades cleanly
    with patched_homr_download_timeout(60.0, download_utils_mod=SimpleNamespace()):
        pass


def _make_zip_bytes(member_name: str, payload: bytes) -> bytes:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member_name, payload)
    return buf.getvalue()


class _LocalMirrorServer:
    """Ephemeral 127.0.0.1 ThreadingHTTPServer for deterministic download/redirect/failure tests."""

    def __init__(self, handler_fn):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                handler_fn(self)

            def log_message(self, format, *args):
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_LocalMirrorServer":
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def test_issue41_302_dns_failure_fails_over_to_mirror2_and_verifies_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import socket
    from pdf2musescore.model_store import ModelAsset, download_and_verify_asset

    payload = b"ONNX_SEGNET_VERIFIED_BYTES_" * 400
    digest = hashlib.sha256(payload).hexdigest()
    zip_bytes = _make_zip_bytes("segnet.onnx", payload)
    hits: list[str] = []

    def handler(req):
        hits.append(req.path)
        if req.path == "/primary/segnet.onnx.zip":
            req.send_response(302)
            req.send_header("Location", "https://dns-broken-cdn.example.test/segnet.onnx.zip")
            req.end_headers()
        elif req.path == "/mirror2/segnet.onnx.zip":
            req.send_response(200)
            req.send_header("Content-Length", str(len(zip_bytes)))
            req.end_headers()
            req.wfile.write(zip_bytes)
        else:
            req.send_response(404)
            req.end_headers()

    real_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host, *args, **kwargs):
        if host == "dns-broken-cdn.example.test":
            raise socket.gaierror(11004, "getaddrinfo failed")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.delenv("PDF2MSCZ_MODEL_MIRROR_BASE_URL", raising=False)

    with _LocalMirrorServer(handler) as srv:
        asset = ModelAsset(
            rel_path="segmentation/segnet.onnx",
            size_bytes=len(payload),
            sha256=digest,
            urls=(
                f"{srv.base_url}/primary/segnet.onnx.zip",
                f"{srv.base_url}/mirror2/segnet.onnx.zip",
            ),
            zip_member="segnet.onnx",
        )
        chunks: list[int] = []
        staged = download_and_verify_asset(
            asset,
            tmp_path / ".staging",
            progress_chunk=chunks.append,
            max_attempts=2,
            retry_backoff=0.005,
            allowed_hosts=frozenset({"dns-broken-cdn.example.test"}),
            allow_local_http=True,
        )

    assert staged.is_file()
    assert staged.read_bytes() == payload
    assert sum(chunks) == len(zip_bytes)
    assert "/primary/segnet.onnx.zip" in hits
    assert "/mirror2/segnet.onnx.zip" in hits


def test_untrusted_redirect_hop_and_https_downgrade_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import urllib.request
    from pdf2musescore.model_store import (
        ModelAsset,
        _TrustedModelRedirectHandler,
        download_and_verify_asset,
        validate_model_url,
    )

    monkeypatch.delenv("PDF2MSCZ_MODEL_MIRROR_BASE_URL", raising=False)

    # Direct URL validation rejects untrusted hosts and non-HTTPS schemes
    with pytest.raises(ModelDownloadError, match="Untrusted model download host"):
        validate_model_url("https://evil.example.com/model.onnx")
    with pytest.raises(ModelDownloadError, match="Untrusted model download URL scheme"):
        validate_model_url("http://github.com/model.onnx")
    assert validate_model_url("http://127.0.0.1:8080/a.onnx", allow_local_http=True).startswith("http://127.0.0.1")

    # HTTPS -> HTTP scheme downgrade blocked even when allow_local_http=True
    handler_obj = _TrustedModelRedirectHandler(
        allowed_hosts=frozenset({"github.com"}),
        allow_local_http=True,
    )
    https_req = urllib.request.Request("https://github.com/tomermayost/pdf2musescore/releases/download/models-v1/a.onnx")
    with pytest.raises(ModelDownloadError, match="HTTPS-to-HTTP"):
        handler_obj.redirect_request(https_req, None, 302, "Found", {}, "http://127.0.0.1:9999/a.onnx")

    # Live 302 -> https://evil.example.com/model.onnx rejected before reading body
    evil_called = False

    def server_handler(req):
        nonlocal evil_called
        if req.path == "/redirect-evil":
            req.send_response(302)
            req.send_header("Location", "https://evil.example.com/model.onnx")
            req.end_headers()
        else:
            evil_called = True
            req.send_response(200)
            req.end_headers()

    payload = b"valid-model"
    with _LocalMirrorServer(server_handler) as srv:
        asset = ModelAsset(
            rel_path="det.onnx",
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            urls=(f"{srv.base_url}/redirect-evil",),
        )
        with pytest.raises(ModelDownloadError, match="Untrusted model download host: evil.example.com"):
            download_and_verify_asset(
                asset,
                tmp_path / ".staging",
                max_attempts=1,
                allow_local_http=True,
            )
    assert evil_called is False
    assert not (tmp_path / ".staging" / "det.onnx").exists()


@pytest.mark.parametrize(
    "mode",
    ["403", "404", "429", "500", "502", "503", "truncate", "captive_portal", "bad_zip", "missing_member"],
)
def test_http_errors_truncation_and_captive_portal_rejected_without_poisoning_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    import hashlib
    from pdf2musescore.model_store import ModelAsset, download_and_verify_asset

    monkeypatch.delenv("PDF2MSCZ_MODEL_MIRROR_BASE_URL", raising=False)
    valid_payload = b"GOOD_MODEL_WEIGHTS_1234567890"
    valid_sha = hashlib.sha256(valid_payload).hexdigest()

    # Pre-seed a final cache directory with an existing valid file to prove failure never poisons it
    final_cache = tmp_path / "final_cache"
    final_cache.mkdir()
    existing_valid = final_cache / "det.onnx"
    existing_valid.write_bytes(valid_payload)

    def handler(req):
        if mode in {"403", "404", "429", "500", "502", "503"}:
            req.send_response(int(mode))
            req.end_headers()
            req.wfile.write(b"error")
        elif mode == "truncate":
            req.send_response(200)
            req.send_header("Content-Length", "1000")
            req.end_headers()
            req.wfile.write(b"partial-data")
        elif mode == "captive_portal":
            body = b"<html><body>Hotel Wi-Fi Captive Portal Login</body></html>"
            req.send_response(200)
            req.send_header("Content-Type", "text/html")
            req.send_header("Content-Length", str(len(body)))
            req.end_headers()
            req.wfile.write(body)
        elif mode == "bad_zip":
            body = b"not a zip archive at all"
            req.send_response(200)
            req.send_header("Content-Length", str(len(body)))
            req.end_headers()
            req.wfile.write(body)
        elif mode == "missing_member":
            body = _make_zip_bytes("wrong_name.onnx", valid_payload)
            req.send_response(200)
            req.send_header("Content-Length", str(len(body)))
            req.end_headers()
            req.wfile.write(body)

    with _LocalMirrorServer(handler) as srv:
        asset = ModelAsset(
            rel_path="det.onnx",
            size_bytes=len(valid_payload),
            sha256=valid_sha,
            urls=(f"{srv.base_url}/asset",),
            zip_member="det.onnx" if mode in {"bad_zip", "missing_member"} else None,
        )
        staging = tmp_path / ".staging"
        with pytest.raises(ModelDownloadError):
            download_and_verify_asset(
                asset,
                staging,
                max_attempts=2 if mode in {"429", "500", "502", "503", "truncate", "bad_zip"} else 1,
                retry_backoff=0.002,
                allow_local_http=True,
            )

    # Zero partial or final files left in staging; existing valid cache untouched
    assert not list(staging.rglob("*.part"))
    assert not (staging / "det.onnx").exists()
    assert existing_valid.read_bytes() == valid_payload


def test_tier1_read_only_bundled_resolution_unicode_and_zero_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from pdf2musescore import model_store

    det = b"DET_BUNDLED"
    rec = b"REC_BUNDLED"
    cls = b"CLS_BUNDLED"
    fake_pinned = (
        model_store.ModelAsset("PP-OCRv6_det_small.onnx", len(det), hashlib.sha256(det).hexdigest(), ("https://github.com/a",)),
        model_store.ModelAsset("PP-OCRv6_rec_small.onnx", len(rec), hashlib.sha256(rec).hexdigest(), ("https://github.com/b",)),
        model_store.ModelAsset("ch_ppocr_mobile_v2.0_cls_mobile.onnx", len(cls), hashlib.sha256(cls).hexdigest(), ("https://github.com/c",)),
    )
    monkeypatch.setitem(model_store.PINNED_RAPIDOCR_ASSETS, "3.10.0", fake_pinned)

    # Non-ASCII Unicode bundled models directory
    bundled_root = tmp_path / "שלום_מודלים"
    bundled_ocr = bundled_root / "rapidocr" / "3.10.0"
    bundled_ocr.mkdir(parents=True)
    (bundled_ocr / "PP-OCRv6_det_small.onnx").write_bytes(det)
    (bundled_ocr / "PP-OCRv6_rec_small.onnx").write_bytes(rec)
    (bundled_ocr / "ch_ppocr_mobile_v2.0_cls_mobile.onnx").write_bytes(cls)
    before_files = sorted(p.name for p in bundled_ocr.iterdir())

    # Spy on mkdir/write_text targeting bundled_root to assert zero writes on Tier 1 dir
    real_mkdir = Path.mkdir

    def guarded_mkdir(self, *args, **kwargs):
        if str(bundled_root) in str(self):
            raise AssertionError(f"Tier 1 bundled dir must be read-only, attempted mkdir on {self}")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", guarded_mkdir)

    mgr = ModelManager(
        tmp_path / "writable_models",
        homr_version="0.7.1",
        ocr_version="3.10.0",
        required_homr_files=lambda: {"segnet.onnx": "segmentation"},
        download_homr=lambda seg, _tr: (seg / "segnet.onnx").write_bytes(b"SEG"),
        bundled_models_dir=bundled_root,
    )
    st = mgr.status()
    assert st.ocr_dir == bundled_ocr
    assert "rapidocr" not in st.missing
    assert st.missing == ("homr",)

    st_after = mgr.ensure()
    assert st_after.ready is True
    assert st_after.ocr_dir == bundled_ocr
    assert sorted(p.name for p in bundled_ocr.iterdir()) == before_files
    assert not (bundled_ocr / MANIFEST_NAME).exists()
    assert not (tmp_path / "writable_models" / "rapidocr").exists()

    # Env var & helper checks for get_bundled_models_dir / resolve_rapidocr_dir
    assert model_store.get_bundled_models_dir(environ={"PDF2MSCZ_BUNDLED_MODELS_DIR": ""}) is None
    assert model_store.get_bundled_models_dir(environ={"PDF2MSCZ_BUNDLED_MODELS_DIR": "none"}) is None
    assert model_store.get_bundled_models_dir(environ={"PDF2MSCZ_BUNDLED_MODELS_DIR": str(bundled_root)}) == bundled_root
    assert model_store.resolve_rapidocr_dir(tmp_path / "w", rapidocr_version="3.10.0", bundled_models_dir=bundled_root) == bundled_ocr
    assert model_store.resolve_rapidocr_dir(tmp_path / "w", rapidocr_version="3.10.0", bundled_models_dir=None) == tmp_path / "w" / "rapidocr" / "3.10.0"
    assert model_store.resolve_rapidocr_dir(None, rapidocr_version="3.10.0", bundled_models_dir=None) is None


def test_safe_v070_cache_adoption_and_corrupt_file_redownload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import json
    from pdf2musescore import model_store

    seg_bytes = b"SEGNET_071_GOOD_" * 30
    enc_bytes = b"ENCODER_071_GOOD_" * 30
    dec_bytes = b"DECODER_071_GOOD_" * 30
    seg_zip = _make_zip_bytes("segnet.onnx", seg_bytes)
    enc_zip = _make_zip_bytes("encoder.onnx", enc_bytes)
    dec_zip = _make_zip_bytes("decoder.onnx", dec_bytes)
    requests_seen: list[str] = []

    def handler(req):
        requests_seen.append(req.path)
        table = {
            "/segnet.onnx.zip": seg_zip,
            "/encoder.onnx.zip": enc_zip,
            "/decoder.onnx.zip": dec_zip,
        }
        body = table.get(req.path)
        if body is None:
            req.send_response(404)
            req.end_headers()
            return
        req.send_response(200)
        req.send_header("Content-Length", str(len(body)))
        req.end_headers()
        req.wfile.write(body)

    with _LocalMirrorServer(handler) as srv:
        monkeypatch.setenv("PDF2MSCZ_MODEL_MIRROR_BASE_URL", srv.base_url)
        fake_homr_assets = (
            model_store.ModelAsset(
                "segmentation/segnet.onnx",
                len(seg_bytes),
                hashlib.sha256(seg_bytes).hexdigest(),
                ("https://github.com/liebharc/homr/releases/download/onnx_checkpoints/segnet.onnx.zip",),
                zip_member="segnet.onnx",
            ),
            model_store.ModelAsset(
                "transformer/encoder.onnx",
                len(enc_bytes),
                hashlib.sha256(enc_bytes).hexdigest(),
                ("https://github.com/liebharc/homr/releases/download/onnx_checkpoints/encoder.onnx.zip",),
                zip_member="encoder.onnx",
            ),
            model_store.ModelAsset(
                "transformer/decoder.onnx",
                len(dec_bytes),
                hashlib.sha256(dec_bytes).hexdigest(),
                ("https://github.com/liebharc/homr/releases/download/onnx_checkpoints/decoder.onnx.zip",),
                zip_member="decoder.onnx",
            ),
        )
        monkeypatch.setitem(model_store.PINNED_HOMR_ASSETS, "0.7.1", fake_homr_assets)

        # Case A: Existing v0.7.0 files matching pinned SHA-256 (with no manifest yet) -> adopted with zero downloads & manifest upgraded with sha256
        models_a = tmp_path / "adopt_ok"
        homr_a = models_a / "homr" / "0.7.1"
        (homr_a / "segmentation").mkdir(parents=True)
        (homr_a / "transformer").mkdir(parents=True)
        (homr_a / "segmentation" / "segnet.onnx").write_bytes(seg_bytes)
        (homr_a / "transformer" / "encoder.onnx").write_bytes(enc_bytes)
        (homr_a / "transformer" / "decoder.onnx").write_bytes(dec_bytes)

        mgr_a = ModelManager(
            models_a,
            homr_version="0.7.1",
            ocr_version="3.10.0",
            init_ocr=lambda d: (d / "det.onnx").write_bytes(b"OCR"),
            bundled_models_dir=None,
        )
        st_a = mgr_a.ensure()
        assert st_a.ready is True
        assert requests_seen == []
        manifest_a = json.loads((homr_a / MANIFEST_NAME).read_text(encoding="utf-8"))
        assert manifest_a["sha256"]["segmentation/segnet.onnx"] == hashlib.sha256(seg_bytes).hexdigest()

        # Case B: Existing non-empty corrupt file (b"<html>") -> rejected and re-downloaded cleanly
        models_b = tmp_path / "adopt_corrupt"
        homr_b = models_b / "homr" / "0.7.1"
        (homr_b / "segmentation").mkdir(parents=True)
        (homr_b / "transformer").mkdir(parents=True)
        (homr_b / "segmentation" / "segnet.onnx").write_bytes(b"<html>corrupt captive portal</html>")
        (homr_b / "transformer" / "encoder.onnx").write_bytes(enc_bytes)
        (homr_b / "transformer" / "decoder.onnx").write_bytes(dec_bytes)

        mgr_b = ModelManager(
            models_b,
            homr_version="0.7.1",
            ocr_version="3.10.0",
            init_ocr=lambda d: (d / "det.onnx").write_bytes(b"OCR"),
            bundled_models_dir=None,
        )
        st_b = mgr_b.ensure()
        assert st_b.ready is True
        assert requests_seen == ["/segnet.onnx.zip"]
        assert (homr_b / "segmentation" / "segnet.onnx").read_bytes() == seg_bytes
        manifest_b = json.loads((homr_b / MANIFEST_NAME).read_text(encoding="utf-8"))
        assert manifest_b["sha256"]["segmentation/segnet.onnx"] == hashlib.sha256(seg_bytes).hexdigest()


def test_pinned_assets_contract_matches_installed_homr_and_rapidocr() -> None:
    import homr.number_recognition as homr_num_rec
    import homr.segmentation.config as homr_seg_cfg
    import homr.staff_relations as homr_staff_rel
    import homr.transformer.configs as homr_tr_cfg
    from rapidocr.inference_engine.base import FileInfo, InferSession
    from rapidocr.utils.typings import EngineType, LangCls, LangDet, LangRec, ModelType, OCRVersion, TaskType

    from pdf2musescore.engines.homr_engine import get_engine_version, get_rapidocr_version, sanitize_version
    from pdf2musescore.model_store import (
        HOMR_MIRROR_V2_RELEASE_BASE,
        MODEL_MIRROR_RELEASE_BASE,
        PINNED_HOMR_ASSETS,
        PINNED_RAPIDOCR_ASSETS,
    )

    homr_ver = sanitize_version(get_engine_version())
    assert homr_ver in PINNED_HOMR_ASSETS, f"Installed homr {homr_ver} missing from PINNED_HOMR_ASSETS"
    expected_homr_rel = {
        f"segmentation/{Path(homr_seg_cfg.segnet_path_onnx).name}",
        f"transformer/{Path(homr_tr_cfg.default_config.filepaths.encoder_path).name}",
        f"transformer/{Path(homr_tr_cfg.default_config.filepaths.decoder_path).name}",
        f"staff_relations/{Path(homr_staff_rel.model_path).name}",
        f"staff_relations/{Path(homr_staff_rel.horizontal_model_path).name}",
        f"number_recognition/{Path(homr_num_rec.model_path).name}",
    }
    pinned_homr = PINNED_HOMR_ASSETS[homr_ver]
    assert len(pinned_homr) == 6
    pinned_homr_rel = {a.rel_path for a in pinned_homr}
    assert pinned_homr_rel == expected_homr_rel

    for asset in pinned_homr:
        assert asset.zip_member == Path(asset.rel_path).name
        expected_zip_name = f"{Path(asset.rel_path).stem}.zip"
        assert all(not u.endswith(".onnx.zip") for u in asset.urls)
        assert any(u.endswith(f"/{expected_zip_name}") for u in asset.urls)
        assert any(u.startswith(HOMR_MIRROR_V2_RELEASE_BASE) for u in asset.urls)

    assert "0.7.1" not in PINNED_HOMR_ASSETS
    assert set(PINNED_HOMR_ASSETS) == {homr_ver}

    ocr_ver = sanitize_version(get_rapidocr_version())
    assert ocr_ver in PINNED_RAPIDOCR_ASSETS, f"Installed rapidocr {ocr_ver} missing from PINNED_RAPIDOCR_ASSETS"
    for ocr_asset in PINNED_RAPIDOCR_ASSETS[ocr_ver]:
        assert ocr_asset.urls and all(u.startswith(MODEL_MIRROR_RELEASE_BASE) for u in ocr_asset.urls)
    pinned_ocr_by_name = {a.rel_path: a.sha256 for a in PINNED_RAPIDOCR_ASSETS[ocr_ver]}

    expected_infos = [
        FileInfo(
            engine_type=EngineType.ONNXRUNTIME,
            ocr_version=OCRVersion.PPOCRV6,
            task_type=TaskType.DET,
            lang_type=LangDet.CH,
            model_type=ModelType.SMALL,
        ),
        FileInfo(
            engine_type=EngineType.ONNXRUNTIME,
            ocr_version=OCRVersion.PPOCRV6,
            task_type=TaskType.REC,
            lang_type=LangRec.CH,
            model_type=ModelType.SMALL,
        ),
        FileInfo(
            engine_type=EngineType.ONNXRUNTIME,
            ocr_version=OCRVersion.PPOCRV4,
            task_type=TaskType.CLS,
            lang_type=LangCls.CH,
            model_type=ModelType.MOBILE,
        ),
    ]
    for fi in expected_infos:
        meta = InferSession.get_model_url(fi)
        fname = Path(str(meta["model_dir"])).name
        sha = str(meta["SHA256"]).lower()
        assert fname in pinned_ocr_by_name, f"RapidOCR asset {fname} missing from PINNED_RAPIDOCR_ASSETS"
        assert pinned_ocr_by_name[fname] == sha, f"SHA-256 mismatch for {fname}"


def test_concurrent_ensure_waiter_receives_live_progress_and_cancels_under_250ms(tmp_path: Path) -> None:
    lock_held = threading.Event()
    release_t1 = threading.Event()
    t2_cancel = threading.Event()
    t2_progress: list[tuple[int, int]] = []
    t2_exc: list[BaseException] = []
    t2_cancel_elapsed: list[float] = []

    def slow_homr(seg_dir: Path, tr_dir: Path) -> None:
        lock_held.set()
        (seg_dir / "segnet.onnx").write_bytes(b"S" * 512)
        # Wait until Thread 2 has observed progress and cancelled, or safety timeout
        release_t1.wait(timeout=3.0)
        (tr_dir / "encoder.onnx").write_bytes(b"E" * 512)
        (tr_dir / "decoder.onnx").write_bytes(b"D" * 512)

    mgr1 = _make_fake_manager(tmp_path / "shared", homr_dl=slow_homr, poll_interval=0.01)
    mgr2 = _make_fake_manager(tmp_path / "shared", homr_dl=slow_homr, poll_interval=0.01)

    t1 = threading.Thread(target=mgr1.ensure)
    t1.start()
    assert lock_held.wait(timeout=2.0)

    got_progress = threading.Event()

    def on_t2_progress(done: int, total: int) -> None:
        t2_progress.append((done, total))
        if done > 0:
            got_progress.set()

    def run_t2() -> None:
        try:
            mgr2.ensure(progress=on_t2_progress, is_cancelled=t2_cancel.is_set)
        except BaseException as exc:
            t2_exc.append(exc)

    t2 = threading.Thread(target=run_t2)
    t2.start()

    # Wait until Thread 2 receives live progress broadcast while waiting on _MODEL_DOWNLOAD_LOCK
    assert got_progress.wait(timeout=2.0), "Waiting thread did not receive live progress updates"
    assert any(done >= 512 and total > 0 for done, total in t2_progress)

    # Trigger cancellation on Thread 2 and measure response latency (< 250 ms)
    t0 = time.monotonic()
    t2_cancel.set()
    t2.join(timeout=2.0)
    elapsed = time.monotonic() - t0
    t2_cancel_elapsed.append(elapsed)

    release_t1.set()
    t1.join(timeout=3.0)

    assert not t2.is_alive()
    assert len(t2_exc) == 1 and isinstance(t2_exc[0], CancelledError)
    assert t2_cancel_elapsed[0] < 0.25, f"Cancellation took {t2_cancel_elapsed[0]:.3f}s (expected < 0.25s)"


def test_create_rapidocr_reader_offline_socket_guard_and_explicit_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket
    import sys
    from types import ModuleType
    from pdf2musescore.model_store import create_rapidocr_reader

    def block_network(*args, **kwargs):
        raise socket.gaierror(11004, "getaddrinfo failed")

    monkeypatch.setattr(socket, "getaddrinfo", block_network)
    monkeypatch.setattr(socket.socket, "connect", block_network)
    monkeypatch.setenv("PDF2MSCZ_BUNDLED_MODELS_DIR", "none")

    captured: dict[str, object] = {}

    class _FakeOCRVersion:
        PPOCRV4 = "PP-OCRv4"

    class _FakeRapidOCR:
        def __init__(self, params=None):
            captured["params"] = dict(params or {})

    fake_mod = ModuleType("rapidocr")
    fake_mod.OCRVersion = _FakeOCRVersion
    fake_mod.RapidOCR = _FakeRapidOCR
    monkeypatch.setitem(sys.modules, "rapidocr", fake_mod)

    ocr_dir = tmp_path / "rapidocr" / "3.10.0"
    ocr_dir.mkdir(parents=True)
    reader = create_rapidocr_reader(ocr_dir)
    assert isinstance(reader, _FakeRapidOCR)
    params = captured["params"]
    assert params["Det.model_path"] == str(ocr_dir / "PP-OCRv6_det_small.onnx")
    assert params["Det.limit_type"] == "max"
    assert params["Det.limit_side_len"] == 2048
    assert params["Cls.model_path"] == str(ocr_dir / "ch_ppocr_mobile_v2.0_cls_mobile.onnx")
    assert params["Cls.ocr_version"] == _FakeOCRVersion.PPOCRV4
    assert params["Rec.model_path"] == str(ocr_dir / "PP-OCRv6_rec_small.onnx")
    assert not any(
        k.startswith("EngineConfig.onnxruntime.") and k.endswith("_num_threads")
        for k in params
    )


def test_download_and_verify_asset_ssl_fallback_and_fast_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import io
    import ssl
    import urllib.error

    from pdf2musescore.model_store import ModelAsset, download_and_verify_asset

    payload = b"verified-model-bytes-for-ssl-fallback"
    asset = ModelAsset(
        rel_path="segmentation/test_ssl.onnx",
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        urls=(
            "https://github.com/liebharc/homr/releases/download/onnx_checkpoints/test_ssl.onnx",
            "https://github.com/tomermayost/pdf2musescore/releases/download/models-v1/test_ssl.onnx",
        ),
    )

    class _FakeResp(io.BytesIO):
        def __init__(self, data: bytes) -> None:
            super().__init__(data)
            self.headers = {"Content-Length": str(len(data))}

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            self.close()

    # 1. Primary SSL cert error -> open_https_with_fallback retries once with fallback and succeeds
    from pdf2musescore.model_store import _TrustedModelRedirectHandler

    calls: list[str] = []
    seen_handler_types: list[type] = []

    def fake_open_with_fallback(req, *, timeout=60.0, handlers=()):
        calls.append(req.full_url)
        seen_handler_types.extend(type(h) for h in handlers)
        return _FakeResp(payload)

    monkeypatch.setattr("pdf2musescore.model_store.open_https_with_fallback", fake_open_with_fallback)
    staged = download_and_verify_asset(asset, tmp_path / "stage_ok", max_attempts=3, retry_backoff=10.0)
    assert staged.read_bytes() == payload
    assert len(calls) == 1
    assert seen_handler_types == [_TrustedModelRedirectHandler]

    # 2. Persistent SSLCertVerificationError fails fast without retry sleeps or leftover .part files
    ssl_calls: list[str] = []
    sleeps: list[float] = []

    def fake_open_ssl_fail(req, *, timeout=60.0, handlers=()):
        ssl_calls.append(req.full_url)
        raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "unable to get issuer certificate"))

    monkeypatch.setattr("pdf2musescore.model_store.open_https_with_fallback", fake_open_ssl_fail)
    monkeypatch.setattr("pdf2musescore.model_store._cancellable_sleep", lambda s, _c: sleeps.append(s))

    with pytest.raises(ModelDownloadError, match="SSL certificate verification failed") as exc_info:
        download_and_verify_asset(asset, tmp_path / "stage_fail", max_attempts=3, retry_backoff=10.0)
    assert exc_info.value.is_ssl_error is True
    assert len(ssl_calls) == 1
    assert sleeps == []
    assert not list((tmp_path / "stage_fail").rglob("*.part"))


def test_primary_sha256_mismatch_logs_warning_and_fails_over_to_models_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import hashlib
    from pdf2musescore.model_store import ModelAsset, download_and_verify_asset

    monkeypatch.delenv("PDF2MSCZ_MODEL_MIRROR_BASE_URL", raising=False)
    good_payload = b"HOMR_100_ENCODER_VERIFIED_" * 200
    bad_payload = b"CORRUPTED_PRIMARY_BYTES___" * 200
    good_zip = _make_zip_bytes("encoder_617.onnx", good_payload)
    bad_zip = _make_zip_bytes("encoder_617.onnx", bad_payload)
    hits: list[str] = []

    def handler(req):
        hits.append(req.path)
        body = bad_zip if req.path == "/upstream/encoder_617.zip" else good_zip
        req.send_response(200)
        req.send_header("Content-Length", str(len(body)))
        req.end_headers()
        req.wfile.write(body)

    with _LocalMirrorServer(handler) as srv:
        asset = ModelAsset(
            rel_path="transformer/encoder_617.onnx",
            size_bytes=len(good_payload),
            sha256=hashlib.sha256(good_payload).hexdigest(),
            urls=(
                f"{srv.base_url}/upstream/encoder_617.zip",
                f"{srv.base_url}/models-v2/encoder_617.zip",
            ),
            zip_member="encoder_617.onnx",
        )
        with caplog.at_level("WARNING", logger="pdf2musescore.model_store"):
            staged = download_and_verify_asset(
                asset,
                tmp_path / ".staging",
                max_attempts=1,
                allow_local_http=True,
            )

    assert staged.read_bytes() == good_payload
    assert hits == ["/upstream/encoder_617.zip", "/models-v2/encoder_617.zip"]
    assert "Integrity check failed for transformer/encoder_617.onnx" in caplog.text
    assert "failing over to next mirror" in caplog.text


def test_sibling_version_reuse_on_upgrade_and_stale_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import hashlib
    import json
    from pdf2musescore import model_store

    seg_bytes = b"SHARED_SEGNET_308_" * 50
    enc_bytes = b"ENC_617_" * 40
    dec_bytes = b"DEC_617_" * 40
    sr_v_bytes = b"STAFF_REL_V_" * 30
    sr_h_bytes = b"STAFF_REL_H_" * 30
    num_bytes = b"NUMBERS_V1_" * 30

    zip_map = {
        "/segnet_308.zip": _make_zip_bytes("segnet_308.onnx", seg_bytes),
        "/encoder_617.zip": _make_zip_bytes("encoder_617.onnx", enc_bytes),
        "/decoder_617.zip": _make_zip_bytes("decoder_617.onnx", dec_bytes),
        "/staff_rel_v.zip": _make_zip_bytes("staff_rel_v.onnx", sr_v_bytes),
        "/staff_rel_h.zip": _make_zip_bytes("staff_rel_h.onnx", sr_h_bytes),
        "/numbers_v1.zip": _make_zip_bytes("numbers_v1.onnx", num_bytes),
    }
    http_hits: list[str] = []

    def handler(req):
        http_hits.append(req.path)
        body = zip_map.get(req.path)
        if body is None:
            req.send_response(404)
            req.end_headers()
            return
        req.send_response(200)
        req.send_header("Content-Length", str(len(body)))
        req.end_headers()
        req.wfile.write(body)

    def _asset(rel: str, data: bytes, stem: str) -> model_store.ModelAsset:
        return model_store.ModelAsset(
            rel_path=rel,
            size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            urls=(f"https://github.com/liebharc/homr/releases/download/onnx_checkpoints/{stem}.zip",),
            zip_member=Path(rel).name,
        )

    fake_100 = (
        _asset("segmentation/segnet_308.onnx", seg_bytes, "segnet_308"),
        _asset("transformer/encoder_617.onnx", enc_bytes, "encoder_617"),
        _asset("transformer/decoder_617.onnx", dec_bytes, "decoder_617"),
        _asset("staff_relations/staff_rel_v.onnx", sr_v_bytes, "staff_rel_v"),
        _asset("staff_relations/staff_rel_h.onnx", sr_h_bytes, "staff_rel_h"),
        _asset("number_recognition/numbers_v1.onnx", num_bytes, "numbers_v1"),
    )

    models_dir = tmp_path / "models"
    old_dir = models_dir / "homr" / "0.7.1"
    (old_dir / "segmentation").mkdir(parents=True)
    (old_dir / "transformer").mkdir(parents=True)
    (old_dir / "segmentation" / "segnet_308.onnx").write_bytes(seg_bytes)
    (old_dir / "transformer" / "encoder_509.onnx").write_bytes(b"old-509-enc")
    # Hidden dot-dir and empty sibling dir must be ignored cleanly by _try_reuse_from_sibling
    (models_dir / "homr" / ".tmp_hidden" / "segmentation").mkdir(parents=True)
    (models_dir / "homr" / "0.6.0").mkdir(parents=True)

    with _LocalMirrorServer(handler) as srv:
        monkeypatch.setenv("PDF2MSCZ_MODEL_MIRROR_BASE_URL", srv.base_url)
        monkeypatch.setitem(model_store.PINNED_HOMR_ASSETS, "1.0.0", fake_100)
        progress_events: list[tuple[int, int]] = []
        mgr = ModelManager(
            models_dir,
            homr_version="1.0.0",
            ocr_version="3.10.0",
            init_ocr=lambda d: (d / "det.onnx").write_bytes(b"OCR"),
            bundled_models_dir=None,
        )
        with caplog.at_level("INFO", logger="pdf2musescore.model_store"):
            st = mgr.ensure(progress=lambda d, t: progress_events.append((d, t)))

    assert st.ready is True
    assert "/segnet_308.zip" not in http_hits
    assert sorted(http_hits) == [
        "/decoder_617.zip",
        "/encoder_617.zip",
        "/numbers_v1.zip",
        "/staff_rel_h.zip",
        "/staff_rel_v.zip",
    ]
    assert (models_dir / "homr" / "1.0.0" / "segmentation" / "segnet_308.onnx").read_bytes() == seg_bytes
    assert not old_dir.exists()
    assert not (models_dir / "homr" / "0.6.0").exists()
    manifest = json.loads((models_dir / "homr" / "1.0.0" / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert len(manifest["sha256"]) == 6
    assert "Reused verified segmentation/segnet_308.onnx model from prior version cache (0.7.1 -> 1.0.0)" in caplog.text
    assert progress_events


def test_sibling_reuse_corrupt_toctou_oserror_cancel_and_enospc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import errno
    import hashlib
    from pdf2musescore import model_store

    payload = b"SEGNET_DATA_" * 40
    sha = hashlib.sha256(payload).hexdigest()
    asset = model_store.ModelAsset(
        rel_path="segmentation/segnet.onnx",
        size_bytes=len(payload),
        sha256=sha,
        urls=("https://github.com/liebharc/homr/releases/download/onnx_checkpoints/segnet.zip",),
        zip_member="segnet.onnx",
    )
    zip_bytes = _make_zip_bytes("segnet.onnx", payload)

    def handler(req):
        req.send_response(200)
        req.send_header("Content-Length", str(len(zip_bytes)))
        req.end_headers()
        req.wfile.write(zip_bytes)

    # 1. Corrupt sibling same-size file -> skipped, downloaded cleanly
    models_1 = tmp_path / "m1"
    sib_1 = models_1 / "homr" / "0.7.1" / "segmentation" / "segnet.onnx"
    sib_1.parent.mkdir(parents=True)
    sib_1.write_bytes(b"X" * len(payload))
    mgr_1 = ModelManager(models_1, homr_version="1.0.0", ocr_version="3.10.0", bundled_models_dir=None)
    assert mgr_1._try_reuse_from_sibling(
        engine="homr", ver_dir=mgr_1.homr_dir, asset=asset, staging_root=tmp_path / "st1", is_cancelled=lambda: False
    ) is None

    # 2. TOCTOU corruption during copy -> logs warning, unlinks staged file, falls back to download
    sib_1.write_bytes(payload)
    real_copy = model_store._copy_file_cancellable
    monkeypatch.setattr(
        model_store,
        "_copy_file_cancellable",
        lambda src, dst, cancel: dst.write_bytes(b"tampered" + b"0" * (len(payload) - 8)),
    )
    with _LocalMirrorServer(handler) as srv:
        monkeypatch.setenv("PDF2MSCZ_MODEL_MIRROR_BASE_URL", srv.base_url)
        monkeypatch.setitem(model_store.PINNED_HOMR_ASSETS, "1.0.0", (asset,))
        mgr_toctou = ModelManager(
            models_1,
            homr_version="1.0.0",
            ocr_version="3.10.0",
            init_ocr=lambda d: (d / "det.onnx").write_bytes(b"OCR"),
            bundled_models_dir=None,
        )
        with caplog.at_level("WARNING", logger="pdf2musescore.model_store"):
            assert mgr_toctou.ensure().ready is True
    assert "failed verification; falling back to download" in caplog.text
    assert (models_1 / "homr" / "1.0.0" / "segmentation" / "segnet.onnx").read_bytes() == payload

    # 3. Non-ENOSPC OSError during copy -> logs warning and returns None
    # Re-create sibling cache (mgr_toctou.ensure() pruned 0.7.1 after 1.0.0 verified)
    sib_1.parent.mkdir(parents=True, exist_ok=True)
    sib_1.write_bytes(payload)
    monkeypatch.setattr(
        model_store,
        "_copy_file_cancellable",
        lambda *_a: (_ for _ in ()).throw(OSError(errno.EIO, "i/o error")),
    )
    caplog.clear()
    with caplog.at_level("WARNING", logger="pdf2musescore.model_store"):
        assert mgr_toctou._try_reuse_from_sibling(
            engine="homr", ver_dir=mgr_toctou.homr_dir, asset=asset, staging_root=tmp_path / "st3", is_cancelled=lambda: False
        ) is None
    assert "falling back to download" in caplog.text

    # 4. ENOSPC during copy -> raises ModelDownloadError with errno_code=ENOSPC immediately
    monkeypatch.setattr(
        model_store,
        "_copy_file_cancellable",
        lambda *_a: (_ for _ in ()).throw(OSError(errno.ENOSPC, "no space left")),
    )
    with pytest.raises(ModelDownloadError, match="no space left") as ei_enospc:
        mgr_toctou._try_reuse_from_sibling(
            engine="homr", ver_dir=mgr_toctou.homr_dir, asset=asset, staging_root=tmp_path / "st4", is_cancelled=lambda: False
        )
    assert ei_enospc.value.errno_code == errno.ENOSPC

    # 5. Mid-copy cancellation in _copy_file_cancellable -> raises CancelledError and removes staged file
    monkeypatch.setattr(model_store, "_copy_file_cancellable", real_copy)
    cancel_calls = {"n": 0}

    def _cancel_mid() -> bool:
        cancel_calls["n"] += 1
        return cancel_calls["n"] >= 2

    st5 = tmp_path / "st5"
    with pytest.raises(CancelledError):
        mgr_toctou._try_reuse_from_sibling(
            engine="homr", ver_dir=mgr_toctou.homr_dir, asset=asset, staging_root=st5, is_cancelled=_cancel_mid
        )
    assert not (st5 / asset.rel_path).exists()


def test_issue138_frozen_unpinned_version_pins_and_reuses_segnet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import hashlib
    import json
    from types import SimpleNamespace
    from pdf2musescore import config as cfg_mod
    from pdf2musescore import model_store
    from pdf2musescore.engines import homr_engine

    model_store.clear_frozen_version_warning_cache()

    seg_bytes = b"SEGNET_SHARED_" * 30
    enc_bytes = b"ENC_100_" * 30
    dec_bytes = b"DEC_100_" * 30
    sr_v_bytes = b"SR_V_100_" * 30
    sr_h_bytes = b"SR_H_100_" * 30
    num_bytes = b"NUM_100_" * 30

    def _asset(rel: str, name: str, data: bytes) -> model_store.ModelAsset:
        return model_store.ModelAsset(
            rel,
            len(data),
            hashlib.sha256(data).hexdigest(),
            (f"https://github.com/liebharc/homr/releases/download/onnx_checkpoints/{name}.zip",),
            zip_member=f"{name}.onnx",
        )

    fake_100 = (
        _asset("segmentation/segnet_308.onnx", "segnet_308", seg_bytes),
        _asset("transformer/encoder_617.onnx", "encoder_617", enc_bytes),
        _asset("transformer/decoder_617.onnx", "decoder_617", dec_bytes),
        _asset("staff_relations/staff_relations_pdmx2.onnx", "staff_relations_pdmx2", sr_v_bytes),
        _asset("staff_relations/staff_pieces_h1.onnx", "staff_pieces_h1", sr_h_bytes),
        _asset("number_recognition/numbers_v1.onnx", "numbers_v1", num_bytes),
    )
    zip_table = {
        "/segnet_308.zip": _make_zip_bytes("segnet_308.onnx", seg_bytes),
        "/encoder_617.zip": _make_zip_bytes("encoder_617.onnx", enc_bytes),
        "/decoder_617.zip": _make_zip_bytes("decoder_617.onnx", dec_bytes),
        "/staff_relations_pdmx2.zip": _make_zip_bytes("staff_relations_pdmx2.onnx", sr_v_bytes),
        "/staff_pieces_h1.zip": _make_zip_bytes("staff_pieces_h1.onnx", sr_h_bytes),
        "/numbers_v1.zip": _make_zip_bytes("numbers_v1.onnx", num_bytes),
    }
    requests_seen: list[str] = []

    def handler(req):
        requests_seen.append(req.path)
        body = zip_table.get(req.path)
        if body is None:
            req.send_response(404)
            req.end_headers()
            return
        req.send_response(200)
        req.send_header("Content-Length", str(len(body)))
        req.end_headers()
        req.wfile.write(body)

    # Plant exact #138 state: valid 3-file models/homr/0.7.1 manifest WITH sha256
    models_dir = tmp_path / "models"
    old_dir = models_dir / "homr" / "0.7.1"
    (old_dir / "segmentation").mkdir(parents=True)
    (old_dir / "transformer").mkdir(parents=True)
    (old_dir / "segmentation" / "segnet_308.onnx").write_bytes(seg_bytes)
    (old_dir / "transformer" / "encoder_509.onnx").write_bytes(b"OLD_ENC")
    (old_dir / "transformer" / "decoder_509.onnx").write_bytes(b"OLD_DEC")
    (old_dir / MANIFEST_NAME).write_text(
        json.dumps({
            "version": "0.7.1",
            "files": {
                "segmentation/segnet_308.onnx": len(seg_bytes),
                "transformer/encoder_509.onnx": 7,
                "transformer/decoder_509.onnx": 7,
            },
            "sha256": {
                "segmentation/segnet_308.onnx": hashlib.sha256(seg_bytes).hexdigest(),
                "transformer/encoder_509.onnx": hashlib.sha256(b"OLD_ENC").hexdigest(),
                "transformer/decoder_509.onnx": hashlib.sha256(b"OLD_DEC").hexdigest(),
            },
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(cfg_mod, "is_frozen", lambda: True)
    monkeypatch.setattr(model_store, "get_engine_version", lambda: "0.7.1")
    monkeypatch.setattr(homr_engine, "get_engine_version", lambda: "0.7.1")
    monkeypatch.setattr(model_store, "PINNED_HOMR_ASSETS", {"1.0.0": fake_100})

    fake_seg_cfg = SimpleNamespace(segnet_path_onnx="C:/ro/segnet_308.onnx", segnet_path_onnx_fp16="C:/ro/s16.onnx")
    fake_main = SimpleNamespace(segnet_path_onnx="C:/ro/segnet_308.onnx", segnet_path_onnx_fp16="C:/ro/s16.onnx")
    fake_inf = SimpleNamespace(segnet_path_onnx="C:/ro/segnet_308.onnx", segnet_path_onnx_fp16="C:/ro/s16.onnx")
    fake_tr_cfg = SimpleNamespace(
        default_config=SimpleNamespace(filepaths=SimpleNamespace(encoder_path="C:/ro/e.onnx", decoder_path="C:/ro/d.onnx"))
    )

    with _LocalMirrorServer(handler) as srv:
        monkeypatch.setenv("PDF2MSCZ_MODEL_MIRROR_BASE_URL", srv.base_url)
        with caplog.at_level("WARNING", logger="pdf2musescore.model_store"):
            mgr = ModelManager(
                models_dir,
                ocr_version="3.10.0",
                init_ocr=lambda d: (d / "det.onnx").write_bytes(b"OCR"),
                bundled_models_dir=None,
            )
            assert mgr.homr_version == "1.0.0"
            assert mgr.status().ready is False
            assert mgr.ensure().ready is True
            hdir, _ = homr_engine.configure_model_cache(
                models_dir,
                rapidocr_version="3.10.0",
                homr_main=fake_main,
                homr_seg_cfg=fake_seg_cfg,
                homr_seg_inf=fake_inf,
                homr_tr_cfg=fake_tr_cfg,
            )
            assert hdir == models_dir / "homr" / "1.0.0"

    # Warning emitted exactly once despite both ModelManager and configure_model_cache resolving
    fallback_warns = [r.message for r in caplog.records if "resolved unpinned homr version" in r.message]
    assert len(fallback_warns) == 1
    # segnet_308 was reused locally; only the other 5 assets were downloaded
    assert "/segnet_308.zip" not in requests_seen
    assert sorted(requests_seen) == sorted([
        "/encoder_617.zip",
        "/decoder_617.zip",
        "/staff_relations_pdmx2.zip",
        "/staff_pieces_h1.zip",
        "/numbers_v1.zip",
    ])
    manifest_100 = json.loads((models_dir / "homr" / "1.0.0" / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert len(manifest_100["sha256"]) == 6
    assert not old_dir.exists()


def test_verify_manifest_completeness_and_zero_redownload_adoption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import json
    from pdf2musescore import model_store

    a_bytes = b"ASSET_A_" * 20
    b_bytes = b"ASSET_B_" * 20
    a_asset = model_store.ModelAsset(
        "sub/a.onnx",
        len(a_bytes),
        hashlib.sha256(a_bytes).hexdigest(),
        ("https://github.com/liebharc/homr/releases/download/onnx_checkpoints/a.zip",),
        zip_member="a.onnx",
    )
    b_asset = model_store.ModelAsset(
        "sub/b.onnx",
        len(b_bytes),
        hashlib.sha256(b_bytes).hexdigest(),
        ("https://github.com/liebharc/homr/releases/download/onnx_checkpoints/b.zip",),
        zip_member="b.onnx",
    )
    monkeypatch.setattr(model_store, "PINNED_HOMR_ASSETS", {"1.0.0": (a_asset, b_asset)})

    models_dir = tmp_path / "models"
    ver_dir = models_dir / "homr" / "1.0.0"
    (ver_dir / "sub").mkdir(parents=True)
    (ver_dir / "sub" / "a.onnx").write_bytes(a_bytes)
    (ver_dir / "sub" / "b.onnx").write_bytes(b_bytes)
    # Partial manifest missing sub/b.onnx, plus leftover .staging dir
    (ver_dir / MANIFEST_NAME).write_text(
        json.dumps({
            "version": "1.0.0",
            "files": {"sub/a.onnx": len(a_bytes)},
            "sha256": {"sub/a.onnx": a_asset.sha256},
        }),
        encoding="utf-8",
    )
    (ver_dir / ".staging").mkdir()
    (ver_dir / ".staging" / "junk.part").write_bytes(b"stale")

    mgr = ModelManager(
        models_dir,
        homr_version="1.0.0",
        ocr_version="3.10.0",
        init_ocr=lambda d: (d / "det.onnx").write_bytes(b"OCR"),
        bundled_models_dir=None,
    )
    st = mgr.status()
    assert st.ready is False
    assert st.missing == ("homr/sub/b.onnx", "rapidocr")

    # Wrong size in manifest for sub/b.onnx also marks it missing (deduplicated)
    (ver_dir / MANIFEST_NAME).write_text(
        json.dumps({
            "version": "1.0.0",
            "files": {"sub/a.onnx": len(a_bytes), "sub/b.onnx": len(b_bytes) + 5},
            "sha256": {"sub/a.onnx": a_asset.sha256, "sub/b.onnx": b_asset.sha256},
        }),
        encoding="utf-8",
    )
    assert mgr._homr_missing() == ["homr/sub/b.onnx"]

    # When both files on disk already verify SHA-256, ensure() downloads ZERO files and cleans .staging
    requests_seen: list[str] = []
    with _LocalMirrorServer(lambda req: requests_seen.append(req.path)) as srv:
        monkeypatch.setenv("PDF2MSCZ_MODEL_MIRROR_BASE_URL", srv.base_url)
        assert mgr.ensure().ready is True
    assert requests_seen == []
    assert not (ver_dir / ".staging").exists()
    manifest_after = json.loads((ver_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest_after["files"] == {"sub/a.onnx": len(a_bytes), "sub/b.onnx": len(b_bytes)}

    # Missing file on disk (even when manifest lists expected size) is detected
    (ver_dir / "sub" / "b.onnx").unlink()
    assert mgr._homr_missing() == ["homr/sub/b.onnx"]

