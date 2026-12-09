"""Integration test: build the standalone executable and verify bundled models & cold-cache provisioning."""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import threading
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from pdf2musescore import __version__
from pdf2musescore.model_store import MANIFEST_NAME, PINNED_HOMR_ASSETS, PINNED_RAPIDOCR_ASSETS, sha256_file

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "tmp" / "dist" / "pdf2musescore" / "pdf2musescore.exe"
SETUP_EXE = ROOT / "tmp" / "dist" / f"pdf2musescore-{__version__}-setup-x64.exe"

pytestmark = pytest.mark.integration


def _needs_rebuild() -> bool:
    if not EXE.is_file():
        return True
    exe_mtime = EXE.stat().st_mtime
    watched = [ROOT / "packaging" / "pdf2musescore.spec", *(ROOT / "src" / "pdf2musescore").rglob("*.py")]
    return any(p.stat().st_mtime > exe_mtime for p in watched)


def _prepare_local_homr_mirror_dir() -> Path | None:
    """Return a directory containing the 3 pinned homr 0.7.1 .onnx.zip files, or None if unavailable."""
    mirror_v1 = ROOT / "tmp" / "models_mirror_v1"
    expected_zips = [f"{Path(a.rel_path).name}.zip" for a in PINNED_HOMR_ASSETS["0.7.1"]]
    if mirror_v1.is_dir() and all((mirror_v1 / z).is_file() for z in expected_zips):
        return mirror_v1

    cached_homr = ROOT / "tmp" / "models" / "homr" / "0.7.1"
    if cached_homr.is_dir() and all((cached_homr / a.rel_path).is_file() for a in PINNED_HOMR_ASSETS["0.7.1"]):
        out_dir = ROOT / "tmp" / "packaging_test_mirror"
        out_dir.mkdir(parents=True, exist_ok=True)
        for asset in PINNED_HOMR_ASSETS["0.7.1"]:
            src = cached_homr / asset.rel_path
            zpath = out_dir / f"{src.name}.zip"
            if not zpath.is_file():
                with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
                    zf.write(src, arcname=src.name)
        return out_dir

    return None


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        return None


def test_build_and_smoke_run():
    if _needs_rebuild():
        pyinstaller = ROOT / ".venv" / "Scripts" / "pyinstaller.exe"
        res = subprocess.run(
            [
                str(pyinstaller),
                str(ROOT / "packaging" / "pdf2musescore.spec"),
                "--distpath", str(ROOT / "tmp" / "dist"),
                "--workpath", str(ROOT / "tmp" / "build"),
                "--noconfirm",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert res.returncode == 0, res.stderr

    assert EXE.is_file()
    internal = EXE.parent / "_internal"
    assert list(internal.glob("homr-*.dist-info")), "homr dist-info metadata must be bundled for version display"
    assert list(internal.glob("rapidocr-*.dist-info")), "rapidocr dist-info metadata must be bundled for cache versioning"
    assert list(internal.glob("truststore-*.dist-info")), "truststore dist-info metadata must be bundled for Windows SSL"
    assert (internal / "certifi" / "cacert.pem").is_file(), "certifi cacert.pem must be bundled for SSL fallback"
    assert (internal / "pdf2musescore" / "assets" / "icon.ico").is_file()
    assert (internal / "pdf2musescore" / "assets" / "icon.png").is_file()

    internal_homr = internal / "homr"
    assert not list(internal_homr.rglob("*.onnx")), "homr .onnx models should not be bundled in the installer"
    internal_ocr = internal / "rapidocr"
    assert not list(internal_ocr.rglob("*.onnx")), "rapidocr .onnx models should not be inside _internal/rapidocr"

    bundled_ocr = internal / "bundled_models" / "rapidocr" / "3.10.0"
    assert bundled_ocr.is_dir(), f"Missing bundled RapidOCR models at {bundled_ocr}"
    assert (bundled_ocr / "MODEL_LICENSES.md").is_file(), "MODEL_LICENSES.md must be bundled alongside RapidOCR models"
    for asset in PINNED_RAPIDOCR_ASSETS["3.10.0"]:
        target = bundled_ocr / asset.rel_path
        assert target.is_file(), f"Missing bundled RapidOCR asset: {target}"
        assert target.stat().st_size == asset.size_bytes
        assert sha256_file(target) == asset.sha256

    res = subprocess.run([str(EXE), "--version"], timeout=30)
    assert res.returncode == 0
    res_self = subprocess.run([str(EXE), "--self-test"], timeout=60)
    assert res_self.returncode == 0

    # Unconditional Store-mode cold-cache unreachable-mirror test (always runs on CI too)
    unreach_models = ROOT / "tmp" / "packaging_unreach_models"
    unreach_logs = ROOT / "tmp" / "packaging_unreach_logs"
    shutil.rmtree(unreach_models, ignore_errors=True)
    shutil.rmtree(unreach_logs, ignore_errors=True)
    env_unreach = dict(os.environ)
    env_unreach["PDF2MSCZ_MODEL_MIRROR_BASE_URL"] = "http://127.0.0.1:1"
    env_unreach["PDF2MSCZ_MODELS_DIR"] = str(unreach_models)
    env_unreach["PDF2MSCZ_LOG_DIR"] = str(unreach_logs)
    env_unreach["PDF2MSCZ_STORE_MODE"] = "1"
    res_unreach = subprocess.run(
        [str(EXE), "--download-models", "--no-ui"],
        env=env_unreach,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_unreach.returncode == 1
    unreach_log_file = unreach_logs / "pdf2musescore.log"
    assert unreach_log_file.is_file()
    assert "modelscope.cn" not in unreach_log_file.read_text(encoding="utf-8", errors="replace").lower()

    # Store-mode cold-cache happy-path test against an ephemeral local mirror server
    mirror_dir = _prepare_local_homr_mirror_dir()
    if mirror_dir is not None:
        cold_models = ROOT / "tmp" / "packaging_cold_models"
        cold_logs = ROOT / "tmp" / "packaging_cold_logs"
        shutil.rmtree(cold_models, ignore_errors=True)
        shutil.rmtree(cold_logs, ignore_errors=True)

        handler_cls = functools.partial(_QuietHandler, directory=str(mirror_dir))
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            env_cold = dict(os.environ)
            env_cold["PDF2MSCZ_MODEL_MIRROR_BASE_URL"] = f"http://127.0.0.1:{port}"
            env_cold["PDF2MSCZ_MODELS_DIR"] = str(cold_models)
            env_cold["PDF2MSCZ_LOG_DIR"] = str(cold_logs)
            env_cold["PDF2MSCZ_STORE_MODE"] = "1"
            res_cold = subprocess.run(
                [str(EXE), "--download-models", "--no-ui"],
                env=env_cold,
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert res_cold.returncode == 0, f"stderr={res_cold.stderr}\nstdout={res_cold.stdout}"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

        # RapidOCR stayed in read-only _internal/bundled_models and was NOT duplicated into writable cache
        assert not (cold_models / "rapidocr").exists()
        homr_manifest = cold_models / "homr" / "0.7.1" / MANIFEST_NAME
        assert homr_manifest.is_file()
        manifest_data = json.loads(homr_manifest.read_text(encoding="utf-8"))
        assert len(manifest_data.get("sha256", {})) == 3
        cold_log_file = cold_logs / "pdf2musescore.log"
        assert cold_log_file.is_file()
        assert "modelscope.cn" not in cold_log_file.read_text(encoding="utf-8", errors="replace").lower()

    if SETUP_EXE.is_file():
        assert 1_000_000 < SETUP_EXE.stat().st_size < 135_000_000
