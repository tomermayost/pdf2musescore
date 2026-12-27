"""Integration test: build the standalone executable and verify bundled models & cold-cache provisioning."""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from pdf2musescore import __version__
from pdf2musescore.engines.homr_engine import get_engine_version, sanitize_version
from pdf2musescore.model_store import MANIFEST_NAME, PINNED_HOMR_ASSETS, PINNED_RAPIDOCR_ASSETS, sha256_file
from tests.helpers.paths import resolve_local_models_dir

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


def _prepare_local_homr_mirror_dir(homr_ver: str) -> Path | None:
    """Return a directory containing all pinned homr archive .zip files, or None if unavailable."""
    pinned_assets = PINNED_HOMR_ASSETS.get(homr_ver)
    if not pinned_assets:
        return None
    expected_zips = [Path(urlsplit(a.urls[0]).path).name for a in pinned_assets]
    for mirror_cand in (ROOT / "tmp" / "models_mirror_v2", ROOT / "tmp" / "models_mirror_v1"):
        if mirror_cand.is_dir() and all((mirror_cand / z).is_file() for z in expected_zips):
            return mirror_cand

    for models_root in (resolve_local_models_dir(), ROOT / "tmp" / "models"):
        cached_homr = models_root / "homr" / homr_ver
        if cached_homr.is_dir() and all((cached_homr / a.rel_path).is_file() for a in pinned_assets):
            out_dir = ROOT / "tmp" / "packaging_test_mirror"
            out_dir.mkdir(parents=True, exist_ok=True)
            for asset, zip_name in zip(pinned_assets, expected_zips, strict=True):
                src = cached_homr / asset.rel_path
                zpath = out_dir / zip_name
                if not zpath.is_file():
                    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
                        zf.write(src, arcname=asset.zip_member or src.name)
            return out_dir

    return None


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        return None


def test_build_and_smoke_run():
    if _needs_rebuild():
        pyinstaller = Path(sys.executable).parent / "pyinstaller.exe"
        if not pyinstaller.is_file():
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
    expected_homr_ver = next(iter(PINNED_HOMR_ASSETS))
    expected_ocr_ver = next(iter(PINNED_RAPIDOCR_ASSETS))
    homr_dists = sorted(p.name for p in internal.glob("homr-*.dist-info"))
    ocr_dists = sorted(p.name for p in internal.glob("rapidocr-*.dist-info"))
    assert homr_dists == [f"homr-{expected_homr_ver}.dist-info"], f"Expected single pinned homr dist-info, got {homr_dists}"
    assert ocr_dists == [f"rapidocr-{expected_ocr_ver}.dist-info"], f"Expected single pinned rapidocr dist-info, got {ocr_dists}"
    assert list(internal.glob("truststore-*.dist-info")), "truststore dist-info metadata must be bundled for Windows SSL"
    assert (internal / "certifi" / "cacert.pem").is_file(), "certifi cacert.pem must be bundled for SSL fallback"
    assert (internal / "pdf2musescore" / "assets" / "icon.ico").is_file()
    assert (internal / "pdf2musescore" / "assets" / "icon.png").is_file()
    assert (internal / "THIRD_PARTY_NOTICES.txt").is_file(), "THIRD_PARTY_NOTICES.txt must be bundled in _internal"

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
    homr_ver = sanitize_version(get_engine_version())
    mirror_dir = _prepare_local_homr_mirror_dir(homr_ver)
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
        homr_manifest = cold_models / "homr" / homr_ver / MANIFEST_NAME
        assert homr_manifest.is_file()
        manifest_data = json.loads(homr_manifest.read_text(encoding="utf-8"))
        assert len(manifest_data.get("sha256", {})) == len(PINNED_HOMR_ASSETS[homr_ver])
        cold_log_file = cold_logs / "pdf2musescore.log"
        assert cold_log_file.is_file()
        assert "modelscope.cn" not in cold_log_file.read_text(encoding="utf-8", errors="replace").lower()

    if SETUP_EXE.is_file():
        assert 1_000_000 < SETUP_EXE.stat().st_size < 135_000_000


def _setup_stale_dist_info_sim(sim_root: Path) -> tuple[Path, str]:
    """Copy the frozen bundle to ``sim_root/app`` and plant stale #138 metadata."""
    if _needs_rebuild():
        test_build_and_smoke_run()
    homr_ver = next(iter(PINNED_HOMR_ASSETS))
    shutil.rmtree(sim_root, ignore_errors=True)
    sim_app = sim_root / "app"
    shutil.copytree(EXE.parent, sim_app)
    sim_internal = sim_app / "_internal"

    stale_homr = sim_internal / "homr-0.7.1.dist-info"
    stale_homr.mkdir(parents=True)
    (stale_homr / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: homr\nVersion: 0.7.1\n", encoding="utf-8"
    )
    (sim_internal / "rapidocr-3.0.0.dist-info").mkdir(parents=True)
    return sim_app / "pdf2musescore.exe", homr_ver


def _plant_old_homr_071_cache(models_root: Path, homr_ver: str, seg_src: Path | None) -> None:
    seg_asset = PINNED_HOMR_ASSETS[homr_ver][0]
    old_dir = models_root / "homr" / "0.7.1"
    (old_dir / "segmentation").mkdir(parents=True)
    (old_dir / "transformer").mkdir(parents=True)
    if seg_src is not None and seg_src.is_file():
        shutil.copy2(seg_src, old_dir / seg_asset.rel_path)
        seg_size = seg_asset.size_bytes
        seg_sha = seg_asset.sha256
    else:
        stub = b"STUB_SEGNET_071"
        (old_dir / seg_asset.rel_path).write_bytes(stub)
        seg_size = len(stub)
        seg_sha = "0" * 64
    (old_dir / "transformer" / "encoder_pytorch_model_509.onnx").write_bytes(b"OLD_ENC")
    (old_dir / "transformer" / "decoder_pytorch_model_509.onnx").write_bytes(b"OLD_DEC")
    (old_dir / MANIFEST_NAME).write_text(
        json.dumps({
            "version": "0.7.1",
            "files": {
                seg_asset.rel_path: seg_size,
                "transformer/encoder_pytorch_model_509.onnx": 7,
                "transformer/decoder_pytorch_model_509.onnx": 7,
            },
            "sha256": {
                seg_asset.rel_path: seg_sha,
                "transformer/encoder_pytorch_model_509.onnx": "1" * 64,
                "transformer/decoder_pytorch_model_509.onnx": "2" * 64,
            },
        }),
        encoding="utf-8",
    )


def test_frozen_stale_dist_info_unreachable_mirror():
    """Always-run CI test: stale homr-0.7.1 + empty rapidocr-3.0.0 still target pinned 1.0.0."""
    sim_root = ROOT / "tmp" / "packaging_upgrade_sim"
    sim_exe, homr_ver = _setup_stale_dist_info_sim(sim_root)
    unreach_models = sim_root / "unreach_models"
    unreach_logs = sim_root / "unreach_logs"
    _plant_old_homr_071_cache(unreach_models, homr_ver, seg_src=None)
    env_unreach = dict(os.environ)
    env_unreach["PDF2MSCZ_MODEL_MIRROR_BASE_URL"] = "http://127.0.0.1:1"
    env_unreach["PDF2MSCZ_MODELS_DIR"] = str(unreach_models)
    env_unreach["PDF2MSCZ_LOG_DIR"] = str(unreach_logs)
    env_unreach["PDF2MSCZ_STORE_MODE"] = "1"
    res_unreach = subprocess.run(
        [str(sim_exe), "--download-models", "--no-ui"],
        env=env_unreach,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_unreach.returncode == 1
    log_text = (unreach_logs / "pdf2musescore.log").read_text(encoding="utf-8", errors="replace")
    assert f"env[homr] = {homr_ver}" in log_text
    assert "Multiple distributions found for 'homr'" in log_text
    assert f"Missing or invalid homr {homr_ver} model file(s)" in log_text
    assert "Missing or invalid homr 0.7.1 model file(s)" not in log_text
    shutil.rmtree(sim_root / "app", ignore_errors=True)
    shutil.rmtree(unreach_models, ignore_errors=True)


def test_frozen_stale_dist_info_full_mirror():
    """Local mirror test: stale #138 install reuses segnet_308, provisions 1.0.0, and prunes 0.7.1."""
    homr_ver = next(iter(PINNED_HOMR_ASSETS))
    mirror_dir = _prepare_local_homr_mirror_dir(homr_ver)
    if mirror_dir is None:
        pytest.skip(f"Local homr {homr_ver} mirror cache unavailable (e.g. CI runner without cached ONNX weights).")

    sim_root = ROOT / "tmp" / "packaging_upgrade_sim_mirror"
    sim_exe, _ = _setup_stale_dist_info_sim(sim_root)
    seg_asset = PINNED_HOMR_ASSETS[homr_ver][0]
    real_seg = None
    for cand_root in (resolve_local_models_dir(), ROOT / "tmp" / "models"):
        cand_seg = cand_root / "homr" / homr_ver / seg_asset.rel_path
        if cand_seg.is_file() and cand_seg.stat().st_size == seg_asset.size_bytes:
            real_seg = cand_seg
            break

    cold_models = sim_root / "cold_models"
    cold_logs = sim_root / "cold_logs"
    _plant_old_homr_071_cache(cold_models, homr_ver, seg_src=real_seg)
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
            [str(sim_exe), "--download-models", "--no-ui"],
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

    manifest_path = cold_models / "homr" / homr_ver / MANIFEST_NAME
    assert manifest_path.is_file()
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest_data.get("sha256", {})) == len(PINNED_HOMR_ASSETS[homr_ver])
    assert not (cold_models / "homr" / "0.7.1").exists()
    cold_log = (cold_logs / "pdf2musescore.log").read_text(encoding="utf-8", errors="replace")
    if real_seg is not None:
        assert f"Reused verified {seg_asset.rel_path}" in cold_log
    shutil.rmtree(sim_root / "app", ignore_errors=True)
    shutil.rmtree(cold_models, ignore_errors=True)
