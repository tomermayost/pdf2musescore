import logging
from pathlib import Path

from pdf2musescore import __main__ as entry
from pdf2musescore import config as cfgmod
from pdf2musescore import gui
from pdf2musescore.logging_setup import _HANDLER_TAG


def _cleanup_handlers():
    for target in (logging.getLogger("pdf2musescore"), logging.getLogger()):
        for h in list(target.handlers):
            if getattr(h, _HANDLER_TAG, False):
                target.removeHandler(h)
                h.close()


def test_main_ok(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("PDF2MSCZ_LOG_DIR", str(tmp_path / "logs"))
    seen = []
    monkeypatch.setattr(gui, "run_gui", lambda c: seen.append(c))
    try:
        assert entry.main([]) == 0 and seen
    finally:
        _cleanup_handlers()
    log_text = (tmp_path / "logs" / "pdf2musescore.log").read_text(encoding="utf-8")
    assert "Environment diagnostic info:" in log_text
    assert "Runtime CPU governor configured:" in log_text
    assert "env[cpu_topology] =" in log_text
    assert "env[runtime_perf] =" in log_text
    assert (tmp_path / "logs" / "crash.log").is_file()


def test_main_version(capsys):
    assert entry.main(["--version"]) == 0
    out = capsys.readouterr().out
    assert "By Tomer Mayost" in out
    assert "(homr " in out


def test_main_self_test():
    import homr.main as hmain
    import homr.number_recognition as hnr
    import homr.segmentation.config as hsc
    import homr.segmentation.inference_segnet as hsi
    import homr.staff_relations as hsr
    import homr.transformer.configs as htc

    fp = htc.default_config.filepaths
    snap_seg = (
        hsc.segnet_path_onnx,
        hsc.segnet_path_onnx_fp16,
        hmain.segnet_path_onnx,
        hmain.segnet_path_onnx_fp16,
        hsi.segnet_path_onnx,
        hsi.segnet_path_onnx_fp16,
    )
    snap_tr = (fp.encoder_path, fp.decoder_path, fp.encoder_path_fp16, fp.decoder_path_fp16)
    snap_tr_dir = getattr(htc.FilePaths, "_pdf2musescore_tr_dir", None)
    snap_sr = (
        hsr.model_path,
        hsr.horizontal_model_path,
        hsr.StaffRelationModel.__init__.__defaults__,
        hsr.get_model.__defaults__,
        dict(hsr._models),
    )
    snap_nr = (hnr.model_path, hnr.NumberReader.__init__.__defaults__, hnr._reader)

    assert entry.main(["--self-test"]) == 0

    assert (
        hsc.segnet_path_onnx,
        hsc.segnet_path_onnx_fp16,
        hmain.segnet_path_onnx,
        hmain.segnet_path_onnx_fp16,
        hsi.segnet_path_onnx,
        hsi.segnet_path_onnx_fp16,
    ) == snap_seg
    assert (fp.encoder_path, fp.decoder_path, fp.encoder_path_fp16, fp.decoder_path_fp16) == snap_tr
    assert getattr(htc.FilePaths, "_pdf2musescore_tr_dir", None) == snap_tr_dir
    assert (
        hsr.model_path,
        hsr.horizontal_model_path,
        hsr.StaffRelationModel.__init__.__defaults__,
        hsr.get_model.__defaults__,
        dict(hsr._models),
    ) == snap_sr
    assert (hnr.model_path, hnr.NumberReader.__init__.__defaults__, hnr._reader) == snap_nr


def test_main_self_test_rejects_unpinned_or_duplicate_frozen_dist_info(monkeypatch, tmp_path):
    import pytest

    monkeypatch.setattr(entry, "get_engine_version", lambda: "0.7.1")
    with pytest.raises(RuntimeError, match="PINNED_HOMR_ASSETS"):
        entry.main(["--self-test"])

    monkeypatch.setattr(entry, "get_engine_version", lambda: "1.0.0")
    monkeypatch.setattr(entry, "get_rapidocr_version", lambda: "3.10.0")
    meipass = tmp_path / "_internal"
    (meipass / "homr-0.7.1.dist-info").mkdir(parents=True)
    (meipass / "homr-1.0.0.dist-info").mkdir(parents=True)
    (meipass / "rapidocr-3.10.0.dist-info").mkdir(parents=True)
    monkeypatch.setattr(entry.sys, "frozen", True, raising=False)
    monkeypatch.setattr(entry.sys, "_MEIPASS", str(meipass), raising=False)
    with pytest.raises(RuntimeError, match="expected exactly 1 homr dist-info"):
        entry.main(["--self-test"])


def test_main_bad_config(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("PDF2MSCZ_LOG_LEVEL", "LOUD")
    monkeypatch.setattr(entry, "_show_fatal", lambda m: None)
    try:
        assert entry.main() == 2
    finally:
        _cleanup_handlers()


def test_main_crash(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("PDF2MSCZ_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(entry, "_show_fatal", lambda m: None)

    def boom(c):
        raise RuntimeError("x")
    monkeypatch.setattr(gui, "run_gui", boom)
    try:
        assert entry.main() == 1
    finally:
        _cleanup_handlers()


def test_main_download_models_modes(monkeypatch, tmp_path):
    from pdf2musescore.engines.homr_engine import CancelledError
    from pdf2musescore.model_store import ModelStatus

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("PDF2MSCZ_LOG_DIR", str(tmp_path / "logs"))

    class _FakeMgr:
        mode = "ready"
        calls = 0

        def __init__(self, models_dir):
            self.models_dir = models_dir

        def status(self):
            ready = _FakeMgr.mode == "ready"
            return ModelStatus(ready=ready, missing=() if ready else ("homr",), homr_dir=tmp_path, ocr_dir=tmp_path)

        def ensure(self, progress=None, is_cancelled=lambda: False):
            _FakeMgr.calls += 1
            if progress:
                progress(0, 100)
                progress(50, 100)
                progress(100, 100)
            if _FakeMgr.mode == "cancel":
                raise CancelledError("aborted")
            if _FakeMgr.mode == "fail":
                raise RuntimeError("network down")
            return ModelStatus(ready=True, missing=(), homr_dir=tmp_path, ocr_dir=tmp_path)

    monkeypatch.setattr(entry, "ModelManager", _FakeMgr)

    try:
        # 1. Already ready -> exits 0 immediately without calling ensure
        _FakeMgr.mode = "ready"
        assert entry.main(["--download-models", "--no-ui"]) == 0
        assert _FakeMgr.calls == 0

        # 2. Headless success -> exits 0 and logs progress buckets
        _FakeMgr.mode = "download"
        assert entry.main(["--download-models", "--no-ui"]) == 0
        assert _FakeMgr.calls == 1

        # 3. Cancelled -> exits 2
        _FakeMgr.mode = "cancel"
        assert entry.main(["--download-models", "--no-ui"]) == 2

        # 4. Unexpected error -> exits 1
        _FakeMgr.mode = "fail"
        assert entry.main(["--download-models", "--no-ui"]) == 1

        # 5. UI mode delegates to run_download_window
        import pdf2musescore.ui_download as ui_dl

        _FakeMgr.mode = "download"
        monkeypatch.setattr(ui_dl, "run_download_window", lambda mgr: 0)
        assert entry.main(["--download-models"]) == 0
    finally:
        _cleanup_handlers()


def test_frozen_data_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(cfgmod.sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert cfgmod.default_data_dir() == tmp_path / "pdf2musescore"
    assert cfgmod.AppConfig().log_dir == tmp_path / "pdf2musescore" / "logs"


def test_dev_data_dir():
    assert cfgmod.default_data_dir() == Path("tmp")


def test_ascii_safe_base_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    assert cfgmod.ascii_safe_base_dir(Path(r"C:\Users\משתמש\AppData")) == tmp_path / "pdf2musescore"
    assert cfgmod.ascii_safe_base_dir(Path(r"C:\Users\alice\AppData")) == Path(r"C:\Users\alice\AppData")
