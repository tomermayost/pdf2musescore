"""Application entry point."""

from __future__ import annotations

import logging
import sys

from pdf2musescore import AUTHOR_CREDIT, __version__
from pdf2musescore.config import AppConfig, ConfigError, is_msix_package, load_config
from pdf2musescore.diagnostics import install_crash_handlers, install_stdio_capture, log_environment
from pdf2musescore.engines.homr_engine import CancelledError, get_engine_version, get_rapidocr_version
from pdf2musescore.logging_setup import setup_logging
from pdf2musescore.model_store import ModelManager
from pdf2musescore.runtime_perf import configure_inference_runtime

_SELF_TEST_MODULES: tuple[str, ...] = (
    "pdf2musescore.bug_report",
    "pdf2musescore.config",
    "pdf2musescore.deps",
    "pdf2musescore.diagnostics",
    "pdf2musescore.engines",
    "pdf2musescore.engines.base",
    "pdf2musescore.engines.homr_engine",
    "pdf2musescore.exporters",
    "pdf2musescore.exporters.musescore",
    "pdf2musescore.fs_utils",
    "pdf2musescore.fullscore",
    "pdf2musescore.fullscore.align",
    "pdf2musescore.fullscore.align.key_harmony",
    "pdf2musescore.fullscore.align.merge",
    "pdf2musescore.fullscore.align.page_align",
    "pdf2musescore.fullscore.align.rhythm_repair",
    "pdf2musescore.fullscore.align.sidecar",
    "pdf2musescore.fullscore.align.staff_reconcile",
    "pdf2musescore.fullscore.chunking",
    "pdf2musescore.fullscore.homr_patch",
    "pdf2musescore.fullscore.instruments",
    "pdf2musescore.fullscore.runner",
    "pdf2musescore.fullscore.staves",
    "pdf2musescore.gui",
    "pdf2musescore.install_detect",
    "pdf2musescore.instrument_names",
    "pdf2musescore.instrument_ocr",
    "pdf2musescore.logging_setup",
    "pdf2musescore.model_store",
    "pdf2musescore.musicxml",
    "pdf2musescore.musicxml.merge",
    "pdf2musescore.musicxml.meter",
    "pdf2musescore.musicxml.parts",
    "pdf2musescore.musicxml.pitch_clef",
    "pdf2musescore.musicxml.sanitize",
    "pdf2musescore.musicxml.titles",
    "pdf2musescore.musicxml.tuplets",
    "pdf2musescore.musicxml.xml_utils",
    "pdf2musescore.net_ssl",
    "pdf2musescore.ocr",
    "pdf2musescore.options",
    "pdf2musescore.pipeline",
    "pdf2musescore.preferences",
    "pdf2musescore.rehearsal",
    "pdf2musescore.release_notes",
    "pdf2musescore.runtime_perf",
    "pdf2musescore.sections",
    "pdf2musescore.tempo",
    "pdf2musescore.ui_copy",
    "pdf2musescore.ui_download",
    "pdf2musescore.ui_error_dialog",
    "pdf2musescore.ui_guide",
    "pdf2musescore.ui_popups",
    "pdf2musescore.ui_theme",
    "pdf2musescore.ui_widgets",
    "pdf2musescore.updater",
    "pdf2musescore.win_dnd",
    "pdf2musescore.xml_common",
)


def _run_download_models(config: AppConfig, log: logging.Logger, *, no_ui: bool) -> int:
    try:
        manager = ModelManager(config.models_dir)
        st = manager.status()
        if st.ready:
            log.info("AI models already present and verified (%s, %s)", st.homr_dir, st.ocr_dir)
            return 0
        if no_ui:
            last_bucket = [-1]

            def _log_progress(done_b: int, total_b: int) -> None:
                pct = min(100, int(100 * done_b / max(total_b, 1)))
                bucket = pct // 10
                if bucket != last_bucket[0]:
                    last_bucket[0] = bucket
                    log.info(
                        "Downloading AI models: %.0f / ~%.0f MB (%d%%)",
                        done_b / 1e6,
                        max(total_b, 1) / 1e6,
                        pct,
                    )

            manager.ensure(progress=_log_progress)
            return 0
        from pdf2musescore.ui_download import run_download_window

        return int(run_download_window(manager))
    except CancelledError:
        log.info("AI model download cancelled by user")
        return 2
    except Exception:
        log.exception("AI model download failed")
        return 1


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if "--version" in args:
        if sys.stdout is not None:
            print(f"pdf2musescore {__version__} (homr {get_engine_version()}) ({AUTHOR_CREDIT})")
        return 0
    if "--self-test" in args:
        import importlib
        import ssl
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import certifi
        import cv2  # noqa: F401
        import homr.main
        import homr.music_xml
        import homr.number_recognition as homr_num_rec
        import homr.segmentation.config as homr_seg_cfg
        import homr.segmentation.inference_segnet as homr_seg_inf
        import homr.staff_relations as homr_staff_rel
        import homr.transformer.configs as homr_tr_cfg
        import musicxml_instruments
        import onnxruntime as ort
        import pypdfium2  # noqa: F401
        import rapidocr  # noqa: F401
        import truststore  # noqa: F401
        from PIL import ImageTk  # noqa: F401

        from pdf2musescore.engines.homr_engine import configure_model_cache
        from pdf2musescore.model_store import PINNED_HOMR_ASSETS, PINNED_RAPIDOCR_ASSETS
        from pdf2musescore.net_ssl import create_merged_ssl_context, create_primary_ssl_context
        from pdf2musescore.ui_theme import get_assets_dir

        for mod_name in _SELF_TEST_MODULES:
            importlib.import_module(mod_name)

        def _check(cond: bool, msg: str) -> None:
            if not cond:
                raise RuntimeError(f"Self-test failed: {msg}")

        assets = get_assets_dir()
        _check((assets / "icon.ico").is_file(), "icon.ico missing")
        _check((assets / "icon.png").is_file(), "icon.png missing")
        _check(Path(certifi.where()).is_file(), "certifi cacert.pem missing")
        for ssl_ctx in (create_primary_ssl_context(), create_merged_ssl_context()):
            _check(ssl_ctx.verify_mode == ssl.CERT_REQUIRED, "SSL verify_mode must be CERT_REQUIRED")
            _check(ssl_ctx.check_hostname is True, "SSL check_hostname must be True")
        _check(len(musicxml_instruments.INSTRUMENT_CATALOG) >= 75, "INSTRUMENT_CATALOG incomplete")
        _check(get_engine_version() != "unknown", "homr engine version unknown")
        _check(get_rapidocr_version() != "unknown", "rapidocr version unknown")
        _check(
            get_engine_version() in PINNED_HOMR_ASSETS,
            f"homr version {get_engine_version()!r} missing from PINNED_HOMR_ASSETS",
        )
        _check(
            get_rapidocr_version() in PINNED_RAPIDOCR_ASSETS,
            f"rapidocr version {get_rapidocr_version()!r} missing from PINNED_RAPIDOCR_ASSETS",
        )
        if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
            meipass_dir = Path(sys._MEIPASS)
            homr_dists = sorted(p.name for p in meipass_dir.glob("homr-*.dist-info"))
            ocr_dists = sorted(p.name for p in meipass_dir.glob("rapidocr-*.dist-info"))
            _check(len(homr_dists) == 1, f"expected exactly 1 homr dist-info in _MEIPASS, found {homr_dists}")
            _check(len(ocr_dists) == 1, f"expected exactly 1 rapidocr dist-info in _MEIPASS, found {ocr_dists}")
        _check(bool(ort.get_available_providers()), "no onnxruntime providers available")

        orig_seg_paths = (
            homr_seg_cfg.segnet_path_onnx,
            homr_seg_cfg.segnet_path_onnx_fp16,
            homr.main.segnet_path_onnx,
            homr.main.segnet_path_onnx_fp16,
            homr_seg_inf.segnet_path_onnx,
            homr_seg_inf.segnet_path_onnx_fp16,
        )
        fp_default = homr_tr_cfg.default_config.filepaths
        orig_tr_attrs = {
            a: getattr(fp_default, a)
            for a in ("encoder_path", "decoder_path", "encoder_path_fp16", "decoder_path_fp16")
        }
        orig_cls_tr_dir = getattr(homr_tr_cfg.FilePaths, "_pdf2musescore_tr_dir", None)
        orig_sr_paths = (homr_staff_rel.model_path, homr_staff_rel.horizontal_model_path)
        orig_sr_init_defaults = homr_staff_rel.StaffRelationModel.__init__.__defaults__
        orig_sr_get_defaults = homr_staff_rel.get_model.__defaults__
        orig_sr_models = dict(homr_staff_rel._models)
        orig_nr_path = homr_num_rec.model_path
        orig_nr_init_defaults = homr_num_rec.NumberReader.__init__.__defaults__
        orig_nr_reader = homr_num_rec._reader
        try:
            with TemporaryDirectory() as td:
                hdir, _ = configure_model_cache(Path(td))
                fresh_fp = homr_tr_cfg.Config().filepaths
                for attr in ("encoder_path", "decoder_path", "encoder_path_fp16", "decoder_path_fp16"):
                    _check(
                        Path(getattr(fresh_fp, attr)).parent == hdir / "transformer",
                        f"transformer {attr} not redirected to {hdir / 'transformer'}",
                    )
                _check(
                    Path(homr_seg_inf.segnet_path_onnx).parent == hdir / "segmentation",
                    f"segnet_path_onnx not redirected to {hdir / 'segmentation'}",
                )
                _check(
                    Path(homr_staff_rel.model_path).parent == hdir / "staff_relations",
                    f"staff_relations.model_path not redirected to {hdir / 'staff_relations'}",
                )
                _check(
                    Path(homr_staff_rel.horizontal_model_path).parent == hdir / "staff_relations",
                    f"staff_relations.horizontal_model_path not redirected to {hdir / 'staff_relations'}",
                )
                _check(
                    homr_staff_rel.StaffRelationModel.__init__.__defaults__ == (homr_staff_rel.model_path,),
                    "StaffRelationModel.__init__.__defaults__ not rebound",
                )
                _check(
                    homr_staff_rel.get_model.__defaults__ == (homr_staff_rel.model_path,),
                    "staff_relations.get_model.__defaults__ not rebound",
                )
                _check(
                    Path(homr_num_rec.model_path).parent == hdir / "number_recognition",
                    f"number_recognition.model_path not redirected to {hdir / 'number_recognition'}",
                )
                _check(
                    homr_num_rec.NumberReader.__init__.__defaults__ == (homr_num_rec.model_path,),
                    "NumberReader.__init__.__defaults__ not rebound",
                )
                _check(Path(fresh_fp.rhythmtokenizer).is_file(), "rhythmtokenizer file missing")
                if getattr(sys, "frozen", False):
                    st = ModelManager(Path(td)).status()
                    _check("rapidocr" not in st.missing, "bundled rapidocr missing in frozen build")
                    _check(
                        not any(m.startswith("rapidocr") for m in st.missing),
                        f"bundled rapidocr assets missing in frozen build: {st.missing}",
                    )
        finally:
            (
                homr_seg_cfg.segnet_path_onnx,
                homr_seg_cfg.segnet_path_onnx_fp16,
                homr.main.segnet_path_onnx,
                homr.main.segnet_path_onnx_fp16,
                homr_seg_inf.segnet_path_onnx,
                homr_seg_inf.segnet_path_onnx_fp16,
            ) = orig_seg_paths
            for attr, val in orig_tr_attrs.items():
                setattr(fp_default, attr, val)
            homr_tr_cfg.FilePaths._pdf2musescore_tr_dir = orig_cls_tr_dir
            homr_staff_rel.model_path, homr_staff_rel.horizontal_model_path = orig_sr_paths
            homr_staff_rel.StaffRelationModel.__init__.__defaults__ = orig_sr_init_defaults
            homr_staff_rel.get_model.__defaults__ = orig_sr_get_defaults
            homr_staff_rel._models.clear()
            homr_staff_rel._models.update(orig_sr_models)
            homr_num_rec.model_path = orig_nr_path
            homr_num_rec.NumberReader.__init__.__defaults__ = orig_nr_init_defaults
            homr_num_rec._reader = orig_nr_reader
        return 0
    try:
        config = load_config()
    except ConfigError as exc:
        setup_logging("INFO")
        logging.getLogger("pdf2musescore").error("Invalid configuration: %s", exc)
        _show_fatal(f"Invalid configuration:\n{exc}")
        return 2
    log = setup_logging(config.log_level, config.log_dir, config.third_party_log_level)
    crash_handle = install_crash_handlers(config.log_dir)
    restore_stdio = install_stdio_capture()
    try:
        configure_inference_runtime(
            cpu_threads=config.cpu_threads,
            background_priority=config.background_priority,
            eager_ort=False,
        )
        log.info(
            "pdf2musescore %s (homr %s) starting (python %s, frozen=%s, msix=%s)",
            __version__,
            get_engine_version(),
            sys.version.split()[0],
            getattr(sys, "frozen", False),
            is_msix_package(),
        )
        log_environment(log)
        if "--download-models" in args:
            return _run_download_models(config, log, no_ui=("--no-ui" in args))
        from pdf2musescore.gui import run_gui
        try:
            run_gui(config)
        except Exception as exc:
            log.exception("Fatal error")
            _show_fatal(str(exc))
            return 1
        return 0
    finally:
        restore_stdio()
        crash_handle.uninstall()


def _show_fatal(message: str) -> None:  # pragma: no cover - UI popup
    try:
        from tkinter import messagebox
        messagebox.showerror("PDF to MuseScore", message)
    except Exception:
        pass


if __name__ == "__main__":  # pragma: no cover
    code = main()
    import os
    os._exit(code)
