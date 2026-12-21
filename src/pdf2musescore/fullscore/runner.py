"""Page-level OMR runner for Full Score Mode."""

from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2

from ..diagnostics import memory_snapshot
from ..engines.base import OmrError
from ..engines.homr_engine import CancelledError, PageFailure, configure_model_cache
from ..rehearsal import PositionedRehearsal
from ..runtime_perf import ensure_inference_runtime_configured
from ..tempo import PositionedTempo, TempoMarking, extract_system_band_annotations
from .align import PageSidecar, write_page_sidecar
from .chunking import detect_system_barlines_with_skew, staff_barlines_from_system
from .homr_patch import DEFAULT_TARGET_WIDTH, fullscore_homr_context
from .instruments import extract_instrument_labels
from .staves import flatten_filter_and_extend_staves

log = logging.getLogger(__name__)

_PAGE_NUM_RE = re.compile(r"page_(\d+)", re.IGNORECASE)


def _parse_page_number(img_path: Path, fallback_idx: int) -> int:
    m = _PAGE_NUM_RE.search(img_path.stem)
    if m:
        return int(m.group(1))
    return fallback_idx


def _is_non_music_page_error(exc: Exception) -> bool:
    if type(exc).__name__ == "NoStaffDetectedError":
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "no staffs found",
            "no noteheads or clefs found",
            "no staves found",
        )
    )


def _default_load_homr_modules() -> dict[str, Any]:  # pragma: no cover - integration imports
    import homr.main as hmain
    import homr.music_xml_generator as hxml
    import homr.resize as hresize
    import homr.staff_parsing as hsp
    from homr.model import MultiStaff
    from homr.transformer.configs import Config

    return {
        "main": hmain,
        "xml": hxml,
        "resize": hresize,
        "staff_parsing": hsp,
        "MultiStaff": MultiStaff,
        "Config": Config,
    }


def extract_page_header_markings(
    img_path: Path,
    *,
    top_staff_y: float,
    median_gap: float,
    sys_min_x: float = 0.0,
    sys_max_x: float = 0.0,
    ocr_reader: Any = None,
    ocr_dir: Path | None = None,
) -> tuple[TempoMarking | None, list[PositionedTempo], list[PositionedRehearsal]]:
    """Extract rehearsal marks and positioned tempos/expressions above ``top_staff_y`` in one OCR pass."""
    if top_staff_y < 25:
        return None, [], []
    page_img = cv2.imread(str(img_path))
    if page_img is None:
        log.warning("Could not read %s for header OCR", img_path)
        return None, [], []

    h_px = page_img.shape[0]
    y_bot = max(1, min(int(top_staff_y) + 8, h_px))
    min_reh_y = max(0, int(top_staff_y) - int(max(170.0, median_gap * 2.2)))
    max_reh_y = int(top_staff_y - max(15.0, 0.15 * median_gap))
    res = extract_system_band_annotations(
        page_img,
        0,
        y_bot,
        sys_min_x=float(sys_min_x),
        sys_max_x=float(sys_max_x),
        expr_min_y=min_reh_y,
        unboxed_min_y=min_reh_y,
        unboxed_max_y=max_reh_y,
        ocr_reader=ocr_reader,
        ocr_dir=ocr_dir,
        source_name=Path(img_path).name,
    )
    primary_tempo: TempoMarking | None = None
    for pt in res.tempos:
        if not pt.tempo.is_expression:
            primary_tempo = pt.tempo
            break
    return primary_tempo, res.tempos, res.rehearsal_marks


def _init_fullscore_homr_and_ocr(
    homr_modules: dict[str, Any] | None,
    models_dir: Path | None,
    ocr_reader_factory: Callable[[Path | None], Any] | None,
    is_cancelled: Callable[[], bool],
) -> tuple[dict[str, Any], Path | None, Any, Any, Any]:
    """Load homr modules, provision/configure OCR models, and construct processing arguments."""
    if homr_modules is None:  # pragma: no cover - real model provisioning
        ensure_inference_runtime_configured()
        mods = _default_load_homr_modules()
    else:
        mods = homr_modules
    hmain = mods["main"]
    hxml = mods["xml"]

    ocr_ver_dir: Path | None = None
    if homr_modules is None:  # pragma: no cover - real model provisioning
        import onnxruntime as ort

        from ..config import is_frozen
        from ..model_store import ModelManager, create_rapidocr_reader, patched_homr_download_timeout

        ort.set_default_logger_severity(3)
        if models_dir is not None:
            mgr = ModelManager(models_dir)
            if not mgr.status().ready:
                mgr.ensure(is_cancelled=is_cancelled)
            _, ocr_ver_dir = configure_model_cache(models_dir)
        else:
            if is_frozen():
                raise OmrError("Packaged build requires an explicit writable models_dir.")
            with patched_homr_download_timeout():
                hmain.download_weights(segnet_use_gpu=False, transformer_use_gpu=False, coreml_encoder=False)

        # homr page and staff parsing run sequentially on a single worker thread, so lazy
        # initialization of homr.staff_relations._models and homr.number_recognition._reader
        # after path redirection is race-free.
        try:
            import homr.number_recognition as hnum
        except ImportError:
            hnum = None
        if hnum is not None:
            hnum_path = getattr(hnum, "model_path", None)
            if not hnum_path or not Path(hnum_path).is_file():
                log.warning(
                    "homr number_recognition model missing at %s; "
                    "time-signature numerators and multi-rest counts will degrade",
                    hnum_path,
                )

    ocr_reader: Any = None
    if ocr_reader_factory is not None:
        ocr_reader = ocr_reader_factory(ocr_ver_dir)
    elif homr_modules is None:  # pragma: no cover - real RapidOCR init
        ocr_reader = create_rapidocr_reader(ocr_ver_dir, models_dir=models_dir)

    cfg = hmain.ProcessingConfig(
        enable_debug=False,
        enable_cache=False,
        write_staff_positions=False,
        read_staff_positions=False,
        selected_staff=-1,
        transformer_use_gpu=False,
        segnet_use_gpu=False,
        coreml_encoder=False,
        title_detection=False,
    )
    xargs = hxml.XmlGeneratorArguments(large_page=False, metronome=None, tempo=None)
    return mods, ocr_ver_dir, ocr_reader, cfg, xargs


def _detect_page_barlines_for_chunking(
    preprocessed_img: Any,
    kept_staffs: Sequence[Any],
    pno: int,
    enable_staff_chunking: bool,
) -> tuple[list[Any], float, float]:
    """Detect system barlines for staff chunking, falling back to single-pass OMR on failure."""
    if not enable_staff_chunking:
        return [], 0.0, 0.0
    try:
        bls, y_mid, dx_per_dy = detect_system_barlines_with_skew(preprocessed_img, kept_staffs)
        return bls, y_mid, dx_per_dy
    except Exception as exc:
        log.warning(
            "System barline detection failed on page %d (%s); using single-pass OMR",
            pno,
            exc,
        )
        return [], 0.0, 0.0


def _process_fullscore_page(
    img_path: Path,
    idx: int,
    total_pages: int,
    *,
    pno: int,
    cfg: Any,
    xargs: Any,
    hmain: Any,
    hsp: Any,
    hxml: Any,
    multi_staff_cls: Any,
    tr_config_cls: Any,
    ocr_reader: Any,
    ocr_ver_dir: Path | None,
    enable_staff_chunking: bool,
    active_page: dict[str, Any],
) -> tuple[str, Any]:
    """Run detection, OCR, OMR, MusicXML generation, and sidecar persistence for one page."""
    log.info("Full score OMR: page %d/%d (%s, %s)", idx, total_pages, img_path.name, memory_snapshot())
    started = time.monotonic()
    debug_obj = None
    try:
        multi_staffs, preprocessed_img, debug_obj, _title_future, raw_staff_count, to_input_image = (
            hmain.detect_staffs_in_image(str(img_path), cfg)
        )
        log.info(
            "Page %d detection: raw_staff_count=%d, initial MultiStaff counts=%s",
            pno,
            raw_staff_count,
            [len(ms.staffs) for ms in multi_staffs],
        )

        layout = flatten_filter_and_extend_staves(multi_staffs, to_input_image)
        if not layout.kept_staffs:
            log.info("Skipping non-music/cover page %d (%s): 0 staves kept", pno, img_path.name)
            return "skip", pno

        labels = extract_instrument_labels(
            img_path,
            layout.staff_cys,
            layout.crop_x,
            layout.median_gap,
            layout.y_lo,
            layout.y_hi,
            ocr_reader=ocr_reader,
            ocr_dir=ocr_ver_dir,
        )

        in_sys_min_x, _ = to_input_image((float(layout.sys_min_x), 0.0))
        in_sys_max_x, _ = to_input_image((float(layout.sys_max_x), 0.0))
        tempo, positioned_tempos, rehearsal_marks = extract_page_header_markings(
            img_path,
            top_staff_y=layout.top_staff_y,
            median_gap=layout.median_gap,
            sys_min_x=float(in_sys_min_x),
            sys_max_x=float(in_sys_max_x),
            ocr_reader=ocr_reader,
            ocr_dir=ocr_ver_dir,
        )

        active_page["idx"] = idx
        active_page["staff_count"] = len(layout.kept_staffs)
        bls, y_mid, dx_per_dy = _detect_page_barlines_for_chunking(
            preprocessed_img, layout.kept_staffs, pno, enable_staff_chunking
        )
        active_page["barlines"] = bls
        active_page["barlines_y_mid"] = y_mid
        active_page["barlines_skew"] = dx_per_dy

        full_system = [multi_staff_cls(layout.kept_staffs, [])]
        tr_cfg = tr_config_cls()
        tr_cfg.use_gpu_inference = False
        tr_cfg.use_coreml_encoder = False

        result_staffs = hsp.parse_staffs(
            debug_obj,
            full_system,
            preprocessed_img,
            config=tr_cfg,
            selected_staff=-1,
            page_to_input_image=to_input_image,
        )

        xml_el = hxml.generate_xml(xargs, result_staffs, title=f"Page {pno}")
        xml_path = img_path.with_suffix(".musicxml")
        ET.ElementTree(xml_el).write(xml_path, encoding="unicode", xml_declaration=True)

        in_barline_xs: tuple[int, ...] = ()
        if active_page["barlines"] and layout.kept_staffs:
            top_bls = staff_barlines_from_system(
                active_page["barlines"],
                layout.kept_staffs[0],
                y_mid=float(active_page["barlines_y_mid"]),
                dx_per_dy=float(active_page["barlines_skew"]),
            )
            top_y_ref = float(getattr(layout.kept_staffs[0], "min_y", 0.0))
            in_barline_xs = tuple(
                int(round(to_input_image((float(bx), top_y_ref))[0]))
                for bx in top_bls
            )

        write_page_sidecar(
            PageSidecar(
                page_number=pno,
                staff_count=len(layout.kept_staffs),
                staff_cys=layout.staff_cys,
                staff_y_norms=layout.staff_y_norms,
                labels=labels,
                sys_min_x=int(in_sys_min_x),
                sys_max_x=int(in_sys_max_x),
                crop_x=layout.crop_x,
                tempo=tempo,
                positioned_tempos=tuple(positioned_tempos),
                rehearsal_marks=tuple(rehearsal_marks),
                barline_xs=in_barline_xs,
            ),
            xml_path,
        )
        log.info(
            "Full score page %d/%d done in %.2fs -> %s (%d staves)",
            idx,
            total_pages,
            time.monotonic() - started,
            xml_path.name,
            len(layout.kept_staffs),
        )
        return "ok", xml_path
    except CancelledError:
        raise
    except Exception as exc:
        elapsed = time.monotonic() - started
        if _is_non_music_page_error(exc):
            log.info(
                "Skipping non-music/cover page %d (%s) after %.2fs: %s",
                pno,
                img_path.name,
                elapsed,
                exc,
            )
            return "skip", pno
        log.error(
            "Full score OMR failed on page %d (%s) after %.2fs: %s: %s",
            pno,
            img_path.name,
            elapsed,
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        return "fail", PageFailure(pno, img_path.name, type(exc).__name__, str(exc) or type(exc).__name__)
    finally:
        if debug_obj is not None and hasattr(debug_obj, "clean_debug_files_from_previous_runs"):
            try:
                debug_obj.clean_debug_files_from_previous_runs()
            except Exception:
                pass


def run_fullscore_homr(
    image_paths: Sequence[Path],
    *,
    page_cb: Callable[[int, int], None] | None = None,
    staff_cb: Callable[[int, int, int, int], None] | None = None,
    is_cancelled: Callable[[], bool] = lambda: False,
    target_width: int = DEFAULT_TARGET_WIDTH,
    segnet_step_size: int = 320,
    min_notehead_size: int = 4,
    preprocess_mode: str = "auto",
    enable_staff_chunking: bool = True,
    models_dir: Path | None = None,
    homr_modules: dict[str, Any] | None = None,
    ocr_reader_factory: Callable[[Path | None], Any] | None = None,
) -> list[Path]:
    """Run Full Score Mode OMR on ``image_paths`` inside a scoped homr patch context."""
    if is_cancelled():
        raise CancelledError("Conversion aborted by user.")

    mods, ocr_ver_dir, ocr_reader, cfg, xargs = _init_fullscore_homr_and_ocr(
        homr_modules, models_dir, ocr_reader_factory, is_cancelled
    )
    hmain = mods["main"]
    hxml = mods["xml"]
    hresize = mods["resize"]
    hsp = mods["staff_parsing"]
    multi_staff_cls = mods["MultiStaff"]
    tr_config_cls = mods["Config"]

    outputs: list[Path] = []
    failures: list[PageFailure] = []
    skipped_pages: list[int] = []
    total_pages = len(image_paths)

    active_page: dict[str, Any] = {
        "idx": 1,
        "staff_count": 0,
        "barlines": [],
        "barlines_y_mid": 0.0,
        "barlines_skew": 0.0,
    }

    def _barlines_for_staff(staff: Any) -> list[int]:
        bls = active_page["barlines"]
        if not bls:
            return []
        return staff_barlines_from_system(
            bls,
            staff,
            y_mid=float(active_page["barlines_y_mid"]),
            dx_per_dy=float(active_page["barlines_skew"]),
        )

    def _on_staff_progress(staff_idx: int) -> None:
        if staff_cb is not None and active_page["staff_count"] > 0:
            staff_cb(
                active_page["idx"],
                total_pages,
                min(active_page["staff_count"], staff_idx + 1),
                active_page["staff_count"],
            )

    with fullscore_homr_context(
        target_width=int(target_width),
        segnet_step_size=int(segnet_step_size),
        min_notehead_size=int(min_notehead_size),
        preprocess_mode=preprocess_mode,
        enable_staff_chunking=enable_staff_chunking,
        barlines_provider=_barlines_for_staff,
        is_cancelled=is_cancelled,
        staff_progress_cb=_on_staff_progress,
        homr_resize=hresize,
        homr_staff_parsing=hsp,
        homr_main=hmain,
    ):
        for idx, img in enumerate(image_paths, start=1):
            img_path = Path(img)
            if is_cancelled():
                raise CancelledError("Conversion aborted by user.")
            if page_cb is not None:
                page_cb(idx, total_pages)

            pno = _parse_page_number(img_path, idx)
            status, payload = _process_fullscore_page(
                img_path,
                idx,
                total_pages,
                pno=pno,
                cfg=cfg,
                xargs=xargs,
                hmain=hmain,
                hsp=hsp,
                hxml=hxml,
                multi_staff_cls=multi_staff_cls,
                tr_config_cls=tr_config_cls,
                ocr_reader=ocr_reader,
                ocr_ver_dir=ocr_ver_dir,
                enable_staff_chunking=enable_staff_chunking,
                active_page=active_page,
            )
            if status == "ok":
                outputs.append(payload)
            elif status == "skip":
                skipped_pages.append(payload)
            else:
                failures.append(payload)

    if skipped_pages:
        log.info("Skipped %d non-music page(s): %s", len(skipped_pages), skipped_pages)
    if failures and outputs:
        summary = "; ".join(f.format_summary() for f in failures)
        log.warning("%d of %d full-score page(s) failed: %s", len(failures), total_pages, summary)
    elif not outputs:
        if failures:
            summary = "; ".join(f.format_summary() for f in failures)
            raise OmrError(f"homr could not read any of the {total_pages} full-score page(s): {summary}")
        raise OmrError(f"No music staves found across {total_pages} selected full-score page(s).")

    return sorted(outputs)
