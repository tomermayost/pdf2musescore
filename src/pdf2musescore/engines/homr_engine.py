"""homr deep-learning OMR engine (renders PDF pages via pypdfium2, preprocesses, and runs homr)."""

from __future__ import annotations

import contextlib
import gc
import logging
import math
import re
import shutil
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..diagnostics import memory_snapshot, resolve_package_version
from ..instrument_names import is_percussion_instrument, is_recognized_instrument_label
from ..instrument_ocr import InstrumentLabel, extract_header_instrument_label, extract_instrument_labels
from ..options import DEFAULT_RENDER_DPI
from ..runtime_perf import ensure_inference_runtime_configured
from .base import CancelledError, OmrEngine, OmrError, OmrMemoryError, OmrRenderError

log = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
SUPPORTED_INPUT_EXTS: tuple[str, ...] = (".pdf", *SUPPORTED_IMAGE_EXTS)

MAX_RENDER_DIM: int = 10_000
MAX_RENDER_PIXELS: int = 60_000_000
MIN_CLAMPED_SLIVER_PX: int = 32
MIN_OOM_RETRY_SHORT_PX: int = 1_000

_CV2_OOM_TOKENS: tuple[str, ...] = (
    "insufficient memory",
    "failed to allocate",
    "outofmemoryerror",
    "out of memory",
)
_INVALID_DIM_USER_MSG = (
    "This PDF page has invalid page dimensions and could not be rendered. "
    "Re-export or print it to a standard page size (such as Letter or A4) and try again."
)
_UNSUPPORTED_DIM_USER_MSG = (
    "This PDF page has unsupported page dimensions and could not be rendered safely. "
    "Re-export or print it to a standard page size (such as Letter or A4) and try again."
)
_EXTREME_ASPECT_USER_MSG = (
    "This PDF page has an unsupported extreme aspect ratio. "
    "Re-export or print it to a standard page size (such as Letter or A4) and try again."
)
_LARGE_PAGE_OOM_USER_MSG = (
    "Not enough free memory to render this large PDF page. "
    "Close other memory-heavy apps, or re-export/split the PDF at a standard page size "
    "(such as Letter or A4) and try again."
)


def is_image_file(path: Path) -> bool:
    """Return True if ``path`` has a supported sheet-music image file extension."""
    return Path(path).suffix.lower() in SUPPORTED_IMAGE_EXTS


def is_supported_input(path: Path) -> bool:
    """Return True if ``path`` is a supported PDF or sheet-music image file."""
    return Path(path).suffix.lower() in SUPPORTED_INPUT_EXTS


def load_pil_image_rgb(path: Path, page_number: int = 1) -> Image.Image:
    """Load an image file (or specific frame of a multi-page TIFF) as RGB with EXIF orientation and white alpha composite."""
    path = Path(path)
    with Image.open(path) as im:
        n_frames = max(1, int(getattr(im, "n_frames", 1)))
        if page_number < 1 or page_number > n_frames:
            raise ValueError(f"Page {page_number} out of range (1..{n_frames})")
        if n_frames > 1:
            im.seek(page_number - 1)
        frame = ImageOps.exif_transpose(im)
        if frame.mode in ("RGBA", "LA") or (frame.mode == "P" and "transparency" in frame.info):
            rgba = frame.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            return bg
        return frame.convert("RGB")


def get_engine_version() -> str:
    """Return the installed homr OMR engine version, or ``'unknown'`` if metadata is missing."""
    return resolve_package_version("homr") or "unknown"


def get_rapidocr_version() -> str:
    """Return the installed rapidocr version, or ``'unknown'`` if metadata is missing."""
    return resolve_package_version("rapidocr") or "unknown"


def prune_stale_version_dirs(parent_dir: Path, keep_version: str) -> list[Path]:
    """Delete cached engine-version directories under ``parent_dir`` except ``keep_version``."""
    parent_dir = Path(parent_dir)
    if not parent_dir.is_dir():
        return []
    removed: list[Path] = []
    for child in sorted(parent_dir.iterdir()):
        if child.is_dir() and child.name != keep_version:
            try:
                shutil.rmtree(child)
                removed.append(child)
                log.info("Removed stale AI model cache directory: %s", child)
            except OSError as exc:
                log.warning("Could not remove stale AI model cache %s: %s", child, exc)
    return removed


def sanitize_version(raw: str) -> str:
    """Normalize an engine version string into a filesystem-safe directory component."""
    cleaned = (raw or "").strip() or "unknown"
    return re.sub(r"[^0-9A-Za-z._-]", "_", cleaned)


_TRANSFORMER_WEIGHT_ATTRS: tuple[str, ...] = (
    "encoder_path",
    "decoder_path",
    "encoder_path_fp16",
    "decoder_path_fp16",
)


def _redirect_transformer_filepaths(filepaths: Any, tr_dir: Path) -> None:
    """Redirect downloadable transformer ONNX weight attributes into ``tr_dir``."""
    for attr in _TRANSFORMER_WEIGHT_ATTRS:
        if hasattr(filepaths, attr):
            setattr(filepaths, attr, str(tr_dir / Path(getattr(filepaths, attr)).name))


_UNSET_MOD: Any = object()


def apply_homr_model_paths(
    seg_dir: Path,
    tr_dir: Path,
    staff_rel_dir: Path | None = None,
    num_rec_dir: Path | None = None,
    *,
    homr_main: Any = None,
    homr_seg_cfg: Any = None,
    homr_seg_inf: Any = None,
    homr_tr_cfg: Any = None,
    homr_staff_rel: Any = _UNSET_MOD,
    homr_num_rec: Any = _UNSET_MOD,
    create_dirs: bool = True,
) -> None:
    """Point homr's segmentation, transformer, staff_relations, and number_recognition paths."""
    eff_staff_rel_dir = (
        Path(staff_rel_dir) if staff_rel_dir is not None else Path(seg_dir).parent / "staff_relations"
    )
    eff_num_rec_dir = (
        Path(num_rec_dir) if num_rec_dir is not None else Path(seg_dir).parent / "number_recognition"
    )
    using_fakes = any(m is not None for m in (homr_main, homr_seg_cfg, homr_seg_inf, homr_tr_cfg))

    if homr_main is None:
        import homr.main as homr_main
    if homr_seg_cfg is None:
        import homr.segmentation.config as homr_seg_cfg
    if homr_seg_inf is None:
        import homr.segmentation.inference_segnet as homr_seg_inf
    if homr_tr_cfg is None:
        import homr.transformer.configs as homr_tr_cfg
    if homr_staff_rel is _UNSET_MOD:
        if not using_fakes:
            try:
                import homr.staff_relations as homr_staff_rel
            except ImportError:
                homr_staff_rel = None
        else:
            # Keep legacy 4-fake unit tests isolated from real homr.staff_relations globals.
            log.debug(
                "Skipping real homr.staff_relations path redirection because test fakes were supplied"
            )
            homr_staff_rel = None
    if homr_num_rec is _UNSET_MOD:
        if not using_fakes:
            try:
                import homr.number_recognition as homr_num_rec
            except ImportError:
                homr_num_rec = None
        else:
            # Keep legacy 4-fake unit tests isolated from real homr.number_recognition globals.
            log.debug(
                "Skipping real homr.number_recognition path redirection because test fakes were supplied"
            )
            homr_num_rec = None

    if create_dirs:
        seg_dir.mkdir(parents=True, exist_ok=True)
        tr_dir.mkdir(parents=True, exist_ok=True)
        if homr_staff_rel is not None or staff_rel_dir is not None:
            eff_staff_rel_dir.mkdir(parents=True, exist_ok=True)
        if homr_num_rec is not None or num_rec_dir is not None:
            eff_num_rec_dir.mkdir(parents=True, exist_ok=True)

    new_seg = str(seg_dir / Path(homr_seg_cfg.segnet_path_onnx).name)
    new_seg_fp16 = str(seg_dir / Path(homr_seg_cfg.segnet_path_onnx_fp16).name)
    for mod in (homr_seg_cfg, homr_main, homr_seg_inf):
        if hasattr(mod, "segnet_path_onnx"):
            mod.segnet_path_onnx = new_seg
        if hasattr(mod, "segnet_path_onnx_fp16"):
            mod.segnet_path_onnx_fp16 = new_seg_fp16

    _redirect_transformer_filepaths(homr_tr_cfg.default_config.filepaths, tr_dir)
    fp_cls = getattr(homr_tr_cfg, "FilePaths", None)
    if isinstance(fp_cls, type):
        # homr.main.process_image constructs a fresh Config() -> FilePaths() on every page;
        # wrap __init__ idempotently so newly constructed instances use the writable tr_dir too.
        fp_cls._pdf2musescore_tr_dir = tr_dir
        if not hasattr(fp_cls, "_pdf2musescore_orig_init"):
            orig_init = fp_cls.__init__

            def _patched_filepaths_init(self: Any, *args: Any, **kwargs: Any) -> None:
                orig_init(self, *args, **kwargs)
                active_tr_dir = getattr(type(self), "_pdf2musescore_tr_dir", None)
                if active_tr_dir is not None:
                    _redirect_transformer_filepaths(self, Path(active_tr_dir))

            fp_cls._pdf2musescore_orig_init = orig_init
            fp_cls.__init__ = _patched_filepaths_init

    if homr_staff_rel is not None:
        old_rel = getattr(homr_staff_rel, "model_path", None)
        old_horiz = getattr(homr_staff_rel, "horizontal_model_path", None)
        rel_name = (
            Path(old_rel).name
            if old_rel
            else getattr(homr_staff_rel, "model_name", None)
        )
        new_rel = str(eff_staff_rel_dir / Path(rel_name).name) if rel_name else None
        new_horiz = (
            str(eff_staff_rel_dir / Path(old_horiz).name)
            if old_horiz
            else None
        )
        if new_rel is not None:
            homr_staff_rel.model_path = new_rel
            sr_cls = getattr(homr_staff_rel, "StaffRelationModel", None)
            if sr_cls is not None and hasattr(sr_cls, "__init__"):
                sr_init = sr_cls.__init__
                if hasattr(sr_init, "__defaults__"):
                    sr_init.__defaults__ = (new_rel,)
            get_model_fn = getattr(homr_staff_rel, "get_model", None)
            if callable(get_model_fn) and hasattr(get_model_fn, "__defaults__"):
                get_model_fn.__defaults__ = (new_rel,)
        if new_horiz is not None:
            homr_staff_rel.horizontal_model_path = new_horiz
        cache_cleared = False
        if (new_rel is not None and new_rel != old_rel) or (
            new_horiz is not None and new_horiz != old_horiz
        ):
            models_cache = getattr(homr_staff_rel, "_models", None)
            if isinstance(models_cache, dict):
                models_cache.clear()
                cache_cleared = True
        log.debug(
            "Redirected homr.staff_relations paths: vertical=%s, horizontal=%s (cache_cleared=%s)",
            new_rel,
            new_horiz,
            cache_cleared,
        )

    if homr_num_rec is not None:
        old_num = getattr(homr_num_rec, "model_path", None)
        new_num = str(eff_num_rec_dir / Path(old_num).name) if old_num else None
        reader_cleared = False
        if new_num is not None:
            homr_num_rec.model_path = new_num
            nr_cls = getattr(homr_num_rec, "NumberReader", None)
            if nr_cls is not None and hasattr(nr_cls, "__init__"):
                nr_init = nr_cls.__init__
                if hasattr(nr_init, "__defaults__"):
                    nr_init.__defaults__ = (new_num,)
            if new_num != old_num and hasattr(homr_num_rec, "_reader"):
                homr_num_rec._reader = None
                reader_cleared = True
        log.debug(
            "Redirected homr.number_recognition path: model=%s (reader_cleared=%s)",
            new_num,
            reader_cleared,
        )


def configure_model_cache(
    models_dir: Path,
    homr_version: str | None = None,
    rapidocr_version: str | None = None,
    *,
    homr_main: Any = None,
    homr_seg_cfg: Any = None,
    homr_seg_inf: Any = None,
    homr_tr_cfg: Any = None,
    homr_staff_rel: Any = _UNSET_MOD,
    homr_num_rec: Any = _UNSET_MOD,
) -> tuple[Path, Path]:
    """Redirect downloadable homr and rapidocr ONNX weights into version-scoped writable directories.

    Upgrading either engine changes its version folder, forcing fresh weight downloads
    automatically and cleaning up obsolete model directories. Bundled tokenizer JSON files
    remain untouched in their package directory.
    """
    from ..model_store import resolve_bundled_engine_dir, resolve_effective_engine_version

    safe_homr = resolve_effective_engine_version("homr", homr_version)
    safe_ocr = resolve_effective_engine_version("rapidocr", rapidocr_version)

    bundled_homr = resolve_bundled_engine_dir("homr", safe_homr)
    bundled_ocr = resolve_bundled_engine_dir("rapidocr", safe_ocr)

    homr_root = Path(models_dir) / "homr"
    ocr_root = Path(models_dir) / "rapidocr"

    if bundled_homr is not None:
        homr_ver_dir = bundled_homr
        seg_dir = homr_ver_dir / "segmentation"
        tr_dir = homr_ver_dir / "transformer"
        staff_rel_dir = homr_ver_dir / "staff_relations"
        num_rec_dir = homr_ver_dir / "number_recognition"
        apply_homr_model_paths(
            seg_dir,
            tr_dir,
            staff_rel_dir,
            num_rec_dir,
            homr_main=homr_main,
            homr_seg_cfg=homr_seg_cfg,
            homr_seg_inf=homr_seg_inf,
            homr_tr_cfg=homr_tr_cfg,
            homr_staff_rel=homr_staff_rel,
            homr_num_rec=homr_num_rec,
            create_dirs=False,
        )
    else:
        homr_ver_dir = homr_root / safe_homr
        seg_dir = homr_ver_dir / "segmentation"
        tr_dir = homr_ver_dir / "transformer"
        staff_rel_dir = homr_ver_dir / "staff_relations"
        num_rec_dir = homr_ver_dir / "number_recognition"
        apply_homr_model_paths(
            seg_dir,
            tr_dir,
            staff_rel_dir,
            num_rec_dir,
            homr_main=homr_main,
            homr_seg_cfg=homr_seg_cfg,
            homr_seg_inf=homr_seg_inf,
            homr_tr_cfg=homr_tr_cfg,
            homr_staff_rel=homr_staff_rel,
            homr_num_rec=homr_num_rec,
            create_dirs=True,
        )
        prune_stale_version_dirs(homr_root, safe_homr)

    if bundled_ocr is not None:
        ocr_ver_dir = bundled_ocr
    else:
        ocr_ver_dir = ocr_root / safe_ocr
        ocr_ver_dir.mkdir(parents=True, exist_ok=True)
        prune_stale_version_dirs(ocr_root, safe_ocr)

    log.info(
        "Configured versioned AI model cache: homr=%s (%s), rapidocr=%s (%s)",
        safe_homr,
        homr_ver_dir,
        safe_ocr,
        ocr_ver_dir,
    )
    return homr_ver_dir, ocr_ver_dir


_apply_homr_model_paths = apply_homr_model_paths

_RANGE_TOKEN_RE = re.compile(r"^(\d+)(?:\s*-\s*(\d+))?$")


def get_pdf_page_count(pdf: Path) -> int:
    """Return the total number of pages in ``pdf`` (or frames in a sheet-music image)."""
    path = Path(pdf)
    if is_image_file(path):
        with Image.open(path) as im:
            return max(1, int(getattr(im, "n_frames", 1)))

    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(path))
    try:
        return len(doc)
    finally:
        if hasattr(doc, "close"):
            doc.close()


def parse_page_spec(spec: str | None, total_pages: int) -> list[int]:
    """Parse a 1-based page specification like ``'2-3, 5'`` or ``''``/``'all'`` into sorted 1-based page numbers."""
    if total_pages <= 0:
        raise OmrError("PDF has no pages")
    text = (spec or "").strip().lower()
    if not text or text == "all":
        return list(range(1, total_pages + 1))

    selected: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        m = _RANGE_TOKEN_RE.match(token)
        if not m:
            raise OmrError(f"Invalid page range {token!r}. Use e.g. '2-3' or '1, 3-4'.")
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) is not None else start
        if start < 1 or end < start:
            raise OmrError(f"Invalid page range {token!r}. Page numbers must start at 1 and be in order.")
        if end > total_pages:
            raise OmrError(f"Page {end} is out of range (PDF has {total_pages} page(s)).")
        selected.update(range(start, end + 1))

    if not selected:
        raise OmrError("No pages selected.")
    return sorted(selected)


def deskew_image(bgr: np.ndarray) -> np.ndarray:
    """Estimate page skew from near-horizontal staff lines (up to +/-10 deg) and rotate to level."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180.0, threshold=100, minLineLength=max(40, gray.shape[1] // 8), maxLineGap=15
    )
    if lines is None or len(lines) == 0:
        return bgr
    angles: list[float] = []
    for line in np.reshape(lines, (-1, 4)):
        x1, y1, x2, y2 = int(line[0]), int(line[1]), int(line[2]), int(line[3])
        if x2 == x1:
            continue
        deg = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if -10.0 <= deg <= 10.0:
            angles.append(deg)
    if not angles:
        return bgr
    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.05:
        return bgr
    h, w = bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), median_angle, 1.0)
    return cv2.warpAffine(bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def preprocess_page_image(bgr: np.ndarray, mode: str = "auto", deskew: bool = False) -> np.ndarray:
    """Apply optional deskew and image enhancement ('auto', 'faded', 'binarize', 'none')."""
    out = deskew_image(bgr) if deskew else bgr
    mode = (mode or "auto").strip().lower()
    if mode in ("auto", "none"):
        return out
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out
    if mode == "faded":
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        boosted = cv2.convertScaleAbs(clahe, alpha=1.35, beta=-35)
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        sharpened = cv2.filter2D(boosted, -1, kernel)
        return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    if mode == "binarize":
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12
        )
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    return out


def compute_pdf_render_scale(
    w_pt: float,
    h_pt: float,
    dpi: float,
    *,
    max_dim: int = MAX_RENDER_DIM,
    max_pixels: int = MAX_RENDER_PIXELS,
) -> tuple[float, bool]:
    """Compute a bounded PDFium render scale and whether the requested DPI was clamped.

    Guarantees post-``math.ceil`` pixel dimensions stay within ``max_dim`` per side and
    ``max_pixels`` total area, and rejects invalid or extreme sliver page dimensions.
    """
    try:
        w = float(w_pt)
        h = float(h_pt)
        dpi_f = float(dpi)
        max_dim_f = float(max_dim)
        max_pixels_f = float(max_pixels)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OmrRenderError(
            f"Invalid PDF page render parameters: w_pt={w_pt!r}, h_pt={h_pt!r}, dpi={dpi!r}",
            is_user_error=True,
            user_message=_INVALID_DIM_USER_MSG,
        ) from exc

    if (
        isinstance(w_pt, bool)
        or isinstance(h_pt, bool)
        or isinstance(dpi, bool)
        or isinstance(max_dim, bool)
        or isinstance(max_pixels, bool)
        or not math.isfinite(w)
        or w <= 0.0
        or not math.isfinite(h)
        or h <= 0.0
        or not math.isfinite(dpi_f)
        or dpi_f <= 0.0
        or not math.isfinite(max_dim_f)
        or max_dim_f <= 0.0
        or not math.isfinite(max_pixels_f)
        or max_pixels_f <= 0.0
    ):
        raise OmrRenderError(
            f"Invalid PDF page dimensions or render limits: "
            f"w_pt={w_pt!r}, h_pt={h_pt!r}, dpi={dpi!r}, max_dim={max_dim!r}, max_pixels={max_pixels!r}",
            is_user_error=True,
            user_message=_INVALID_DIM_USER_MSG,
        )

    area = w * h
    if not math.isfinite(area) or area <= 0.0:
        raise OmrRenderError(
            f"Invalid PDF page area ({area!r}) for dimensions {w!r}x{h!r} pt",
            is_user_error=True,
            user_message=_INVALID_DIM_USER_MSG,
        )

    requested = dpi_f / 72.0
    if not math.isfinite(requested) or requested <= 0.0:
        raise OmrRenderError(
            f"Invalid requested render scale ({requested!r}) for dpi={dpi_f!r}",
            is_user_error=True,
            user_message=_INVALID_DIM_USER_MSG,
        )

    effective = min(requested, max_dim / max(w, h), math.sqrt(max_pixels / area))

    for _ in range(8):
        if effective <= 0.0 or not math.isfinite(effective):
            break
        w_px = math.ceil(w * effective)
        h_px = math.ceil(h * effective)
        if w_px <= max_dim and h_px <= max_dim and w_px * h_px <= max_pixels:
            break
        candidates: list[float] = []
        if w_px > max_dim:
            candidates.append(math.nextafter(max_dim / w, 0.0))
        if h_px > max_dim:
            candidates.append(math.nextafter(max_dim / h, 0.0))
        if w_px * h_px > max_pixels:
            one_px_candidates: list[float] = []
            if w_px > 1:
                one_px_candidates.append(math.nextafter((w_px - 1) / w, 0.0))
            if h_px > 1:
                one_px_candidates.append(math.nextafter((h_px - 1) / h, 0.0))
            s_p = effective * math.sqrt(max_pixels / (w_px * h_px))
            if one_px_candidates:
                s_p = min(s_p, max(one_px_candidates))
            candidates.append(s_p)
        next_scale = min(candidates) if candidates else math.nextafter(effective, 0.0)
        effective = min(next_scale, math.nextafter(effective, 0.0))

    if not math.isfinite(effective) or effective <= 0.0:
        raise OmrRenderError(
            f"Could not compute a valid render scale for {w:.2f}x{h:.2f} pt at {dpi_f:.1f} DPI",
            is_user_error=True,
            user_message=_UNSUPPORTED_DIM_USER_MSG,
        )

    w_px = math.ceil(w * effective)
    h_px = math.ceil(h * effective)
    if w_px < 1 or h_px < 1 or w_px > max_dim or h_px > max_dim or w_px * h_px > max_pixels:
        raise OmrRenderError(
            f"Rendered dimensions {w_px}x{h_px} px exceed safe bounds "
            f"(max_dim={max_dim}, max_pixels={max_pixels}) for {w:.2f}x{h:.2f} pt",
            is_user_error=True,
            user_message=_UNSUPPORTED_DIM_USER_MSG,
        )

    clamped = effective < requested
    if clamped and min(w, h) * effective < MIN_CLAMPED_SLIVER_PX:
        raise OmrRenderError(
            f"Clamped render scale {effective:.6g} yields sliver dimensions "
            f"{w_px}x{h_px} px from {w:.2f}x{h:.2f} pt (minimum short side: {MIN_CLAMPED_SLIVER_PX} px)",
            is_user_error=True,
            user_message=_EXTREME_ASPECT_USER_MSG,
        )

    return effective, clamped


def _is_cv2_oom(exc: BaseException) -> bool:
    """Return True if ``exc`` is an OpenCV out-of-memory error."""
    if not isinstance(exc, cv2.error):
        return False
    sts_no_mem = getattr(getattr(cv2, "Error", None), "StsNoMem", -4)
    if getattr(exc, "code", None) == sts_no_mem:
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _CV2_OOM_TOKENS)


def _render_page_bgr(page: Any, scale: float) -> np.ndarray:
    """Render a pypdfium2 page to a contiguous BGR array and close bitmap resources."""
    bitmap: Any = None
    pil: Any = None
    try:
        bitmap = page.render(scale=scale)
        if hasattr(bitmap, "to_numpy"):
            arr = np.array(bitmap.to_numpy(), copy=True, order="C")
            if arr.ndim == 2:
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            if arr.ndim == 3 and arr.shape[2] == 3:
                return arr
            if arr.ndim == 3 and arr.shape[2] == 4:
                return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
            if arr.ndim == 3 and arr.shape[2] == 1:
                return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
            raise OmrRenderError(f"Unexpected rendered bitmap shape: {arr.shape}")
        pil = bitmap.to_pil()
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    finally:
        if pil is not None and hasattr(pil, "close"):
            try:
                pil.close()
            except Exception:
                pass
        if bitmap is not None and hasattr(bitmap, "close"):
            try:
                bitmap.close()
            except Exception:
                pass


def _default_render_pdf(pdf: Path, out_dir: Path, dpi: int,
                        pages_spec: str | None = None,
                        is_cancelled: Callable[[], bool] = lambda: False,
                        preprocess_mode: str = "auto",
                        deskew: bool = False,
                        *,
                        max_dim: int = MAX_RENDER_DIM,
                        max_pixels: int = MAX_RENDER_PIXELS) -> list[Path]:
    pdf = Path(pdf)
    if is_image_file(pdf):
        try:
            n_pages = get_pdf_page_count(pdf)
        except (OmrError, CancelledError):
            raise
        except MemoryError as exc:
            raise OmrMemoryError(f"Out of memory inspecting image ({memory_snapshot()})") from exc
        except Exception as exc:
            raise OmrRenderError(f"Failed to inspect image: {type(exc).__name__}: {exc}") from exc
        page_numbers = parse_page_spec(pages_spec, n_pages)
        log.info(
            "Rendering image %s (total_frames=%d, selected=%s, preprocess=%s, deskew=%s)",
            pdf.name, n_pages, page_numbers, preprocess_mode, deskew,
        )
        pages: list[Path] = []
        for pno in page_numbers:
            if is_cancelled():
                raise CancelledError("Conversion aborted by user.")
            try:
                pil = load_pil_image_rgb(pdf, page_number=pno)
                bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
                bgr = preprocess_page_image(bgr, mode=preprocess_mode, deskew=deskew)
                h_px, w_px = bgr.shape[:2]
                img_path = out_dir / f"page_{pno:03d}.png"
                if not cv2.imwrite(str(img_path), bgr):
                    raise OmrRenderError(f"Could not save rendered page {pno} ({w_px}x{h_px} px) to {img_path}")
                file_bytes = img_path.stat().st_size if img_path.is_file() else 0
                log.info("Image page %d saved: %s (%dx%d px, %d bytes)", pno, img_path.name, w_px, h_px, file_bytes)
                pages.append(img_path)
            except (OmrError, CancelledError):
                raise
            except (MemoryError, cv2.error) as exc:
                if isinstance(exc, cv2.error) and not _is_cv2_oom(exc):
                    raise OmrRenderError(f"Failed to prepare image page {pno}: {type(exc).__name__}: {exc}") from exc
                raise OmrMemoryError(
                    f"Out of memory loading image page {pno} — try a smaller image ({memory_snapshot()})"
                ) from exc
            except Exception as exc:
                raise OmrRenderError(f"Failed to prepare image page {pno}: {type(exc).__name__}: {exc}") from exc
        return pages

    import pypdfium2 as pdfium

    try:
        doc = pdfium.PdfDocument(str(pdf))
    except (OmrError, CancelledError):
        raise
    except MemoryError as exc:
        raise OmrMemoryError(f"Out of memory opening PDF ({memory_snapshot()})") from exc
    except Exception as exc:
        raise OmrRenderError(f"Failed to open PDF: {type(exc).__name__}: {exc}") from exc
    try:
        n_pages = len(doc)
        if n_pages == 0:
            raise OmrError(f"PDF has no pages: {pdf}")
        try:
            pdf_ver = doc.get_version()
        except Exception:
            pdf_ver = "unknown"
        page_numbers = parse_page_spec(pages_spec, n_pages)
        log.info(
            "Rendering PDF %s (version=%s, total_pages=%d, selected=%s, dpi=%d, preprocess=%s, deskew=%s)",
            pdf.name, pdf_ver, n_pages, page_numbers, dpi, preprocess_mode, deskew,
        )
        pages = []
        for pno in page_numbers:
            if is_cancelled():
                raise CancelledError("Conversion aborted by user.")
            page: Any = None
            try:
                try:
                    page = doc[pno - 1]
                    w_pt, h_pt = page.get_size()
                except (OmrError, CancelledError):
                    raise
                except MemoryError as exc:
                    raise OmrMemoryError(
                        f"Out of memory reading metadata for page {pno} ({memory_snapshot()})"
                    ) from exc
                except Exception as exc:
                    raise OmrRenderError(f"Failed to render page {pno}: {type(exc).__name__}: {exc}") from exc

                eff_scale, clamped = compute_pdf_render_scale(
                    w_pt, h_pt, dpi, max_dim=max_dim, max_pixels=max_pixels
                )
                if clamped:
                    est_w = math.ceil(float(w_pt) * eff_scale)
                    est_h = math.ceil(float(h_pt) * eff_scale)
                    log.warning(
                        "Page %d (%.0fx%.0f pt) exceeds safe render bounds at %d DPI; "
                        "clamping to %.1f effective DPI (~%dx%d px)",
                        pno,
                        w_pt,
                        h_pt,
                        dpi,
                        eff_scale * 72.0,
                        est_w,
                        est_h,
                    )

                bgr: np.ndarray | None = None
                for attempt in (0, 1):
                    if attempt > 0 and is_cancelled():
                        raise CancelledError("Conversion aborted by user.")
                    retry_after_oom = False
                    oom_detail = ""
                    try:
                        bgr = _render_page_bgr(page, eff_scale)
                        bgr = preprocess_page_image(bgr, mode=preprocess_mode, deskew=deskew)
                        h_px, w_px = bgr.shape[:2]
                        eff_dpi = eff_scale * 72.0
                        if clamped or attempt > 0:
                            log.info(
                                "Page %d: %.0fx%.0f pt -> %dx%d px at %.1f effective DPI (requested %d DPI)",
                                pno,
                                w_pt,
                                h_pt,
                                w_px,
                                h_px,
                                eff_dpi,
                                dpi,
                            )
                        else:
                            log.info("Page %d: %.0fx%.0f pt -> %dx%d px at %d DPI", pno, w_pt, h_pt, w_px, h_px, dpi)
                        img_path = out_dir / f"page_{pno:03d}.png"
                        if not cv2.imwrite(str(img_path), bgr):
                            raise OmrRenderError(
                                f"Could not save rendered page {pno} ({w_px}x{h_px} px) to {img_path}"
                            )
                        file_bytes = img_path.stat().st_size if img_path.is_file() else 0
                        log.info("Page %d saved: %s (%d bytes)", pno, img_path.name, file_bytes)
                        pages.append(img_path)
                        break
                    except (OmrError, CancelledError):
                        raise
                    except (MemoryError, cv2.error) as exc:
                        if isinstance(exc, cv2.error) and not _is_cv2_oom(exc):
                            raise OmrRenderError(
                                f"Failed to render page {pno}: {type(exc).__name__}: {exc}"
                            ) from exc
                        half_scale = eff_scale * 0.5
                        can_retry = (
                            attempt == 0
                            and min(float(w_pt), float(h_pt)) * half_scale >= MIN_OOM_RETRY_SHORT_PX
                        )
                        if can_retry:
                            retry_after_oom = True
                            oom_detail = f"{type(exc).__name__}: {exc}"
                        elif clamped:
                            raise OmrMemoryError(
                                f"Out of memory rendering large page {pno} at {eff_scale * 72.0:.1f} effective DPI "
                                f"(requested {dpi} DPI; {memory_snapshot()})",
                                user_message=_LARGE_PAGE_OOM_USER_MSG,
                            ) from exc
                        else:
                            raise OmrMemoryError(
                                f"Out of memory rendering page {pno} at {dpi} DPI — "
                                f"try a lower Render DPI ({memory_snapshot()})"
                            ) from exc
                    except Exception as exc:
                        raise OmrRenderError(f"Failed to render page {pno}: {type(exc).__name__}: {exc}") from exc

                    if retry_after_oom:
                        bgr = None
                        gc.collect()
                        new_scale = eff_scale * 0.5
                        est_w = math.ceil(float(w_pt) * new_scale)
                        est_h = math.ceil(float(h_pt) * new_scale)
                        log.warning(
                            "Out of memory rendering page %d at %.1f effective DPI (%s; %s); "
                            "retrying once at %.1f effective DPI (~%dx%d px)",
                            pno,
                            eff_scale * 72.0,
                            oom_detail,
                            memory_snapshot(),
                            new_scale * 72.0,
                            est_w,
                            est_h,
                        )
                        eff_scale = new_scale
                        continue
            finally:
                if page is not None and hasattr(page, "close"):
                    try:
                        page.close()
                    except Exception:
                        pass
        return pages
    finally:
        if hasattr(doc, "close"):
            doc.close()


@dataclass(frozen=True)
class PageFailure:
    """Details of a single page OMR failure for diagnostics and user reporting."""

    page: int
    image: str
    error_type: str
    message: str

    def format_summary(self) -> str:
        return f"page {self.page} ({self.image}): {self.error_type}: {self.message}"


def _image_dimensions(path: Path) -> str:
    try:
        with Image.open(path) as im:
            return f"{im.width}x{im.height} px"
    except Exception:
        return "unknown size"


def is_non_music_page_error(exc: Exception) -> bool:
    """Return True if ``exc`` indicates a page contained no recognizable music staves."""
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


_is_non_music_page_error = is_non_music_page_error


def run_pages(
    image_paths: Sequence[Path],
    process_one: Callable[[Path], Path | None],
    page_cb: Callable[[int, int], None] | None = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> list[Path]:
    """Run ``process_one`` on each rendered page with verbose logging, timing, and error capture."""
    outputs: list[Path] = []
    failures: list[PageFailure] = []
    skipped_pages: list[int] = []
    total = len(image_paths)
    for idx, img in enumerate(image_paths, start=1):
        if is_cancelled():
            raise CancelledError("Conversion aborted by user.")
        if page_cb:
            page_cb(idx, total)
        dims = _image_dimensions(img)
        log.info("homr: page %d/%d start (%s, %s, %s)", idx, total, img.name, dims, memory_snapshot())
        started = time.monotonic()
        try:
            xml_path = process_one(img)
            elapsed = time.monotonic() - started
            if xml_path is not None and Path(xml_path).is_file():
                outputs.append(Path(xml_path))
                log.info("homr: page %d/%d done in %.2fs -> %s", idx, total, elapsed, Path(xml_path).name)
            else:
                log.warning("homr produced no MusicXML for page %d (%s) after %.2fs", idx, img.name, elapsed)
                failures.append(PageFailure(idx, img.name, "NoOutput", "homr produced no MusicXML"))
        except CancelledError:
            raise
        except Exception as exc:
            elapsed = time.monotonic() - started
            if _is_non_music_page_error(exc):
                skipped_pages.append(idx)
                log.warning(
                    "Skipping page %d/%d (%s) with no music staves detected after %.2fs: %s",
                    idx,
                    total,
                    img.name,
                    elapsed,
                    exc,
                )
                continue
            log.error(
                "homr failed on page %d (%s) after %.2fs: %s: %s",
                idx,
                img.name,
                elapsed,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            failures.append(PageFailure(idx, img.name, type(exc).__name__, str(exc) or type(exc).__name__))

    if skipped_pages:
        log.warning(
            "Skipped %d of %d page(s) with no music staves detected: %s",
            len(skipped_pages),
            total,
            skipped_pages,
        )
    if failures and outputs:
        summary = "; ".join(f.format_summary() for f in failures)
        log.warning("%d of %d page(s) could not be read: %s", len(failures), total, summary)
    elif failures and not outputs:
        summary = "; ".join(f.format_summary() for f in failures)
        raise OmrError(f"homr could not read any of the {total} page(s): {summary}")
    elif not outputs and not failures:
        raise OmrError(f"No music staves found across {total} selected page(s).")
    return outputs


def _identity_pt(pt: tuple[float, float]) -> tuple[float, float]:
    return float(pt[0]), float(pt[1])


def _resolve_system_geometry(
    multi_staffs: Sequence[Any],
    parts: Sequence[ET.Element],
    to_input_image: Callable[[tuple[float, float]], tuple[float, float]] | None,
) -> tuple[int, float, float, list[float], list[float], list[float], float]:
    """Compute System 1 input-image coordinates and per-part vertical centers."""
    if not multi_staffs:
        return 0, 0.0, 0.0, [], [], [], 60.0
    sys0_staffs = sorted(getattr(multi_staffs[0], "staffs", ()), key=lambda s: float(s.min_y))
    if not sys0_staffs:
        return 0, 0.0, 0.0, [], [], [], 60.0

    map_pt = to_input_image if to_input_image is not None else _identity_pt
    left_xs: list[float] = []
    top_ys: list[float] = []
    bot_ys: list[float] = []
    cys: list[float] = []
    heights: list[float] = []
    for st in sys0_staffs:
        lx, ty = map_pt((float(st.min_x), float(st.min_y)))
        _, by = map_pt((float(st.max_x), float(st.max_y)))
        left_xs.append(float(lx))
        top_ys.append(float(ty))
        bot_ys.append(float(by))
        cys.append(0.5 * (float(ty) + float(by)))
        sub_staffs: Sequence[Any] | None = None
        if getattr(st, "is_grandstaff", False) and callable(getattr(st, "split", None)):
            sub_staffs = st.split()
        if sub_staffs:
            for sub in sub_staffs:
                _, sty = map_pt((float(sub.min_x), float(sub.min_y)))
                _, sby = map_pt((float(sub.max_x), float(sub.max_y)))
                heights.append(max(20.0, abs(float(sby) - float(sty))))
        elif getattr(st, "is_grandstaff", False):
            heights.append(max(20.0, abs(float(by) - float(ty)) / 3.5))
        else:
            heights.append(max(20.0, abs(float(by) - float(ty))))

    sys_left_x = float(np.median(left_xs))
    crop_x = max(0, int(min(left_xs)) - 5)
    top_staff_y = min(top_ys)
    avg_h = float(np.mean(heights))

    part_staff_counts: list[int] = []
    for p in parts:
        st_txt = (p.findtext("./measure/attributes/staves") or "").strip()
        part_staff_counts.append(int(st_txt) if st_txt.isdigit() and int(st_txt) >= 1 else 1)

    part_cys: list[float] = []
    part_tops: list[float] = []
    part_bots: list[float] = []
    if len(sys0_staffs) == len(parts):
        part_cys = cys
        part_tops = top_ys
        part_bots = bot_ys
    elif sum(part_staff_counts) == len(sys0_staffs):
        cursor = 0
        for cnt in part_staff_counts:
            sl_cys = cys[cursor : cursor + cnt]
            part_cys.append(float(np.mean(sl_cys)))
            part_tops.append(top_ys[cursor])
            part_bots.append(bot_ys[cursor + cnt - 1])
            cursor += cnt

    return crop_x, sys_left_x, top_staff_y, part_cys, part_tops, part_bots, avg_h


def _resolve_all_systems_boxes(
    multi_staffs: Sequence[Any],
    to_input_image: Callable[[tuple[float, float]], tuple[float, float]] | None,
) -> list[tuple[float, float, float, float]]:
    """Return ``(sys_min_x, sys_max_x, sys_top_y, sys_bot_y)`` per system sorted top-to-bottom."""
    map_pt = to_input_image if to_input_image is not None else _identity_pt
    boxes: list[tuple[float, float, float, float]] = []
    for ms in multi_staffs:
        staffs = getattr(ms, "staffs", ())
        if not staffs:
            continue
        xs0: list[float] = []
        xs1: list[float] = []
        ys0: list[float] = []
        ys1: list[float] = []
        for st in staffs:
            lx, ty = map_pt((float(st.min_x), float(st.min_y)))
            rx, by = map_pt((float(st.max_x), float(st.max_y)))
            xs0.append(float(lx))
            xs1.append(float(rx))
            ys0.append(float(ty))
            ys1.append(float(by))
        boxes.append((min(xs0), max(xs1), min(ys0), max(ys1)))
    boxes.sort(key=lambda b: b[2])
    return boxes


_PLUCKED_STRING_TOKENS = ("harp", "guitar", "lute", "banjo", "mandolin", "ukulele")


def _is_bowed_string_score_parts(score_parts: Sequence[ET.Element]) -> bool:
    """Return True when the score has a single bowed-string part (e.g. ``strings.cello``)."""
    if len(score_parts) != 1:
        return False
    sound = (score_parts[0].findtext("./score-instrument/instrument-sound") or "").strip().lower()
    if not sound.startswith("strings."):
        return False
    return not any(tok in sound for tok in _PLUCKED_STRING_TOKENS)


def _detect_and_apply_standard_instruments(
    img_path: Path,
    score_parts: Sequence[ET.Element],
    parts: Sequence[ET.Element],
    crop_x: float,
    top_staff_y: float,
    part_cys: Sequence[float],
    part_tops: Sequence[float],
    part_bots: Sequence[float],
    avg_h: float,
    *,
    ocr_reader: Any,
    ocr_dir: Path | None,
    margin_ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None,
    header_ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None,
    fallback_instruments: Sequence[str] | None,
) -> tuple[list[str], list[InstrumentLabel | None]]:
    """Detect margin/header instrument names and apply instrument metadata to score parts."""
    from ..musicxml import (
        extract_part_initial_clef,
        is_homr_default_voice,
        set_score_part_instrument,
        sync_part_transpose,
    )

    detected: list[InstrumentLabel | None] = [None] * len(score_parts)
    if crop_x >= 40 and len(part_cys) == len(score_parts):
        gaps = [part_cys[i + 1] - part_cys[i] for i in range(len(part_cys) - 1)]
        median_gap = float(np.median(gaps)) if gaps else max(60.0, avg_h * 1.4)
        y_lo = part_tops[0] - 0.6 * avg_h
        y_hi = part_bots[-1] + 0.6 * avg_h
        margin_labels = extract_instrument_labels(
            Path(img_path),
            part_cys,
            crop_x,
            median_gap,
            y_lo,
            y_hi,
            ocr_reader=ocr_reader,
            ocr_dir=ocr_dir,
            ocr_runner=margin_ocr_runner,
        )
        for idx, lbl in enumerate(margin_labels):
            if not lbl.is_fallback and is_recognized_instrument_label(lbl.full_name):
                detected[idx] = lbl
            elif not lbl.is_fallback:
                log.debug("Standard mode skipped non-instrument margin text on slot %d: %r", idx, lbl.full_name)

    if len(score_parts) == 1 and detected[0] is None and top_staff_y >= 25:
        detected[0] = extract_header_instrument_label(
            Path(img_path),
            top_staff_y,
            ocr_reader=ocr_reader,
            ocr_dir=ocr_dir,
            ocr_runner=header_ocr_runner,
        )

    resolved_names: list[str] = []
    pitched_i = 0
    for idx, sp in enumerate(score_parts):
        part_el = parts[idx] if idx < len(parts) else None
        clef = extract_part_initial_clef(part_el)
        lbl = detected[idx]
        if lbl is not None:
            prof, is_perc = set_score_part_instrument(
                sp,
                lbl.full_name,
                abbreviation=lbl.abbreviation,
                clef=clef,
                pitched_channel_index=pitched_i,
            )
            sync_part_transpose(part_el, prof)
            if not is_perc:
                pitched_i += 1
            resolved_names.append(lbl.full_name)
        elif (
            fallback_instruments is not None
            and idx < len(fallback_instruments)
            and fallback_instruments[idx]
            and fallback_instruments[idx].strip() not in ("Piano", "Voice")
            and is_recognized_instrument_label(fallback_instruments[idx])
            and is_homr_default_voice(sp)
        ):
            fb_name = fallback_instruments[idx].strip()
            prof, is_perc = set_score_part_instrument(
                sp,
                fb_name,
                clef=clef,
                pitched_channel_index=pitched_i,
            )
            sync_part_transpose(part_el, prof)
            if not is_perc:
                pitched_i += 1
            resolved_names.append(fb_name)
        elif is_homr_default_voice(sp):
            prof, _ = set_score_part_instrument(
                sp,
                "Piano",
                abbreviation="Pno.",
                clef=clef,
                pitched_channel_index=pitched_i,
            )
            sync_part_transpose(part_el, prof)
            pitched_i += 1
            resolved_names.append("Piano")
        else:
            pname = (sp.findtext("part-name") or "").strip() or f"Part {idx + 1}"
            if not is_percussion_instrument(pname):
                pitched_i += 1
            resolved_names.append(pname)

    return resolved_names, detected


def _collect_standard_page_annotations(
    img: np.ndarray,
    gray: np.ndarray,
    img_path: Path,
    sys_boxes: Sequence[tuple[float, float, float, float]],
    avg_h: float,
    *,
    is_bowed_strings: bool,
    allow_techniques: bool,
    detect_tempo: bool,
    detect_rehearsal: bool,
    ocr_reader: Any,
    ocr_dir: Path | None,
    tempo_ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None,
    rehearsal_ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None,
) -> tuple[list[list[Any]], list[list[Any]], list[list[Any]], list[list[int]], list[tuple[float, float]]]:
    """Extract per-system tempo/expression/technique annotations, rehearsal marks, and barlines."""
    from .. import tempo as tempo_mod
    from ..rehearsal import assign_boxed_rehearsal_marks_to_systems

    all_sys_tempos: list[list[Any]] = []
    all_sys_rehearsals: list[list[Any]] = []
    all_sys_barlines: list[list[int]] = []
    all_sys_x_bounds: list[tuple[float, float]] = []
    boxed_by_sys = (
        assign_boxed_rehearsal_marks_to_systems(
            img,
            sys_boxes,
            avg_h=avg_h,
            ocr_reader=ocr_reader,
            ocr_dir=ocr_dir,
            ocr_runner=rehearsal_ocr_runner,
            source_name=Path(img_path).name,
        )
        if detect_rehearsal
        else [[] for _ in sys_boxes]
    )
    has_any_boxed = any(boxed_by_sys)
    for s_idx, (sx0, sx1, sy0, sy1) in enumerate(sys_boxes):
        expr_min_y = max(0, int(sy0) - int(max(95.0, avg_h * 2.4)))
        unboxed_max_y = int(sy0 - max(18.0, 0.28 * max(20.0, avg_h)))
        prev_tech_kwargs: dict[str, Any] = {}
        if s_idx == 0:
            if sy0 < 25:
                all_sys_tempos.append([])
                all_sys_rehearsals.append(list(boxed_by_sys[s_idx]))
                all_sys_barlines.append([])
                all_sys_x_bounds.append((sx0, sx1))
                continue
            band_top, band_bot = 0, int(sy0) + 8
        else:
            prev_bot = sys_boxes[s_idx - 1][3]
            band_bot = int(sy0) + 6
            default_band_top = max(int(prev_bot) - 4, int(sy0) - int(max(110.0, avg_h * 2.6)))
            if sy0 > prev_bot:
                expr_min_y = max(expr_min_y, int(0.5 * (prev_bot + sy0)))
            if is_bowed_strings and detect_tempo:
                band_top = max(0, int(prev_bot) - 6)
                prev_tech_kwargs = {
                    "prev_sys_bot_y": int(prev_bot),
                    "prev_sys_min_x": sys_boxes[s_idx - 1][0],
                    "prev_sys_max_x": sys_boxes[s_idx - 1][1],
                    "prev_tech_max_y": int(min(prev_bot + max(90.0, avg_h * 2.2), 0.5 * (prev_bot + sy0))),
                    "tempo_min_y": max(default_band_top, int(prev_bot) + 4),
                }
            else:
                band_top = default_band_top

        if detect_tempo or detect_rehearsal:
            band_res = tempo_mod.extract_system_band_annotations(
                img,
                band_top,
                band_bot,
                sys_min_x=sx0,
                sys_max_x=sx1,
                expr_min_y=expr_min_y,
                unboxed_min_y=expr_min_y,
                unboxed_max_y=unboxed_max_y,
                detect_tempo=detect_tempo,
                detect_rehearsal=detect_rehearsal,
                detect_boxed_rehearsal=False,
                detect_unboxed_rehearsal=(not has_any_boxed),
                precomputed_boxed_rehearsals=boxed_by_sys[s_idx] if detect_rehearsal else (),
                ocr_reader=ocr_reader,
                ocr_dir=ocr_dir,
                tempo_ocr_runner=tempo_ocr_runner,
                rehearsal_ocr_runner=rehearsal_ocr_runner,
                source_name=Path(img_path).name,
                include_techniques=allow_techniques,
                **prev_tech_kwargs,
            )
            if is_bowed_strings and detect_tempo and s_idx >= 1 and band_res.prev_system_techniques:
                all_sys_tempos[s_idx - 1].extend(band_res.prev_system_techniques)
                all_sys_tempos[s_idx - 1].sort(key=lambda item: item.x_left)
            all_sys_tempos.append(band_res.tempos)
            all_sys_rehearsals.append(band_res.rehearsal_marks)
            all_sys_barlines.append(tempo_mod.detect_staff_barlines(gray, int(sy0), int(sy1), int(sx0), int(sx1)))
            all_sys_x_bounds.append((sx0, sx1))
        else:
            all_sys_tempos.append([])
            all_sys_rehearsals.append([])
            all_sys_barlines.append([])
            all_sys_x_bounds.append((sx0, sx1))

    if is_bowed_strings and detect_tempo and all_sys_tempos:
        below_techs = tempo_mod.extract_techniques_below_system(
            img,
            max(0, int(sys_boxes[-1][3]) - 6),
            min(img.shape[0], int(sys_boxes[-1][3]) + int(max(95.0, avg_h * 2.4))),
            sys_min_x=sys_boxes[-1][0],
            sys_max_x=sys_boxes[-1][1],
            ocr_reader=ocr_reader,
            ocr_dir=ocr_dir,
            tempo_ocr_runner=tempo_ocr_runner,
            source_name=Path(img_path).name,
        )
        if below_techs:
            all_sys_tempos[-1].extend(below_techs)
            all_sys_tempos[-1].sort(key=lambda item: item.x_left)

    return boxed_by_sys, all_sys_tempos, all_sys_rehearsals, all_sys_barlines, all_sys_x_bounds


def _apply_standard_page_sections(
    img: np.ndarray,
    root: ET.Element,
    img_path: Path,
    sys_boxes: Sequence[tuple[float, float, float, float]],
    avg_h: float,
    resolved_names: Sequence[str],
    score_parts: Sequence[ET.Element],
    boxed_by_sys: Sequence[Sequence[Any]],
    all_sys_rehearsals: Sequence[Sequence[Any]],
    all_sys_tempos: Sequence[Sequence[Any]],
    *,
    ocr_reader: Any,
    ocr_dir: Path | None,
    section_ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None,
) -> list[int]:
    """Detect and apply section headings while excluding rehearsal, tempo, and part-name boxes."""
    try:
        from .. import sections as sections_mod

        exclude_boxes_by_sys: list[list[tuple[float, float, float, float]]] = []
        for s_idx in range(len(sys_boxes)):
            boxes: list[tuple[float, float, float, float]] = []
            for pr in boxed_by_sys[s_idx]:
                boxes.append((float(pr.x_left), float(pr.y_top), float(pr.x_right), float(pr.y_bottom)))
            if s_idx < len(all_sys_rehearsals):
                for pr in all_sys_rehearsals[s_idx]:
                    boxes.append((float(pr.x_left), float(pr.y_top), float(pr.x_right), float(pr.y_bottom)))
            if s_idx < len(all_sys_tempos):
                for pt in all_sys_tempos[s_idx]:
                    boxes.append((float(pt.x_left), float(pt.y_top), float(pt.x_right), float(pt.y_bottom)))
            exclude_boxes_by_sys.append(boxes)

        part_names_for_sections = list(resolved_names) + [
            name
            for sp in score_parts
            for name in (
                (sp.findtext("part-name") or "").strip(),
                (sp.findtext("part-abbreviation") or "").strip(),
            )
            if name
        ]
        return sections_mod.detect_and_apply_page_sections(
            img,
            root,
            sys_boxes,
            avg_h=avg_h,
            part_names_lower=part_names_for_sections,
            boxed_rehearsals_by_sys=boxed_by_sys,
            exclude_boxes_by_sys=exclude_boxes_by_sys,
            ocr_reader=ocr_reader,
            ocr_dir=ocr_dir,
            ocr_runner=section_ocr_runner,
            source_name=Path(img_path).name,
        )
    except Exception as exc:
        log.warning("Section heading detection failed on %s: %s", Path(img_path).name, exc)
        return []


def annotate_standard_page_instruments(
    img_path: Path,
    xml_path: Path,
    multi_staffs: Sequence[Any],
    to_input_image: Callable[[tuple[float, float]], tuple[float, float]] | None = None,
    *,
    ocr_reader: Any = None,
    ocr_dir: Path | None = None,
    margin_ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
    header_ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
    detect_tempo: bool = True,
    tempo_ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
    detect_rehearsal: bool = True,
    rehearsal_ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
    detect_sections: bool = True,
    section_ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
    fallback_instruments: Sequence[str] | None = None,
) -> list[str]:
    """Detect written instrument names, tempo/expressions, and rehearsal marks in Standard Mode."""
    from ..rehearsal import map_system_rehearsal_marks_to_measures
    from ..tempo import map_system_tempos_to_measures

    xml_path = Path(xml_path)
    if not xml_path.is_file():
        return []
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as exc:
        log.warning("Could not parse %s for standard instrument annotation: %s", xml_path, exc)
        return []

    score_parts = root.findall("./part-list/score-part")
    parts = root.findall("part")
    if not score_parts or not parts:
        return []

    crop_x, _sys_left_x, top_staff_y, part_cys, part_tops, part_bots, avg_h = _resolve_system_geometry(
        multi_staffs, parts, to_input_image
    )
    resolved_names, detected = _detect_and_apply_standard_instruments(
        img_path,
        score_parts,
        parts,
        crop_x,
        top_staff_y,
        part_cys,
        part_tops,
        part_bots,
        avg_h,
        ocr_reader=ocr_reader,
        ocr_dir=ocr_dir,
        margin_ocr_runner=margin_ocr_runner,
        header_ocr_runner=header_ocr_runner,
        fallback_instruments=fallback_instruments,
    )

    is_bowed_strings = _is_bowed_string_score_parts(score_parts)
    allow_techniques = is_bowed_strings or all(
        (sp.findtext("./score-instrument/instrument-sound") or "").strip().lower() in ("", "keyboard.piano", "voice")
        and detected[i] is None
        for i, sp in enumerate(score_parts)
    )

    if (detect_tempo or detect_rehearsal or detect_sections) and multi_staffs:
        sys_boxes = _resolve_all_systems_boxes(multi_staffs, to_input_image)
        if sys_boxes:
            img = cv2.imread(str(img_path))
            if img is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                (
                    boxed_by_sys,
                    all_sys_tempos,
                    all_sys_rehearsals,
                    all_sys_barlines,
                    all_sys_x_bounds,
                ) = _collect_standard_page_annotations(
                    img,
                    gray,
                    img_path,
                    sys_boxes,
                    avg_h,
                    is_bowed_strings=is_bowed_strings,
                    allow_techniques=allow_techniques,
                    detect_tempo=detect_tempo,
                    detect_rehearsal=detect_rehearsal,
                    ocr_reader=ocr_reader,
                    ocr_dir=ocr_dir,
                    tempo_ocr_runner=tempo_ocr_runner,
                    rehearsal_ocr_runner=rehearsal_ocr_runner,
                )
                section_sys_indices = (
                    _apply_standard_page_sections(
                        img,
                        root,
                        img_path,
                        sys_boxes,
                        avg_h,
                        resolved_names,
                        score_parts,
                        boxed_by_sys,
                        all_sys_rehearsals,
                        all_sys_tempos,
                        ocr_reader=ocr_reader,
                        ocr_dir=ocr_dir,
                        section_ocr_runner=section_ocr_runner,
                    )
                    if detect_sections
                    else []
                )
                if detect_tempo:
                    map_system_tempos_to_measures(
                        root,
                        all_sys_tempos,
                        system_barlines=all_sys_barlines,
                        system_x_bounds=all_sys_x_bounds,
                        section_system_indices=section_sys_indices,
                    )
                if detect_rehearsal:
                    map_system_rehearsal_marks_to_measures(
                        root,
                        all_sys_rehearsals,
                        system_barlines=all_sys_barlines,
                        system_x_bounds=all_sys_x_bounds,
                    )

    ET.indent(root)
    ET.ElementTree(root).write(xml_path, encoding="UTF-8", xml_declaration=True)
    log.info("Standard mode instruments for %s: %s", Path(img_path).name, resolved_names)
    return resolved_names


def resolve_effective_standard_systems(
    multi_staffs: Sequence[Any],
    *,
    assign_parts_fn: Callable[[list[Any]], Any] | None = None,
) -> list[Any]:
    """Return the exact ``MultiStaff`` list ``homr.staff_parsing.parse_staffs`` writes to MusicXML."""
    rows = list(multi_staffs or ())
    if not rows:
        return []
    staff_counts = {len(getattr(row, "staffs", ())) for row in rows}
    if len(staff_counts) > 1:
        assign_fn = assign_parts_fn
        if assign_fn is None:  # pragma: no cover - thin default homr import
            from homr.staff_parsing import _assign_parts as assign_fn
        if assign_fn(rows) is None:
            broken: list[Any] = []
            for row in rows:
                brk = getattr(row, "break_apart", None)
                if callable(brk):
                    broken.extend(brk())
                else:
                    broken.extend(SimpleNamespace(staffs=[st]) for st in getattr(row, "staffs", ()))
            log.debug(
                "Standard mode mirrored parse_staffs break_apart(): %d non-uniform systems -> %d single-slot systems",
                len(rows),
                len(broken),
            )
            return broken
    log.debug(
        "Standard mode effective systems: %d (staff counts=%s)",
        len(rows),
        [len(getattr(r, "staffs", ())) for r in rows],
    )
    return rows


@contextlib.contextmanager
def capture_standard_homr_geometry(
    hmain: Any,
    captured: dict[str, Any],
    *,
    assign_parts_fn: Callable[[list[Any]], Any] | None = None,
) -> Iterator[None]:
    """Capture post-``repair_systems`` (and ``parse_staffs``-effective) geometry from ``homr.main``."""
    orig_detect = hmain.detect_staffs_in_image
    has_repair = hasattr(hmain, "repair_systems")
    orig_repair = getattr(hmain, "repair_systems", None)

    def _capturing_detect(*args: Any, **kwargs: Any) -> Any:
        res = orig_detect(*args, **kwargs)
        captured["multi_staffs"] = list(res[0]) if res and res[0] is not None else []
        captured["to_input_image"] = res[5] if len(res) > 5 else None
        return res

    def _capturing_repair(debug: Any, staffs: Any, *args: Any, **kwargs: Any) -> Any:
        repaired = orig_repair(debug, staffs, *args, **kwargs)
        captured["multi_staffs"] = resolve_effective_standard_systems(
            repaired,
            assign_parts_fn=assign_parts_fn,
        )
        return repaired

    hmain.detect_staffs_in_image = _capturing_detect
    if has_repair and callable(orig_repair):
        hmain.repair_systems = _capturing_repair
    try:
        yield
    finally:
        hmain.detect_staffs_in_image = orig_detect
        if has_repair:
            hmain.repair_systems = orig_repair


def find_missing_required_homr_models(
    *,
    homr_seg_inf: Any = None,
    homr_tr_cfg: Any = None,
    homr_staff_rel: Any = _UNSET_MOD,
) -> list[Path]:
    """Return deduplicated required homr ONNX model paths that are missing or empty (read-only)."""
    using_fakes = homr_seg_inf is not None or homr_tr_cfg is not None
    if homr_seg_inf is None:
        import homr.segmentation.inference_segnet as homr_seg_inf
    if homr_tr_cfg is None:
        import homr.transformer.configs as homr_tr_cfg
    if homr_staff_rel is _UNSET_MOD:
        if not using_fakes:
            try:
                import homr.staff_relations as homr_staff_rel
            except ImportError:
                homr_staff_rel = None
        else:
            homr_staff_rel = None

    fp_cfg = (
        homr_tr_cfg.Config().filepaths
        if callable(getattr(homr_tr_cfg, "Config", None))
        else homr_tr_cfg.default_config.filepaths
    )
    candidates: list[tuple[str, Any]] = [
        ("segnet_path_onnx", getattr(homr_seg_inf, "segnet_path_onnx", None)),
        ("encoder_path", getattr(fp_cfg, "encoder_path", None)),
        ("decoder_path", getattr(fp_cfg, "decoder_path", None)),
    ]
    if homr_staff_rel is not None:
        candidates.extend([
            ("staff_relations.model_path", getattr(homr_staff_rel, "model_path", None)),
            ("staff_relations.horizontal_model_path", getattr(homr_staff_rel, "horizontal_model_path", None)),
        ])

    missing: list[Path] = []
    seen: set[str] = set()
    for label, raw_path in candidates:
        if not raw_path:
            key = f"<{label}>"
            if key not in seen:
                seen.add(key)
                missing.append(Path(key))
            continue
        p = Path(raw_path)
        key = str(p)
        if key in seen:
            continue
        try:
            ok = p.is_file() and p.stat().st_size > 0
        except OSError:
            ok = False
        if not ok:
            seen.add(key)
            missing.append(p)
    return missing


def assert_required_homr_models_present(
    *,
    homr_seg_inf: Any = None,
    homr_tr_cfg: Any = None,
    homr_staff_rel: Any = _UNSET_MOD,
) -> None:
    """Fail fast with an actionable ``OmrError`` if any required homr ONNX file is missing or empty."""
    missing = find_missing_required_homr_models(
        homr_seg_inf=homr_seg_inf,
        homr_tr_cfg=homr_tr_cfg,
        homr_staff_rel=homr_staff_rel,
    )
    if missing:
        full_joined = ", ".join(str(p) for p in missing)
        short_joined = ", ".join(f"{p.parent.name}/{p.name}" if p.parent.name else p.name for p in missing)
        log.error("Required homr AI model file(s) missing or empty: %s", full_joined)
        raise OmrError(
            f"Required homr AI model file(s) missing or empty ({len(missing)}): {short_joined}. "
            "Restart the app or reinstall to download and verify AI models."
        )


def _default_run_homr(image_paths: Sequence[Path],
                      page_cb: Callable[[int, int], None] | None = None,
                      is_cancelled: Callable[[], bool] = lambda: False,
                      segnet_step_size: int = 320,
                      min_notehead_size: int = 4,
                      preprocess_mode: str = "auto",
                      models_dir: Path | None = None) -> list[Path]:  # pragma: no cover - integration
    if is_cancelled():
        raise CancelledError("Conversion aborted by user.")

    ensure_inference_runtime_configured()
    import homr.main as hmain
    import homr.title_detection as htitle
    import onnxruntime as ort
    from homr.main import ProcessingConfig, XmlGeneratorArguments, download_weights, process_image

    ort.set_default_logger_severity(3)
    from ..config import is_frozen
    from ..model_store import ModelManager, create_rapidocr_reader, patched_homr_download_timeout

    ocr_ver_dir: Path | None = None
    if models_dir is not None:
        mgr = ModelManager(models_dir)
        if not mgr.status().ready:
            mgr.ensure(is_cancelled=is_cancelled)
        _, ocr_ver_dir = configure_model_cache(models_dir)
    else:
        if is_frozen():
            raise OmrError("Packaged build requires an explicit writable models_dir.")
        with patched_homr_download_timeout():
            download_weights(segnet_use_gpu=False, transformer_use_gpu=False, coreml_encoder=False)

    assert_required_homr_models_present()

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
    if htitle._reader is None:
        htitle._reader = create_rapidocr_reader(ocr_ver_dir, models_dir=models_dir)
    cfg = ProcessingConfig(
        enable_debug=False,
        enable_cache=False,
        write_staff_positions=False,
        read_staff_positions=False,
        selected_staff=-1,
        transformer_use_gpu=False,
        segnet_use_gpu=False,
        coreml_encoder=False,
        title_detection=True,
    )
    xargs = XmlGeneratorArguments(large_page=False, metronome=None, tempo=None)

    orig_extract = hmain.extract
    orig_ellipses = hmain.create_bounding_ellipses
    orig_clahe = hmain.color_adjust.apply_clahe
    captured: dict[str, Any] = {}

    def _custom_extract(preprocessed, img_path, step_size=320, use_cache=False, use_gpu_inference=False):
        return orig_extract(
            preprocessed,
            img_path,
            step_size=int(segnet_step_size),
            use_cache=use_cache,
            use_gpu_inference=use_gpu_inference,
        )

    def _custom_ellipses(notehead_map, min_size=(4, 4), **kwargs):
        ms = (int(min_notehead_size), int(min_notehead_size))
        return orig_ellipses(notehead_map, min_size=ms, **kwargs)

    hmain.extract = _custom_extract
    hmain.create_bounding_ellipses = _custom_ellipses
    if (preprocess_mode or "auto").strip().lower() == "none":
        hmain.color_adjust.apply_clahe = lambda img: img

    carry_instruments: list[str] = []
    inherited_times: list[Any] | None = None
    last_ts_fn = getattr(hmain, "last_time_signatures", None)
    if not callable(last_ts_fn):
        from homr.music_xml_generator import last_time_signatures as last_ts_fn
    from ..musicxml import ends_with_final_barline

    try:
        with capture_standard_homr_geometry(hmain, captured):
            def _process_one(img: Path) -> Path | None:
                nonlocal inherited_times
                captured.clear()
                if inherited_times is not None:
                    log.info(
                        "Page %s inheriting active time signature(s) from previous page: %s",
                        img.name,
                        inherited_times,
                    )
                    process_image(str(img), cfg, xargs, inherited_times)
                else:
                    process_image(str(img), cfg, xargs)
                xml_path = img.with_suffix(".musicxml")
                if not xml_path.is_file():
                    return None
                try:
                    # Read raw XML BEFORE annotate_standard_page_instruments post-processes it.
                    # Deliberate local multi-piece songbook guard: do not carry time signatures
                    # across an explicit final barline into a new piece on the next page.
                    raw_root = ET.parse(xml_path).getroot()
                    raw_parts = raw_root.findall("part")
                    if raw_parts and ends_with_final_barline(raw_parts[0]):
                        inherited_times = None
                        log.debug("Resetting inherited_times after final barline on %s", img.name)
                    else:
                        raw_ts = last_ts_fn(raw_root)
                        inherited_times = raw_ts if any(t is not None for t in raw_ts) else None
                except Exception as exc:
                    log.warning("Could not extract ending time signature(s) from %s: %s", img.name, exc)
                try:
                    resolved = annotate_standard_page_instruments(
                        img,
                        xml_path,
                        captured.get("multi_staffs", ()),
                        captured.get("to_input_image"),
                        ocr_reader=htitle._reader,
                        ocr_dir=ocr_ver_dir,
                        fallback_instruments=carry_instruments or None,
                    )
                    if any(
                        name and name.strip() not in ("Piano", "Voice") for name in resolved
                    ):
                        carry_instruments[:] = list(resolved)
                except Exception as exc:
                    log.warning("Standard instrument annotation failed on %s: %s", img.name, exc)
                return xml_path

            return run_pages(image_paths, _process_one, page_cb=page_cb, is_cancelled=is_cancelled)
    finally:
        hmain.extract = orig_extract
        hmain.create_bounding_ellipses = orig_ellipses
        hmain.color_adjust.apply_clahe = orig_clahe


class HomrEngine(OmrEngine):
    name = "homr"

    def __init__(self, dpi: int = DEFAULT_RENDER_DPI,
                 pages_spec: str | None = None,
                 is_cancelled: Callable[[], bool] = lambda: False,
                 preprocess_mode: str = "auto",
                 deskew: bool = False,
                 segnet_step_size: int = 320,
                 min_notehead_size: int = 4,
                 renderer: Callable[..., list[Path]] = _default_render_pdf,
                 runner: Callable[..., list[Path]] = _default_run_homr,
                 page_callback: Callable[[int, int], None] | None = None,
                 models_dir: Path | None = None,
                 full_score: bool = False,
                 full_score_target_width: int = 3840,
                 staff_callback: Callable[[int, int, int, int], None] | None = None,
                 fullscore_runner: Callable[..., list[Path]] | None = None) -> None:
        self.dpi = dpi
        self.pages_spec = pages_spec
        self._is_cancelled = is_cancelled
        self.preprocess_mode = preprocess_mode
        self.deskew = deskew
        self.segnet_step_size = segnet_step_size
        self.min_notehead_size = min_notehead_size
        self._render = renderer
        self._run = runner
        self._page_cb = page_callback
        self.models_dir = models_dir
        self.full_score = bool(full_score)
        self.full_score_target_width = int(full_score_target_width)
        self._staff_cb = staff_callback
        self._fullscore_run = fullscore_runner

    def recognize(self, pdf: Path, out_dir: Path) -> list[Path]:
        pdf, out_dir = Path(pdf), Path(out_dir)
        if not pdf.is_file():
            raise OmrError(f"Input PDF not found: {pdf}")
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            if self._render is _default_render_pdf:
                pages = self._render(
                    pdf, out_dir, self.dpi, self.pages_spec, self._is_cancelled,
                    self.preprocess_mode, self.deskew
                )
            else:
                pages = self._render(pdf, out_dir, self.dpi, self.pages_spec, self._is_cancelled)
        except (OmrError, CancelledError):
            raise
        except Exception as exc:
            log.exception("Failed to render PDF pages")
            if isinstance(exc, MemoryError) or _is_cv2_oom(exc):
                raise OmrMemoryError(f"Failed to render PDF pages: {type(exc).__name__}: {exc}") from exc
            raise OmrRenderError(f"Failed to render PDF pages: {type(exc).__name__}: {exc}") from exc

        log.info(
            "Rendered %d page(s) at %d DPI (preprocess=%s, deskew=%s, step=%d, min_notehead=%d, full_score=%s); running homr AI...",
            len(pages), self.dpi, self.preprocess_mode, self.deskew,
            self.segnet_step_size, self.min_notehead_size, self.full_score,
        )
        try:
            if self.full_score:
                fs_runner = self._fullscore_run
                if fs_runner is None:
                    from ..fullscore.runner import run_fullscore_homr

                    fs_runner = run_fullscore_homr
                outputs = sorted(
                    fs_runner(
                        pages,
                        page_cb=self._page_cb,
                        staff_cb=self._staff_cb,
                        is_cancelled=self._is_cancelled,
                        target_width=self.full_score_target_width,
                        segnet_step_size=self.segnet_step_size,
                        min_notehead_size=self.min_notehead_size,
                        preprocess_mode=self.preprocess_mode,
                        models_dir=self.models_dir,
                    )
                )
            elif self._run is _default_run_homr:
                outputs = sorted(
                    self._run(
                        pages, self._page_cb, self._is_cancelled,
                        self.segnet_step_size, self.min_notehead_size, self.preprocess_mode,
                        models_dir=self.models_dir,
                    )
                )
            else:
                outputs = sorted(self._run(pages, self._page_cb, self._is_cancelled))
        except (OmrError, CancelledError):
            raise
        except Exception as exc:
            log.exception("homr recognition failed")
            if isinstance(exc, MemoryError) or _is_cv2_oom(exc):
                raise OmrMemoryError(f"homr recognition ran out of memory: {type(exc).__name__}: {exc}") from exc
            raise OmrError(f"homr recognition failed: {type(exc).__name__}: {exc}") from exc

        if not outputs:
            raise OmrError("homr produced no MusicXML output (score may be unreadable)")
        log.info("homr produced %d file(s): %s", len(outputs), [p.name for p in outputs])
        return outputs
