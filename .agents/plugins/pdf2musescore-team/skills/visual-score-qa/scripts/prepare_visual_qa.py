"""Deterministic visual QA rendering, alignment, side-by-side comparison, and cropping CLI."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

log = logging.getLogger("pdf2musescore.visual_qa")

VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_NATURAL_RE = re.compile(r"(\d+)")


def _natural_sort_key(path: Path) -> list[int | str]:
    """Return a case-insensitive natural sort key for rendered page filenames."""
    return [int(part) if part.isdigit() else part for part in _NATURAL_RE.split(path.name.lower())]


def configure_logging(
    level_name: str | None = None,
    log_file: Path | None = None,
) -> logging.Logger:
    """Configure verbose logging with an explicit or env-driven log level."""
    raw = (level_name or os.environ.get("PDF2MSCZ_LOG_LEVEL") or "INFO").strip().upper()
    if raw not in VALID_LOG_LEVELS:
        raise ValueError(f"Invalid log level {raw!r}; expected one of {VALID_LOG_LEVELS}")
    level = getattr(logging, raw)

    logger = logging.getLogger("pdf2musescore.visual_qa")
    logger.setLevel(level)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    logger.propagate = False
    logger.debug("Logging configured at level=%s (log_file=%s)", raw, log_file)
    return logger


def validate_tmp_output_dir(path: Path, *, allow_non_tmp: bool = False) -> Path:
    """Ensure output paths stay inside a ``tmp`` directory unless explicitly overridden."""
    resolved = Path(path).resolve()
    if not allow_non_tmp and not any(part.lower() == "tmp" for part in resolved.parts):
        raise ValueError(
            f"Refusing to write visual QA outputs outside a 'tmp' directory: {resolved}. "
            "Pass --allow-non-tmp to override."
        )
    return resolved


def ensure_workspace_on_sys_path(workspace: Path) -> Path:
    """Add ``<workspace>/src`` to ``sys.path`` when present so ``pdf2musescore`` imports cleanly."""
    ws = Path(workspace).resolve()
    src_dir = ws / "src"
    if src_dir.is_dir():
        src_str = str(src_dir)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)
            log.debug("Added workspace src to sys.path: %s", src_dir)
    return ws


def resolve_models_dir(workspace: Path) -> Path:
    """Resolve local ONNX models directory without hardcoded user paths."""
    env_dir = os.environ.get("PDF2MUSESCORE_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        candidate = Path(local_app) / "pdf2musescore" / "models"
        if candidate.is_dir():
            return candidate
    return Path(workspace).resolve() / "tmp" / "models"


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load Segoe UI / Arial on Windows, falling back to Pillow's default font."""
    candidates = (
        [Path(r"C:\Windows\Fonts\segoeuib.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf")]
        if bold
        else [Path(r"C:\Windows\Fonts\segoeui.ttf"), Path(r"C:\Windows\Fonts\arial.ttf")]
    )
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def trim_whitespace(img: Image.Image, *, pad: int = 16, threshold: int = 248) -> Image.Image:
    """Gently trim outer blank margins and apply balanced white padding."""
    rgb = img.convert("RGB")
    gray = rgb.convert("L")
    mask = gray.point(lambda p: 255 if p < threshold else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return rgb
    cropped = rgb.crop(bbox)
    return ImageOps.expand(cropped, border=pad, fill=(255, 255, 255))


def parse_crop_box(raw: str, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Parse ``x0,y0,x1,y1`` as normalized (0..1) fractions or pixel coordinates."""
    parts = [p.strip() for p in (raw or "").split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"Crop box must have 4 comma-separated numbers (got {raw!r})")
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"Crop box contains non-numeric values: {raw!r}") from exc

    if all(0.0 <= v <= 1.0 for v in vals):
        x0 = int(round(vals[0] * img_w))
        y0 = int(round(vals[1] * img_h))
        x1 = int(round(vals[2] * img_w))
        y1 = int(round(vals[3] * img_h))
    else:
        x0, y0, x1, y1 = (int(round(v)) for v in vals)

    x0 = max(0, min(img_w - 1, x0))
    y0 = max(0, min(img_h - 1, y0))
    x1 = max(0, min(img_w, x1))
    y1 = max(0, min(img_h, y1))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(
            f"Invalid crop box after clamping ({x0},{y0},{x1},{y1}) for image {img_w}x{img_h}"
        )
    return (x0, y0, x1, y1)


def render_source_pages(
    source: Path,
    out_dir: Path,
    *,
    pages_spec: str | None = None,
    preview_dpi: int = 200,
) -> list[dict[str, Any]]:
    """Render selected pages of a source PDF or image into ``out_dir`` as RGB PNGs."""
    import pypdfium2 as pdfium

    from pdf2musescore.engines.homr_engine import (
        get_pdf_page_count,
        is_image_file,
        load_pil_image_rgb,
        parse_page_spec,
    )

    src = Path(source)
    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    total_pages = get_pdf_page_count(src)
    selected = parse_page_spec(pages_spec, total_pages)
    log.info("Rendering %d source page(s) from %s (selected=%s, dpi=%d)", len(selected), src.name, selected, preview_dpi)

    rendered: list[dict[str, Any]] = []
    if is_image_file(src):
        for pno in selected:
            pil = load_pil_image_rgb(src, page_number=pno)
            dst = out / f"source_p{pno:03d}.png"
            pil.save(dst, format="PNG")
            log.debug("Saved source image page %d -> %s (%dx%d)", pno, dst.name, pil.width, pil.height)
            rendered.append({"page": pno, "path": str(dst), "width": pil.width, "height": pil.height})
        return rendered

    doc = pdfium.PdfDocument(str(src))
    try:
        for pno in selected:
            page = doc[pno - 1]
            try:
                pil = page.render(scale=preview_dpi / 72.0).to_pil().convert("RGB")
            finally:
                page.close()
            dst = out / f"source_p{pno:03d}.png"
            pil.save(dst, format="PNG")
            log.debug("Saved source PDF page %d -> %s (%dx%d)", pno, dst.name, pil.width, pil.height)
            rendered.append({"page": pno, "path": str(dst), "width": pil.width, "height": pil.height})
    finally:
        doc.close()
    return rendered


def render_mscz_pages(
    mscz_path: Path,
    out_dir: Path,
    *,
    musescore_exe: Path,
    preview_dpi: int = 200,
    prefix: str = "aligned",
    timeout_sec: int = 180,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> list[dict[str, Any]]:
    """Render all pages of ``mscz_path`` to PNG via MuseScore 4 CLI and normalize page names."""
    mscz = Path(mscz_path)
    ms_exe = Path(musescore_exe)
    if not mscz.is_file():
        raise FileNotFoundError(f"MuseScore file not found: {mscz}")
    if not ms_exe.is_file():
        raise FileNotFoundError(f"MuseScore executable not found: {ms_exe}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob(f"{prefix}*.png"):
        stale.unlink(missing_ok=True)

    raw_target = out / f"{prefix}.png"
    cmd = [str(ms_exe), "-r", str(int(preview_dpi)), "-o", str(raw_target), str(mscz)]
    log.info("Rendering MuseScore pages via CLI: %s", " ".join(cmd))
    res = runner(cmd, capture_output=True, text=True, timeout=timeout_sec)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"MuseScore CLI failed (code {res.returncode}): {detail}")

    raw_pages = sorted(out.glob(f"{prefix}*.png"), key=_natural_sort_key)
    if not raw_pages:
        raise RuntimeError(f"MuseScore CLI produced no PNG files in {out}")

    normalized: list[dict[str, Any]] = []
    temp_paths: list[Path] = []
    for idx, src_png in enumerate(raw_pages, start=1):
        tmp_png = out / f"__tmp_{prefix}_{idx:03d}.png"
        src_png.rename(tmp_png)
        temp_paths.append(tmp_png)

    for idx, tmp_png in enumerate(temp_paths, start=1):
        dst_png = out / f"{prefix}_p{idx:03d}.png"
        tmp_png.rename(dst_png)
        with Image.open(dst_png) as im:
            w, h = im.size
        log.debug("MuseScore rendered %s page %d -> %s (%dx%d)", prefix, idx, dst_png.name, w, h)
        normalized.append({"page": idx, "path": str(dst_png), "width": w, "height": h})

    log.info("MuseScore rendered %d page(s) for %s", len(normalized), prefix)
    return normalized


def derive_reflow_mscz(
    aligned_xml: Path,
    reflow_xml: Path,
    reflow_mscz: Path,
    *,
    musescore_exe: Path,
    exporter_factory: Callable[[Path], Any] | None = None,
) -> Path:
    """Create the default reflowed ``.mscz`` from ``aligned_xml`` without re-running OMR.

    Preserves system breaks only at measures carrying an explicit section heading
    (``has_section_heading``), aligning closely with Single-Part ``merge.py`` behavior
    (note: Single-Part production preserves page-start headings only when mid-page
    sections exist or the prior page ended with a final barline, and Full Score
    strips all breaks). Plain mid-piece key/time changes, repeats, and double barlines
    do not force orphan system breaks.
    """
    from pdf2musescore.exporters.musescore import MuseScoreExporter
    from pdf2musescore.musicxml import (
        read_score,
        strip_layout_breaks,
        write_musicxml,
    )
    from pdf2musescore.sections import has_section_heading

    root = read_score(Path(aligned_xml))
    preserve_indices: set[int] = set()
    first_part = root.find("part")
    if first_part is not None:
        measures = first_part.findall("measure")
        for idx in range(1, len(measures)):
            if has_section_heading(measures[idx]):
                preserve_indices.add(idx)

    strip_layout_breaks(root, preserve_measure_indices=preserve_indices or None)
    write_musicxml(root, Path(reflow_xml))
    exporter_cls = exporter_factory or MuseScoreExporter
    exporter = exporter_cls(Path(musescore_exe))
    result = exporter.export(Path(reflow_xml), Path(reflow_mscz))
    log.info("Derived reflowed score %s (preserved_sections=%d)", result.name, len(preserve_indices))
    return Path(result)


def _fit_width(img: Image.Image, max_w: int) -> Image.Image:
    if img.width <= max_w:
        return img
    scale = max_w / float(img.width)
    return img.resize((max_w, max(1, int(round(img.height * scale)))), Image.Resampling.LANCZOS)


def _placeholder_panel(width: int, height: int, message: str = "(No corresponding page)") -> Image.Image:
    panel = Image.new("RGB", (max(300, width), max(240, height)), (248, 250, 252))
    draw = ImageDraw.Draw(panel)
    font = _load_font(22, bold=True)
    draw.rectangle((10, 10, panel.width - 11, panel.height - 11), outline=(203, 213, 225), width=2)
    bbox = draw.textbbox((0, 0), message, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((panel.width - tw) // 2, (panel.height - th) // 2), message, fill=(100, 116, 139), font=font)
    return panel


def compose_side_by_side(
    left_img: Image.Image | None,
    right_img: Image.Image | None,
    out_path: Path,
    *,
    left_label: str = "Source (Expected)",
    right_label: str = "MuseScore 4 Output (Actual)",
    title: str | None = None,
    max_panel_width: int = 1100,
    trim: bool = True,
) -> Path:
    """Compose a labeled side-by-side Before/After PNG card."""
    left = _fit_width(trim_whitespace(left_img) if trim else left_img.convert("RGB"), max_panel_width) if left_img is not None else None
    right = _fit_width(trim_whitespace(right_img) if trim else right_img.convert("RGB"), max_panel_width) if right_img is not None else None

    if left is None and right is None:
        raise ValueError("At least one of left_img or right_img must be provided")
    if left is None and right is not None:
        left = _placeholder_panel(right.width, right.height)
    if right is None and left is not None:
        right = _placeholder_panel(left.width, left.height)
    assert left is not None and right is not None

    margin = 24
    gap = 28
    title_h = 44 if title else 0
    label_h = 34
    content_h = max(left.height, right.height)
    canvas_w = margin * 2 + left.width + gap + right.width
    canvas_h = margin * 2 + title_h + label_h + content_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(22, bold=True)
    label_font = _load_font(17, bold=True)

    y_cursor = margin
    if title:
        draw.text((margin, y_cursor + 4), title, fill=(15, 23, 42), font=title_font)
        y_cursor += title_h

    left_x = margin
    right_x = margin + left.width + gap
    draw.text((left_x, y_cursor + 4), left_label, fill=(30, 58, 138), font=label_font)
    draw.text((right_x, y_cursor + 4), right_label, fill=(21, 128, 61), font=label_font)
    y_cursor += label_h

    canvas.paste(left, (left_x, y_cursor))
    canvas.paste(right, (right_x, y_cursor))
    draw.rectangle((left_x - 1, y_cursor - 1, left_x + left.width, y_cursor + left.height), outline=(148, 163, 184), width=1)
    draw.rectangle((right_x - 1, y_cursor - 1, right_x + right.width, y_cursor + right.height), outline=(148, 163, 184), width=1)

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst, format="PNG")
    log.debug("Saved side-by-side comparison %s (%dx%d)", dst.name, canvas_w, canvas_h)
    return dst


def slice_horizontal_strips(
    left_path: Path | None,
    right_path: Path | None,
    out_dir: Path,
    *,
    page_index: int,
    num_strips: int = 3,
    overlap_ratio: float = 0.12,
) -> list[dict[str, Any]]:
    """Slice source & output pages into overlapping horizontal zoom bands for crisp inspection."""
    if num_strips <= 0:
        return []
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    left_full = trim_whitespace(Image.open(left_path)) if left_path and Path(left_path).is_file() else None
    right_full = trim_whitespace(Image.open(right_path)) if right_path and Path(right_path).is_file() else None
    if left_full is None and right_full is None:
        return []

    strips_meta: list[dict[str, Any]] = []
    step = 1.0 / float(num_strips)
    pad = overlap_ratio * 0.5
    for band in range(num_strips):
        y0_f = max(0.0, band * step - (pad if band > 0 else 0.0))
        y1_f = min(1.0, (band + 1) * step + (pad if band < num_strips - 1 else 0.0))

        left_crop = None
        if left_full is not None:
            ly0 = int(round(y0_f * left_full.height))
            ly1 = max(ly0 + 1, int(round(y1_f * left_full.height)))
            left_crop = left_full.crop((0, ly0, left_full.width, ly1))

        right_crop = None
        if right_full is not None:
            ry0 = int(round(y0_f * right_full.height))
            ry1 = max(ry0 + 1, int(round(y1_f * right_full.height)))
            right_crop = right_full.crop((0, ry0, right_full.width, ry1))

        dst = out / f"compare_p{page_index:03d}_band{band + 1}.png"
        compose_side_by_side(
            left_crop,
            right_crop,
            dst,
            left_label=f"Source P{page_index} — Band {band + 1}/{num_strips} ({int(y0_f * 100)}%-{int(y1_f * 100)}%)",
            right_label=f"MuseScore Output P{page_index} — Band {band + 1}/{num_strips}",
            trim=False,
        )
        strips_meta.append(
            {
                "page": page_index,
                "band": band + 1,
                "y_range": [round(y0_f, 3), round(y1_f, 3)],
                "path": str(dst),
            }
        )
    return strips_meta


def summarize_musicxml(path: Path) -> dict[str, Any]:
    """Extract structural score metrics from a ``.musicxml`` or ``.mscz`` file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Score file not found for summary: {target}")

    if target.suffix.lower() == ".mscz":
        with zipfile.ZipFile(target) as zf:
            mscx_names = [n for n in zf.namelist() if n.endswith(".mscx")]
            if not mscx_names:
                raise ValueError(f"No .mscx entry found inside {target}")
            root = ET.fromstring(zf.read(mscx_names[0]))
        parts = root.findall("./Score/Part")
        staves = root.findall("./Score/Staff")
        part_names = [
            (p.findtext("trackName") or p.findtext("./Instrument/longName") or f"Part {idx}").strip()
            for idx, p in enumerate(parts, start=1)
        ]
        measures = len(staves[0].findall("Measure")) if staves else 0
        notes = len(root.findall(".//Chord/Note"))
        tempos = ["".join(t.itertext()).strip() for t in root.findall(".//Tempo/text") if "".join(t.itertext()).strip()]
        rehearsals = [
            "".join(r.itertext()).strip() for r in root.findall(".//RehearsalMark/text") if "".join(r.itertext()).strip()
        ]
        return {
            "format": "mscz",
            "parts": len(parts),
            "part_names": part_names,
            "measures": measures,
            "notes": notes,
            "tempos": tempos,
            "rehearsal_marks": rehearsals,
        }

    root = ET.parse(target).getroot()
    score_parts = root.findall("./part-list/score-part")
    part_names = [(sp.findtext("part-name") or sp.get("id") or "").strip() for sp in score_parts]
    parts = root.findall("part")
    measures = len(parts[0].findall("measure")) if parts else 0
    notes = sum(1 for n in root.findall(".//note") if n.find("rest") is None)
    time_sigs: list[str] = []
    keys: list[str] = []
    clefs: list[str] = []
    tempos: list[str] = []
    rehearsals: list[str] = []
    if parts:
        for m in parts[0].findall("measure"):
            for t in m.findall("./attributes/time"):
                b, bt = t.findtext("beats"), t.findtext("beat-type")
                if b and bt:
                    time_sigs.append(f"M{m.get('number')}:{b}/{bt}")
            for k in m.findall("./attributes/key"):
                f = k.findtext("fifths")
                if f is not None:
                    keys.append(f"M{m.get('number')}:fifths={f}")
            for c in m.findall("./attributes/clef"):
                sg, ln = c.findtext("sign"), c.findtext("line") or ""
                if sg:
                    clefs.append(f"M{m.get('number')}:{sg}{ln}")
            for r in m.findall(".//rehearsal"):
                if r.text and r.text.strip():
                    rehearsals.append(f"M{m.get('number')}:{r.text.strip()}")
            for d in m.findall("direction"):
                words = " ".join((w.text or "").strip() for w in d.findall(".//words") if (w.text or "").strip())
                bpm = d.findtext(".//metronome/per-minute")
                if words or bpm:
                    tempos.append(f"M{m.get('number')}:{words}{f' (BPM={bpm})' if bpm else ''}".strip())

    return {
        "format": "musicxml",
        "parts": len(parts),
        "part_names": part_names,
        "measures": measures,
        "notes": notes,
        "time_signatures": time_sigs,
        "keys": keys,
        "clefs": clefs,
        "tempos": tempos,
        "rehearsal_marks": rehearsals,
    }


def run_prepare(
    *,
    source: Path,
    workspace: Path,
    out_dir: Path | None = None,
    pages_spec: str | None = None,
    mode: str = "single",
    dpi: int | None = None,
    preview_dpi: int = 200,
    preprocess: str = "auto",
    deskew: bool = False,
    existing_mscz: Path | None = None,
    strips: int = 3,
    musescore_exe: Path | None = None,
    log_level: str | None = None,
    allow_non_tmp: bool = False,
    pipeline_factory: Callable[..., Any] | None = None,
    musescore_runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    exporter_factory: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    """Run conversion (or stage an existing .mscz) and generate all visual QA artifacts."""
    t0 = time.perf_counter()
    ws = ensure_workspace_on_sys_path(workspace)
    src = Path(source).resolve()

    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_stem = re.sub(r"[^0-9A-Za-z._-]", "_", src.stem)[:40] or "score"
        target_out = ws / "tmp" / "visual_qa" / f"{stamp}_{safe_stem}"
    else:
        target_out = Path(out_dir)
    resolved_out = validate_tmp_output_dir(target_out, allow_non_tmp=allow_non_tmp)
    resolved_out.mkdir(parents=True, exist_ok=True)
    configure_logging(log_level, log_file=resolved_out / "visual_qa.log")

    from pdf2musescore.config import AppConfig
    from pdf2musescore.deps import MUSESCORE, find_tool
    from pdf2musescore.options import DEFAULT_RENDER_DPI, FULL_SCORE_DEFAULT_DPI, ConversionOptions
    from pdf2musescore.pipeline import Pipeline

    ms_path = Path(musescore_exe) if musescore_exe else find_tool(MUSESCORE)
    if ms_path is None or not Path(ms_path).is_file():
        raise FileNotFoundError("MuseScore 4 executable not found; pass --musescore-exe explicitly.")

    is_fullscore = mode.strip().lower() == "fullscore"
    effective_dpi = int(dpi) if dpi is not None else (FULL_SCORE_DEFAULT_DPI if is_fullscore else DEFAULT_RENDER_DPI)
    log.info(
        "Starting visual QA preparation: source=%s, mode=%s, dpi=%d, preview_dpi=%d, pages=%s, existing_mscz=%s",
        src.name, mode, effective_dpi, preview_dpi, pages_spec or "all", existing_mscz,
    )

    source_pages = render_source_pages(
        src,
        resolved_out / "source",
        pages_spec=pages_spec,
        preview_dpi=preview_dpi,
    )

    scores_dir = resolved_out / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    aligned_mscz: Path | None = None
    reflow_mscz: Path | None = None
    aligned_xml: Path | None = None
    reflow_xml: Path | None = None
    reflow_same_as_aligned = False

    if existing_mscz is not None:
        ext_src = Path(existing_mscz).resolve()
        if not ext_src.is_file():
            raise FileNotFoundError(f"Existing MuseScore file not found: {ext_src}")
        reflow_mscz = scores_dir / "reflow.mscz"
        shutil.copy2(ext_src, reflow_mscz)
        aligned_mscz = reflow_mscz
        reflow_same_as_aligned = True
        log.info("Staged existing .mscz for visual QA: %s", reflow_mscz.name)
    else:
        work_dir = resolved_out / "work"
        cfg = AppConfig(
            work_dir=work_dir,
            models_dir=resolve_models_dir(ws),
            log_level="DEBUG",
            musescore_path=Path(ms_path),
        )
        opts = ConversionOptions(
            render_dpi=effective_dpi,
            preprocess_mode=preprocess,
            deskew=deskew,
            keep_line_breaks=True,
            full_score=is_fullscore,
        )
        aligned_mscz = scores_dir / "aligned.mscz"
        pipe_cls = pipeline_factory or Pipeline
        pipe = pipe_cls(cfg)
        pipe.convert(src, aligned_mscz, pages_spec=pages_spec, options=opts)

        staged_jobs = sorted(work_dir.glob("job-*/score.musicxml"), key=lambda p: p.stat().st_mtime)
        if staged_jobs:
            aligned_xml = scores_dir / "aligned.musicxml"
            shutil.copy2(staged_jobs[-1], aligned_xml)
            log.info("Captured staged MusicXML: %s", aligned_xml.name)

        if is_fullscore or aligned_xml is None:
            reflow_same_as_aligned = True
            reflow_mscz = aligned_mscz
        else:
            reflow_xml = scores_dir / "reflow.musicxml"
            reflow_mscz = scores_dir / "reflow.mscz"
            derive_reflow_mscz(
                aligned_xml,
                reflow_xml,
                reflow_mscz,
                musescore_exe=Path(ms_path),
                exporter_factory=exporter_factory,
            )

    assert aligned_mscz is not None and reflow_mscz is not None
    aligned_pages = render_mscz_pages(
        aligned_mscz,
        resolved_out / "aligned",
        musescore_exe=Path(ms_path),
        preview_dpi=preview_dpi,
        prefix="aligned",
        runner=musescore_runner,
    )
    if reflow_same_as_aligned:
        reflow_pages = aligned_pages
    else:
        reflow_pages = render_mscz_pages(
            reflow_mscz,
            resolved_out / "reflow",
            musescore_exe=Path(ms_path),
            preview_dpi=preview_dpi,
            prefix="reflow",
            runner=musescore_runner,
        )

    compare_pages: list[dict[str, Any]] = []
    strip_pages: list[dict[str, Any]] = []
    max_pages = max(len(source_pages), len(aligned_pages))
    for idx in range(max_pages):
        s_meta = source_pages[idx] if idx < len(source_pages) else None
        a_meta = aligned_pages[idx] if idx < len(aligned_pages) else None
        s_img = Image.open(s_meta["path"]) if s_meta else None
        a_img = Image.open(a_meta["path"]) if a_meta else None
        p_label = s_meta["page"] if s_meta else idx + 1
        cmp_dst = resolved_out / "compare" / f"compare_aligned_p{idx + 1:03d}.png"
        compose_side_by_side(
            s_img,
            a_img,
            cmp_dst,
            left_label=f"Source Page {p_label}",
            right_label=f"MuseScore Output Page {idx + 1} ({'Existing' if existing_mscz else 'Line-Break Aligned'})",
            title=f"Visual QA Comparison — {src.name} (Page Pair {idx + 1}/{max_pages})",
        )
        if s_img is not None:
            s_img.close()
        if a_img is not None:
            a_img.close()
        compare_pages.append({"pair_index": idx + 1, "source_page": p_label if s_meta else None, "path": str(cmp_dst)})

        strip_pages.extend(
            slice_horizontal_strips(
                Path(s_meta["path"]) if s_meta else None,
                Path(a_meta["path"]) if a_meta else None,
                resolved_out / "strips",
                page_index=idx + 1,
                num_strips=strips,
            )
        )

    summary_target = aligned_xml if (aligned_xml and aligned_xml.is_file()) else aligned_mscz
    score_summary = summarize_musicxml(summary_target)
    elapsed = round(time.perf_counter() - t0, 2)

    manifest: dict[str, Any] = {
        "source_name": src.name,
        "mode": mode,
        "pages_spec": pages_spec or "all",
        "options": {
            "render_dpi": effective_dpi,
            "preview_dpi": preview_dpi,
            "preprocess_mode": preprocess,
            "deskew": deskew,
            "existing_mscz": existing_mscz is not None,
            "reflow_same_as_aligned": reflow_same_as_aligned,
        },
        "elapsed_sec": elapsed,
        "out_dir": str(resolved_out),
        "scores": {
            "aligned_mscz": str(aligned_mscz),
            "reflow_mscz": str(reflow_mscz),
            "aligned_musicxml": str(aligned_xml) if aligned_xml else None,
            "reflow_musicxml": str(reflow_xml) if reflow_xml else None,
        },
        "source_pages": source_pages,
        "aligned_pages": aligned_pages,
        "reflow_pages": reflow_pages,
        "compare_pages": compare_pages,
        "strips": strip_pages,
        "score_summary": score_summary,
    }
    manifest_path = resolved_out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log.info("Visual QA preparation finished in %.2fs -> %s", elapsed, manifest_path)
    return manifest


def run_crop(
    *,
    left: Path,
    left_box: str,
    out: Path,
    right: Path | None = None,
    right_box: str | None = None,
    title: str | None = None,
    left_label: str = "Source (Expected)",
    right_label: str = "MuseScore 4 Output (Actual)",
    log_level: str | None = None,
    allow_non_tmp: bool = False,
) -> Path:
    """Create a zoomed single or side-by-side Before/After evidence crop PNG."""
    dst = validate_tmp_output_dir(Path(out), allow_non_tmp=allow_non_tmp)
    dst.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(log_level)

    left_path = Path(left)
    if not left_path.is_file():
        raise FileNotFoundError(f"Left image not found: {left_path}")
    with Image.open(left_path) as lim:
        l_rgb = lim.convert("RGB")
        l_coords = parse_crop_box(left_box, l_rgb.width, l_rgb.height)
        l_crop = l_rgb.crop(l_coords)

    if right is None:
        l_crop.save(dst, format="PNG")
        log.info("Saved single crop %s (%dx%d)", dst, l_crop.width, l_crop.height)
        return dst

    right_path = Path(right)
    if not right_path.is_file():
        raise FileNotFoundError(f"Right image not found: {right_path}")
    with Image.open(right_path) as rim:
        r_rgb = rim.convert("RGB")
        r_coords = parse_crop_box(right_box or left_box, r_rgb.width, r_rgb.height)
        r_crop = r_rgb.crop(r_coords)

    compose_side_by_side(
        l_crop,
        r_crop,
        dst,
        left_label=left_label,
        right_label=right_label,
        title=title,
        trim=False,
    )
    log.info("Saved Before/After crop card %s", dst)
    return dst


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prepare_visual_qa.py",
        description="Render, align, compare, and crop sheet music for manual visual QA.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Render source & MuseScore outputs and build comparison sheets.")
    p_prep.add_argument("--source", required=True, type=Path, help="Source PDF or sheet-music image.")
    p_prep.add_argument("--workspace", default=Path("."), type=Path, help="pdf2musescore workspace root.")
    p_prep.add_argument("--out-dir", default=None, type=Path, help="Output directory (must be inside tmp/).")
    p_prep.add_argument("--pages", default=None, help="Optional page selection spec (e.g. '1' or '2-3, 5').")
    p_prep.add_argument("--mode", choices=("single", "fullscore"), default="single", help="Conversion mode.")
    p_prep.add_argument("--dpi", type=int, default=None, help="OMR render DPI (default 400 single / 500 fullscore).")
    p_prep.add_argument("--preview-dpi", type=int, default=200, help="PNG preview render DPI (default 200).")
    p_prep.add_argument("--preprocess", choices=("auto", "faded", "binarize", "none"), default="auto")
    p_prep.add_argument("--deskew", action="store_true", help="Enable page deskew preprocessing.")
    p_prep.add_argument("--existing-mscz", default=None, type=Path, help="Skip OMR and render an existing .mscz.")
    p_prep.add_argument("--strips", type=int, default=3, help="Number of overlapping horizontal zoom bands per page.")
    p_prep.add_argument("--musescore-exe", default=None, type=Path, help="Explicit path to MuseScore4.exe.")
    p_prep.add_argument("--log-level", default=None, choices=VALID_LOG_LEVELS, help="Logging verbosity.")
    p_prep.add_argument("--allow-non-tmp", action="store_true", help="Override tmp/ output directory safety check.")

    p_crop = sub.add_parser("crop", help="Create a zoomed single or side-by-side discrepancy evidence crop.")
    p_crop.add_argument("--left", required=True, type=Path, help="Source PNG image.")
    p_crop.add_argument("--right", default=None, type=Path, help="Optional MuseScore output PNG image.")
    p_crop.add_argument("--left-box", required=True, help="Crop box 'x0,y0,x1,y1' (normalized 0..1 or pixels).")
    p_crop.add_argument("--right-box", default=None, help="Optional right crop box (defaults to --left-box).")
    p_crop.add_argument("--out", required=True, type=Path, help="Destination crop PNG (inside tmp/).")
    p_crop.add_argument("--title", default=None, help="Optional banner title for side-by-side crop.")
    p_crop.add_argument("--left-label", default="Source (Expected)")
    p_crop.add_argument("--right-label", default="MuseScore 4 Output (Actual)")
    p_crop.add_argument("--log-level", default=None, choices=VALID_LOG_LEVELS)
    p_crop.add_argument("--allow-non-tmp", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "prepare":
        manifest = run_prepare(
            source=args.source,
            workspace=args.workspace,
            out_dir=args.out_dir,
            pages_spec=args.pages,
            mode=args.mode,
            dpi=args.dpi,
            preview_dpi=args.preview_dpi,
            preprocess=args.preprocess,
            deskew=args.deskew,
            existing_mscz=args.existing_mscz,
            strips=args.strips,
            musescore_exe=args.musescore_exe,
            log_level=args.log_level,
            allow_non_tmp=args.allow_non_tmp,
        )
        sys.stdout.write(f"{Path(manifest['out_dir']) / 'manifest.json'}\n")
        return 0
    if args.command == "crop":
        dst = run_crop(
            left=args.left,
            right=args.right,
            left_box=args.left_box,
            right_box=args.right_box,
            out=args.out,
            title=args.title,
            left_label=args.left_label,
            right_label=args.right_label,
            log_level=args.log_level,
            allow_non_tmp=args.allow_non_tmp,
        )
        sys.stdout.write(f"{dst}\n")
        return 0
    return 2  # pragma: no cover - argparse enforces choices


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
