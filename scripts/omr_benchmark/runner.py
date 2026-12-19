"""End-to-end OMR-NED benchmark runner for pdf2musescore.

Supports:
  - ``local``: bundled Bach fixture (``tests/fixtures/bach_cello_suite_2.pdf`` +
    ``.mscz``) plus any paired ``.pdf``/``.png`` + ``.musicxml`` files in
    ``PDF2MUSESCORE_TEST_SCORES_DIR``.
  - ``sheet-music-photos``: public domain scans & smartphone photos from
    ``https://github.com/liebharc/sheet-music-photos`` (cloned to
    ``tmp/datasets/sheet-music-photos`` on first use).
  - ``polish-scores``: optional HuggingFace ``btrkeks/polish-scores`` dataset
    (requires ``pip install -e ".[benchmark]"``).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from scripts.omr_benchmark.compare import summarize_records
from scripts.omr_benchmark.report import generate_html_report
from scripts.omr_benchmark.store import (
    BenchmarkRecord,
    JsonlBenchmarkStore,
    build_failure_record,
    build_success_record,
)
from tests.helpers.musicxml_eval import ScoreConfig, extract_mscz_musicxml, score_musicxml
from tests.helpers.paths import ROOT, resolve_local_models_dir

log = logging.getLogger(__name__)

_SHEET_PHOTOS_REPO = "https://github.com/liebharc/sheet-music-photos.git"
SHEET_PHOTOS_COMMIT = "e03314bddbdb7ce7714ee529b8543e94e9f16b73"
_SCAN_DPI = 200
_DEFAULT_SCORE_CONFIG = ScoreConfig(
    notes_and_rests_only=True,
    ignore_unreliable_articulation=True,
)


@dataclass(frozen=True)
class BenchmarkSample:
    """Single input score paired with its expected MusicXML ground truth."""

    sample_id: str
    dataset: str
    input_path: Path
    expected_xml_path: Path
    pages_spec: str | None = None
    dpi: int | None = None
    deskew: bool | None = None


def _safe_filename(sample_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("_") or "sample"


def load_local_samples(work_dir: Path) -> list[BenchmarkSample]:
    """Load bundled Bach fixture plus any paired files in ``PDF2MUSESCORE_TEST_SCORES_DIR``."""
    samples: list[BenchmarkSample] = []
    bach_pdf = ROOT / "tests" / "fixtures" / "bach_cello_suite_2.pdf"
    bach_mscz = ROOT / "tests" / "fixtures" / "bach_cello_suite_2.mscz"
    if bach_pdf.is_file() and bach_mscz.is_file():
        gt_xml = work_dir / "gt" / "bach_cello_suite_2.musicxml"
        if not gt_xml.is_file():
            gt_xml = extract_mscz_musicxml(bach_mscz, work_dir / "gt")
        samples.append(
            BenchmarkSample(
                sample_id="bach_cello_suite_2_p1",
                dataset="local",
                input_path=bach_pdf,
                expected_xml_path=gt_xml,
                pages_spec="1",
            )
        )

    import os

    scores_dir_raw = os.environ.get("PDF2MUSESCORE_TEST_SCORES_DIR", "").strip()
    if scores_dir_raw:
        scores_dir = Path(scores_dir_raw)
        if scores_dir.is_dir():
            for xml_path in sorted(scores_dir.rglob("*.musicxml")):
                for ext in (".pdf", ".png", ".jpg", ".jpeg"):
                    cand = xml_path.with_suffix(ext)
                    if cand.is_file():
                        rel_id = cand.relative_to(scores_dir).with_suffix("").as_posix()
                        samples.append(
                            BenchmarkSample(
                                sample_id=rel_id,
                                dataset="local",
                                input_path=cand,
                                expected_xml_path=xml_path,
                            )
                        )
                        break
    return samples


def _ensure_sheet_music_photos(dataset_dir: Path, commit: str = SHEET_PHOTOS_COMMIT) -> None:
    if not (dataset_dir / "scans").is_dir():
        dataset_dir.parent.mkdir(parents=True, exist_ok=True)
        log.info("Cloning %s (pinned to %s) into %s", _SHEET_PHOTOS_REPO, commit[:8], dataset_dir)
        subprocess.run(
            ["git", "clone", "--no-checkout", "--filter=blob:none", _SHEET_PHOTOS_REPO, str(dataset_dir)],
            check=True,
        )
        subprocess.run(["git", "-C", str(dataset_dir), "checkout", "--quiet", commit], check=True)
    elif (dataset_dir / ".git").exists():
        head_proc = subprocess.run(
            ["git", "-C", str(dataset_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if head_proc.returncode == 0 and head_proc.stdout.strip() != commit:
            log.info("Updating sheet-music-photos checkout to pinned commit %s", commit[:8])
            subprocess.run(["git", "-C", str(dataset_dir), "fetch", "--quiet", "origin", commit], check=True)
            subprocess.run(["git", "-C", str(dataset_dir), "checkout", "--quiet", commit], check=True)


def _rasterize_first_page(pdf_path: Path, out_png: Path, dpi: int = _SCAN_DPI) -> Path:
    import pypdfium2 as pdfium

    out_png.parent.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        doc[0].render(scale=dpi / 72.0).to_pil().save(out_png)
    finally:
        doc.close()
    return out_png


def load_sheet_music_photos_samples(
    dataset_dir: Path,
    work_dir: Path,
    *,
    only: str = "all",
    verified_only: bool = False,
    limit: int | None = None,
) -> list[BenchmarkSample]:
    """Load scans and/or smartphone photos from pinned ``liebharc/sheet-music-photos``."""
    _ensure_sheet_music_photos(dataset_dir)
    scans_root = dataset_dir / "scans"
    photos_root = dataset_dir / "photos"
    samples: list[BenchmarkSample] = []

    if only in ("all", "scans") and scans_root.is_dir():
        for scan_dir in sorted(p for p in scans_root.iterdir() if p.is_dir()):
            if limit is not None and len(samples) >= limit:
                return samples
            gt = _pick_sheet_photos_gt(scan_dir, verified_only)
            pdf = scan_dir / "page.pdf"
            if gt is None or not pdf.is_file():
                continue
            png = work_dir / "sheet_scans" / f"{scan_dir.name}.png"
            if not png.is_file():
                _rasterize_first_page(pdf, png, dpi=_SCAN_DPI)
            samples.append(
                BenchmarkSample(
                    sample_id=f"scan/{scan_dir.name}",
                    dataset=f"sheet-music-photos@{SHEET_PHOTOS_COMMIT[:8]}",
                    input_path=png,
                    expected_xml_path=gt,
                )
            )

    if only in ("all", "photos") and scans_root.is_dir():
        # Upstream liebharc/sheet-music-photos stores photos under scans/<scan_id>/photos/photos.json.
        for scan_dir in sorted(p for p in scans_root.iterdir() if p.is_dir()):
            photos_dir = scan_dir / "photos"
            manifest_path = photos_dir / "photos.json"
            if not manifest_path.is_file():
                continue
            gt = _pick_sheet_photos_gt(scan_dir, verified_only)
            if gt is None:
                continue
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = payload.get("photos", []) if isinstance(payload, dict) else []
            for entry in entries:
                if limit is not None and len(samples) >= limit:
                    return samples
                fname = str(entry.get("file") or "").strip()
                if not fname:
                    continue
                img_path = photos_dir / fname
                if not img_path.is_file():
                    continue
                samples.append(
                    BenchmarkSample(
                        sample_id=f"photo/{scan_dir.name}/{img_path.stem}",
                        dataset=f"sheet-music-photos@{SHEET_PHOTOS_COMMIT[:8]}",
                        input_path=img_path,
                        expected_xml_path=gt,
                    )
                )

    # Legacy top-level photos/**/*.json layout fallback (kept for backwards compatibility).
    if only in ("all", "photos") and photos_root.is_dir():
        for meta_path in sorted(photos_root.rglob("*.json")):
            if limit is not None and len(samples) >= limit:
                return samples
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            scan_name = str(meta.get("scan") or "")
            if not scan_name:
                continue
            gt = _pick_sheet_photos_gt(scans_root / scan_name, verified_only)
            if gt is None:
                continue
            img_path = None
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                cand = meta_path.with_suffix(ext)
                if cand.is_file():
                    img_path = cand
                    break
            if img_path is None:
                continue
            rel_id = img_path.relative_to(photos_root).with_suffix("").as_posix()
            samples.append(
                BenchmarkSample(
                    sample_id=f"photo/{rel_id}",
                    dataset=f"sheet-music-photos@{SHEET_PHOTOS_COMMIT[:8]}",
                    input_path=img_path,
                    expected_xml_path=gt,
                )
            )

    return samples


def _pick_sheet_photos_gt(scan_dir: Path, verified_only: bool) -> Path | None:
    names = ("page.musicxml",) if verified_only else ("page.musicxml", "reference.musicxml")
    for name in names:
        cand = scan_dir / name
        if cand.is_file():
            return cand
    return None


def load_polish_scores_samples(work_dir: Path, limit: int | None = None) -> list[BenchmarkSample]:
    """Load ``btrkeks/polish-scores`` from HuggingFace (requires optional ``benchmark`` extra)."""
    try:
        import music21  # type: ignore[import-not-found]
        from datasets import Image, load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Dataset 'polish-scores' requires optional benchmark extras. "
            'Install with: pip install -e ".[benchmark]"'
        ) from exc

    ds = load_dataset("btrkeks/polish-scores")["train"]
    ds = ds.cast_column("image", Image(decode=False))
    img_dir = work_dir / "polish_scores"
    img_dir.mkdir(parents=True, exist_ok=True)
    samples: list[BenchmarkSample] = []

    for idx, row in enumerate(ds):
        if limit is not None and len(samples) >= limit:
            break
        kern = str(row["transcription_kern"])
        img_bytes = row["image"]["bytes"]
        img_path = img_dir / f"{idx}.png"
        xml_path = img_dir / f"{idx}.musicxml"
        if not img_path.is_file():
            img_path.write_bytes(img_bytes)
        if not xml_path.is_file():
            first_line = next(
                (ln.strip() for ln in kern.splitlines() if ln.strip() and not ln.strip().startswith("!")),
                "",
            )
            if first_line and not first_line.startswith("**"):
                n_spines = len(first_line.split("\t"))
                kern = "\t".join(["**kern"] * n_spines) + "\n" + kern
            score = music21.converter.parse(kern, format="humdrum")
            score.write("musicxml", fp=str(xml_path))
        samples.append(
            BenchmarkSample(
                sample_id=f"polish/{idx}",
                dataset="polish-scores",
                input_path=img_path,
                expected_xml_path=xml_path,
            )
        )
    return samples


def load_golden_samples(
    work_dir: Path,
    *,
    cache_dir: Path | None = None,
    categories: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[BenchmarkSample]:
    """Load pinned, SHA-256-verified Golden Corpus entries from ``golden_corpus.json``."""
    from tests.helpers.golden_corpus import (
        DEFAULT_CACHE_DIR,
        ensure_asset,
        load_golden_corpus_entries,
        prepare_ground_truth_xml,
    )

    resolved_cache = cache_dir or DEFAULT_CACHE_DIR
    entries = load_golden_corpus_entries(categories=categories)
    if limit is not None:
        entries = entries[:limit]

    samples: list[BenchmarkSample] = []
    for entry in entries:
        in_path = ensure_asset(entry.input_asset, cache_dir=resolved_cache)
        gt_xml = prepare_ground_truth_xml(entry, cache_dir=resolved_cache, work_dir=work_dir)
        samples.append(
            BenchmarkSample(
                sample_id=entry.entry_id,
                dataset=f"golden/{entry.category}",
                input_path=in_path,
                expected_xml_path=gt_xml,
                pages_spec=entry.pages_spec,
                dpi=entry.dpi,
                deskew=entry.deskew,
            )
        )
    return samples


def make_pipeline_converter(
    *,
    work_dir: Path,
    mode: str = "standard",
    dpi: int | None = None,
    preprocess: str = "auto",
    deskew: bool | None = None,
    models_dir: Path | None = None,
) -> Callable[[BenchmarkSample, Path], Path]:
    """Build a converter callable that runs ``pdf2musescore.pipeline.Pipeline``.

    Explicit ``dpi`` / ``deskew`` arguments override per-sample manifest settings;
    passing ``None`` uses each sample's setting (falling back to 200 DPI / ``False``).
    """
    import os

    from pdf2musescore.config import AppConfig, load_config
    from pdf2musescore.options import ConversionOptions
    from pdf2musescore.pipeline import Pipeline

    resolved_models = models_dir or resolve_local_models_dir()
    env_subset = {
        k: v
        for k, v in os.environ.items()
        if k in ("PDF2MSCZ_CPU_THREADS", "PDF2MSCZ_BACKGROUND_PRIORITY")
    }
    env_cfg = load_config(path=work_dir / "__nonexistent_config__.toml", environ=env_subset)

    def _convert(sample: BenchmarkSample, out_xml: Path) -> Path:
        sample_dpi = dpi if dpi is not None else (sample.dpi if sample.dpi is not None else 200)
        sample_deskew = (
            deskew if deskew is not None else (sample.deskew if sample.deskew is not None else False)
        )
        cfg = AppConfig(
            work_dir=work_dir / "jobs" / _safe_filename(sample.sample_id),
            models_dir=resolved_models,
            render_dpi=sample_dpi,
            cpu_threads=env_cfg.cpu_threads,
            background_priority=env_cfg.background_priority,
        )
        opts = ConversionOptions(
            render_dpi=sample_dpi,
            preprocess_mode=preprocess,
            deskew=sample_deskew,
            full_score=(mode == "fullscore"),
        )
        out_xml.parent.mkdir(parents=True, exist_ok=True)
        return Pipeline(cfg).convert(
            sample.input_path,
            out_xml,
            pages_spec=sample.pages_spec,
            options=opts,
        )

    return _convert


def run_benchmark(
    samples: Sequence[BenchmarkSample],
    output_jsonl: Path,
    *,
    converter: Callable[[BenchmarkSample, Path], Path],
    score_config: ScoreConfig = _DEFAULT_SCORE_CONFIG,
    continue_run: bool = False,
    save_xml: bool = True,
    limit: int | None = None,
) -> dict[str, BenchmarkRecord]:
    """Execute ``converter`` across ``samples``, score with OMR-NED, and persist JSONL."""
    store = JsonlBenchmarkStore(output_jsonl)
    skip_ids = store.already_processed_ids() if continue_run else set()
    if not continue_run:
        store.reset()

    selected = list(samples[:limit]) if limit is not None else list(samples)
    xml_dir = output_jsonl.parent / f"{output_jsonl.stem}_xml"

    for idx, sample in enumerate(selected, start=1):
        if sample.sample_id in skip_ids:
            log.info("[%d/%d] Skipping already-processed %s", idx, len(selected), sample.sample_id)
            continue

        t0 = time.perf_counter()
        safe = _safe_filename(sample.sample_id)
        pred_xml = xml_dir / f"{safe}_actual.musicxml"
        exp_copy = xml_dir / f"{safe}_expected.musicxml"
        # Clear any stale outputs from previous runs before invoking OMR.
        pred_xml.unlink(missing_ok=True)
        exp_copy.unlink(missing_ok=True)
        exp_rel = f"{xml_dir.name}/{exp_copy.name}" if save_xml else None
        act_rel = f"{xml_dir.name}/{pred_xml.name}" if save_xml else None

        try:
            produced = converter(sample, pred_xml)
            if save_xml:
                xml_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(sample.expected_xml_path, exp_copy)
                if produced.resolve() != pred_xml.resolve() and produced.is_file():
                    shutil.copyfile(produced, pred_xml)
            ned_res, events = score_musicxml(sample.expected_xml_path, produced, config=score_config)
            rec = build_success_record(
                sample.sample_id,
                sample.dataset,
                ned_res,
                events,
                elapsed_s=time.perf_counter() - t0,
                expected_xml_rel=exp_rel if exp_copy.is_file() else None,
                actual_xml_rel=act_rel if pred_xml.is_file() else None,
            )
            log.info(
                "[%d/%d] %s -> NED=%.2f%% (rhythm=%.2f%% pitch=%.2f%% lift=%.2f%%) in %.1fs",
                idx,
                len(selected),
                sample.sample_id,
                ned_res.ned * 100.0,
                ned_res.rhythm_ned * 100.0,
                ned_res.pitch_ned * 100.0,
                ned_res.lift_ned * 100.0,
                rec.elapsed_s,
            )
        except Exception as exc:
            log.error("[%d/%d] %s FAILED: %s", idx, len(selected), sample.sample_id, exc)
            rec = build_failure_record(
                sample.sample_id,
                sample.dataset,
                repr(exc),
                elapsed_s=time.perf_counter() - t0,
                expected_xml_rel=None,
                actual_xml_rel=None,
            )
        store.append(rec)

    return store.load_records()


def update_scores(
    output_jsonl: Path,
    *,
    score_config: ScoreConfig = _DEFAULT_SCORE_CONFIG,
    rescore_failures: bool = False,
) -> dict[str, BenchmarkRecord]:
    """Recompute OMR-NED from saved companion MusicXML files without re-running OMR."""
    store = JsonlBenchmarkStore(output_jsonl)
    records = store.load_records()
    updated: list[BenchmarkRecord] = []
    base_dir = output_jsonl.parent

    for rec in records.values():
        if rec.error is not None and not rescore_failures:
            updated.append(rec)
            continue
        if not rec.expected_xml_rel or not rec.actual_xml_rel:
            updated.append(rec)
            continue
        exp_p = base_dir / rec.expected_xml_rel
        act_p = base_dir / rec.actual_xml_rel
        if not (exp_p.is_file() and act_p.is_file()):
            updated.append(rec)
            continue
        try:
            ned_res, events = score_musicxml(exp_p, act_p, config=score_config)
            updated.append(
                build_success_record(
                    rec.sample_id,
                    rec.dataset,
                    ned_res,
                    events,
                    elapsed_s=rec.elapsed_s,
                    expected_xml_rel=rec.expected_xml_rel,
                    actual_xml_rel=rec.actual_xml_rel,
                )
            )
        except Exception as exc:
            updated.append(
                build_failure_record(
                    rec.sample_id,
                    rec.dataset,
                    repr(exc),
                    elapsed_s=rec.elapsed_s,
                    expected_xml_rel=rec.expected_xml_rel,
                    actual_xml_rel=rec.actual_xml_rel,
                )
            )
    store.rewrite(updated)
    return store.load_records()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run pdf2musescore OMR-NED benchmark.")
    parser.add_argument(
        "--dataset",
        choices=("local", "golden", "sheet-music-photos", "polish-scores"),
        default="local",
    )
    parser.add_argument(
        "--category",
        action="append",
        default=None,
        help="golden dataset category filter (repeatable: verified_scan, phone_photo, openscore_part, openscore_quartet).",
    )
    parser.add_argument("--only", choices=("all", "scans", "photos"), default="all")
    parser.add_argument("--verified", action="store_true", help="sheet-music-photos: verified pages only.")
    parser.add_argument("--mode", choices=("standard", "fullscore"), default="standard")
    parser.add_argument(
        "--dpi",
        type=int,
        default=None,
        help="Override render DPI for all samples (default: per-sample manifest DPI or 200).",
    )
    parser.add_argument("--preprocess", choices=("auto", "faded", "binarize", "none"), default="auto")
    parser.add_argument(
        "--deskew",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override deskew for all samples (default: per-sample manifest setting or False).",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--continue", dest="continue_run", action="store_true")
    parser.add_argument("--update", action="store_true", help="Recompute NED without re-running OMR.")
    parser.add_argument("--no-save-xml", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--html-report", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "tmp" / "benchmarks" / "work")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "tmp" / "datasets" / "sheet-music-photos")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    out_jsonl = args.output or (ROOT / "tmp" / "benchmarks" / f"{args.dataset}_{args.mode}.jsonl")
    score_cfg = ScoreConfig(
        notes_and_rests_only=True,
        ignore_unreliable_articulation=True,
    )

    if args.update:
        records = update_scores(out_jsonl, score_config=score_cfg)
    else:
        if args.dataset == "local":
            samples = load_local_samples(args.work_dir)
        elif args.dataset == "golden":
            samples = load_golden_samples(
                args.work_dir,
                categories=args.category,
                limit=args.limit,
            )
        elif args.dataset == "sheet-music-photos":
            samples = load_sheet_music_photos_samples(
                args.dataset_dir,
                args.work_dir,
                only=args.only,
                verified_only=args.verified,
                limit=args.limit,
            )
        else:
            samples = load_polish_scores_samples(args.work_dir, limit=args.limit)

        if not samples:
            log.warning("No samples discovered for dataset=%s", args.dataset)
            return 1

        converter = make_pipeline_converter(
            work_dir=args.work_dir,
            mode=args.mode,
            dpi=args.dpi,
            preprocess=args.preprocess,
            deskew=args.deskew,
        )
        records = run_benchmark(
            samples,
            out_jsonl,
            converter=converter,
            score_config=score_cfg,
            continue_run=args.continue_run,
            save_xml=not args.no_save_xml,
            limit=args.limit,
        )

    sys.stdout.write("\n" + summarize_records(records, label=out_jsonl.stem) + "\n")
    if args.html_report is not None:
        html_out = generate_html_report(out_jsonl, args.html_report)
        sys.stdout.write(f"HTML report written to: {html_out}\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
