"""Zero-drift MusicXML snapshot recorder and verifier for Issue #27 refactors.

Runs the public ``pdf2musescore.pipeline.Pipeline.convert`` entrypoint under
single-threaded CPU ONNX Runtime / RapidOCR settings (patched strictly at the
third-party library boundary), normalizes volatile metadata only (CRLF -> LF,
``<encoding-date>`` text, and ``<software>pdf2musescore ...</software>`` suffix),
and verifies 0-byte drift against a recorded baseline manifest.

Usage:
    python scripts/zero_drift_snapshot.py record --output tmp/zero_drift_snapshot/baseline.json
    python scripts/zero_drift_snapshot.py verify --baseline tmp/zero_drift_snapshot/baseline.json
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import hashlib
import json
import logging
import re
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

log = logging.getLogger("zero_drift_snapshot")

VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_ENCODING_DATE_RE = re.compile(r"(<encoding-date>)(.*?)(</encoding-date>)", flags=re.DOTALL)
_SOFTWARE_VERSION_RE = re.compile(r"(<software>)pdf2musescore\s+[^<]+(</software>)")
_DIFF_PREVIEW_MAX_LINES = 60
_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SnapshotSample:
    """Definition of one deterministic snapshot conversion case."""

    sample_id: str
    input_path: Path
    pages_spec: str | None
    options: Any
    required: bool = True
    source_label: str = ""


def normalize_musicxml_bytes(raw_bytes: bytes) -> bytes:
    """Normalize only volatile metadata while preserving every musical byte.

    Transformations applied:
      1. Convert CRLF line endings to LF.
      2. Defensively strip text inside ``<encoding-date>...</encoding-date>`` (if emitted).
      3. Defensively strip version suffix from ``<software>pdf2musescore ...</software>`` (if emitted).
    """
    text = raw_bytes.decode("utf-8")
    text = text.replace("\r\n", "\n")
    text = _ENCODING_DATE_RE.sub(r"\1\3", text)
    text = _SOFTWARE_VERSION_RE.sub(r"\1pdf2musescore\2", text)
    return text.encode("utf-8")


@contextlib.contextmanager
def deterministic_ort_threading() -> Iterator[None]:
    """Force single-threaded CPU execution at third-party ORT/RapidOCR boundaries."""
    import onnxruntime as ort
    from rapidocr import RapidOCR

    from pdf2musescore.runtime_perf import budget_override

    orig_ort_init = ort.InferenceSession.__init__
    orig_rapidocr_init = RapidOCR.__init__

    def _patched_ort_init(
        self: Any,
        path_or_bytes: Any,
        sess_options: Any = None,
        providers: Any = None,
        provider_options: Any = None,
        **kwargs: Any,
    ) -> Any:
        if sess_options is None:
            sess_options = ort.SessionOptions()
        if getattr(sess_options, "intra_op_num_threads", 0) <= 0:
            sess_options.intra_op_num_threads = 1
        if getattr(sess_options, "inter_op_num_threads", 0) <= 0:
            sess_options.inter_op_num_threads = 1
        for key in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
            try:
                existing = sess_options.get_session_config_entry(key)
            except Exception:
                existing = None
            if existing is None or str(existing).strip() == "":
                try:
                    sess_options.add_session_config_entry(key, "0")
                except Exception:
                    pass
        if providers is None:
            providers = ["CPUExecutionProvider"]
        return orig_ort_init(
            self,
            path_or_bytes,
            sess_options=sess_options,
            providers=providers,
            provider_options=provider_options,
            **kwargs,
        )

    _patched_ort_init.__wrapped__ = orig_ort_init  # type: ignore[attr-defined]

    def _patched_rapidocr_init(
        self: Any,
        config_path: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        merged: dict[str, Any] = dict(params) if params is not None else {}
        for key in (
            "EngineConfig.onnxruntime.intra_op_num_threads",
            "EngineConfig.onnxruntime.inter_op_num_threads",
        ):
            val = merged.get(key)
            if val is None or val <= 0:
                merged[key] = 1
        return orig_rapidocr_init(self, config_path=config_path, params=merged)

    log.debug("Enabling single-thread CPU determinism for ONNX Runtime and RapidOCR")
    with budget_override(intra_op_threads=1, inter_op_threads=1, allow_spinning="0", cv2_threads=1):
        ort.InferenceSession.__init__ = _patched_ort_init  # type: ignore[method-assign]
        RapidOCR.__init__ = _patched_rapidocr_init  # type: ignore[method-assign]
        try:
            yield
        finally:
            ort.InferenceSession.__init__ = orig_ort_init  # type: ignore[method-assign]
            RapidOCR.__init__ = orig_rapidocr_init  # type: ignore[method-assign]
            log.debug("Restored ONNX Runtime and RapidOCR constructors")


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        force=True,
    )
    logging.getLogger("pdf2musescore").setLevel(level)


def _slugify(sample_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("_")


def _resolve_samples(*, include_optional_local: bool, only: Sequence[str] | None) -> list[SnapshotSample]:
    from pdf2musescore.options import ConversionOptions
    from tests.helpers.golden_corpus import ensure_asset, load_golden_corpus_entries
    from tests.helpers.paths import resolve_test_pdf

    wanted = [item.strip() for item in (only or ()) if item.strip()]
    wanted_set = set(wanted)

    golden_ids = (
        "openscore/andree_q1_viola_p1",
        "verified/gallagher_p1",
        "openscore/andree_q1_quartet_p1",
    )
    golden_map = {entry.entry_id: entry for entry in load_golden_corpus_entries(ids=golden_ids)}

    specs: list[tuple[str, bool, str]] = [
        ("bach_bwv1008_p1", True, "tests/fixtures/bach_cello_suite_2.pdf"),
        ("golden_viola_p1", True, "openscore/andree_q1_viola_p1"),
        ("golden_gallagher_p1", True, "verified/gallagher_p1"),
        ("golden_quartet_std_p1", True, "openscore/andree_q1_quartet_p1"),
        ("golden_quartet_fullscore_p1", True, "openscore/andree_q1_quartet_p1"),
    ]
    if include_optional_local:
        specs.append(("green_hill_p2", False, "local:PDF2MUSESCORE_GREEN_HILL_PDF"))

    known_ids = {s_id for s_id, _, _ in specs}
    if wanted_set:
        unknown = sorted(wanted_set - known_ids)
        if unknown:
            raise ValueError(f"Unknown sample id(s): {unknown}. Known ids: {sorted(known_ids)}")
        specs = [spec for spec in specs if spec[0] in wanted_set]

    samples: list[SnapshotSample] = []
    for sample_id, required, source_label in specs:
        if sample_id == "bach_bwv1008_p1":
            bach_pdf = ROOT / "tests" / "fixtures" / "bach_cello_suite_2.pdf"
            if not bach_pdf.is_file():
                raise FileNotFoundError(f"Required fixture missing: {bach_pdf}")
            samples.append(
                SnapshotSample(
                    sample_id=sample_id,
                    input_path=bach_pdf,
                    pages_spec="1",
                    options=ConversionOptions(render_dpi=400, full_score=False),
                    required=True,
                    source_label=source_label,
                )
            )
        elif sample_id in (
            "golden_viola_p1",
            "golden_gallagher_p1",
            "golden_quartet_std_p1",
            "golden_quartet_fullscore_p1",
        ):
            entry = golden_map.get(source_label)
            if entry is None:
                raise KeyError(f"Required golden corpus entry missing from manifest: {source_label}")
            input_path = ensure_asset(entry.input_asset)
            full_score = sample_id == "golden_quartet_fullscore_p1"
            samples.append(
                SnapshotSample(
                    sample_id=sample_id,
                    input_path=input_path,
                    pages_spec=entry.pages_spec,
                    options=ConversionOptions(render_dpi=entry.dpi, deskew=entry.deskew, full_score=full_score),
                    required=required,
                    source_label=source_label,
                )
            )
        elif sample_id == "green_hill_p2":
            green_hill_pdf = resolve_test_pdf(
                "PDF2MUSESCORE_GREEN_HILL_PDF",
                "green hill",
                "the-green-hill-b-appermont.pdf",
            )
            if green_hill_pdf is None or not green_hill_pdf.is_file():
                log.info("Optional local fixture 'green_hill_p2' not found; omitting")
                continue
            samples.append(
                SnapshotSample(
                    sample_id=sample_id,
                    input_path=green_hill_pdf,
                    pages_spec="2",
                    options=ConversionOptions(render_dpi=500, full_score=True),
                    required=False,
                    source_label=source_label,
                )
            )

    if not samples:
        raise RuntimeError("No snapshot samples selected to run.")
    return samples


def _ensure_models_ready(models_dir: Path) -> None:
    from pdf2musescore.model_store import ModelManager

    status = ModelManager(models_dir).status()
    if not status.ready:
        raise RuntimeError(
            f"Required local AI models are missing in {models_dir}: {', '.join(status.missing)}. "
            "Provision models before running zero_drift_snapshot.py."
        )
    log.info("Verified local AI models are ready (homr=%s, rapidocr=%s)", status.homr_dir, status.ocr_dir)


def _xml_storage_dir(manifest_path: Path) -> Path:
    return manifest_path.parent / f"{manifest_path.stem}_xml"


def _run_samples(
    samples: Sequence[SnapshotSample],
    *,
    work_root: Path,
    models_dir: Path,
    log_level: str,
) -> dict[str, bytes]:
    from pdf2musescore.config import AppConfig
    from pdf2musescore.pipeline import Pipeline

    results: dict[str, bytes] = {}
    raw_dir = work_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_dir = work_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    with deterministic_ort_threading():
        for idx, sample in enumerate(samples, start=1):
            slug = _slugify(sample.sample_id)
            sample_work_dir = work_root / slug
            out_xml = raw_dir / f"{slug}.musicxml"
            out_xml.unlink(missing_ok=True)
            cfg = AppConfig(
                log_level=log_level,
                work_dir=sample_work_dir,
                models_dir=models_dir,
                log_dir=log_dir,
            )
            log.info(
                "[%d/%d] Running %s (source=%s, pages=%r, dpi=%d, deskew=%s, full_score=%s)",
                idx,
                len(samples),
                sample.sample_id,
                sample.source_label,
                sample.pages_spec,
                sample.options.render_dpi,
                sample.options.deskew,
                sample.options.full_score,
            )
            started = time.monotonic()
            Pipeline(cfg).convert(sample.input_path, out_xml, sample.pages_spec, sample.options)
            raw_bytes = out_xml.read_bytes()
            norm_bytes = normalize_musicxml_bytes(raw_bytes)
            elapsed = time.monotonic() - started
            digest = hashlib.sha256(norm_bytes).hexdigest()
            log.info(
                "[%d/%d] Finished %s in %.2fs (raw=%dB, norm=%dB, sha256=%s)",
                idx,
                len(samples),
                sample.sample_id,
                elapsed,
                len(raw_bytes),
                len(norm_bytes),
                digest[:12],
            )
            results[sample.sample_id] = norm_bytes
    return results


def _write_manifest(
    manifest_path: Path,
    samples: Sequence[SnapshotSample],
    norm_by_id: dict[str, bytes],
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    xml_dir = _xml_storage_dir(manifest_path)
    xml_dir.mkdir(parents=True, exist_ok=True)

    sample_entries: dict[str, dict[str, Any]] = {}
    for sample in samples:
        if sample.sample_id not in norm_by_id:
            continue
        norm_bytes = norm_by_id[sample.sample_id]
        slug = _slugify(sample.sample_id)
        xml_path = xml_dir / f"{slug}.musicxml"
        xml_path.write_bytes(norm_bytes)
        rel_xml = xml_path.relative_to(manifest_path.parent).as_posix()
        sample_entries[sample.sample_id] = {
            "source": sample.source_label,
            "pages_spec": sample.pages_spec,
            "options": {
                "render_dpi": sample.options.render_dpi,
                "deskew": sample.options.deskew,
                "full_score": sample.options.full_score,
            },
            "sha256": hashlib.sha256(norm_bytes).hexdigest(),
            "byte_length": len(norm_bytes),
            "xml_path": rel_xml,
        }

    try:
        import onnxruntime as ort

        ort_providers = list(ort.get_available_providers())
    except Exception:
        ort_providers = []

    payload = {
        "schema_version": _SCHEMA_VERSION,
        "ort_available_providers": ort_providers,
        "normalization": [
            "crlf_to_lf",
            "strip_encoding_date_text_defensive",
            "strip_pdf2musescore_software_version_defensive",
        ],
        "samples": sample_entries,
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log.info("Wrote snapshot manifest (%d sample(s)) to %s", len(sample_entries), manifest_path)


def _format_diff_preview(expected: bytes, actual: bytes, sample_id: str) -> str:
    expected_lines = expected.decode("utf-8", errors="replace").splitlines(keepends=True)
    actual_lines = actual.decode("utf-8", errors="replace").splitlines(keepends=True)
    diff = list(
        difflib.unified_diff(
            expected_lines,
            actual_lines,
            fromfile=f"baseline/{sample_id}.musicxml",
            tofile=f"head/{sample_id}.musicxml",
            n=2,
        )
    )
    if not diff:
        return "(no text-line diff; raw byte representation differs)"
    preview = diff[:_DIFF_PREVIEW_MAX_LINES]
    suffix = ""
    if len(diff) > _DIFF_PREVIEW_MAX_LINES:
        suffix = f"\n... ({len(diff) - _DIFF_PREVIEW_MAX_LINES} more diff line(s) truncated)"
    return "".join(preview).rstrip("\n") + suffix


def _cmd_record(args: argparse.Namespace) -> int:
    from tests.helpers.paths import resolve_local_models_dir

    only = args.only.split(",") if args.only else None
    models_dir = resolve_local_models_dir()
    _ensure_models_ready(models_dir)
    samples = _resolve_samples(include_optional_local=args.include_optional_local, only=only)
    norm_by_id = _run_samples(
        samples,
        work_root=Path(args.work_dir),
        models_dir=models_dir,
        log_level=args.log_level,
    )
    _write_manifest(Path(args.output), samples, norm_by_id)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from tests.helpers.paths import resolve_local_models_dir

    baseline_path = Path(args.baseline)
    if not baseline_path.is_file():
        log.error("Baseline manifest not found: %s", baseline_path)
        return 1

    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_samples: dict[str, dict[str, Any]] = baseline_data.get("samples", {})
    if not baseline_samples:
        log.error("Baseline manifest contains no samples: %s", baseline_path)
        return 1

    only = args.only.split(",") if args.only else None
    models_dir = resolve_local_models_dir()
    _ensure_models_ready(models_dir)
    samples = _resolve_samples(include_optional_local=args.include_optional_local, only=only)

    missing_in_baseline = [s.sample_id for s in samples if s.sample_id not in baseline_samples]
    if missing_in_baseline:
        log.error("Sample(s) missing from baseline manifest %s: %s", baseline_path, missing_in_baseline)
        return 1

    active_ids = {s.sample_id for s in samples}
    unchecked_in_baseline = sorted(sid for sid in baseline_samples if sid not in active_ids)
    if unchecked_in_baseline:
        log.warning(
            "Baseline manifest %s contains %d sample(s) not executed in this verify run: %s",
            baseline_path,
            len(unchecked_in_baseline),
            unchecked_in_baseline,
        )

    norm_by_id = _run_samples(
        samples,
        work_root=Path(args.work_dir),
        models_dir=models_dir,
        log_level=args.log_level,
    )

    if args.head_output:
        _write_manifest(Path(args.head_output), samples, norm_by_id)

    mismatches = 0
    for sample in samples:
        entry = baseline_samples[sample.sample_id]
        expected_sha = str(entry["sha256"]).lower()
        expected_len = int(entry["byte_length"])
        xml_rel = entry.get("xml_path")
        if not xml_rel:
            log.error("FAIL %s: baseline entry missing 'xml_path'", sample.sample_id)
            mismatches += 1
            continue
        baseline_xml_path = baseline_path.parent / xml_rel
        if not baseline_xml_path.is_file():
            log.error("FAIL %s: baseline XML missing: %s", sample.sample_id, baseline_xml_path)
            mismatches += 1
            continue
        expected_bytes = baseline_xml_path.read_bytes()
        actual_bytes = norm_by_id[sample.sample_id]
        actual_sha = hashlib.sha256(actual_bytes).hexdigest()
        actual_len = len(actual_bytes)
        if actual_sha == expected_sha and actual_bytes == expected_bytes and actual_len == expected_len:
            log.info("PASS %s: 0-byte diff (%d bytes, sha256=%s)", sample.sample_id, actual_len, actual_sha[:12])
        else:
            mismatches += 1
            log.error(
                "FAIL %s: baseline=(%dB, %s) != head=(%dB, %s)\n%s",
                sample.sample_id,
                expected_len,
                expected_sha[:12],
                actual_len,
                actual_sha[:12],
                _format_diff_preview(expected_bytes, actual_bytes, sample.sample_id),
            )

    if mismatches:
        log.error("Zero-drift verification FAILED (%d/%d sample(s) drifted)", mismatches, len(samples))
        return 1
    log.info("Zero-drift verification PASSED (%d/%d sample(s) identical)", len(samples), len(samples))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record and verify zero-drift normalized MusicXML snapshots via Pipeline.convert.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--log-level",
        default="INFO",
        choices=VALID_LOG_LEVELS,
        help="Logging verbosity level (default: INFO).",
    )
    common.add_argument(
        "--only",
        default=None,
        help="Comma-separated list of sample IDs to run.",
    )
    common.add_argument(
        "--include-optional-local",
        action="store_true",
        help="Also include optional local fixture 'green_hill_p2' if configured and present.",
    )

    record_p = sub.add_parser("record", parents=[common], help="Record baseline normalized MusicXML snapshots.")
    record_p.add_argument("--output", required=True, help="Output JSON manifest path.")
    record_p.add_argument(
        "--work-dir",
        default=str(ROOT / "tmp" / "zero_drift_snapshot" / "work_record"),
        help="Working directory under tmp/ for conversion artifacts.",
    )
    record_p.set_defaults(func=_cmd_record)

    verify_p = sub.add_parser("verify", parents=[common], help="Verify current output against a baseline manifest.")
    verify_p.add_argument("--baseline", required=True, help="Baseline JSON manifest path.")
    verify_p.add_argument(
        "--head-output",
        default=None,
        help="Optional output path to persist head snapshot manifest and normalized XML files.",
    )
    verify_p.add_argument(
        "--work-dir",
        default=str(ROOT / "tmp" / "zero_drift_snapshot" / "work_verify"),
        help="Working directory under tmp/ for conversion artifacts.",
    )
    verify_p.set_defaults(func=_cmd_verify)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)
    try:
        return int(args.func(args))
    except Exception:
        log.exception("zero_drift_snapshot failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
