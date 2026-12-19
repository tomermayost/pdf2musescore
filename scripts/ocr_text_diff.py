"""OCR text and structure regression detector for MusicXML pipeline outputs.

Runs ``pdf2musescore.pipeline.Pipeline.convert`` under production configuration
(honoring ``PDF2MSCZ_CPU_THREADS``, without forcing single-threaded ORT), extracts
normalized text and structural inventories from the emitted MusicXML, and records
or verifies zero recall/precision/mutation drift against a baseline JSON manifest.

Usage:
    python scripts/ocr_text_diff.py record --output tmp/ocr_text_diff/baseline.json
    python scripts/ocr_text_diff.py verify --baseline tmp/ocr_text_diff/baseline.json
    python scripts/ocr_text_diff.py compare --baseline tmp/ocr_text_diff/baseline.json --head tmp/ocr_text_diff/head.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

log = logging.getLogger("ocr_text_diff")

VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_SCHEMA_VERSION = 1

_LIST_CATEGORIES: tuple[str, ...] = (
    "work_title",
    "movement_title",
    "credit_words",
    "part_names",
    "part_abbreviations",
    "instrument_names",
    "rehearsals",
    "words",
    "sound_tempos",
)
_FULLSCORE_GOLDEN_IDS: tuple[tuple[str, str], ...] = (
    ("fullscore/openscore_andree_q1_quartet_p1", "openscore/andree_q1_quartet_p1"),
    ("fullscore/openscore_arriaga_q1_quartet_p1", "openscore/arriaga_q1_quartet_p1"),
)
_GREEN_HILL_SAMPLE_ID = "fullscore/green_hill_p2"
_GREEN_HILL_SOURCE_LABEL = "local:PDF2MUSESCORE_GREEN_HILL_PDF"
_BACH_SAMPLE_ID = "bach_bwv1008_p1"
_BACH_SOURCE_LABEL = "tests/fixtures/bach_cello_suite_2.pdf"


@dataclass(frozen=True)
class OcrSample:
    """Definition of one OCR text regression conversion case."""

    sample_id: str
    input_path: Path
    pages_spec: str | None
    options: Any
    required: bool = True
    source_label: str = ""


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


def _norm_text(element: ET.Element) -> str:
    return " ".join("".join(element.itertext()).split())


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _strip_xml_namespaces(root: ET.Element) -> None:
    if "}" not in root.tag:
        return
    for elem in root.iter():
        if "}" in elem.tag:
            elem.tag = elem.tag.split("}", 1)[1]


def extract_musicxml_text_inventory(xml_source: Path | bytes | str) -> dict[str, Any]:
    """Parse MusicXML and extract normalized text and structural inventories.

    Accepts a ``Path`` to a MusicXML file, raw XML ``bytes``, or an XML ``str``.
    Whitespace inside extracted text values is collapsed with
    ``" ".join(text.split())`` and empty strings are omitted.
    """
    if isinstance(xml_source, Path):
        root = ET.fromstring(xml_source.read_bytes())
    elif isinstance(xml_source, bytes):
        root = ET.fromstring(xml_source)
    elif isinstance(xml_source, str):
        root = ET.fromstring(xml_source.lstrip("\ufeff"))
    else:
        raise TypeError(f"Expected Path, bytes, or str XML input, got {type(xml_source).__name__}")

    _strip_xml_namespaces(root)

    work_title = [text for el in root.findall("./work/work-title") if (text := _norm_text(el))]
    movement_title = [text for el in root.findall("./movement-title") if (text := _norm_text(el))]
    credit_words = [text for el in root.findall("./credit/credit-words") if (text := _norm_text(el))]
    part_names = [text for el in root.findall("./part-list/score-part/part-name") if (text := _norm_text(el))]
    part_abbreviations = [
        text for el in root.findall("./part-list/score-part/part-abbreviation") if (text := _norm_text(el))
    ]
    instrument_names = [
        text for el in root.findall("./part-list/score-part/score-instrument/instrument-name") if (text := _norm_text(el))
    ]

    rehearsals: list[dict[str, str]] = []
    words: list[dict[str, str]] = []
    sound_tempos: list[dict[str, str]] = []
    measure_counts: dict[str, int] = {}

    parts = root.findall("./part")
    for part_el in parts:
        part_id = str(part_el.attrib.get("id", ""))
        measures = part_el.findall("./measure")
        measure_counts[part_id] = len(measures)
        for measure_el in measures:
            measure_num = str(measure_el.attrib.get("number", ""))
            for el in measure_el.findall("./direction/direction-type/rehearsal"):
                text = _norm_text(el)
                if text:
                    rehearsals.append(
                        {
                            "part": part_id,
                            "measure": measure_num,
                            "enclosure": str(el.attrib.get("enclosure", "")),
                            "text": text,
                        }
                    )
            for el in measure_el.findall("./direction/direction-type/words"):
                text = _norm_text(el)
                if text:
                    words.append(
                        {
                            "part": part_id,
                            "measure": measure_num,
                            "text": text,
                        }
                    )
            for el in measure_el.findall(".//sound[@tempo]"):
                tempo = str(el.attrib["tempo"]).strip()
                if tempo:
                    sound_tempos.append(
                        {
                            "part": part_id,
                            "measure": measure_num,
                            "tempo": tempo,
                        }
                    )

    page_count = 1 + len(parts[0].findall(".//print[@new-page='yes']")) if parts else 0

    return {
        "work_title": work_title,
        "movement_title": movement_title,
        "credit_words": credit_words,
        "part_names": part_names,
        "part_abbreviations": part_abbreviations,
        "instrument_names": instrument_names,
        "rehearsals": rehearsals,
        "words": words,
        "sound_tempos": sound_tempos,
        "page_count": page_count,
        "measure_counts": measure_counts,
    }


def _multiset_diff(base_items: Sequence[Any], head_items: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    base_counts: Counter[str] = Counter()
    head_counts: Counter[str] = Counter()
    item_by_key: dict[str, Any] = {}

    for item in base_items:
        key = _canonical_json(item)
        base_counts[key] += 1
        item_by_key.setdefault(key, item)
    for item in head_items:
        key = _canonical_json(item)
        head_counts[key] += 1
        item_by_key.setdefault(key, item)

    missing: list[Any] = []
    for key, count in (base_counts - head_counts).items():
        missing.extend([item_by_key[key]] * count)

    extra: list[Any] = []
    for key, count in (head_counts - base_counts).items():
        extra.extend([item_by_key[key]] * count)

    return missing, extra


def compare_inventories(baseline: dict[str, Any], head: dict[str, Any]) -> list[str]:
    """Compare two extracted MusicXML inventories and return human-readable diffs.

    Reports recall losses (missing baseline entries), precision losses/mutations
    (extra head entries), ordering mismatches for identical multisets, and exact
    ``page_count`` / ``measure_counts`` discrepancies.
    """
    diffs: list[str] = []

    for category in _LIST_CATEGORIES:
        if category not in baseline or category not in head:
            missing_side = "baseline" if category not in baseline else "head"
            if category not in baseline and category not in head:
                missing_side = "baseline and head"
            diffs.append(f"{category}: missing key in {missing_side}")
            continue
        base_val = baseline[category]
        head_val = head[category]
        if not isinstance(base_val, list) or not isinstance(head_val, list):
            diffs.append(
                f"{category}: expected list values (baseline={type(base_val).__name__}, head={type(head_val).__name__})"
            )
            continue
        missing, extra = _multiset_diff(base_val, head_val)
        if missing or extra:
            parts = [f"baseline_count={len(base_val)}", f"head_count={len(head_val)}"]
            if missing:
                parts.append(f"missing={_canonical_json(missing)}")
            if extra:
                parts.append(f"extra={_canonical_json(extra)}")
            diffs.append(f"{category}: " + " ".join(parts))
        elif base_val != head_val:
            diffs.append(
                f"{category}: sequence order mismatch (count={len(base_val)}) "
                f"baseline={_canonical_json(base_val)} head={_canonical_json(head_val)}"
            )

    if "page_count" not in baseline or "page_count" not in head:
        missing_side = "baseline" if "page_count" not in baseline else "head"
        if "page_count" not in baseline and "page_count" not in head:
            missing_side = "baseline and head"
        diffs.append(f"page_count: missing key in {missing_side}")
    else:
        base_pages = baseline["page_count"]
        head_pages = head["page_count"]
        if type(base_pages) is not int or type(head_pages) is not int or base_pages != head_pages:
            diffs.append(f"page_count: baseline={base_pages!r} head={head_pages!r}")

    if "measure_counts" not in baseline or "measure_counts" not in head:
        missing_side = "baseline" if "measure_counts" not in baseline else "head"
        if "measure_counts" not in baseline and "measure_counts" not in head:
            missing_side = "baseline and head"
        diffs.append(f"measure_counts: missing key in {missing_side}")
    else:
        base_mc = baseline["measure_counts"]
        head_mc = head["measure_counts"]
        if not isinstance(base_mc, dict) or not isinstance(head_mc, dict):
            diffs.append(
                f"measure_counts: expected dict values (baseline={type(base_mc).__name__}, head={type(head_mc).__name__})"
            )
        elif base_mc != head_mc:
            missing_parts = sorted(set(base_mc) - set(head_mc))
            extra_parts = sorted(set(head_mc) - set(base_mc))
            changed = {
                part_id: [base_mc[part_id], head_mc[part_id]]
                for part_id in sorted(set(base_mc) & set(head_mc))
                if base_mc[part_id] != head_mc[part_id]
            }
            parts = []
            if missing_parts:
                parts.append(f"missing_parts={_canonical_json(missing_parts)}")
            if extra_parts:
                parts.append(f"extra_parts={_canonical_json(extra_parts)}")
            if changed:
                parts.append(f"changed={_canonical_json(changed)}")
            diffs.append("measure_counts: " + " ".join(parts))

    return diffs


def _resolve_total_metric(
    manifest: dict[str, Any],
    sample_ids: Sequence[str],
    manifest_key: str,
    sample_key: str,
) -> float | None:
    samples = manifest.get("samples")
    if isinstance(samples, dict) and set(sample_ids) == set(samples.keys()):
        top_val = manifest.get(manifest_key)
        if _is_number(top_val):
            return round(float(top_val), 3)
    if not isinstance(samples, dict) or not sample_ids:
        return None
    total = 0.0
    for sample_id in sample_ids:
        entry = samples.get(sample_id)
        if not isinstance(entry, dict):
            return None
        val = entry.get(sample_key)
        if not _is_number(val):
            return None
        total += float(val)
    return round(total, 3)


def compare_manifests(
    baseline_manifest: dict[str, Any],
    head_manifest: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Compare every sample in ``baseline_manifest`` against ``head_manifest``."""
    baseline_samples = baseline_manifest.get("samples")
    head_samples = head_manifest.get("samples")
    if not isinstance(baseline_samples, dict):
        raise ValueError("Baseline manifest is missing a valid 'samples' mapping.")
    if not isinstance(head_samples, dict):
        raise ValueError("Head manifest is missing a valid 'samples' mapping.")

    diffs: list[str] = []
    per_sample_diffs: dict[str, list[str]] = {}
    missing_in_head: list[str] = []
    samples_passed = 0
    samples_failed = 0

    for sample_id, base_entry in baseline_samples.items():
        if sample_id not in head_samples:
            missing_in_head.append(sample_id)
            msg = "missing from head manifest"
            per_sample_diffs[sample_id] = [msg]
            diffs.append(f"[{sample_id}] {msg}")
            samples_failed += 1
            continue

        head_entry = head_samples[sample_id]
        base_inv = base_entry.get("inventory") if isinstance(base_entry, dict) else None
        head_inv = head_entry.get("inventory") if isinstance(head_entry, dict) else None
        if not isinstance(base_inv, dict) or not isinstance(head_inv, dict):
            sample_diffs = [
                "invalid inventory payload "
                f"(baseline={type(base_inv).__name__}, head={type(head_inv).__name__})"
            ]
        else:
            sample_diffs = compare_inventories(base_inv, head_inv)

        if sample_diffs:
            per_sample_diffs[sample_id] = sample_diffs
            for item in sample_diffs:
                diffs.append(f"[{sample_id}] {item}")
            samples_failed += 1
        else:
            samples_passed += 1

    extra_in_head = sorted(sid for sid in head_samples if sid not in baseline_samples)
    checked_ids = list(baseline_samples.keys())
    head_present_ids = [sid for sid in checked_ids if sid in head_samples]

    base_wall_s = _resolve_total_metric(baseline_manifest, checked_ids, "total_wall_s", "wall_s")
    head_wall_s = _resolve_total_metric(head_manifest, head_present_ids, "total_wall_s", "wall_s")
    base_cpu_s = _resolve_total_metric(baseline_manifest, checked_ids, "total_cpu_s", "cpu_s")
    head_cpu_s = _resolve_total_metric(head_manifest, head_present_ids, "total_cpu_s", "cpu_s")

    summary: dict[str, Any] = {
        "samples_checked": len(checked_ids),
        "samples_passed": samples_passed,
        "samples_failed": samples_failed,
        "missing_in_head": missing_in_head,
        "extra_in_head": extra_in_head,
        "per_sample_diffs": per_sample_diffs,
        "baseline_total_wall_s": base_wall_s,
        "head_total_wall_s": head_wall_s,
        "baseline_total_cpu_s": base_cpu_s,
        "head_total_cpu_s": head_cpu_s,
    }
    if base_wall_s is not None and head_wall_s is not None:
        summary["wall_delta_s"] = round(head_wall_s - base_wall_s, 3)
        if head_wall_s > 0:
            summary["wall_speedup"] = round(base_wall_s / head_wall_s, 3)
    if base_cpu_s is not None and head_cpu_s is not None:
        summary["cpu_delta_s"] = round(head_cpu_s - base_cpu_s, 3)
        if head_cpu_s > 0:
            summary["cpu_speedup"] = round(base_cpu_s / head_cpu_s, 3)

    return diffs, summary


def _resolve_samples(*, include_optional_local: bool, only: Sequence[str] | None) -> list[OcrSample]:
    from pdf2musescore.options import ConversionOptions
    from tests.helpers.golden_corpus import ensure_asset, load_golden_corpus_entries
    from tests.helpers.paths import resolve_test_pdf

    wanted = [item.strip() for item in (only or ()) if item.strip()]
    wanted_set = set(wanted)

    golden_entries = load_golden_corpus_entries()
    golden_map = {entry.entry_id: entry for entry in golden_entries}

    specs: list[tuple[str, bool, str, str, Any, bool]] = [
        (entry.entry_id, True, entry.entry_id, "golden", entry, False) for entry in golden_entries
    ]
    specs.append((_BACH_SAMPLE_ID, True, _BACH_SOURCE_LABEL, "bach", None, False))
    for sample_id, golden_id in _FULLSCORE_GOLDEN_IDS:
        entry = golden_map.get(golden_id)
        if entry is None:
            raise KeyError(f"Required golden corpus entry missing from manifest: {golden_id}")
        specs.append((sample_id, True, golden_id, "golden", entry, True))
    if include_optional_local:
        specs.append((_GREEN_HILL_SAMPLE_ID, False, _GREEN_HILL_SOURCE_LABEL, "green_hill", None, True))

    known_ids = {spec[0] for spec in specs}
    if wanted_set:
        unknown = sorted(wanted_set - known_ids)
        if unknown:
            raise ValueError(f"Unknown sample id(s): {unknown}. Known ids: {sorted(known_ids)}")
        specs = [spec for spec in specs if spec[0] in wanted_set]

    samples: list[OcrSample] = []
    for sample_id, required, source_label, kind, entry, full_score in specs:
        if kind == "golden":
            input_path = ensure_asset(entry.input_asset)
            samples.append(
                OcrSample(
                    sample_id=sample_id,
                    input_path=input_path,
                    pages_spec=entry.pages_spec,
                    options=ConversionOptions(
                        render_dpi=entry.dpi,
                        deskew=entry.deskew,
                        full_score=full_score,
                    ),
                    required=required,
                    source_label=source_label,
                )
            )
        elif kind == "bach":
            bach_pdf = ROOT / "tests" / "fixtures" / "bach_cello_suite_2.pdf"
            if not bach_pdf.is_file():
                raise FileNotFoundError(f"Required fixture missing: {bach_pdf}")
            samples.append(
                OcrSample(
                    sample_id=sample_id,
                    input_path=bach_pdf,
                    pages_spec="1",
                    options=ConversionOptions(render_dpi=400, deskew=False, full_score=False),
                    required=True,
                    source_label=source_label,
                )
            )
        elif kind == "green_hill":
            green_hill_pdf = resolve_test_pdf(
                "PDF2MUSESCORE_GREEN_HILL_PDF",
                "green hill",
                "the-green-hill-b-appermont.pdf",
            )
            if green_hill_pdf is None or not green_hill_pdf.is_file():
                log.info("Optional local fixture %r not found; omitting", _GREEN_HILL_SAMPLE_ID)
                continue
            samples.append(
                OcrSample(
                    sample_id=sample_id,
                    input_path=green_hill_pdf,
                    pages_spec="2",
                    options=ConversionOptions(render_dpi=500, deskew=False, full_score=True),
                    required=False,
                    source_label=source_label,
                )
            )

    if not samples:
        raise RuntimeError("No OCR text diff samples selected to run.")
    return samples


def _ensure_models_ready(models_dir: Path) -> None:
    from pdf2musescore.model_store import ModelManager

    status = ModelManager(models_dir).status()
    if not status.ready:
        raise RuntimeError(
            f"Required local AI models are missing in {models_dir}: {', '.join(status.missing)}. "
            "Provision models before running ocr_text_diff.py."
        )
    log.info("Verified local AI models are ready")


def _resolve_cpu_threads() -> int:
    raw = os.environ.get("PDF2MSCZ_CPU_THREADS", "").strip()
    if not raw:
        return 0
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"PDF2MSCZ_CPU_THREADS must be an integer, got {raw!r}") from exc
    if value < -1:
        raise ValueError(f"PDF2MSCZ_CPU_THREADS must be >= -1, got {value}")
    return value


def _resolve_git_head() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            if sha:
                return sha
    except (OSError, subprocess.SubprocessError) as exc:
        log.debug("Could not determine git HEAD: %s", exc)
    return "unknown"


def _run_samples(
    samples: Sequence[OcrSample],
    *,
    work_root: Path,
    models_dir: Path,
    log_level: str,
) -> dict[str, Any]:
    from pdf2musescore.config import AppConfig
    from pdf2musescore.pipeline import Pipeline

    cpu_threads = _resolve_cpu_threads()
    raw_dir = work_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_dir = work_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    sample_entries: dict[str, dict[str, Any]] = {}
    total_wall_s = 0.0
    total_cpu_s = 0.0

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
            cpu_threads=cpu_threads,
        )
        log.info(
            "[%d/%d] Running %s (source=%s, pages=%r, dpi=%d, deskew=%s, full_score=%s, cpu_threads=%d)",
            idx,
            len(samples),
            sample.sample_id,
            sample.source_label,
            sample.pages_spec,
            sample.options.render_dpi,
            sample.options.deskew,
            sample.options.full_score,
            cpu_threads,
        )
        wall_start = time.monotonic()
        cpu_start = time.process_time()
        Pipeline(cfg).convert(sample.input_path, out_xml, sample.pages_spec, sample.options)
        wall_s = round(time.monotonic() - wall_start, 3)
        cpu_s = round(time.process_time() - cpu_start, 3)
        inventory = extract_musicxml_text_inventory(out_xml)

        total_wall_s += wall_s
        total_cpu_s += cpu_s
        sample_entries[sample.sample_id] = {
            "source": sample.source_label,
            "pages_spec": sample.pages_spec,
            "options": {
                "render_dpi": sample.options.render_dpi,
                "deskew": sample.options.deskew,
                "full_score": sample.options.full_score,
            },
            "wall_s": wall_s,
            "cpu_s": cpu_s,
            "inventory": inventory,
        }
        log.info(
            "[%d/%d] Finished %s in wall=%.3fs cpu=%.3fs (pages=%d, words=%d, rehearsals=%d, tempos=%d)",
            idx,
            len(samples),
            sample.sample_id,
            wall_s,
            cpu_s,
            inventory["page_count"],
            len(inventory["words"]),
            len(inventory["rehearsals"]),
            len(inventory["sound_tempos"]),
        )

    try:
        import onnxruntime as ort

        ort_providers = list(ort.get_available_providers())
    except Exception:
        ort_providers = []

    return {
        "schema_version": _SCHEMA_VERSION,
        "git_head": _resolve_git_head(),
        "cpu_threads": cpu_threads,
        "ort_available_providers": ort_providers,
        "total_wall_s": round(total_wall_s, 3),
        "total_cpu_s": round(total_cpu_s, 3),
        "samples": sample_entries,
    }


def _write_manifest(manifest_path: Path, payload: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log.info(
        "Wrote OCR text diff manifest (%d sample(s), wall=%.3fs, cpu=%.3fs) to %s",
        len(payload.get("samples", {})),
        float(payload.get("total_wall_s", 0.0)),
        float(payload.get("total_cpu_s", 0.0)),
        manifest_path,
    )


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Manifest root must be a JSON object: {manifest_path}")
    samples = data.get("samples")
    if not isinstance(samples, dict) or not samples:
        raise ValueError(f"Manifest contains no samples: {manifest_path}")
    return data


def _log_comparison_result(diffs: Sequence[str], summary: dict[str, Any], label: str) -> None:
    extra_in_head = summary.get("extra_in_head") or []
    if extra_in_head:
        log.warning("Head manifest contains %d extra sample(s) not in baseline: %s", len(extra_in_head), extra_in_head)

    timing_parts: list[str] = []
    if summary.get("baseline_total_wall_s") is not None and summary.get("head_total_wall_s") is not None:
        speedup = summary.get("wall_speedup")
        speedup_txt = f" ({speedup:.3f}x)" if speedup is not None else ""
        timing_parts.append(
            f"wall={summary['baseline_total_wall_s']:.3f}s->{summary['head_total_wall_s']:.3f}s{speedup_txt}"
        )
    if summary.get("baseline_total_cpu_s") is not None and summary.get("head_total_cpu_s") is not None:
        speedup = summary.get("cpu_speedup")
        speedup_txt = f" ({speedup:.3f}x)" if speedup is not None else ""
        timing_parts.append(
            f"cpu={summary['baseline_total_cpu_s']:.3f}s->{summary['head_total_cpu_s']:.3f}s{speedup_txt}"
        )
    timing_suffix = f" | {' '.join(timing_parts)}" if timing_parts else ""

    if diffs:
        for line in diffs:
            log.error("DIFF %s", line)
        log.error(
            "%s FAILED (%d/%d passed, %d failed, %d diff line(s))%s",
            label,
            summary["samples_passed"],
            summary["samples_checked"],
            summary["samples_failed"],
            len(diffs),
            timing_suffix,
        )
    else:
        log.info(
            "%s PASSED (%d/%d passed, 0 diffs)%s",
            label,
            summary["samples_passed"],
            summary["samples_checked"],
            timing_suffix,
        )


def _cmd_record(args: argparse.Namespace) -> int:
    from tests.helpers.paths import resolve_local_models_dir

    only = [item.strip() for item in args.only.split(",") if item.strip()] if args.only else None
    models_dir = resolve_local_models_dir()
    _ensure_models_ready(models_dir)
    samples = _resolve_samples(include_optional_local=args.include_optional_local, only=only)
    manifest = _run_samples(
        samples,
        work_root=Path(args.work_dir),
        models_dir=models_dir,
        log_level=args.log_level,
    )
    _write_manifest(Path(args.output), manifest)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from tests.helpers.paths import resolve_local_models_dir

    baseline_path = Path(args.baseline)
    baseline_data = _load_manifest(baseline_path)
    baseline_samples: dict[str, Any] = baseline_data["samples"]

    only = [item.strip() for item in args.only.split(",") if item.strip()] if args.only else None
    models_dir = resolve_local_models_dir()
    _ensure_models_ready(models_dir)
    samples = _resolve_samples(include_optional_local=args.include_optional_local, only=only)

    missing_in_baseline = [s.sample_id for s in samples if s.sample_id not in baseline_samples]
    if missing_in_baseline:
        log.error("Sample(s) missing from baseline manifest %s: %s", baseline_path, missing_in_baseline)
        return 1

    baseline_view = baseline_data
    if only:
        active_ids = {s.sample_id for s in samples}
        unchecked_in_baseline = sorted(sid for sid in baseline_samples if sid not in active_ids)
        if unchecked_in_baseline:
            log.warning(
                "Baseline manifest %s contains %d sample(s) not executed in this --only verify run: %s",
                baseline_path,
                len(unchecked_in_baseline),
                unchecked_in_baseline,
            )
        baseline_view = {
            "samples": {sid: baseline_samples[sid] for sid in baseline_samples if sid in active_ids},
        }

    head_manifest = _run_samples(
        samples,
        work_root=Path(args.work_dir),
        models_dir=models_dir,
        log_level=args.log_level,
    )
    if args.head_output:
        _write_manifest(Path(args.head_output), head_manifest)

    diffs, summary = compare_manifests(baseline_view, head_manifest)
    _log_comparison_result(diffs, summary, "OCR text diff verification")
    return 1 if diffs else 0


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline_data = _load_manifest(Path(args.baseline))
    head_data = _load_manifest(Path(args.head))
    diffs, summary = compare_manifests(baseline_data, head_data)
    _log_comparison_result(diffs, summary, "OCR text diff comparison")
    return 1 if diffs else 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record, verify, and compare MusicXML OCR text/structure inventories via Pipeline.convert.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_common = argparse.ArgumentParser(add_help=False)
    run_common.add_argument(
        "--log-level",
        default="INFO",
        choices=VALID_LOG_LEVELS,
        help="Logging verbosity level (default: INFO).",
    )
    run_common.add_argument(
        "--only",
        default=None,
        help="Comma-separated list of sample IDs to run.",
    )
    run_common.add_argument(
        "--include-optional-local",
        action="store_true",
        help=f"Also include optional local fixture '{_GREEN_HILL_SAMPLE_ID}' if configured and present.",
    )

    record_p = sub.add_parser("record", parents=[run_common], help="Record baseline OCR text/structure manifest.")
    record_p.add_argument("--output", required=True, help="Output JSON manifest path.")
    record_p.add_argument(
        "--work-dir",
        default=str(ROOT / "tmp" / "ocr_text_diff" / "work_record"),
        help="Working directory under tmp/ for conversion artifacts.",
    )
    record_p.set_defaults(func=_cmd_record)

    verify_p = sub.add_parser("verify", parents=[run_common], help="Run pipeline and verify against a baseline.")
    verify_p.add_argument("--baseline", required=True, help="Baseline JSON manifest path.")
    verify_p.add_argument(
        "--head-output",
        default=None,
        help="Optional output path to persist the head JSON manifest.",
    )
    verify_p.add_argument(
        "--work-dir",
        default=str(ROOT / "tmp" / "ocr_text_diff" / "work_verify"),
        help="Working directory under tmp/ for conversion artifacts.",
    )
    verify_p.set_defaults(func=_cmd_verify)

    compare_p = sub.add_parser("compare", help="Compare two previously recorded JSON manifests.")
    compare_p.add_argument("--baseline", required=True, help="Baseline JSON manifest path.")
    compare_p.add_argument("--head", required=True, help="Head JSON manifest path.")
    compare_p.add_argument(
        "--log-level",
        default="INFO",
        choices=VALID_LOG_LEVELS,
        help="Logging verbosity level (default: INFO).",
    )
    compare_p.set_defaults(func=_cmd_compare)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)
    try:
        return int(args.func(args))
    except Exception:
        log.exception("ocr_text_diff failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
