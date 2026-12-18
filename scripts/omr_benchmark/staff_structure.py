"""Fast Windows-safe staff-structure regression benchmark.

Stops immediately after ``homr`` staff detection + system repair (skipping slow
TrOMR note recognition) to verify that preprocessing, DPI changes, and scan
degradations never drop staves, split/merge systems, or break grand-staff grouping.

Results are stored as human-readable JSONL under ``tmp/benchmarks/``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from tests.helpers.degradations import VARIANTS, apply_variant

log = logging.getLogger(__name__)

CORRECT = "correct"


@dataclass(frozen=True)
class PageSpec:
    """Ground-truth staff layout for a single page."""

    page_id: str
    image_path: Path
    expected_systems: list[int]
    expected_layout: list[list[bool]] | None = None


def classify_structure(result: dict[str, Any], expected: Sequence[int]) -> str:
    """Classify a staff-detection outcome into a concrete failure bucket."""
    if result.get("error"):
        return "error"
    systems = list(result.get("systems") or [])
    exp_list = list(expected)
    if not systems:
        return "no_staffs"
    detected_staffs = int(result.get("detected_staffs", sum(systems)))
    if sum(systems) < detected_staffs:
        return "staffs_dropped"
    if systems == exp_list:
        return CORRECT
    if sum(systems) < sum(exp_list):
        return "missed_staffs"
    if sum(systems) > sum(exp_list):
        return "extra_staffs"
    if len(systems) > len(exp_list):
        return "systems_split"
    if len(systems) < len(exp_list):
        return "systems_merged"
    return "some_systems_wrong"


def detect_staffs_in_page(
    image_path: Path,
    *,
    preprocess_mode: str = "auto",
    deskew: bool = False,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Run pdf2musescore preprocessing + homr staff detection + system repair (no TrOMR).

    Note: temporarily overrides ``homr.main.color_adjust.apply_clahe`` when
    ``preprocess_mode == 'none'`` and is intended for single-threaded calls.
    """
    import tempfile

    import homr.main as hmain
    import homr.system_repair as hrepair
    import onnxruntime as ort
    from homr.main import ProcessingConfig, detect_staffs_in_image, download_weights

    from pdf2musescore.engines.homr_engine import configure_model_cache, preprocess_page_image
    from pdf2musescore.model_store import patched_homr_download_timeout

    ort.set_default_logger_severity(3)
    if models_dir is not None:
        configure_model_cache(models_dir)
    with patched_homr_download_timeout():
        download_weights(segnet_use_gpu=False, transformer_use_gpu=False, coreml_encoder=False)

    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"error": f"Failed to read image: {image_path.name}"}

    processed = preprocess_page_image(bgr, mode=preprocess_mode, deskew=deskew)
    cfg = ProcessingConfig(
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

    def _counts(multi_staffs: Sequence[Any]) -> list[int]:
        return [sum(2 if getattr(s, "is_grandstaff", False) else 1 for s in m.staffs) for m in multi_staffs]

    orig_clahe = hmain.color_adjust.apply_clahe
    if (preprocess_mode or "auto").strip().lower() == "none":
        hmain.color_adjust.apply_clahe = lambda img: img

    try:
        with tempfile.TemporaryDirectory(prefix="p2m_struct_") as tmp:
            pre_path = Path(tmp) / f"{image_path.stem}.png"
            cv2.imwrite(str(pre_path), processed)
            det_out = detect_staffs_in_image(str(pre_path), cfg)
            detected = det_out[0]
            debug_obj = det_out[2] if len(det_out) >= 3 else None
            if debug_obj is not None and hasattr(hrepair, "repair_systems"):
                repaired = hrepair.repair_systems(debug_obj, detected)
            else:
                repaired = hrepair._ensure_same_number_of_staffs(detected)
    except Exception as exc:
        log.exception("Staff-structure detection failed for %s", image_path.name)
        return {"error": repr(exc)[:240]}
    finally:
        hmain.color_adjust.apply_clahe = orig_clahe

    return {
        "detected_staffs": sum(_counts(detected)),
        "systems": _counts(repaired),
        "layout": [[bool(getattr(s, "is_grandstaff", False)) for s in m.staffs] for m in repaired],
    }


def evaluate_page_variant(
    spec: PageSpec,
    variant: str,
    *,
    work_dir: Path,
    detector: Callable[[Path], dict[str, Any]],
) -> dict[str, Any]:
    """Apply ``variant`` to ``spec.image_path``, run ``detector``, and classify the outcome."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if variant == "clean":
        target_img = spec.image_path
    else:
        bgr = cv2.imread(str(spec.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            result: dict[str, Any] = {"error": f"Failed to read {spec.image_path.name}"}
            result["expected"] = list(spec.expected_systems)
            result["category"] = classify_structure(result, spec.expected_systems)
            return {"variant": variant, "page": spec.page_id, **result}
        degraded = apply_variant(bgr, variant, page_id=spec.page_id)
        target_img = work_dir / f"{spec.page_id}__{variant}.png"
        cv2.imwrite(str(target_img), degraded)

    result = dict(detector(target_img))
    result["expected"] = list(spec.expected_systems)
    result["category"] = classify_structure(result, spec.expected_systems)
    if (
        result["category"] == CORRECT
        and spec.expected_layout is not None
        and result.get("layout") != spec.expected_layout
    ):
        result["category"] = "grand_staffs_wrong"
    return {"variant": variant, "page": spec.page_id, **result}


def load_results(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load staff-structure JSONL results grouped by ``variant -> page_id``."""
    results: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
                variant = str(row.pop("variant"))
                page_id = str(row.pop("page"))
                results[variant][page_id] = row
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                log.warning(
                    "Skipping malformed staff-structure JSONL line %d in %s: %s",
                    line_no,
                    path.name,
                    exc,
                )
    ordered = [v for v in VARIANTS if v in results] + [v for v in results if v not in VARIANTS]
    return {v: dict(sorted(results[v].items())) for v in ordered}


def run_staff_structure(
    pages: Sequence[PageSpec],
    variants: Sequence[str],
    output_path: Path,
    *,
    work_dir: Path,
    detector: Callable[[Path], dict[str, Any]],
    continue_run: bool = False,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Run staff-structure evaluation across ``pages x variants`` with JSONL persistence."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_results(output_path) if continue_run else {}
    appending = continue_run and output_path.is_file()
    needs_leading_nl = False
    if appending and output_path.stat().st_size > 0:
        with output_path.open("rb") as rfh:
            rfh.seek(-1, 2)
            needs_leading_nl = rfh.read(1) != b"\n"

    with output_path.open("a" if appending else "w", encoding="utf-8") as fh:
        if needs_leading_nl:
            fh.write("\n")
        for variant in variants:
            for spec in pages:
                if continue_run and spec.page_id in existing.get(variant, {}):
                    log.debug("Skipping cached %s/%s", variant, spec.page_id)
                    continue
                row = evaluate_page_variant(spec, variant, work_dir=work_dir, detector=detector)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                log.info(
                    "staff-structure %s/%s -> %s (expected=%s actual=%s)",
                    variant,
                    spec.page_id,
                    row["category"],
                    row["expected"],
                    row.get("systems"),
                )
    return load_results(output_path)


def format_report(results: dict[str, dict[str, dict[str, Any]]]) -> str:
    """Format a summary table including 'of clean correct' degradation survival rate."""
    if not results:
        return "No staff-structure results."
    clean = results.get("clean", {})
    clean_correct = {p for p, r in clean.items() if r.get("category") == CORRECT}
    width = max(len(v) for v in results) + 2
    lines = [f"{'variant':<{width}}{'correct':>10}{'of clean correct':>18}"]
    for variant, pages in results.items():
        correct = {p for p, r in pages.items() if r.get("category") == CORRECT}
        of_clean = (
            f"{len(correct & clean_correct)}/{len(clean_correct)}" if clean_correct else "n/a"
        )
        lines.append(f"{variant:<{width}}{f'{len(correct)}/{len(pages)}':>10}{of_clean:>18}")
    lines.append("")
    lines.append("Failures by category:")
    for variant, pages in results.items():
        cats = Counter(r.get("category", "unknown") for r in pages.values() if r.get("category") != CORRECT)
        if cats:
            summary = ", ".join(f"{k}: {v}" for k, v in cats.most_common())
            lines.append(f"  {variant:<{width}}{summary}")
    return "\n".join(lines)


def compare_runs(before_path: Path, after_path: Path) -> tuple[str, int]:
    """Compare two JSONL staff-structure runs and return ``(report_text, broken_count)``."""
    before = load_results(before_path)
    after = load_results(after_path)
    counts: Counter[str] = Counter()
    lines: list[str] = []
    for variant, pages in after.items():
        for page_id, new in sorted(pages.items()):
            old = before.get(variant, {}).get(page_id)
            if old is None:
                continue
            old_out = (old.get("systems"), old.get("category"))
            new_out = (new.get("systems"), new.get("category"))
            if old_out == new_out:
                continue
            was_ok = old.get("category") == CORRECT
            is_ok = new.get("category") == CORRECT
            tag = "fixed" if (is_ok and not was_ok) else ("broken" if (was_ok and not is_ok) else "changed")
            counts[tag] += 1
            lines.append(f"{tag:<8} {variant}/{page_id} expected={new.get('expected')}")
            lines.append(f"  before {old.get('category')}: {old.get('systems', old.get('error'))}")
            lines.append(f"  after  {new.get('category')}: {new.get('systems', new.get('error'))}")
    lines.append(f"\n{counts['fixed']} fixed, {counts['broken']} broken, {counts['changed']} changed")
    return "\n".join(lines), counts["broken"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Staff-structure regression benchmark (JSONL).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_rep = sub.add_parser("report", help="Print a summary report from a JSONL results file.")
    p_rep.add_argument("results", type=Path)

    p_cmp = sub.add_parser("compare", help="Compare two JSONL staff-structure runs.")
    p_cmp.add_argument("before", type=Path)
    p_cmp.add_argument("after", type=Path)
    p_cmp.add_argument("--fail-on-broken", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "report":
        print(format_report(load_results(args.results)))
        return 0
    report_txt, broken = compare_runs(args.before, args.after)
    print(report_txt)
    if args.fail_on_broken and broken > 0:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
