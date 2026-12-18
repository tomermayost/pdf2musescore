"""Architectural layering, private-import, and shared xml_common invariant tests."""

from __future__ import annotations

import ast
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from pdf2musescore import bug_report, gui, ocr
from pdf2musescore.engines import base as engines_base
from pdf2musescore.engines import homr_engine
from pdf2musescore.fullscore import align as fs_align
from pdf2musescore.fullscore import instruments as fs_instruments
from pdf2musescore.xml_common import (
    SECTION_BAR_STYLES,
    fifths_to_key_alters,
    insert_child_in_order,
    wrap_fifths,
)

ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = ROOT / "src" / "pdf2musescore"


def _module_info_from_path(py_path: Path) -> tuple[str, list[str], str | None]:
    """Return ``(module_name, package_parts, subpackage)`` for a file under ``src/pdf2musescore``."""
    rel = py_path.relative_to(ROOT / "src")
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        pkg_parts = parts[:-1]
        module_name = ".".join(pkg_parts)
    else:
        pkg_parts = parts[:-1]
        module_name = ".".join(parts)
    subpackage = pkg_parts[1] if len(pkg_parts) >= 2 else None
    return module_name, pkg_parts, subpackage


def _resolve_import_from(pkg_parts: list[str], node: ast.ImportFrom) -> str:
    """Resolve an absolute or relative ``ast.ImportFrom`` target module path."""
    if node.level == 0:
        return node.module or ""
    up = node.level - 1
    base_len = len(pkg_parts) - up
    assert base_len >= 0, f"Relative import level {node.level} escapes package {'.'.join(pkg_parts)}"
    base = pkg_parts[:base_len]
    if node.module:
        return ".".join([*base, node.module])
    return ".".join(base)


def _subpackage_of_module(module_name: str, is_target_pkg_dir: set[str]) -> str | None:
    """Return the first subpackage segment under ``pdf2musescore`` if ``module_name`` belongs to one."""
    parts = module_name.split(".")
    if len(parts) < 2 or parts[0] != "pdf2musescore":
        return None
    if len(parts) >= 3:
        return parts[1]
    return parts[1] if module_name in is_target_pkg_dir else None


def test_strict_downward_dag_no_reverse_fullscore_imports() -> None:
    fullscore_dir = PKG_ROOT / "fullscore"
    allowed_entrypoints = {
        ("pdf2musescore.pipeline", "pdf2musescore.fullscore.align", "merge_fullscore_files", True),
        ("pdf2musescore.engines.homr_engine", "pdf2musescore.fullscore.runner", "run_fullscore_homr", False),
    }
    observed_entrypoints: set[tuple[str, str, str, bool]] = set()
    violations: list[str] = []

    for py_path in sorted(PKG_ROOT.rglob("*.py")):
        if py_path.is_relative_to(fullscore_dir):
            continue
        mod_name, pkg_parts, _ = _module_info_from_path(py_path)
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        top_level_ids = {id(stmt) for stmt in tree.body}

        for node in ast.walk(tree):
            is_top_level = id(node) in top_level_ids
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "pdf2musescore.fullscore" or alias.name.startswith("pdf2musescore.fullscore."):
                        violations.append(f"{mod_name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                target = _resolve_import_from(pkg_parts, node)
                for alias in node.names:
                    resolved = f"{target}.{alias.name}" if node.module is None and target else target
                    targets_fullscore = (
                        target == "pdf2musescore.fullscore"
                        or target.startswith("pdf2musescore.fullscore.")
                        or resolved == "pdf2musescore.fullscore"
                        or resolved.startswith("pdf2musescore.fullscore.")
                    )
                    if not targets_fullscore:
                        continue
                    key = (mod_name, target, alias.name, is_top_level)
                    if key in allowed_entrypoints:
                        observed_entrypoints.add(key)
                    else:
                        violations.append(
                            f"{mod_name}:{node.lineno} (top_level={is_top_level}) "
                            f"from {target} import {alias.name}"
                        )

    assert violations == [], f"Forbidden reverse fullscore imports: {violations}"
    assert observed_entrypoints == allowed_entrypoints


def test_no_cross_module_private_imports() -> None:
    package_dirs = {
        ".".join(p.parent.relative_to(ROOT / "src").parts)
        for p in PKG_ROOT.rglob("__init__.py")
    }
    violations: list[str] = []

    for py_path in sorted(PKG_ROOT.rglob("*.py")):
        mod_name, pkg_parts, src_subpkg = _module_info_from_path(py_path)
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))

        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            target = _resolve_import_from(pkg_parts, node)
            if target != "pdf2musescore" and not target.startswith("pdf2musescore."):
                continue
            tgt_subpkg = _subpackage_of_module(target, package_dirs)
            for alias in node.names:
                if not alias.name.startswith("_") or alias.name == "__version__":
                    continue
                same_module = target == mod_name
                same_subpkg = src_subpkg is not None and src_subpkg == tgt_subpkg
                if not same_module and not same_subpkg:
                    violations.append(f"{mod_name}:{node.lineno} imports private {alias.name!r} from {target}")

    assert violations == [], f"Cross-module private imports detected: {violations}"


def test_instrument_names_has_no_heavy_or_ocr_imports() -> None:
    target_path = PKG_ROOT / "instrument_names.py"
    tree = ast.parse(target_path.read_text(encoding="utf-8"), filename=str(target_path))
    forbidden = {"cv2", "numpy", "rapidocr", "homr", "ocr", "fullscore"}
    imported_tokens: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_tokens.extend(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_tokens.extend(node.module.split("."))
            for alias in node.names:
                imported_tokens.append(alias.name)

    hits = sorted(set(imported_tokens) & forbidden)
    assert hits == [], f"Forbidden heavy/OCR imports in instrument_names.py: {hits}"


def test_xml_common_constants_and_compat_aliases() -> None:
    assert SECTION_BAR_STYLES == frozenset({"light-light", "heavy-heavy", "light-heavy"})
    assert fs_align._STRUCTURAL_BAR_STYLES == SECTION_BAR_STYLES | {"heavy-light"}
    assert len(fs_align._STRUCTURAL_BAR_STYLES) == 4

    assert engines_base.CancelledError is homr_engine.CancelledError
    assert issubclass(engines_base.CancelledError, RuntimeError)
    assert homr_engine.apply_homr_model_paths is homr_engine._apply_homr_model_paths
    assert gui.GITHUB_REPO_URL == bug_report.GITHUB_REPO_URL
    assert fs_instruments._run_rapidocr_on_crop is ocr.run_rapidocr_on_crop


@pytest.mark.parametrize(
    ("raw_fifths", "expected"),
    [
        (0, 0),
        (5, 5),
        (-5, -5),
        (6, -6),
        (-6, -6),
        (7, -5),
        (-7, 5),
        (12, 0),
        (-12, 0),
    ],
)
def test_wrap_fifths(raw_fifths: int, expected: int) -> None:
    assert wrap_fifths(raw_fifths) == expected


@pytest.mark.parametrize(
    ("fifths", "expected_nonzero"),
    [
        (0, {}),
        (2, {"F": 1, "C": 1}),
        (-3, {"B": -1, "E": -1, "A": -1}),
        (6, {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1, "C": -1}),
        (-6, {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1, "C": -1}),
        (7, {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1}),
        (-7, {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1}),
        (12, {}),
    ],
)
def test_fifths_to_key_alters(fifths: int, expected_nonzero: dict[str, int]) -> None:
    expected = {step: expected_nonzero.get(step, 0) for step in "CDEFGAB"}
    assert fifths_to_key_alters(fifths) == expected


def test_insert_child_in_order() -> None:
    order_idx = {"divisions": 0, "key": 1, "time": 2, "clef": 3}
    attrs = ET.Element("attributes")
    ET.SubElement(attrs, "key")
    ET.SubElement(attrs, "clef")

    # Insert before higher-ranked tag (<key>).
    insert_child_in_order(attrs, ET.Element("divisions"), order_idx)
    assert [el.tag for el in attrs] == ["divisions", "key", "clef"]

    # Insert after lower-ranked (<key>) and before higher-ranked (<clef>).
    insert_child_in_order(attrs, ET.Element("time"), order_idx)
    assert [el.tag for el in attrs] == ["divisions", "key", "time", "clef"]

    # Insert same rank (<key>) after existing <key> and before <time>.
    insert_child_in_order(attrs, ET.Element("key"), order_idx)
    assert [el.tag for el in attrs] == ["divisions", "key", "key", "time", "clef"]

    # Unknown tag appends at the end.
    insert_child_in_order(attrs, ET.Element("transpose"), order_idx)
    assert [el.tag for el in attrs] == ["divisions", "key", "key", "time", "clef", "transpose"]
