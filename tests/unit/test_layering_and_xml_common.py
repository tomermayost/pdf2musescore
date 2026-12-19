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
    dedup_boundary_attributes,
    fifths_to_key_alters,
    insert_child_in_order,
    new_boundary_attr_state,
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


def test_dedup_boundary_attributes_grand_staff_octave_percussion_and_additional_clef() -> None:
    state = new_boundary_attr_state()
    p1_m1 = ET.fromstring(
        """<measure number="1"><attributes>
        <divisions>04</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line><clef-octave-change>0</clef-octave-change></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
        </attributes></measure>"""
    )
    assert dedup_boundary_attributes(p1_m1, False, state) == 0

    # Page 2: normalized divisions "4" == "04", staves=2, clef1 G2 (no octave change == 0) -> stripped;
    # clef2 changes to G2 -> kept; additional="yes" cue clef -> kept and does not overwrite staff 1.
    p2_m1 = ET.fromstring(
        """<measure number="2"><attributes>
        <divisions>4</divisions>
        <staves>2</staves>
        <clef number="1" after-barline="yes"><sign>G</sign><line>2</line></clef>
        <clef number="1" additional="yes"><sign>C</sign><line>3</line></clef>
        <clef number="2"><sign>G</sign><line>2</line></clef>
        </attributes></measure>"""
    )
    assert dedup_boundary_attributes(p2_m1, True, state) == 3
    assert p2_m1.find("./attributes/divisions") is None
    assert p2_m1.find("./attributes/staves") is None
    clefs = p2_m1.findall("./attributes/clef")
    assert [(c.get("number"), c.get("additional"), c.findtext("sign")) for c in clefs] == [
        ("1", "yes", "C"),
        ("2", None, "G"),
    ]

    # Page 3: staff 1 octave-clef (-1) is distinct and preserved; staff 2 G2 is stripped.
    p3_m1 = ET.fromstring(
        """<measure number="3"><attributes>
        <clef number="1"><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef>
        <clef number="2"><sign>G</sign><line>2</line></clef>
        </attributes></measure>"""
    )
    assert dedup_boundary_attributes(p3_m1, True, state) == 1
    assert p3_m1.findtext("./attributes/clef[@number='1']/clef-octave-change") == "-1"
    assert p3_m1.find("./attributes/clef[@number='2']") is None

    # Line-less percussion clef dedups cleanly across page boundaries.
    perc_state = new_boundary_attr_state()
    perc_m1 = ET.fromstring('<measure number="1"><attributes><clef><sign>percussion</sign></clef></attributes></measure>')
    perc_m2 = ET.fromstring('<measure number="2"><attributes><clef><sign>percussion</sign></clef></attributes></measure>')
    assert dedup_boundary_attributes(perc_m1, False, perc_state) == 0
    assert dedup_boundary_attributes(perc_m2, True, perc_state) == 1
    assert perc_m2.find("attributes") is None


def test_dedup_boundary_attributes_mid_measure_clef_change_on_page_start() -> None:
    """In G -> note -> F -> note -> G on Page 2 M1, only the redundant leading G is stripped."""
    state = new_boundary_attr_state()
    p1_m1 = ET.fromstring(
        '<measure number="1"><attributes><clef><sign>G</sign><line>2</line></clef></attributes></measure>'
    )
    p2_m1 = ET.fromstring(
        """<measure number="2">
        <attributes><clef><sign>G</sign><line>2</line></clef></attributes>
        <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>
        <attributes><clef><sign>F</sign><line>4</line></clef></attributes>
        <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration></note>
        <attributes><clef><sign>G</sign><line>2</line></clef></attributes>
        <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>
        </measure>"""
    )
    assert dedup_boundary_attributes(p1_m1, False, state) == 0
    assert dedup_boundary_attributes(p2_m1, True, state) == 1
    remaining_signs = [c.findtext("sign") for c in p2_m1.findall("./attributes/clef")]
    assert remaining_signs == ["F", "G"]
    assert state["clefs"]["1"] == ("G", "2", "")


def test_dedup_boundary_attributes_key_time_scoping_and_edge_cases() -> None:
    state = new_boundary_attr_state()
    p1_m1 = ET.fromstring(
        """<measure number="1"><attributes>
        <key><fifths>-1</fifths><mode>major</mode></key>
        <time symbol="common"><beats>4</beats><beat-type>4</beat-type></time>
        </attributes></measure>"""
    )
    # Mid-page staff 2 key override invalidates global "" key entry.
    p1_m2 = ET.fromstring(
        '<measure number="2"><attributes><key number="2"><fifths>2</fifths><mode>major</mode></key></attributes></measure>'
    )
    # Page 2 global -1 reverts staff 2 back -> MUST NOT be stripped; numeric 4/4 != symbol="common" -> kept.
    p2_m1 = ET.fromstring(
        """<measure number="3"><attributes>
        <key><fifths>-1</fifths><mode>major</mode></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        </attributes></measure>"""
    )
    # Page 3: same global -1 + mode=minor -> mode changed, kept; same numeric 4/4 with preserve_time=True -> kept.
    p3_m1 = ET.fromstring(
        """<measure number="4"><attributes>
        <key><fifths>-1</fifths><mode>minor</mode></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        </attributes></measure>"""
    )
    # Page 4: staff 1 inherits global -1 minor -> stripped; staff 1 numeric 4/4 -> stripped (preserve_time=False).
    p4_m1 = ET.fromstring(
        """<measure number="5"><attributes>
        <key number="1"><fifths>-1</fifths><mode>minor</mode></key>
        <time number="1"><beats>4</beats><beat-type>4</beat-type></time>
        </attributes></measure>"""
    )
    assert dedup_boundary_attributes(p1_m1, False, state) == 0
    assert dedup_boundary_attributes(p1_m2, False, state) == 0
    assert dedup_boundary_attributes(p2_m1, True, state) == 0
    assert p2_m1.findtext("./attributes/key/fifths") == "-1"
    assert p2_m1.findtext("./attributes/time/beats") == "4"
    assert dedup_boundary_attributes(p3_m1, True, state, preserve_time=True) == 0
    assert p3_m1.findtext("./attributes/key/mode") == "minor"
    assert p3_m1.findtext("./attributes/time/beats") == "4"
    assert dedup_boundary_attributes(p4_m1, True, state, preserve_time=False) == 2
    assert p4_m1.find("attributes") is None

    # Non-traditional key, senza-misura time, invalid/empty elements, and staves increase.
    edge_state = new_boundary_attr_state()
    e1 = ET.fromstring(
        """<measure number="1"><attributes>
        <divisions>bad</divisions>
        <staves>1</staves>
        <key><key-step>F</key-step><key-alter>1</key-alter></key>
        <key/>
        <time><senza-misura/></time>
        <time/>
        <clef><line>2</line></clef>
        </attributes></measure>"""
    )
    e2 = ET.fromstring(
        """<measure number="2"><attributes>
        <staves>2</staves>
        <key><key-step>F</key-step><key-alter>1</key-alter></key>
        <time><senza-misura/></time>
        </attributes></measure>"""
    )
    assert dedup_boundary_attributes(e1, False, edge_state) == 0
    assert dedup_boundary_attributes(e2, True, edge_state) == 2
    assert e2.findtext("./attributes/staves") == "2"
    assert e2.find("./attributes/key") is None
    assert e2.find("./attributes/time") is None
