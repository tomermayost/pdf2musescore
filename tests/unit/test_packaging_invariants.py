"""Packaging invariants for frozen self-test module coverage and stdlib-only model staging."""

from __future__ import annotations

import ast
import importlib.util
import pkgutil
import sys
from pathlib import Path

import pdf2musescore
import pdf2musescore.__main__ as app_main
from pdf2musescore.model_store import PINNED_RAPIDOCR_ASSETS

ROOT = Path(__file__).resolve().parents[2]
STAGE_SCRIPT_PATH = ROOT / "scripts" / "stage_bundled_models.py"


def _iter_unconditional_imports(tree: ast.Module) -> list[tuple[str, str]]:
    """Return ``(module_name, location)`` for imports outside ``try/except`` fallback blocks."""
    results: list[tuple[str, str]] = []

    def _visit(node: ast.AST, in_try_body: bool) -> None:
        if isinstance(node, ast.Try):
            for stmt in node.body:
                _visit(stmt, True)
            for handler in node.handlers:
                for stmt in handler.body:
                    _visit(stmt, in_try_body)
            for stmt in node.orelse:
                _visit(stmt, in_try_body)
            for stmt in node.finalbody:
                _visit(stmt, in_try_body)
            return

        if isinstance(node, ast.Import) and not in_try_body:
            for alias in node.names:
                results.append((alias.name.split(".")[0], f"line {node.lineno}: import {alias.name}"))
        elif isinstance(node, ast.ImportFrom) and not in_try_body and node.module:
            results.append((node.module.split(".")[0], f"line {node.lineno}: from {node.module} import ..."))

        for child in ast.iter_child_nodes(node):
            _visit(child, in_try_body)

    _visit(tree, False)
    return results


def test_self_test_modules_match_walk_packages() -> None:
    mods = app_main._SELF_TEST_MODULES

    assert isinstance(mods, tuple)
    assert len(mods) == len(set(mods))
    assert list(mods) == sorted(mods)
    assert "pdf2musescore.__main__" not in mods
    assert "pdf2musescore.gui" in mods

    discovered = tuple(
        sorted(
            info.name
            for info in pkgutil.walk_packages(pdf2musescore.__path__, "pdf2musescore.")
            if info.name != "pdf2musescore.__main__"
        )
    )
    assert mods == discovered


def test_stage_bundled_models_stdlib_only_and_matches_pinned_assets(monkeypatch) -> None:
    source = STAGE_SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(STAGE_SCRIPT_PATH))

    # Never import pdf2musescore anywhere in stage_bundled_models.py (even inside try/except).
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pdf2musescore"), f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("pdf2musescore"), f"Disallowed import: {node.module}"

    # All unconditional imports must belong strictly to the Python stdlib.
    stdlib_names = set(sys.stdlib_module_names) | {"__future__"}
    non_stdlib = [
        (mod, loc)
        for mod, loc in _iter_unconditional_imports(tree)
        if mod not in stdlib_names
    ]
    assert non_stdlib == [], f"Unexpected non-stdlib imports in stage_bundled_models.py: {non_stdlib}"

    spec = importlib.util.spec_from_file_location("stage_bundled_models_test", STAGE_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    stage_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, stage_mod)
    spec.loader.exec_module(stage_mod)

    assert stage_mod.RAPIDOCR_VERSION in PINNED_RAPIDOCR_ASSETS
    expected_assets = [
        (Path(asset.rel_path).name, asset.size_bytes, asset.sha256.lower())
        for asset in PINNED_RAPIDOCR_ASSETS[stage_mod.RAPIDOCR_VERSION]
    ]
    staged_assets = [
        (asset.filename, asset.size_bytes, asset.sha256.lower())
        for asset in stage_mod.PINNED_RAPIDOCR_3_10_0
    ]
    assert staged_assets == expected_assets
