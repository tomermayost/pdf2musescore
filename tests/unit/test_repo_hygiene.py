"""Unit tests for repository hygiene, path sanitization, and env-driven test helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path

from tests.helpers.paths import ROOT, resolve_local_models_dir, resolve_test_pdf

_FORBIDDEN_TOKENS = (
    "tm" + "ayo",
    "bob" + "jp_feedback",
    "Desktop\\" + "\u05ea\u05d5\u05d5\u05d9\u05dd",
    "\u05de\u05e0\u05d7" + "\u05dd",
)
_TEXT_SKIP_EXTS = {".png", ".ico", ".pdf", ".mscz", ".jpg", ".jpeg", ".gif", ".zip", ".exe", ".msix"}


def test_resolve_local_models_dir_env_precedence(monkeypatch, tmp_path: Path) -> None:
    explicit = tmp_path / "custom_models"
    local_app = tmp_path / "localappdata"
    local_models = local_app / "pdf2musescore" / "models"
    local_models.mkdir(parents=True)

    monkeypatch.setenv("PDF2MUSESCORE_MODELS_DIR", str(explicit))
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    assert resolve_local_models_dir() == explicit

    monkeypatch.delenv("PDF2MUSESCORE_MODELS_DIR", raising=False)
    assert resolve_local_models_dir() == local_models

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "missing_appdata"))
    assert resolve_local_models_dir() == ROOT / "tmp" / "models"


def test_resolve_test_pdf_env_precedence(monkeypatch, tmp_path: Path) -> None:
    explicit = tmp_path / "override.pdf"
    scores_dir = tmp_path / "scores"

    monkeypatch.setenv("PDF2MUSESCORE_TEST_PDF_X", str(explicit))
    monkeypatch.setenv("PDF2MUSESCORE_TEST_SCORES_DIR", str(scores_dir))
    assert resolve_test_pdf("PDF2MUSESCORE_TEST_PDF_X", "sub", "piece.pdf") == explicit

    monkeypatch.delenv("PDF2MUSESCORE_TEST_PDF_X", raising=False)
    assert resolve_test_pdf("PDF2MUSESCORE_TEST_PDF_X", "sub", "piece.pdf") == scores_dir / "sub" / "piece.pdf"

    monkeypatch.delenv("PDF2MUSESCORE_TEST_SCORES_DIR", raising=False)
    assert resolve_test_pdf("PDF2MUSESCORE_TEST_PDF_X", "sub", "piece.pdf") is None


def test_tracked_text_files_have_no_personal_paths_or_handles() -> None:
    res = subprocess.run(
        ["git", "ls-files"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    hits: list[str] = []
    for rel in tracked:
        p = ROOT / rel
        if p.suffix.lower() in _TEXT_SKIP_EXTS or not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for token in _FORBIDDEN_TOKENS:
            if token in text:
                hits.append(f"{rel}: contains {token!r}")
    assert hits == []


def test_repo_hygiene_files_present_and_complete() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", "*.pem", "*.key", "tmp/", "*.log", "workers/node_modules/"):
        assert pattern in gitignore, f"Missing {pattern!r} in .gitignore"

    gitattributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in gitattributes
    assert "*.ps1 text eol=crlf" in gitattributes
    assert "*.png binary" in gitattributes

    security_md = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "tomermayost/pdf2musescore/security/advisories" in security_md

