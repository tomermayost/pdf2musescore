"""Unit tests for scripts/extract_release_notes.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from pdf2musescore import __version__
from pdf2musescore.release_notes import parse_release_notes

ROOT = Path(__file__).resolve().parents[2]


def _load_extractor():
    script_path = ROOT / "scripts" / "extract_release_notes.py"
    spec = importlib.util.spec_from_file_location("extract_release_notes", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SAMPLE_CHANGELOG = """# Changelog

All notable changes are documented here.

## [0.9.0] - 2026-12-25

### Added
- **Friendly Feature:** Plain-English description for musicians.

### Internal
- Refactored internal helper modules and CI cache keys.

### Fixed
- **Crash Fix:** Prevented crash on oversized PDF pages.

---

## [0.8.0] - 2026-12-19

### Added
- Previous release note.

[0.9.0]: https://github.com/tomermayost/pdf2musescore/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/tomermayost/pdf2musescore/compare/v0.7.3...v0.8.0
"""


def test_extract_release_notes_strips_internal_and_appends_compare_link() -> None:
    mod = _load_extractor()
    notes = mod.extract_release_notes(SAMPLE_CHANGELOG, "v0.9.0")

    assert "### Added" in notes
    assert "Friendly Feature" in notes
    assert "### Fixed" in notes
    assert "Crash Fix" in notes
    assert "### Internal" not in notes
    assert "Refactored internal helper" not in notes
    assert "Previous release note" not in notes
    assert "**Full Changelog:** https://github.com/tomermayost/pdf2musescore/compare/v0.8.0...v0.9.0" in notes

    # Verify seamless compatibility with the in-app Update hover card parser.
    summary = parse_release_notes(notes)
    assert [s.heading for s in summary.sections] == ["Added", "Fixed"]
    assert summary.total_items == 2


def test_extract_release_notes_errors_on_missing_or_empty_sections() -> None:
    mod = _load_extractor()

    with pytest.raises(ValueError, match="Version must not be empty"):
        mod.normalize_version("v")

    with pytest.raises(ValueError, match="not found"):
        mod.extract_release_notes(SAMPLE_CHANGELOG, "9.9.9")

    only_internal = "## [1.0.0] - 2027-01-01\n\n### Internals\n- Chore only.\n"
    with pytest.raises(ValueError, match="no user-facing release notes"):
        mod.extract_release_notes(only_internal, "1.0.0")

    heading_only = "## [1.0.0] - 2027-01-01\n\n### Added\n\n"
    with pytest.raises(ValueError, match="no user-facing release notes"):
        mod.extract_release_notes(heading_only, "1.0.0")

    crlf_unbracketed = "## [1.1.0]\r\n### Added\r\n- Item A\r\n## 1.0.0\r\n- Old item\r\n"
    extracted = mod.extract_release_notes(crlf_unbracketed, "1.1.0")
    assert "Item A" in extracted
    assert "Old item" not in extracted
    assert "\r" not in extracted


def test_extract_release_notes_cli_and_live_changelog(tmp_path: Path) -> None:
    mod = _load_extractor()
    out_file = tmp_path / "notes.md"

    rc = mod.main(["--version", __version__, "--output", str(out_file), "--log-level", "DEBUG"])
    assert rc == 0
    content = out_file.read_text(encoding="utf-8")
    assert "**Full Changelog:**" in content
    summary = parse_release_notes(content)
    assert summary.total_items > 0

    # Missing changelog file returns exit code 1.
    rc_missing = mod.main(["--version", "0.8.0", "--changelog", str(tmp_path / "nope.md"), "--output", str(out_file)])
    assert rc_missing == 1

    # Unknown version returns exit code 1.
    rc_bad_ver = mod.main(["--version", "99.0.0", "--output", str(out_file)])
    assert rc_bad_ver == 1
