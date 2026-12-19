"""Extract human-readable GitHub Release notes for a version from CHANGELOG.md.

Parses the Keep-a-Changelog ``## [X.Y.Z]`` section matching ``--version``,
strips any optional ``### Internal`` (engineering-only) subsection so end users
and the in-app Update hover card only see clear musician-facing notes, and
appends the ``**Full Changelog:**`` compare link when present.
"""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Sequence
from pathlib import Path

log = logging.getLogger("pdf2musescore.extract_release_notes")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHANGELOG = ROOT / "CHANGELOG.md"
DEFAULT_OUTPUT = ROOT / "tmp" / "release_notes.md"

_VERSION_HEADER_RE = re.compile(r"^##\s+\[([^\]]+)\](?:\s*-\s*.*)?$")
_ANY_H2_RE = re.compile(r"^##\s+")
_SUBHEADING_RE = re.compile(r"^###\s+(.+?)\s*$")
_HORIZONTAL_RULE_RE = re.compile(r"^(?:-\s*){3,}$|^(?:\*\s*){3,}$|^(?:_\s*){3,}$")
_REF_LINK_RE = re.compile(r"^\[([^\]]+)\]:\s*(\S+)\s*$")
_INTERNAL_HEADING_RE = re.compile(r"^internals?(?:\b|[\s/:-])", re.IGNORECASE)


def normalize_version(version: str) -> str:
    """Normalize a version or git tag string (e.g. ``v0.8.0`` -> ``0.8.0``)."""
    cleaned = version.strip()
    if cleaned.lower().startswith("v"):
        cleaned = cleaned[1:].strip()
    if not cleaned:
        raise ValueError("Version must not be empty.")
    return cleaned


def extract_release_notes(changelog_text: str, version: str) -> str:
    """Extract formatted release notes for ``version`` from ``changelog_text``.

    Raises:
        ValueError: If no matching ``## [version]`` section exists or the
            extracted user-facing body is empty.
    """
    target = normalize_version(version)
    lines = changelog_text.splitlines()

    section_lines: list[str] = []
    found_section = False
    compare_url: str | None = None

    for line in lines:
        ref_match = _REF_LINK_RE.match(line.strip())
        if ref_match and ref_match.group(1).strip() == target:
            compare_url = ref_match.group(2).strip()

    for line in lines:
        stripped = line.strip()
        header_match = _VERSION_HEADER_RE.match(stripped)
        if header_match:
            header_ver = header_match.group(1).strip()
            if found_section:
                break
            if header_ver == target:
                found_section = True
            continue
        if not found_section:
            continue
        if _ANY_H2_RE.match(stripped):
            break
        if _REF_LINK_RE.match(stripped):
            continue
        section_lines.append(line)

    if not found_section:
        raise ValueError(f"Version '[{target}]' not found in CHANGELOG.md.")

    filtered_lines: list[str] = []
    skip_internal = False
    for line in section_lines:
        stripped = line.strip()
        sub_match = _SUBHEADING_RE.match(stripped)
        if sub_match:
            heading_text = sub_match.group(1).strip()
            if _INTERNAL_HEADING_RE.match(heading_text):
                log.debug("Omitting internal changelog subsection: %s", heading_text)
                skip_internal = True
                continue
            skip_internal = False
        if skip_internal:
            continue
        if _HORIZONTAL_RULE_RE.match(stripped):
            continue
        filtered_lines.append(line.rstrip())

    # Trim leading/trailing blank lines and collapse consecutive blank lines.
    collapsed: list[str] = []
    for line in filtered_lines:
        if not line and (not collapsed or not collapsed[-1]):
            continue
        collapsed.append(line)
    while collapsed and not collapsed[-1]:
        collapsed.pop()

    has_content = any(line and not _SUBHEADING_RE.match(line) for line in collapsed)
    if not has_content:
        raise ValueError(f"Version '[{target}]' in CHANGELOG.md has no user-facing release notes.")

    if compare_url:
        collapsed.append("")
        collapsed.append(f"**Full Changelog:** {compare_url}")

    return "\n".join(collapsed) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract human-readable GitHub Release notes from CHANGELOG.md.",
    )
    parser.add_argument(
        "--version",
        required=True,
        help="Target release version or tag (e.g. 0.8.0 or v0.8.0).",
    )
    parser.add_argument(
        "--changelog",
        type=Path,
        default=DEFAULT_CHANGELOG,
        help=f"Path to CHANGELOG.md (default: {DEFAULT_CHANGELOG}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output Markdown file path (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    changelog_path: Path = args.changelog
    if not changelog_path.is_file():
        log.error("Changelog file not found: %s", changelog_path)
        return 1

    try:
        changelog_text = changelog_path.read_text(encoding="utf-8")
        notes = extract_release_notes(changelog_text, args.version)
    except ValueError as exc:
        log.error("Failed to extract release notes: %s", exc)
        return 1

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(notes, encoding="utf-8", newline="\n")
    log.info(
        "Wrote human-readable release notes for %s (%d chars) to %s",
        normalize_version(args.version),
        len(notes),
        output_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
