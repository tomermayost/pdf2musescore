"""Pure Markdown release-notes parser for compact desktop update previews."""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass

log = logging.getLogger(__name__)

MAX_RELEASE_NOTES_CHARS = 20_000
MAX_HEADING_CHARS = 90

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# Strip only well-known HTML tags so non-HTML angle-bracket tokens like <part> or <file> remain intact.
_HTML_INLINE_TAG_RE = re.compile(
    r"</?(?:a|b|i|code|strong|em|img|span|sub|sup|del|ins|kbd)(?:[\s/][^<>]*)?>",
    re.IGNORECASE,
)
_HTML_CELL_TAG_RE = re.compile(
    r"</?(?:td|th)(?:[\s/][^<>]*)?>",
    re.IGNORECASE,
)
_HTML_BLOCK_TAG_RE = re.compile(
    r"</?(?:details|summary|br|p|div|ul|ol|li|h[1-6]|hr|blockquote|pre|table|thead|tbody|tr)(?:[\s/][^<>]*)?>",
    re.IGNORECASE,
)

_FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_HORIZONTAL_RULE_RE = re.compile(r"^(?:-\s*){3,}$|^(?:\*\s*){3,}$|^(?:_\s*){3,}$")
_BLOCKQUOTE_PREFIX_RE = re.compile(r"^(?:>\s?)+")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+(.*)$")
_FULL_CHANGELOG_RE = re.compile(r"^(?:\*\*|__)?full\s+changelog(?:\*\*|__)?\s*:", re.IGNORECASE)

_IMAGE_RE = re.compile(r"!\[([^\[\]]*)\]\((?:[^()\s]|\([^()]*\))*\)")
_LINK_RE = re.compile(r"\[([^\[\]]+)\]\((?:[^()\s]|\([^()]*\))*\)")
_PR_ATTRIBUTION_RE = re.compile(
    r"\s+by\s+@[A-Za-z0-9-]+(?:\[bot\])?\s+in\s+https://github\.com/\S+/pull/(\d+)\s*$",
    re.IGNORECASE,
)
_PR_REF_RE = re.compile(r"\(#\d+\)")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_BOLD_STAR_RE = re.compile(r"\*\*([^*]+?)\*\*")
_BOLD_UNDER_RE = re.compile(r"(?<!\w)__([^_]+?)__(?!\w)")
_STRIKE_RE = re.compile(r"~~([^~]+?)~~")
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*(?!\s)([^*]+?)(?<!\s)\*(?!\*)")
_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_(?!\s)([^_]+?)(?<!\s)_(?!\w)")
_WHITESPACE_RE = re.compile(r"\s+")

_REDUNDANT_HEADINGS = frozenset({"what's changed", "what\u2019s changed"})


@dataclass(frozen=True)
class ReleaseNotesSection:
    """A single heading and its cleaned display items."""

    heading: str
    items: tuple[str, ...]


@dataclass(frozen=True)
class ReleaseNotesSummary:
    """Bounded, UI-ready summary of a GitHub release's Markdown body."""

    sections: tuple[ReleaseNotesSection, ...]
    total_items: int
    truncated_count: int


def _clean_inline_markdown(text: str) -> str:
    """Normalize inline Markdown into concise plain text without mangling snake_case identifiers."""
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    cleaned = _IMAGE_RE.sub(r"\1", cleaned)
    cleaned = _LINK_RE.sub(r"\1", cleaned)

    pr_num: str | None = None
    pr_match = _PR_ATTRIBUTION_RE.search(cleaned)
    if pr_match:
        pr_num = pr_match.group(1)
        cleaned = cleaned[: pr_match.start()]

    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _BOLD_STAR_RE.sub(r"\1", cleaned)
    cleaned = _BOLD_UNDER_RE.sub(r"\1", cleaned)
    cleaned = _STRIKE_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_STAR_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_UNDER_RE.sub(r"\1", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if cleaned and pr_num and not _PR_REF_RE.search(cleaned):
        cleaned = f"{cleaned} (#{pr_num})"
    return cleaned


def _truncate_item(text: str, max_chars: int) -> str:
    """Cap an item to ``max_chars`` characters with trailing ellipsis, preferring a word boundary."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return "…"
    budget = max_chars - 1
    cut = text[:budget].rstrip()
    space_idx = cut.rfind(" ")
    if space_idx >= int(budget * 0.6):
        cut = cut[:space_idx].rstrip(" ,;:-")
    if not cut:
        cut = text[:budget]
    return f"{cut}…"


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.strip()
    if len(stripped) < fence_len:
        return False
    return all(ch == fence_char for ch in stripped)


def _preprocess_html(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")[:MAX_RELEASE_NOTES_CHARS]
    cleaned = _HTML_COMMENT_RE.sub("", normalized)
    cleaned = _HTML_BLOCK_TAG_RE.sub("\n", cleaned)
    cleaned = _HTML_CELL_TAG_RE.sub(" ", cleaned)
    cleaned = _HTML_INLINE_TAG_RE.sub("", cleaned)
    return html.unescape(cleaned)


def _strip_closing_heading_hashes(text: str) -> str:
    """Strip ATX closing ``#`` sequence only when separated by whitespace (preserving e.g. ``C#``)."""
    trimmed = text.rstrip()
    bare = trimmed.rstrip("#")
    if bare != trimmed and (not bare or bare[-1].isspace()):
        return bare.rstrip()
    return trimmed


def parse_release_notes(
    notes: str | None,
    *,
    max_items: int = 8,
    max_item_chars: int = 180,
) -> ReleaseNotesSummary:
    """Parse GitHub Release Markdown into a bounded ``ReleaseNotesSummary``."""
    if not notes or not notes.strip():
        return ReleaseNotesSummary(sections=(), total_items=0, truncated_count=0)

    item_limit = max(0, int(max_items))
    char_limit = max(1, int(max_item_chars))
    prepared = _preprocess_html(notes)

    raw_sections: list[tuple[str, list[str]]] = []
    current_heading = ""
    current_items: list[str] = []
    current_item_parts: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    skip_level: int | None = None

    def flush_item() -> None:
        if not current_item_parts:
            return
        joined = " ".join(current_item_parts)
        current_item_parts.clear()
        cleaned = _clean_inline_markdown(joined)
        if not cleaned or _FULL_CHANGELOG_RE.match(cleaned):
            return
        current_items.append(_truncate_item(cleaned, char_limit))

    def flush_section() -> None:
        flush_item()
        if current_items:
            raw_sections.append((current_heading, list(current_items)))
            current_items.clear()

    for raw_line in prepared.split("\n"):
        if fence_char is not None:
            if _is_closing_fence(raw_line, fence_char, fence_len):
                fence_char = None
                fence_len = 0
            continue

        fence_match = _FENCE_OPEN_RE.match(raw_line)
        if fence_match:
            flush_item()
            marker = fence_match.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            continue

        line = _BLOCKQUOTE_PREFIX_RE.sub("", raw_line.lstrip())
        stripped = line.strip()
        if not stripped:
            if skip_level is None:
                flush_item()
            continue

        if _HORIZONTAL_RULE_RE.fullmatch(stripped):
            if skip_level is None:
                flush_item()
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            raw_heading = _strip_closing_heading_hashes(heading_match.group(2))
            heading_text = _truncate_item(_clean_inline_markdown(raw_heading), MAX_HEADING_CHARS)
            if skip_level is not None:
                if level <= skip_level:
                    skip_level = None
                else:
                    continue
            flush_section()
            if heading_text.strip().casefold() == "new contributors":
                skip_level = level
                current_heading = ""
            else:
                current_heading = heading_text
            continue

        if skip_level is not None:
            continue

        if _FULL_CHANGELOG_RE.match(stripped):
            flush_item()
            continue

        bullet_match = _BULLET_RE.match(line)
        if bullet_match:
            flush_item()
            content = bullet_match.group(1).strip()
            if content:
                current_item_parts.append(content)
            continue

        current_item_parts.append(stripped)

    flush_section()

    # Drop a lone redundant "What's Changed" heading since the tooltip header already introduces the release.
    if len(raw_sections) == 1 and raw_sections[0][0].strip().casefold() in _REDUNDANT_HEADINGS:
        raw_sections = [("", raw_sections[0][1])]

    total_items = sum(len(items) for _heading, items in raw_sections)
    kept_sections: list[ReleaseNotesSection] = []
    kept_items = 0
    remaining = item_limit

    for heading, items in raw_sections:
        if remaining <= 0:
            break
        sliced = items[:remaining]
        if sliced:
            kept_sections.append(ReleaseNotesSection(heading=heading, items=tuple(sliced)))
            kept_items += len(sliced)
            remaining -= len(sliced)

    truncated_count = max(0, total_items - kept_items)
    log.debug(
        "Parsed release notes: %d section(s), %d/%d item(s) kept (%d truncated)",
        len(kept_sections),
        kept_items,
        total_items,
        truncated_count,
    )
    return ReleaseNotesSummary(
        sections=tuple(kept_sections),
        total_items=total_items,
        truncated_count=truncated_count,
    )
