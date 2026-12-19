"""Unit tests for the pure Markdown release-notes parser."""

import time

from pdf2musescore.release_notes import (
    MAX_HEADING_CHARS,
    MAX_RELEASE_NOTES_CHARS,
    ReleaseNotesSection,
    ReleaseNotesSummary,
    parse_release_notes,
)


def test_empty_none_whitespace_and_boilerplate_only_return_empty():
    empty = ReleaseNotesSummary(sections=(), total_items=0, truncated_count=0)
    assert parse_release_notes(None) == empty
    assert parse_release_notes("") == empty
    assert parse_release_notes("   \r\n\t  ") == empty

    boilerplate = (
        "<!-- auto-generated comment\nspanning two lines -->\n"
        "---\n"
        "## New Contributors\n"
        "* @newbie made their first contribution in https://github.com/org/repo/pull/99\n"
        "```\nignored code\n```\n"
        "**Full Changelog**: https://github.com/org/repo/compare/v0.7.2...v0.7.3\n"
    )
    assert parse_release_notes(boilerplate) == empty


def test_real_github_auto_generated_notes_and_pr_dedupe():
    notes = (
        "## What's Changed\r\n"
        "* Fix PDF page ordering (#53) by @alice-dev in https://github.com/tomermayost/pdf2musescore/pull/54\r\n"
        "* Bump Pillow from 10.4.0 to 11.0.0 by @dependabot[bot] in https://github.com/tomermayost/pdf2musescore/pull/57\r\n"
        "* Preserve multi-word hyphenated author by @first-last-9 in https://github.com/tomermayost/pdf2musescore/pull/60\r\n"
        "\r\n"
        "## New Contributors\r\n"
        "* @contributor made their first contribution in https://github.com/tomermayost/pdf2musescore/pull/61\r\n"
        "\r\n"
        "**Full Changelog**: https://github.com/tomermayost/pdf2musescore/compare/v0.7.2...v0.7.3\r\n"
    )
    summary = parse_release_notes(notes)
    assert summary.sections == (
        ReleaseNotesSection(
            heading="",
            items=(
                "Fix PDF page ordering (#53)",
                "Bump Pillow from 10.4.0 to 11.0.0 (#57)",
                "Preserve multi-word hyphenated author (#60)",
            ),
        ),
    )
    assert summary.total_items == 3
    assert summary.truncated_count == 0


def test_curly_apostrophe_whats_changed_heading_dropped_when_lone():
    notes = "## What\u2019s Changed\n* Improved startup speed\n"
    summary = parse_release_notes(notes)
    assert summary.sections == (ReleaseNotesSection(heading="", items=("Improved startup speed",)),)


def test_new_contributors_skipped_and_resumes_at_equal_or_higher_heading():
    notes = (
        "# Release v0.8.0\n"
        "## New Contributors\n"
        "Some intro text\n"
        "\n"
        "---\n"
        "### Nested Thanks\n"
        "* @nested should stay skipped\n"
        "## Bug Fixes\n"
        "* Fixed crash on export\n"
        "## New Contributors\n"
        "* @second-newbie should stay skipped\n"
        "# Postscript\n"
        "* Resumed at higher level heading\n"
    )
    summary = parse_release_notes(notes)
    assert summary.sections == (
        ReleaseNotesSection(heading="Bug Fixes", items=("Fixed crash on export",)),
        ReleaseNotesSection(heading="Postscript", items=("Resumed at higher level heading",)),
    )
    assert summary.total_items == 2
    assert summary.truncated_count == 0


def test_custom_headings_preserved_and_empty_sections_dropped():
    notes = (
        "### Empty Section\n"
        "\n"
        "### Highlights\n"
        "* First highlight\n"
        "* Second highlight\n"
        "### Bug Fixes\n"
        "* First fix\n"
        "* Second fix\n"
        "### Trailing Empty\n"
        "Full Changelog: https://github.com/org/repo/compare/v1...v2\n"
    )
    full = parse_release_notes(notes, max_items=10)
    assert full.sections == (
        ReleaseNotesSection(heading="Highlights", items=("First highlight", "Second highlight")),
        ReleaseNotesSection(heading="Bug Fixes", items=("First fix", "Second fix")),
    )

    capped = parse_release_notes(notes, max_items=2)
    assert capped.sections == (
        ReleaseNotesSection(heading="Highlights", items=("First highlight", "Second highlight")),
    )
    assert capped.total_items == 4
    assert capped.truncated_count == 2

    zero = parse_release_notes(notes, max_items=0)
    assert zero.sections == ()
    assert zero.total_items == 4
    assert zero.truncated_count == 4


def test_inline_markdown_images_links_styles_and_snake_case_preserved():
    notes = (
        "* ![preview banner](https://example.com/a_(1).png) "
        "**Bold** __Strong__ *italic* _emph_ ~~old~~ `full_score_target_width` "
        "and plain full_score_target_width with [docs](https://example.com/p_(2))\n"
        "* ![](https://example.com/empty.png)\n"
        "* <!-- comment only -->\n"
        "* by @ghost in https://github.com/org/repo/pull/12\n"
    )
    summary = parse_release_notes(notes)
    assert summary.sections == (
        ReleaseNotesSection(
            heading="",
            items=(
                "preview banner Bold Strong italic emph old full_score_target_width "
                "and plain full_score_target_width with docs",
                # Leading whitespace is required before "by @user in ...", so standalone text is preserved.
                "by @ghost in https://github.com/org/repo/pull/12",
            ),
        ),
    )


def test_html_comments_known_tags_and_non_html_angle_brackets():
    notes = (
        "<!-- single line -->\n"
        "<!-- multi\nline\ncomment -->\n"
        "<details><summary>Details</summary>"
        "<p>Use <b>--input</b> &lt;arg&gt; with <part> and <file><br/></p>"
        "<table><tr><td>Cell A</td><td>Cell B</td></tr></table>"
        '<a href="https://example.com">Link text</a>'
        "</details>\n"
    )
    summary = parse_release_notes(notes)
    items = summary.sections[0].items
    assert any("Use --input" in item and "<part>" in item and "<file>" in item for item in items)
    assert any("Cell A Cell B" in item for item in items)
    assert any("Link text" in item for item in items)
    assert all("<details>" not in item and "<b>" not in item and "<td>" not in item for item in items)


def test_fences_rules_blockquotes_wrapped_lines_and_prose():
    notes = (
        "Opening prose line\n"
        "continued on next line.\n"
        "\n"
        "```python\n"
        "def ignored():\n"
        "    return 1\n"
        "```\n"
        "~~~\n"
        "not closed yet\n"
        "~~\n"
        "still inside tilde fence\n"
        "~~~~\n"
        "> Quoted item line one\n"
        "> continued line two\n"
        "***\n"
        "___\n"
        "- - -\n"
        "1. Numbered entry\n"
        "+ Plus bullet\n"
        "*   \n"
        "Full Changelog: https://example.com/diff\n"
        "```bash\n"
        "unclosed trailing fence line\n"
    )
    summary = parse_release_notes(notes)
    assert summary.sections == (
        ReleaseNotesSection(
            heading="",
            items=(
                "Opening prose line continued on next line.",
                "Quoted item line one continued line two",
                "Numbered entry",
                "Plus bullet",
            ),
        ),
    )


def test_full_changelog_wrapped_or_formatted_and_lone_heading_preserved_with_multiple_sections():
    notes = (
        "## What's Changed\n"
        "* First item\n"
        "__Full Changelog__: https://example.com/a...b\n"
        "* \n"
        "  **Full Changelog**: https://example.com/c...d\n"
        "## Notes\n"
        "* Second item\n"
    )
    summary = parse_release_notes(notes)
    assert summary.sections == (
        ReleaseNotesSection(heading="What's Changed", items=("First item",)),
        ReleaseNotesSection(heading="Notes", items=("Second item",)),
    )


def test_max_release_notes_chars_and_item_truncation():
    filler = "a" * (MAX_RELEASE_NOTES_CHARS + 500)
    truncated_input = f"* First short item\n* {filler}\n* Never reached item\n"
    input_summary = parse_release_notes(truncated_input, max_items=10, max_item_chars=40)
    assert input_summary.sections[0].items[0] == "First short item"
    assert len(input_summary.sections[0].items[1]) == 40
    assert input_summary.sections[0].items[1].endswith("…")
    assert all("Never reached" not in item for item in input_summary.sections[0].items)

    # Word-boundary truncation strips trailing punctuation before ellipsis
    sentence = "Improved multi-staff measure alignment, clef detection, and percussion export accuracy"
    word_cut = parse_release_notes(f"* {sentence}\n", max_item_chars=42)
    item = word_cut.sections[0].items[0]
    assert item.endswith("…")
    assert len(item) <= 42
    assert not item[:-1].endswith((",", ";", ":", "-", " "))

    # max_item_chars=1 returns bare ellipsis
    tiny = parse_release_notes("* Hello world\n", max_item_chars=1)
    assert tiny.sections[0].items == ("…",)


def test_heading_redos_closing_hashes_truncation_and_html_entities():
    # Regression: 20,000-character whitespace heading must complete in linear time (no backtracking stall)
    evil_heading = "# a" + (" " * (MAX_RELEASE_NOTES_CHARS - 20)) + "b\n* Safe item\n"
    t0 = time.perf_counter()
    s1 = parse_release_notes(evil_heading)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert s1.sections == (ReleaseNotesSection(heading="a b", items=("Safe item",)),)

    # Adversarial repeated unclosed tags and brackets also stay fast
    adversarial = ("<a " * 3000) + ("\n* " + "[" * 3000 + " end\n")
    t1 = time.perf_counter()
    s2 = parse_release_notes(adversarial)
    assert time.perf_counter() - t1 < 0.5
    assert s2.total_items >= 1

    # C# heading preserves '#', ATX closing '##' is stripped, long heading is capped, HTML entities unescaped
    long_title = "Very long release section heading " * 5
    notes = (
        "## C#\n"
        "* Keep &lt;arg&gt; &amp; &quot;quoted&quot; text\n"
        "## Highlights ##\n"
        "* Cleaned ATX closing hashes\n"
        f"## {long_title}\n"
        "* Item under capped heading\n"
    )
    s3 = parse_release_notes(notes)
    assert s3.sections[0] == ReleaseNotesSection(
        heading="C#",
        items=('Keep <arg> & "quoted" text',),
    )
    assert s3.sections[1] == ReleaseNotesSection(
        heading="Highlights",
        items=("Cleaned ATX closing hashes",),
    )
    assert len(s3.sections[2].heading) <= MAX_HEADING_CHARS
    assert s3.sections[2].heading.endswith("…")
