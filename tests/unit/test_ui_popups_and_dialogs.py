"""Unit tests for themed completion popups and diagnostic/feedback error dialogs."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path

from pdf2musescore.bug_report import MIN_FEEDBACK_NOTE_CHARS, BugReport, BugReportResult
from pdf2musescore.pipeline import BatchItemResult, BatchResult, ConversionError
from pdf2musescore.ui_error_dialog import ErrorReportDialog
from pdf2musescore.ui_popups import BatchCompletionPopup, CompletionPopup
from pdf2musescore.ui_theme import get_theme


def _make_report(*, kind: str = "auto-report", source_path: Path | None = None) -> BugReport:
    return BugReport(
        title="Sample Report",
        error_type="OmrError",
        user_message="Could not read page 1.",
        error_detail="Sample detail",
        stage="OMR",
        mode="Single Part",
        fingerprint="deadbeef12345678",
        environment={"app": "0.7.3", "os": "Windows 11"},
        source_path=source_path,
        report_kind=kind,
    )


def test_completion_popup_apply_theme(root: tk.Tk, tmp_path: Path) -> None:
    dark = get_theme("dark")
    light = get_theme("light")

    popup = CompletionPopup(
        root,
        tmp_path / "cello_suite.mscz",
        palette=dark,
        open_label="Open in MuseScore 4",
        elapsed_text="0:12",
        master_window_state=lambda: "withdrawn",
        on_open=lambda: None,
        on_reveal=lambda: None,
        on_close=lambda: None,
    )
    try:
        assert popup.cget("bg") == dark.card
        assert popup.accent_bar.cget("bg") == dark.success_border

        popup.apply_theme(light)
        assert popup.cget("bg") == light.card
        assert popup.accent_bar.cget("bg") == light.success_border
    finally:
        if popup.winfo_exists():
            popup.destroy()

    # Calling apply_theme on a destroyed popup must be a safe no-op.
    popup.apply_theme(dark)


def test_batch_completion_popup_apply_theme_success_and_partial_failure(
    root: tk.Tk,
    tmp_path: Path,
) -> None:
    dark = get_theme("dark")
    light = get_theme("light")

    ok_result = BatchResult(
        items=(BatchItemResult(source=tmp_path / "flute.pdf", output=tmp_path / "flute.mscz", status="done"),),
        output_dir=tmp_path,
    )
    ok_popup = BatchCompletionPopup(
        root,
        ok_result,
        palette=dark,
        elapsed_text="0:18",
        master_window_state=lambda: "withdrawn",
        on_open_folder=lambda: None,
        on_close=lambda: None,
    )
    try:
        assert ok_popup.cget("bg") == dark.card
        assert ok_popup.accent_bar.cget("bg") == dark.success_border
        assert ok_popup.report_btn is None

        ok_popup.apply_theme(light)
        assert ok_popup.cget("bg") == light.card
        assert ok_popup.accent_bar.cget("bg") == light.success_border
    finally:
        if ok_popup.winfo_exists():
            ok_popup.destroy()

    partial_result = BatchResult(
        items=(
            BatchItemResult(source=tmp_path / "flute.pdf", output=tmp_path / "flute.mscz", status="done"),
            BatchItemResult(source=Path("bad.pdf"), status="failed", error=ConversionError("boom")),
        ),
        output_dir=tmp_path,
    )
    fail_popup = BatchCompletionPopup(
        root,
        partial_result,
        palette=dark,
        master_window_state=lambda: "withdrawn",
        on_open_folder=lambda: None,
        on_close=lambda: None,
        on_report_failure=lambda: None,
    )
    try:
        assert fail_popup.accent_bar.cget("bg") == dark.warn_border
        assert fail_popup.report_btn is not None

        fail_popup.apply_theme(light)
        assert fail_popup.cget("bg") == light.card
        assert fail_popup.accent_bar.cget("bg") == light.warn_border
        assert fail_popup.accent_bar.cget("bg") != light.accent
        assert fail_popup.accent_bar.cget("bg") != light.success_border
    finally:
        if fail_popup.winfo_exists():
            fail_popup.destroy()


def test_error_report_dialog_show_send_error_and_sent_result(
    root: tk.Tk,
    tmp_path: Path,
) -> None:
    dark = get_theme("dark")
    light = get_theme("light")
    opened_urls: list[str] = []

    dlg = ErrorReportDialog(
        root,
        _make_report(kind="auto-report"),
        palette=dark,
        ui_font="Segoe UI",
        mono_font="Consolas",
        log_dir=tmp_path,
        bug_report_url="https://example.invalid/report",
        is_feedback=False,
        master_window_state=lambda: "withdrawn",
        on_open_guide=lambda: None,
        open_url=opened_urls.append,
        report_submitter=lambda *_a, **_kw: BugReportResult(issue_url="https://example.invalid/issues/1"),
        enqueue=lambda _item: None,
        ask_save=lambda **_kw: "",
        on_close=lambda: None,
    )
    try:
        dlg.show_send_error("network timeout")
        assert "network timeout" in dlg.status_var.get()
        assert str(dlg.send_btn.cget("state")) == "normal"
        assert bool(dlg.fallback_gh_btn.winfo_manager())

        new_url = "https://github.com/tomermayost/pdf2musescore/issues/101"
        dlg.show_sent_result(BugReportResult(issue_url=new_url, issue_number=101, duplicate=False))
        assert "Opened Issue #101" in dlg.status_var.get()
        assert str(dlg.send_btn.cget("state")) == "disabled"
        assert str(dlg.send_btn.cget("text")) == "✓ Sent"
        dlg.issue_link_btn.invoke()
        assert opened_urls == [new_url]

        dup_url = "https://github.com/tomermayost/pdf2musescore/issues/102"
        dlg.show_sent_result(
            BugReportResult(
                issue_url=dup_url,
                issue_number=102,
                duplicate=True,
                attachment_uploaded=True,
            )
        )
        assert "Added +1 to Issue #102 (with private attachment)" in dlg.status_var.get()
        assert str(dlg.send_btn.cget("state")) == "disabled"
        dlg.issue_link_btn.invoke()
        assert opened_urls == [new_url, dup_url]

        dlg.apply_theme(light)
        assert dlg.cget("bg") == light.card
        assert dlg.accent_bar.cget("bg") == light.danger
    finally:
        if dlg.winfo_exists():
            dlg.destroy()


def test_error_report_dialog_feedback_theme_and_attachment_card(
    root: tk.Tk,
    tmp_path: Path,
) -> None:
    dark = get_theme("dark")
    light = get_theme("light")
    source_pdf = tmp_path / "score.pdf"
    source_pdf.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\n")

    dlg = ErrorReportDialog(
        root,
        _make_report(kind="feedback", source_path=source_pdf),
        palette=dark,
        ui_font="Segoe UI",
        mono_font="Consolas",
        log_dir=tmp_path,
        bug_report_url="https://example.invalid/report",
        is_feedback=True,
        master_window_state=lambda: "withdrawn",
        on_open_guide=lambda: None,
        open_url=lambda _u: None,
        report_submitter=lambda *_a, **_kw: BugReportResult(issue_url="https://example.invalid/issues/2"),
        enqueue=lambda _item: None,
        ask_save=lambda **_kw: "",
        on_close=lambda: None,
    )
    try:
        assert dlg.known_issues_banner is not None
        assert dlg.include_source_enabled is True
        assert str(dlg.send_btn.cget("state")) == "disabled"

        dlg.toggle_source_attachment()
        assert dlg.include_source_var.get() is True

        dlg.note_text.insert("1.0", "A" * MIN_FEEDBACK_NOTE_CHARS)
        dlg.refresh_preview()
        assert str(dlg.send_btn.cget("state")) == "normal"

        dlg.apply_theme(light)
        assert dlg.cget("bg") == light.card
        assert dlg.accent_bar.cget("bg") == light.accent
        assert dlg.known_issues_banner.cget("bg") == light.warn_bg

        dlg.note_text.delete("1.0", "end")
        dlg.show_send_error("502")
        assert "502" in dlg.status_var.get()
        assert str(dlg.send_btn.cget("state")) == "disabled"
    finally:
        if dlg.winfo_exists():
            dlg.destroy()
