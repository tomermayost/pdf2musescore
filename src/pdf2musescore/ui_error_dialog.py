"""Themed diagnostic, crash, and feedback bug-report dialog."""

from __future__ import annotations

import logging
import shutil
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import ttk
from typing import Any

from .bug_report import (
    ATTACHMENT_RETENTION_DAYS,
    MAX_ATTACHMENT_BYTES,
    MIN_FEEDBACK_NOTE_CHARS,
    BugReport,
    BugReportResult,
    build_github_issue_url,
    create_diagnostic_zip,
    format_byte_size,
)
from .engines.homr_engine import is_supported_input
from .ui_theme import ThemePalette, apply_windows_titlebar_theme, get_assets_dir
from .ui_widgets import ToolTip

log = logging.getLogger(__name__)

NO_SOURCE_ATTACHMENT_ERROR_TYPES = frozenset(
    {"ModelDownloadError", "InstallError", "ToolNotFoundError"}
)
_XML_FILE_TYPE = ("MusicXML file", "*.musicxml")
_FEEDBACK_HINT_MSG = "Please describe your feedback."
_SEND_DISABLED_TIP = "Description required\nPlease describe the issue or feedback before sending."
_ATTACHED_EMERALD = "#059669"


class ErrorReportDialog(tk.Toplevel):
    """Modal-style themed dialog for conversion failures, prior crashes, and user feedback."""

    def __init__(
        self,
        master: tk.Misc,
        report: BugReport,
        *,
        palette: ThemePalette,
        ui_font: str,
        mono_font: str,
        log_dir: Path,
        bug_report_url: str,
        max_attachment_bytes: int = MAX_ATTACHMENT_BYTES,
        is_crash: bool = False,
        is_feedback: bool = False,
        last_source: Path | None = None,
        last_output: Path | None = None,
        master_window_state: Callable[[], str],
        on_open_guide: Callable[[], Any],
        open_url: Callable[[str], Any],
        report_submitter: Callable[..., BugReportResult],
        enqueue: Callable[[tuple[str, Any]], None],
        ask_save: Callable[..., str],
        on_close: Callable[[], None],
        on_report_updated: Callable[[BugReport], None] | None = None,
        on_thread_started: Callable[[threading.Thread], None] | None = None,
        on_acknowledge_crash: Callable[[], None] | None = None,
        on_saved_xml: Callable[[Path], None] | None = None,
    ) -> None:
        super().__init__(master)
        self._report: BugReport = report
        self._palette: ThemePalette = palette
        self._ui_font = ui_font
        self._mono_font = mono_font
        self._log_dir = Path(log_dir)
        self._bug_report_url = (bug_report_url or "").strip()
        self._max_attachment_bytes = max_attachment_bytes
        self._is_crash = is_crash
        self._is_feedback = is_feedback
        self._last_source = last_source
        self._last_output = last_output
        self._extra_paths: list[Path] = [path for path in (last_source, last_output) if path is not None]
        self._master_window_state = master_window_state
        self._on_open_guide = on_open_guide
        self._open_url = open_url
        self._report_submitter = report_submitter
        self._enqueue = enqueue
        self._ask_save = ask_save
        self._on_close = on_close
        self._on_report_updated = on_report_updated
        self._on_thread_started = on_thread_started
        self._on_acknowledge_crash = on_acknowledge_crash
        self._on_saved_xml = on_saved_xml
        self._report_thread: threading.Thread | None = None

        # Typed widget handles exposed for App orchestration and automated tests.
        self.accent_bar: tk.Frame
        self.note_text: tk.Text
        self.preview_frame: tk.Frame
        self.preview_text: tk.Text
        self.send_btn: ttk.Button
        self.send_btn_tip: ToolTip
        self.save_xml_btn: ttk.Button | None = None
        self.save_zip_btn: ttk.Button
        self.copy_btn: ttk.Button
        self.close_btn: ttk.Button
        self.fallback_gh_btn: ttk.Button
        self.issue_link_btn: tk.Button
        self.status_var: tk.StringVar
        self.include_xml_var: tk.BooleanVar
        self.include_source_var: tk.BooleanVar
        self.include_source_card: tk.Frame | None = None
        self.include_source_box: tk.Canvas | None = None
        self.include_source_title_lbl: tk.Label | None = None
        self.include_source_detail_lbl: tk.Label | None = None
        self.include_source_badge_lbl: tk.Label | None = None
        self.include_source_enabled: bool = False
        self.known_issues_banner: tk.Frame | None = None
        self.known_issues_btn: ttk.Button | None = None

        self._ki_stripe: tk.Frame | None = None
        self._ki_inner: tk.Frame | None = None
        self._ki_lbl: tk.Label | None = None
        self._include_source_stripe: tk.Frame | None = None
        self._include_source_inner: tk.Frame | None = None
        self._include_source_text_col: tk.Frame | None = None
        self._include_source_title_row: tk.Frame | None = None
        self._candidate_source: Path | None = None

        master_state = self._master_window_state()
        self.withdraw()
        self.title(self._dialog_title())
        self.resizable(False, False)
        self.configure(bg=palette.card)
        self._apply_window_icon()

        self.accent_bar = tk.Frame(self, bg=palette.accent if is_feedback else palette.danger, height=4)
        self.accent_bar.pack(fill="x")

        body = ttk.Frame(self, style="Card.TFrame", padding=(20, 14, 20, 16))
        body.pack(fill="both", expand=True)

        self._build_header(body)
        if is_feedback:
            self._build_known_issues_banner(body)
        self._build_note_input(body)
        self._build_source_attachment_card(body)
        self._build_preview_section(body)

        has_staged_xml = report.staged_musicxml is not None and report.staged_musicxml.is_file()
        self.include_xml_var = tk.BooleanVar(self, value=False)
        if has_staged_xml:
            ttk.Checkbutton(
                body,
                text="Include generated score.musicxml when saving Diagnostic ZIP",
                variable=self.include_xml_var,
                style="Studio.TCheckbutton",
            ).pack(anchor="w", pady=(6, 0))

        self._build_status_row(body)
        self._build_button_row(body, has_staged_xml=has_staged_xml)
        self._bind_note_events()
        self.sync_feedback_state()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<Escape>", lambda _e: self._on_close())

        self._center_window()
        if master_state != "withdrawn":
            apply_windows_titlebar_theme(self, palette.is_dark)
            self.deiconify()
            self.lift()
            self.focus_force()
            if is_feedback:
                self.note_text.focus_set()

        log.info(
            "Displayed diagnostic error dialog (fp=%s, is_crash=%s, is_feedback=%s)",
            report.fingerprint,
            is_crash,
            is_feedback,
        )

    def _dialog_title(self) -> str:
        if self._is_feedback:
            return "Send Feedback / Report a Bug — PDF to MuseScore"
        if self._is_crash:
            return "Previous Session Crash — PDF to MuseScore"
        return "Conversion Failed — PDF to MuseScore"

    def _apply_window_icon(self) -> None:
        try:
            ico_path = get_assets_dir() / "icon.ico"
            if ico_path.is_file():
                self.iconbitmap(default=str(ico_path))
        except Exception as exc:
            log.debug("Could not apply error dialog icon: %s", exc)

    def _build_header(self, body: ttk.Frame) -> None:
        hdr = ttk.Frame(body, style="Card.TFrame")
        hdr.pack(fill="x")
        if self._is_feedback:
            heading_text = "💬  Send Feedback or Report an Issue"
        elif self._is_crash:
            heading_text = "⚠  Previous session closed unexpectedly"
        else:
            heading_text = "✕  Conversion failed"
        ttk.Label(hdr, text=heading_text, style="CardTitle.TLabel").pack(side="left")
        meta_text = f"{self._report.mode}  ·  {self._report.stage or 'Conversion'}"
        ttk.Label(hdr, text=meta_text, style="Hint.TLabel").pack(side="right", padx=(16, 0))

        ttk.Label(
            body,
            text=self._report.user_message or "Something went wrong.",
            style="Card.TLabel",
            wraplength=600,
            justify="left",
        ).pack(anchor="w", pady=(8, 2))

        if self._report.musescore_error:
            ttk.Label(
                body,
                text=f"MuseScore 4 error: {self._report.musescore_error}",
                style="ErrorHint.TLabel",
                wraplength=600,
                justify="left",
            ).pack(anchor="w", pady=(2, 2))

        privacy_msg = (
            "Privacy: personal paths and filenames are automatically redacted; your file is never "
            "posted publicly and is only shared privately if you opt in below."
        )
        ttk.Label(body, text=privacy_msg, style="Hint.TLabel", wraplength=600).pack(anchor="w", pady=(2, 8))

    def _build_known_issues_banner(self, body: ttk.Frame) -> None:
        banner = tk.Frame(body, highlightthickness=1)
        banner.pack(fill="x", pady=(0, 8))
        stripe = tk.Frame(banner, width=4)
        stripe.pack(side="left", fill="y")
        inner = tk.Frame(banner)
        inner.pack(side="left", fill="both", expand=True, padx=10, pady=8)

        btn = ttk.Button(
            inner,
            text="View Known Issues",
            style="Secondary.TButton",
            command=self._on_open_guide,
        )
        btn.pack(side="right", padx=(10, 0))

        lbl = tk.Label(
            inner,
            text=(
                "✦  Before sending, click View Known Issues — Full Score (Conductor) mode is still experimental, "
                "and missed repeats, D.C./Coda, 8va, hairpins, fermatas, small-print cue notes, and 1-line drums "
                "are already documented or fixed for a coming update."
            ),
            font=(self._ui_font, 9, "bold"),
            anchor="w",
            justify="left",
            wraplength=410,
        )
        lbl.pack(side="left", fill="x", expand=True)

        self.known_issues_banner = banner
        self.known_issues_btn = btn
        self._ki_stripe = stripe
        self._ki_inner = inner
        self._ki_lbl = lbl
        self._style_known_issues_banner(self._palette)

    def _style_known_issues_banner(self, pal: ThemePalette) -> None:
        if self.known_issues_banner is None or not self.known_issues_banner.winfo_exists():
            return
        self.known_issues_banner.configure(
            bg=pal.warn_bg,
            highlightbackground=pal.warn_border,
            highlightcolor=pal.warn_border,
        )
        if self._ki_stripe is not None and self._ki_stripe.winfo_exists():
            self._ki_stripe.configure(bg=pal.warn_text)
        if self._ki_inner is not None and self._ki_inner.winfo_exists():
            self._ki_inner.configure(bg=pal.warn_bg)
        if self._ki_lbl is not None and self._ki_lbl.winfo_exists():
            self._ki_lbl.configure(bg=pal.warn_bg, fg=pal.warn_text)

    def _build_note_input(self, body: ttk.Frame) -> None:
        note_prompt = (
            "Describe the issue, tricky scan, or feature idea (required):"
            if self._is_feedback
            else "Optional note (what were you converting or trying to do?):"
        )
        ttk.Label(body, text=note_prompt, style="Muted.TLabel").pack(anchor="w", pady=(0, 3))

        p = self._palette
        self.note_text = tk.Text(
            body,
            height=3,
            width=72,
            wrap="word",
            font=(self._ui_font, 9),
            background=p.input_bg,
            foreground=p.text,
            insertbackground=p.text,
            relief="flat",
            borderwidth=0,
            highlightbackground=p.input_border,
            highlightcolor=p.accent,
            highlightthickness=1,
            padx=6,
            pady=4,
        )
        if self._report.user_note:
            self.note_text.insert("1.0", self._report.user_note)
        self.note_text.pack(fill="x", pady=(0, 8))

    def _build_source_attachment_card(self, body: ttk.Frame) -> None:
        report = self._report
        candidate_source = (
            report.source_path
            if (
                report.error_type not in NO_SOURCE_ATTACHMENT_ERROR_TYPES
                and report.source_path is not None
                and report.source_path.is_file()
                and is_supported_input(report.source_path)
            )
            else None
        )
        self._candidate_source = candidate_source
        self.include_source_var = tk.BooleanVar(self, value=False)
        self.include_source_enabled = False

        if candidate_source is None or not self._bug_report_url:
            return
        try:
            src_size = candidate_source.stat().st_size
        except OSError:
            src_size = -1
        if src_size <= 0:
            return

        enabled = src_size <= self._max_attachment_bytes
        self.include_source_enabled = enabled
        hand = "hand2" if enabled else ""

        card = tk.Frame(body, highlightthickness=1, takefocus=1 if enabled else 0, cursor=hand)
        card.pack(fill="x", pady=(0, 8))
        stripe = tk.Frame(card, width=4, cursor=hand)
        stripe.pack(side="left", fill="y")
        inner = tk.Frame(card, cursor=hand)
        inner.pack(side="left", fill="both", expand=True, padx=12, pady=10)

        box = tk.Canvas(inner, width=22, height=22, highlightthickness=0, bd=0, cursor=hand)
        box.pack(side="left", anchor="n", padx=(0, 10), pady=(2, 0))

        text_col = tk.Frame(inner, cursor=hand)
        text_col.pack(side="left", fill="both", expand=True)
        title_row = tk.Frame(text_col, cursor=hand)
        title_row.pack(fill="x")

        title_msg = (
            "Help us fix this much faster — attach your file privately"
            if enabled
            else "Source file exceeds private attachment limit"
        )
        detail_msg = (
            f"📎 {candidate_source.name} ({format_byte_size(src_size)}) · "
            f"Private to maintainers · Auto-deleted after {ATTACHMENT_RETENTION_DAYS} days"
            if enabled
            else (
                f"{candidate_source.name} ({format_byte_size(src_size)} > "
                f"{format_byte_size(self._max_attachment_bytes)} limit)"
            )
        )

        badge_lbl = tk.Label(
            title_row,
            text="",
            font=(self._ui_font, 8, "bold"),
            padx=8,
            pady=2,
            cursor=hand,
        )
        badge_lbl.pack(side="right", padx=(10, 0))

        title_lbl = tk.Label(
            title_row,
            text=title_msg,
            font=(self._ui_font, 10, "bold"),
            anchor="w",
            justify="left",
            cursor=hand,
        )
        title_lbl.pack(side="left", fill="x", expand=True, anchor="w")

        detail_lbl = tk.Label(
            text_col,
            text=detail_msg,
            font=(self._ui_font, 9),
            anchor="w",
            justify="left",
            wraplength=540,
            cursor=hand,
        )
        detail_lbl.pack(anchor="w", pady=(3, 0))

        self.include_source_card = card
        self._include_source_stripe = stripe
        self._include_source_inner = inner
        self.include_source_box = box
        self._include_source_text_col = text_col
        self._include_source_title_row = title_row
        self.include_source_title_lbl = title_lbl
        self.include_source_detail_lbl = detail_lbl
        self.include_source_badge_lbl = badge_lbl

        self._style_attach_card(self._palette)
        self.include_source_var.trace_add("write", lambda *_a: self._style_attach_card(self._palette))
        if enabled:
            for widget in (
                card,
                stripe,
                inner,
                box,
                text_col,
                title_row,
                title_lbl,
                badge_lbl,
                detail_lbl,
            ):
                widget.bind("<Button-1>", self.toggle_source_attachment, add="+")
            card.bind("<Key-space>", self.toggle_source_attachment, add="+")
            card.bind("<Return>", self.toggle_source_attachment, add="+")

    def _style_attach_card(self, pal: ThemePalette) -> None:
        card = self.include_source_card
        if card is None or not card.winfo_exists():
            return
        if not self.include_source_enabled:
            card_bg = pal.card_alt
            card_border = pal.border_strong
            stripe_bg = pal.border_strong
            title_fg = pal.text_muted
            detail_fg = pal.text_subtle
            badge_text = "Too large"
            badge_bg = pal.pill_bg
            badge_fg = pal.pill_text
            box_fill = pal.card
            box_outline = pal.border_strong
        elif self.include_source_var.get():
            card_bg = pal.success_bg
            card_border = _ATTACHED_EMERALD
            stripe_bg = _ATTACHED_EMERALD
            title_fg = pal.success_text
            detail_fg = pal.success_text
            badge_text = "✓ Attached"
            badge_bg = _ATTACHED_EMERALD
            badge_fg = "#FFFFFF"
            box_fill = _ATTACHED_EMERALD
            box_outline = _ATTACHED_EMERALD
        else:
            card_bg = pal.accent_soft
            card_border = pal.accent
            stripe_bg = pal.accent
            title_fg = pal.text
            detail_fg = pal.text_muted
            badge_text = "Recommended"
            badge_bg = pal.accent
            badge_fg = pal.accent_text
            box_fill = pal.input_bg
            box_outline = pal.accent

        card.configure(bg=card_bg, highlightbackground=card_border, highlightcolor=card_border)
        if self._include_source_stripe is not None and self._include_source_stripe.winfo_exists():
            self._include_source_stripe.configure(bg=stripe_bg)
        for frame in (self._include_source_inner, self._include_source_text_col, self._include_source_title_row):
            if frame is not None and frame.winfo_exists():
                frame.configure(bg=card_bg)
        if self.include_source_title_lbl is not None and self.include_source_title_lbl.winfo_exists():
            self.include_source_title_lbl.configure(bg=card_bg, fg=title_fg)
        if self.include_source_detail_lbl is not None and self.include_source_detail_lbl.winfo_exists():
            self.include_source_detail_lbl.configure(bg=card_bg, fg=detail_fg)
        if self.include_source_badge_lbl is not None and self.include_source_badge_lbl.winfo_exists():
            self.include_source_badge_lbl.configure(text=badge_text, bg=badge_bg, fg=badge_fg)
        if self.include_source_box is not None and self.include_source_box.winfo_exists():
            self.include_source_box.configure(bg=card_bg)
            self.include_source_box.delete("all")
            self.include_source_box.create_rectangle(2, 2, 20, 20, fill=box_fill, outline=box_outline, width=2)
            if self.include_source_enabled and self.include_source_var.get():
                self.include_source_box.create_line(  # type: ignore[call-overload]
                    6,
                    11,
                    10,
                    15,
                    16,
                    7,
                    fill="#FFFFFF",
                    width=2.5,
                    capstyle="round",
                    joinstyle="round",
                )

    def _build_preview_section(self, body: ttk.Frame) -> None:
        p = self._palette
        ttk.Label(body, text="Sanitized report preview:", style="Muted.TLabel").pack(anchor="w", pady=(0, 3))
        self.preview_frame = tk.Frame(
            body,
            background=p.log_bg,
            highlightbackground=p.border_strong,
            highlightthickness=1,
        )
        self.preview_frame.pack(fill="both", expand=True)

        preview_scroll = ttk.Scrollbar(self.preview_frame, orient="vertical", style="Studio.Vertical.TScrollbar")
        preview_scroll.pack(side="right", fill="y")

        self.preview_text = tk.Text(
            self.preview_frame,
            height=8 if self.include_source_card is not None else 11,
            width=72,
            wrap="word",
            font=(self._mono_font, 8),
            background=p.log_bg,
            foreground=p.log_fg,
            insertbackground=p.log_fg,
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            padx=8,
            pady=6,
            yscrollcommand=preview_scroll.set,
        )
        self.preview_text.pack(side="left", fill="both", expand=True)
        preview_scroll.configure(command=self.preview_text.yview)
        self._update_preview_text()

    def _build_status_row(self, body: ttk.Frame) -> None:
        p = self._palette
        self.status_var = tk.StringVar(self, value="")
        status_row = ttk.Frame(body, style="Card.TFrame")
        status_row.pack(fill="x", pady=(8, 6))
        ttk.Label(status_row, textvariable=self.status_var, style="Muted.TLabel", wraplength=440).pack(side="left")

        self.issue_link_btn = tk.Button(
            status_row,
            text="",
            background=p.card,
            foreground=p.accent,
            activebackground=p.card,
            activeforeground=p.accent_hover,
            font=(self._ui_font, 8, "underline"),
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            cursor="hand2",
            padx=0,
            pady=0,
        )
        self.fallback_gh_btn = ttk.Button(
            status_row,
            text="Open on GitHub",
            style="Secondary.TButton",
            command=self._open_github_fallback,
        )

    def _build_button_row(self, body: ttk.Frame, *, has_staged_xml: bool) -> None:
        btn_row = ttk.Frame(body, style="Card.TFrame")
        btn_row.pack(fill="x")
        self.send_btn = ttk.Button(
            btn_row,
            text="Send Feedback" if self._is_feedback else "Send Bug Report",
            style="Primary.TButton",
            command=self._on_send,
        )
        self.send_btn.pack(side="left", padx=(0, 8))
        self.send_btn_tip = ToolTip(self.send_btn, "", delay_ms=250, palette=self._palette)

        if has_staged_xml:
            self.save_xml_btn = ttk.Button(
                btn_row,
                text="Save MusicXML anyway",
                style="Success.TButton",
                command=self._on_save_xml,
            )
            self.save_xml_btn.pack(side="left", padx=(0, 8))

        self.save_zip_btn = ttk.Button(
            btn_row,
            text="Save Diagnostic ZIP",
            style="Secondary.TButton",
            command=self._on_save_zip,
        )
        self.save_zip_btn.pack(side="left", padx=(0, 8))

        self.copy_btn = ttk.Button(
            btn_row,
            text="Copy Report",
            style="Secondary.TButton",
            command=self._on_copy,
        )
        self.copy_btn.pack(side="left", padx=(0, 8))

        self.close_btn = ttk.Button(
            btn_row,
            text="Close",
            style="Secondary.TButton",
            command=self._on_close,
        )
        self.close_btn.pack(side="right")

    def _bind_note_events(self) -> None:
        self.note_text.edit_modified(False)
        self.note_text.bind("<<Modified>>", self._on_text_modified, add="+")
        self.note_text.bind("<KeyRelease>", self.refresh_preview, add="+")
        self.note_text.bind("<<Paste>>", lambda _e: self.after_idle(self.refresh_preview), add="+")
        self.note_text.bind("<<Cut>>", lambda _e: self.after_idle(self.refresh_preview), add="+")

    def _center_window(self) -> None:
        self.update_idletasks()
        width = max(560, self.winfo_reqwidth())
        height = self.winfo_reqheight()
        screen_w = max(width, self.winfo_screenwidth())
        screen_h = max(height, self.winfo_screenheight())
        pos_x = max(0, (screen_w - width) // 2)
        pos_y = max(0, (screen_h - height) // 3)
        self.geometry(f"{width}x{height}+{pos_x}+{pos_y}")

    def _current_report(self) -> BugReport:
        updated = self._report.with_user_note(
            self.note_text.get("1.0", "end-1c"),
            extra_paths=self._extra_paths,
        )
        self._report = updated
        if self._on_report_updated is not None:
            self._on_report_updated(updated)
        return updated

    def _update_preview_text(self) -> None:
        current = self._current_report()
        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("1.0", current.to_markdown())
        self.preview_text.configure(state="disabled")

    def toggle_source_attachment(self, _event: tk.Event[Any] | None = None) -> None:
        """Toggle optional private source-file attachment when allowed by size limits."""
        if not self.include_source_enabled:
            return
        self.include_source_var.set(not bool(self.include_source_var.get()))

    def sync_feedback_state(self) -> None:
        """Enable or disable feedback submission based on minimum note length."""
        if not self._is_feedback:
            return
        if str(self.send_btn.cget("text")) == "✓ Sent" or (
            self._report_thread is not None and self._report_thread.is_alive()
        ):
            self.send_btn_tip.text = ""
            self.send_btn_tip.hide()
            return
        note_len = len(self.note_text.get("1.0", "end-1c").strip())
        current_status = self.status_var.get()
        if note_len < MIN_FEEDBACK_NOTE_CHARS:
            self.send_btn.configure(state="disabled")
            self.send_btn_tip.text = _SEND_DISABLED_TIP
            if not current_status or current_status == _FEEDBACK_HINT_MSG:
                self.status_var.set(_FEEDBACK_HINT_MSG)
        else:
            self.send_btn.configure(state="normal")
            self.send_btn_tip.text = ""
            self.send_btn_tip.hide()
            if current_status == _FEEDBACK_HINT_MSG:
                self.status_var.set("")

    def refresh_preview(self, _event: tk.Event[Any] | None = None) -> None:
        """Refresh the redacted report preview and feedback submit availability."""
        self._update_preview_text()
        self.sync_feedback_state()

    def _on_text_modified(self, _event: tk.Event[Any] | None = None) -> None:
        if self.note_text.edit_modified():
            self.note_text.edit_modified(False)
            self.refresh_preview()

    def _open_github_fallback(self) -> None:
        final_rep = self._current_report()
        gh_url = build_github_issue_url(final_rep)
        self._open_url(gh_url)
        self.status_var.set("Opened pre-filled GitHub Issue in your browser.")
        if self._is_crash and self._on_acknowledge_crash is not None:
            self._on_acknowledge_crash()

    def _on_send(self) -> None:
        if self._is_feedback:
            note_len = len(self.note_text.get("1.0", "end-1c").strip())
            if note_len < MIN_FEEDBACK_NOTE_CHARS:
                self.send_btn.configure(state="disabled")
                self.send_btn_tip.text = _SEND_DISABLED_TIP
                self.status_var.set(_FEEDBACK_HINT_MSG)
                return
        final_rep = self._current_report()
        worker_url = self._bug_report_url
        if not worker_url:
            self._open_github_fallback()
            return
        candidate_source = self._candidate_source
        selected_attachment = (
            candidate_source
            if (self.include_source_var.get() and candidate_source is not None and candidate_source.is_file())
            else None
        )
        self.send_btn_tip.text = ""
        self.send_btn_tip.hide()
        self.send_btn.configure(state="disabled")
        if self.fallback_gh_btn.winfo_manager():
            self.fallback_gh_btn.pack_forget()
        if selected_attachment is not None:
            self.status_var.set(
                "Sending feedback & private attachment..."
                if self._is_feedback
                else "Sending bug report & private attachment..."
            )
        else:
            self.status_var.set("Sending feedback..." if self._is_feedback else "Sending bug report...")

        submitter = self._report_submitter
        enqueue = self._enqueue

        def _submit_work() -> None:
            try:
                if selected_attachment is not None:
                    res = submitter(final_rep, worker_url, attachment_path=selected_attachment)
                else:
                    res = submitter(final_rep, worker_url)
                enqueue(("bug_report_sent", res))
            except Exception as exc:
                log.error("Failed to submit bug report: %s", exc)
                enqueue(("bug_report_error", str(exc)))

        thread = threading.Thread(target=_submit_work, daemon=True, name="bug-report")
        self._report_thread = thread
        if self._on_thread_started is not None:
            self._on_thread_started(thread)
        thread.start()

    def _on_save_xml(self) -> None:
        xml_src = self._report.staged_musicxml
        if xml_src is None or not xml_src.is_file():
            return
        stem = (
            self._last_output.stem
            if self._last_output is not None
            else (self._last_source.stem if self._last_source is not None else "score")
        )
        dst = self._ask_save(
            title="Save MusicXML",
            initialfile=f"{stem}.musicxml",
            defaultextension=".musicxml",
            filetypes=[_XML_FILE_TYPE],
        )
        if not dst:
            return
        dst_path = Path(dst)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(xml_src, dst_path)
        if self._on_saved_xml is not None:
            self._on_saved_xml(dst_path)
        self.status_var.set(f"✓ Saved {dst_path.name}")
        log.info("Saved staged MusicXML after export failure: %s", dst_path)

    def _on_save_zip(self) -> None:
        final_rep = self._current_report()
        dst = self._ask_save(
            title="Save Diagnostic ZIP",
            initialfile=f"pdf2musescore-diagnostics-{final_rep.fingerprint[:8]}.zip",
            defaultextension=".zip",
            filetypes=[("ZIP archive", "*.zip")],
        )
        if not dst:
            return
        try:
            out_zip = create_diagnostic_zip(
                Path(dst),
                final_rep,
                log_dir=self._log_dir,
                include_musicxml=bool(self.include_xml_var.get()),
                extra_paths=self._extra_paths,
            )
            self.status_var.set(f"✓ Saved {out_zip.name}")
        except Exception as exc:
            self.status_var.set(f"Could not save ZIP: {exc}")

    def _on_copy(self) -> None:
        final_rep = self._current_report()
        md = final_rep.to_markdown()
        try:
            self.clipboard_clear()
            self.clipboard_append(md)
            self.update_idletasks()
        except Exception as exc:
            log.debug("Clipboard copy failed: %s", exc)
        self.status_var.set("✓ Copied report to clipboard")

    def show_sent_result(self, result: BugReportResult) -> None:
        """Display the created or deduplicated issue link after successful submission."""
        if not self.winfo_exists():
            return
        label_num = f" #{result.issue_number}" if result.issue_number else ""
        attach_suffix = " (with private attachment)" if result.attachment_uploaded else ""
        self.status_var.set(
            f"✓ Added +1 to Issue{label_num}{attach_suffix}:"
            if result.duplicate
            else f"✓ Opened Issue{label_num}{attach_suffix}:"
        )
        self.send_btn.configure(text="✓ Sent", state="disabled")
        issue_url = result.issue_url
        self.issue_link_btn.configure(
            text=issue_url,
            command=lambda: self._open_url(issue_url),
        )
        if not self.issue_link_btn.winfo_manager():
            self.issue_link_btn.pack(side="left", padx=(6, 0))

    def show_send_error(self, error_message: str) -> None:
        """Display submission failure details and expose the GitHub browser fallback."""
        if not self.winfo_exists():
            return
        self.status_var.set(f"Could not send automatically ({error_message}).")
        if self._is_feedback:
            self.sync_feedback_state()
        else:
            self.send_btn.configure(state="normal")
        if not self.fallback_gh_btn.winfo_manager():
            self.fallback_gh_btn.pack(side="right")

    def focus_note(self) -> None:
        """Bring an existing dialog to the foreground and focus its note box."""
        if self._master_window_state() == "withdrawn":
            return
        try:
            self.deiconify()
            self.lift()
            self.focus_force()
            if self.note_text.winfo_exists():
                self.note_text.focus_set()
        except Exception as exc:
            log.debug("Could not focus feedback note widget: %s", exc)

    def hide_tooltip(self) -> None:
        """Hide the Send button tooltip if currently visible."""
        try:
            self.send_btn_tip.hide()
        except Exception as exc:
            log.debug("Could not hide send button tooltip: %s", exc)

    def apply_theme(self, palette: ThemePalette) -> None:
        """Recolor all dialog widgets and update the Windows titlebar theme."""
        self._palette = palette
        if not self.winfo_exists():
            return
        try:
            self.configure(bg=palette.card)
            if self.accent_bar.winfo_exists():
                self.accent_bar.configure(bg=palette.accent if self._is_feedback else palette.danger)
            if self.note_text.winfo_exists():
                self.note_text.configure(
                    background=palette.input_bg,
                    foreground=palette.text,
                    insertbackground=palette.text,
                    highlightbackground=palette.input_border,
                    highlightcolor=palette.accent,
                )
            if self.preview_frame.winfo_exists():
                self.preview_frame.configure(
                    background=palette.log_bg,
                    highlightbackground=palette.border_strong,
                )
            if self.preview_text.winfo_exists():
                self.preview_text.configure(
                    background=palette.log_bg,
                    foreground=palette.log_fg,
                    insertbackground=palette.log_fg,
                )
            if self.issue_link_btn.winfo_exists():
                self.issue_link_btn.configure(
                    background=palette.card,
                    foreground=palette.accent,
                    activebackground=palette.card,
                    activeforeground=palette.accent_hover,
                )
            self._style_attach_card(palette)
            self._style_known_issues_banner(palette)
            self.send_btn_tip.set_palette(palette)
            if self._master_window_state() != "withdrawn":
                apply_windows_titlebar_theme(self, palette.is_dark)
        except Exception as exc:
            log.debug("Could not refresh error dialog theme: %s", exc)
