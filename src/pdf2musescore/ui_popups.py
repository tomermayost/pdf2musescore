"""Themed single-score and batch completion notification popups."""

from __future__ import annotations

import logging
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import ttk
from typing import TYPE_CHECKING

from .ui_theme import ThemePalette, apply_windows_titlebar_theme, get_assets_dir

if TYPE_CHECKING:
    from .pipeline import BatchResult

log = logging.getLogger(__name__)


def _apply_popup_icon(window: tk.Toplevel) -> None:
    try:
        ico_path = get_assets_dir() / "icon.ico"
        if ico_path.is_file():
            window.iconbitmap(default=str(ico_path))
    except Exception as exc:
        log.debug("Could not apply completion popup icon: %s", exc)


def _center_and_present_popup(
    window: tk.Toplevel,
    *,
    min_width: int,
    master_state: str,
    is_dark: bool,
) -> None:
    window.update_idletasks()
    width = max(min_width, window.winfo_reqwidth())
    height = window.winfo_reqheight()
    screen_w = max(width, window.winfo_screenwidth())
    screen_h = max(height, window.winfo_screenheight())
    pos_x = max(0, (screen_w - width) // 2)
    pos_y = max(0, (screen_h - height) // 3)
    window.geometry(f"{width}x{height}+{pos_x}+{pos_y}")

    try:
        window.attributes("-topmost", True)
    except Exception as exc:
        log.debug("Could not set topmost attribute on completion popup: %s", exc)

    if master_state != "withdrawn":
        apply_windows_titlebar_theme(window, is_dark)
        window.deiconify()
        window.lift()
        window.focus_force()


class CompletionPopup(tk.Toplevel):
    """On-top themed popup shown when a single score conversion finishes."""

    def __init__(
        self,
        master: tk.Misc,
        out_path: Path,
        *,
        palette: ThemePalette,
        open_label: str,
        elapsed_text: str = "",
        master_window_state: Callable[[], str],
        on_open: Callable[[], None],
        on_reveal: Callable[[], None],
        on_close: Callable[[], None],
    ) -> None:
        super().__init__(master)
        self._master_window_state = master_window_state
        self._on_open = on_open
        self._on_reveal = on_reveal
        self._on_close = on_close

        master_state = self._master_window_state()
        self.withdraw()
        self.title("Conversion Complete — PDF to MuseScore")
        self.resizable(False, False)
        self.configure(bg=palette.card)
        _apply_popup_icon(self)

        self.accent_bar: tk.Frame = tk.Frame(self, bg=palette.success_border, height=4)
        self.accent_bar.pack(fill="x")

        body = ttk.Frame(self, style="Card.TFrame", padding=(20, 14, 20, 16))
        body.pack(fill="both", expand=True)

        hdr = ttk.Frame(body, style="Card.TFrame")
        hdr.pack(fill="x")
        ttk.Label(hdr, text="✓  Conversion complete", style="CardTitle.TLabel").pack(side="left")
        if elapsed_text:
            ttk.Label(hdr, text=f"Completed in {elapsed_text}", style="Hint.TLabel").pack(
                side="right", padx=(16, 0)
            )

        ttk.Label(body, text=out_path.name, style="CardTitle.TLabel").pack(anchor="w", pady=(10, 2))
        ttk.Label(
            body,
            text=str(out_path.parent),
            style="Hint.TLabel",
            wraplength=380,
        ).pack(anchor="w", pady=(0, 14))

        btn_row = ttk.Frame(body, style="Card.TFrame")
        btn_row.pack(fill="x")
        self.open_btn: ttk.Button = ttk.Button(
            btn_row,
            text=open_label,
            style="Primary.TButton",
            command=self._on_open,
        )
        self.open_btn.pack(side="left", padx=(0, 8))
        self.reveal_btn: ttk.Button = ttk.Button(
            btn_row,
            text="Show in Folder",
            style="Secondary.TButton",
            command=self._on_reveal,
        )
        self.reveal_btn.pack(side="left", padx=(0, 8))
        self.close_btn: ttk.Button = ttk.Button(
            btn_row,
            text="Close",
            style="Secondary.TButton",
            command=self._on_close,
        )
        self.close_btn.pack(side="right")

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<Escape>", lambda _e: self._on_close())
        self.bind("<Return>", lambda _e: self._on_open())

        _center_and_present_popup(
            self,
            min_width=360,
            master_state=master_state,
            is_dark=palette.is_dark,
        )
        log.info("Displayed completion popup for %s", out_path.name)

    def apply_theme(self, palette: ThemePalette) -> None:
        """Recolor popup background, accent stripe, and Windows titlebar."""
        if not self.winfo_exists():
            return
        try:
            self.configure(bg=palette.card)
            if self.accent_bar.winfo_exists():
                self.accent_bar.configure(bg=palette.success_border)
            if self._master_window_state() != "withdrawn":
                apply_windows_titlebar_theme(self, palette.is_dark)
        except Exception as exc:
            log.debug("Could not refresh completion popup theme: %s", exc)


class BatchCompletionPopup(tk.Toplevel):
    """On-top themed summary popup shown after separate-files batch conversions."""

    def __init__(
        self,
        master: tk.Misc,
        result: BatchResult,
        *,
        palette: ThemePalette,
        elapsed_text: str = "",
        master_window_state: Callable[[], str],
        on_open_folder: Callable[[], None],
        on_close: Callable[[], None],
        on_report_failure: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(master)
        self._master_window_state = master_window_state
        self._on_open_folder = on_open_folder
        self._on_close = on_close
        self._on_report_failure = on_report_failure

        has_fail = bool(result.failed)
        self._has_warn_accent = has_fail or bool(result.cancelled)
        accent_color = palette.warn_border if self._has_warn_accent else palette.success_border

        master_state = self._master_window_state()
        self.withdraw()
        self.title("Batch Conversion Complete — PDF to MuseScore")
        self.resizable(False, False)
        self.configure(bg=palette.card)
        _apply_popup_icon(self)

        self.accent_bar: tk.Frame = tk.Frame(self, bg=accent_color, height=4)
        self.accent_bar.pack(fill="x")

        body = ttk.Frame(self, style="Card.TFrame", padding=(20, 14, 20, 16))
        body.pack(fill="both", expand=True)

        hdr = ttk.Frame(body, style="Card.TFrame")
        hdr.pack(fill="x")
        if result.cancelled:
            heading = "Batch cancelled"
        elif has_fail:
            heading = "⚠  Batch finished with some errors"
        else:
            heading = "✓  Batch conversion complete"
        ttk.Label(hdr, text=heading, style="CardTitle.TLabel").pack(side="left")
        if elapsed_text:
            ttk.Label(hdr, text=f"Completed in {elapsed_text}", style="Hint.TLabel").pack(
                side="right", padx=(16, 0)
            )

        summary_line = f"{len(result.succeeded)} of {result.total} part(s) converted"
        if has_fail:
            summary_line += f" · {len(result.failed)} failed"
        if result.cancelled_items:
            summary_line += f" · {len(result.cancelled_items)} cancelled"
        ttk.Label(body, text=summary_line, style="CardTitle.TLabel").pack(anchor="w", pady=(10, 2))
        if result.output_dir is not None:
            ttk.Label(
                body,
                text=f"Saved to: {result.output_dir}",
                style="Hint.TLabel",
                wraplength=420,
            ).pack(anchor="w", pady=(0, 8))

        if has_fail:
            lines = []
            for item in result.failed[:4]:
                reason = item.error.user_message if item.error else "Conversion failed"
                lines.append(f"• {item.source.name}: {reason}")
            if len(result.failed) > 4:
                lines.append(f"• ...and {len(result.failed) - 4} more (see Activity Log)")
            ttk.Label(
                body,
                text="\n".join(lines),
                style="ErrorHint.TLabel",
                wraplength=420,
                justify="left",
            ).pack(anchor="w", pady=(0, 10))

        btn_row = ttk.Frame(body, style="Card.TFrame")
        btn_row.pack(fill="x", pady=(4, 0))
        self.open_folder_btn: ttk.Button = ttk.Button(
            btn_row,
            text="Open Output Folder",
            style="Primary.TButton",
            command=self._on_open_folder,
        )
        self.open_folder_btn.pack(side="left", padx=(0, 8))

        self.report_btn: ttk.Button | None = None
        if has_fail and self._on_report_failure is not None:
            self.report_btn = ttk.Button(
                btn_row,
                text="Report Failure",
                style="Secondary.TButton",
                command=self._on_report_failure,
            )
            self.report_btn.pack(side="left", padx=(0, 8))

        self.close_btn: ttk.Button = ttk.Button(
            btn_row,
            text="Close",
            style="Secondary.TButton",
            command=self._on_close,
        )
        self.close_btn.pack(side="right")

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<Escape>", lambda _e: self._on_close())
        self.bind("<Return>", lambda _e: self._on_open_folder())

        _center_and_present_popup(
            self,
            min_width=390,
            master_state=master_state,
            is_dark=palette.is_dark,
        )
        log.info(
            "Displayed batch completion popup (%d/%d succeeded, %d failed)",
            len(result.succeeded),
            result.total,
            len(result.failed),
        )

    def apply_theme(self, palette: ThemePalette) -> None:
        """Recolor popup background, accent stripe, and Windows titlebar."""
        if not self.winfo_exists():
            return
        try:
            self.configure(bg=palette.card)
            if self.accent_bar.winfo_exists():
                accent_color = palette.warn_border if self._has_warn_accent else palette.success_border
                self.accent_bar.configure(bg=accent_color)
            if self._master_window_state() != "withdrawn":
                apply_windows_titlebar_theme(self, palette.is_dark)
        except Exception as exc:
            log.debug("Could not refresh batch completion popup theme: %s", exc)
