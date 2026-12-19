"""Studio visual theme palettes, Windows DPI/titlebar polish, and pure UI helpers."""

from __future__ import annotations

import ctypes
import logging
import sys
import tkinter as tk
from collections.abc import Sequence
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from tkinter import ttk

from .engines.homr_engine import parse_page_spec

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ThemePalette:
    name: str
    bg: str
    card: str
    card_alt: str
    border: str
    border_strong: str
    text: str
    text_muted: str
    text_subtle: str
    accent: str
    accent_hover: str
    accent_soft: str
    accent_text: str
    success_bg: str
    success_border: str
    success_text: str
    danger: str
    danger_soft: str
    warn_bg: str
    warn_text: str
    warn_border: str
    input_bg: str
    input_border: str
    pill_bg: str
    pill_text: str
    preview_bg: str
    log_bg: str
    log_fg: str
    log_debug: str
    log_warn: str
    log_err: str
    tooltip_bg: str
    tooltip_fg: str
    tooltip_muted: str
    is_dark: bool

    @property
    def disabled_fg(self) -> str:
        """Muted foreground used for disabled preset/mode buttons and captions."""
        return "#64748B" if self.is_dark else self.text_subtle


THEMES: dict[str, ThemePalette] = {
    "light": ThemePalette(
        name="light",
        bg="#E8E4DC",
        card="#F3F0EA",
        card_alt="#ECE8E0",
        border="#D6D0C4",
        border_strong="#B8B0A0",
        text="#1E1C1A",
        text_muted="#4F4A42",
        text_subtle="#666057",
        accent="#2457C5",
        accent_hover="#1C46A3",
        accent_soft="#DCE5F2",
        accent_text="#FAF8F4",
        success_bg="#DDECE2",
        success_border="#8FC5A5",
        success_text="#115E3B",
        danger="#B91C1C",
        danger_soft="#F2DFDF",
        warn_bg="#F1E5C8",
        warn_text="#8A4B08",
        warn_border="#D4B475",
        input_bg="#F8F6F1",
        input_border="#B8B0A0",
        pill_bg="#DFD9CE",
        pill_text="#2F2B26",
        preview_bg="#DDD8CE",
        log_bg="#0F172A",
        log_fg="#E2E8F0",
        log_debug="#94A3B8",
        log_warn="#FBBF24",
        log_err="#F87171",
        tooltip_bg="#1E293B",
        tooltip_fg="#F8FAFC",
        tooltip_muted="#CBD5E1",
        is_dark=False,
    ),
    "dark": ThemePalette(
        name="dark",
        bg="#162032",
        card="#1F2B3E",
        card_alt="#192335",
        border="#364760",
        border_strong="#4E6380",
        text="#F8FAFC",
        text_muted="#CBD5E1",
        text_subtle="#94A3B8",
        accent="#3B82F6",
        accent_hover="#2563EB",
        accent_soft="#1E3A5F",
        accent_text="#FFFFFF",
        success_bg="#064E3B",
        success_border="#059669",
        success_text="#D1FAE5",
        danger="#F87171",
        danger_soft="#451A1A",
        warn_bg="#451A03",
        warn_text="#FCD34D",
        warn_border="#92400E",
        input_bg="#111A2B",
        input_border="#4E6380",
        pill_bg="#334155",
        pill_text="#E2E8F0",
        preview_bg="#111A2B",
        log_bg="#060A12",
        log_fg="#E2E8F0",
        log_debug="#94A3B8",
        log_warn="#FBBF24",
        log_err="#F87171",
        tooltip_bg="#020617",
        tooltip_fg="#F8FAFC",
        tooltip_muted="#94A3B8",
        is_dark=True,
    ),
}

_INTERVAL_NAMES: dict[int, str] = {
    1: "m2",
    2: "M2",
    3: "m3",
    4: "M3",
    5: "P4",
    6: "TT",
    7: "P5",
    8: "m6",
    9: "M6",
    10: "m7",
    11: "M7",
    12: "1 octave",
    24: "2 octaves",
}

_COMMON_TRANSPOSE_INSTRUMENTS: dict[int, str] = {
    2: "B♭",
    7: "F",
    9: "E♭",
}


def get_theme(name: str) -> ThemePalette:
    """Return a known studio theme palette, defaulting to ``'light'``."""
    return THEMES.get((name or "").strip().lower(), THEMES["light"])


def get_assets_dir() -> Path:
    """Return the package assets directory (works both in editable installs and PyInstaller bundles)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        meipass_assets = Path(sys._MEIPASS) / "pdf2musescore" / "assets"
        if meipass_assets.is_dir():
            return meipass_assets
    return Path(__file__).resolve().parent / "assets"


def pick_font_family(available: Sequence[str], preferred: Sequence[str], fallback: str) -> str:
    """Pick the first available font family from ``preferred``, or ``fallback``."""
    available_set = {f.lower(): f for f in available}
    for candidate in preferred:
        matched = available_set.get(candidate.lower())
        if matched:
            return matched
    return fallback


def enable_high_dpi() -> bool:
    """Enable crisp per-monitor/system DPI scaling on Windows. Never raises."""
    if sys.platform != "win32":
        return False
    try:
        shcore = getattr(ctypes, "windll", None)
        if shcore is not None and hasattr(shcore, "shcore"):
            shcore.shcore.SetProcessDpiAwareness(1)
            return True
    except Exception as exc:
        log.debug("SetProcessDpiAwareness(1) unavailable: %s", exc)
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is not None and hasattr(windll, "user32"):
            windll.user32.SetProcessDPIAware()
            return True
    except Exception as exc:
        log.debug("SetProcessDPIAware unavailable: %s", exc)
    return False


def apply_windows_titlebar_theme(window: tk.Misc, dark: bool) -> bool:
    """Hint Windows 10/11 DWM to tint the window title bar dark or light. Never raises."""
    if sys.platform != "win32":
        return False
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None or not hasattr(windll, "dwmapi") or not hasattr(windll, "user32"):
            return False
        window.update_idletasks()
        raw_hwnd = window.winfo_id()
        get_parent = windll.user32.GetParent
        get_parent.argtypes = [wintypes.HWND]
        get_parent.restype = wintypes.HWND
        hwnd = get_parent(raw_hwnd) or raw_hwnd
        dwm_set = windll.dwmapi.DwmSetWindowAttribute
        dwm_set.argtypes = [wintypes.HWND, wintypes.DWORD, wintypes.LPCVOID, wintypes.DWORD]
        # Use c_long (not ctypes.HRESULT) so negative HRESULT values on attr 20
        # fall back to attr 19 instead of raising OSError automatically.
        dwm_set.restype = ctypes.c_long
        value = ctypes.c_int(1 if dark else 0)
        # DWMWA_USE_IMMERSIVE_DARK_MODE = 20 (Windows 11 / Win10 2004+), fallback 19
        res = dwm_set(
            hwnd,
            20,
            ctypes.byref(value),
            ctypes.sizeof(value),
        )
        if res != 0:
            res = dwm_set(
                hwnd,
                19,
                ctypes.byref(value),
                ctypes.sizeof(value),
            )
        return res == 0
    except Exception as exc:
        log.debug("DWM title bar theme hint skipped: %s", exc)
        return False


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


_MONITOR_DEFAULTTONEAREST = 2


def get_monitor_work_area(widget: tk.Misc) -> tuple[int, int, int, int] | None:
    """Return ``(left, top, right, bottom)`` work area for the monitor hosting ``widget``."""
    if sys.platform == "win32":
        try:
            windll = getattr(ctypes, "windll", None)
            if windll is not None and hasattr(windll, "user32"):
                monitor_from_window = windll.user32.MonitorFromWindow
                monitor_from_window.argtypes = [wintypes.HWND, wintypes.DWORD]
                monitor_from_window.restype = wintypes.HMONITOR
                get_monitor_info = windll.user32.GetMonitorInfoW
                get_monitor_info.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
                get_monitor_info.restype = wintypes.BOOL

                hmon = monitor_from_window(wintypes.HWND(widget.winfo_id()), _MONITOR_DEFAULTTONEAREST)
                if hmon:
                    info = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
                    if get_monitor_info(hmon, ctypes.byref(info)):
                        left = int(info.rcWork.left)
                        top = int(info.rcWork.top)
                        right = int(info.rcWork.right)
                        bottom = int(info.rcWork.bottom)
                        if right > left and bottom > top:
                            return (left, top, right, bottom)
        except Exception as exc:
            log.debug("Win32 monitor work-area lookup skipped: %s", exc)

    try:
        scr_w = int(widget.winfo_screenwidth())
        scr_h = int(widget.winfo_screenheight())
        wx = int(widget.winfo_rootx())
        wy = int(widget.winfo_rooty())
        if scr_w > 0 and scr_h > 0 and 0 <= wx < scr_w and 0 <= wy < scr_h:
            return (0, 0, scr_w, scr_h)
    except Exception as exc:
        log.debug("Fallback screen bounds lookup skipped: %s", exc)
    return None


class _FLASHWINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("hwnd", wintypes.HWND),
        ("dwFlags", wintypes.DWORD),
        ("uCount", wintypes.UINT),
        ("dwTimeout", wintypes.DWORD),
    ]


def flash_windows_taskbar(window: tk.Misc, *, play_sound: bool = True) -> bool:
    """Flash the Windows taskbar button and optionally play a subtle notification chime."""
    if sys.platform != "win32":
        return False
    flashed = False
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is not None and hasattr(windll, "user32") and hasattr(windll.user32, "FlashWindowEx"):
            window.update_idletasks()
            raw_hwnd = window.winfo_id()
            get_parent = windll.user32.GetParent
            get_parent.argtypes = [wintypes.HWND]
            get_parent.restype = wintypes.HWND
            hwnd = get_parent(raw_hwnd) or raw_hwnd
            info = _FLASHWINFO(
                cbSize=ctypes.sizeof(_FLASHWINFO),
                hwnd=hwnd,
                dwFlags=0x00000003 | 0x0000000C,  # FLASHW_ALL | FLASHW_TIMERNOFG
                uCount=0,
                dwTimeout=0,
            )
            flash_window_ex = windll.user32.FlashWindowEx
            flash_window_ex.argtypes = [ctypes.POINTER(_FLASHWINFO)]
            flash_window_ex.restype = wintypes.BOOL
            flash_window_ex(ctypes.byref(info))
            flashed = True
    except Exception as exc:
        log.debug("Windows taskbar flash skipped: %s", exc)

    if play_sound:
        try:
            import winsound

            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception as exc:
            log.debug("Notification beep skipped: %s", exc)
    return flashed


def configure_ttk_style(style: ttk.Style, palette: ThemePalette, ui_font: str) -> None:
    """Configure crisp ``clam``-based ttk styles matching ``palette``."""
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(".", background=palette.bg, foreground=palette.text, font=(ui_font, 9))
    style.configure("App.TFrame", background=palette.bg)
    style.configure("Card.TFrame", background=palette.card)
    style.configure("CardAlt.TFrame", background=palette.card_alt)
    style.configure("Banner.TFrame", background=palette.success_bg)
    style.configure("WarnBanner.TFrame", background=palette.warn_bg)

    style.configure("App.TLabel", background=palette.bg, foreground=palette.text, font=(ui_font, 9))
    style.configure("HeaderTitle.TLabel", background=palette.bg, foreground=palette.text, font=(ui_font, 15, "bold"))
    style.configure("HeaderSub.TLabel", background=palette.bg, foreground=palette.text_muted, font=(ui_font, 9))
    style.configure(
        "VersionPill.TLabel",
        background=palette.pill_bg,
        foreground=palette.pill_text,
        font=(ui_font, 8, "bold"),
        padding=(8, 3),
    )

    style.configure("Card.TLabel", background=palette.card, foreground=palette.text, font=(ui_font, 9))
    style.configure("CardTitle.TLabel", background=palette.card, foreground=palette.text, font=(ui_font, 10, "bold"))
    style.configure(
        "SectionHeader.TLabel",
        background=palette.card,
        foreground=palette.text_subtle,
        font=(ui_font, 8, "bold"),
    )
    style.configure("Muted.TLabel", background=palette.card, foreground=palette.text_muted, font=(ui_font, 9))
    style.configure("AppMuted.TLabel", background=palette.bg, foreground=palette.text_muted, font=(ui_font, 9))
    style.configure("Hint.TLabel", background=palette.card, foreground=palette.text_subtle, font=(ui_font, 8))
    style.configure("ErrorHint.TLabel", background=palette.card, foreground=palette.danger, font=(ui_font, 8, "bold"))
    style.configure("AccentHint.TLabel", background=palette.card, foreground=palette.accent, font=(ui_font, 8, "bold"))
    style.configure(
        "BannerText.TLabel",
        background=palette.success_bg,
        foreground=palette.success_text,
        font=(ui_font, 9, "bold"),
    )
    style.configure(
        "WarnBannerText.TLabel",
        background=palette.warn_bg,
        foreground=palette.warn_text,
        font=(ui_font, 8, "bold"),
    )
    style.configure(
        "InlineWarnText.TLabel",
        background=palette.card_alt,
        foreground=palette.text_muted,
        font=(ui_font, 8),
    )
    style.configure(
        "InfoBannerText.TLabel",
        background=palette.accent_soft,
        foreground="#DBEAFE" if palette.is_dark else "#1E40AF",
        font=(ui_font, 8, "bold"),
    )
    style.configure("Footer.TLabel", background=palette.bg, foreground=palette.text_subtle, font=(ui_font, 8))
    style.configure(
        "FooterBadgeOk.TLabel",
        background=palette.bg,
        foreground=palette.success_text if not palette.is_dark else "#34D399",
        font=(ui_font, 8, "bold"),
    )
    style.configure("FooterBadgeMuted.TLabel", background=palette.bg, foreground=palette.text_subtle, font=(ui_font, 8))

    # Buttons
    style.configure(
        "Primary.TButton",
        background=palette.accent,
        foreground=palette.accent_text,
        borderwidth=0,
        focusthickness=0,
        padding=(14, 8),
        font=(ui_font, 10, "bold"),
    )
    style.map(
        "Primary.TButton",
        background=[("disabled", palette.pill_bg), ("pressed", palette.accent_hover), ("active", palette.accent_hover)],
        foreground=[("disabled", palette.text_subtle), ("active", palette.accent_text)],
    )

    style.configure(
        "CompactPrimary.TButton",
        background=palette.accent,
        foreground=palette.accent_text,
        borderwidth=0,
        focusthickness=0,
        padding=(12, 5),
        font=(ui_font, 9, "bold"),
    )
    style.map(
        "CompactPrimary.TButton",
        background=[("disabled", palette.pill_bg), ("pressed", palette.accent_hover), ("active", palette.accent_hover)],
        foreground=[("disabled", palette.text_subtle), ("active", palette.accent_text)],
    )

    style.configure(
        "Secondary.TButton",
        background=palette.card_alt,
        foreground=palette.text,
        bordercolor=palette.border_strong,
        lightcolor=palette.card_alt,
        darkcolor=palette.card_alt,
        borderwidth=1,
        focusthickness=0,
        padding=(10, 4),
        font=(ui_font, 9),
    )
    style.map(
        "Secondary.TButton",
        background=[("disabled", palette.card_alt), ("active", palette.pill_bg)],
        foreground=[("disabled", palette.text_subtle)],
    )

    style.configure(
        "Stepper.TButton",
        background=palette.card_alt,
        foreground=palette.text,
        bordercolor=palette.border_strong,
        borderwidth=1,
        focusthickness=0,
        padding=(6, 2),
        font=(ui_font, 9, "bold"),
    )
    style.map(
        "Stepper.TButton",
        background=[("disabled", palette.card_alt), ("active", palette.pill_bg)],
        foreground=[("disabled", palette.text_subtle)],
    )

    style.configure(
        "Danger.TButton",
        background=palette.danger_soft,
        foreground=palette.danger,
        bordercolor=palette.border_strong,
        borderwidth=1,
        focusthickness=0,
        padding=(12, 8),
        font=(ui_font, 9, "bold"),
    )
    style.map(
        "Danger.TButton",
        background=[("disabled", palette.card_alt), ("active", palette.danger)],
        foreground=[("disabled", palette.text_subtle), ("active", "#FFFFFF")],
    )

    style.configure(
        "Ghost.TButton",
        background=palette.bg,
        foreground=palette.text_muted,
        borderwidth=0,
        focusthickness=0,
        padding=(8, 4),
        font=(ui_font, 8),
    )
    style.map(
        "Ghost.TButton",
        background=[("active", palette.pill_bg)],
        foreground=[("active", palette.text)],
    )

    style.configure(
        "CardGhost.TButton",
        background=palette.card,
        foreground=palette.text_muted,
        borderwidth=0,
        focusthickness=0,
        padding=(6, 4),
        font=(ui_font, 9, "bold"),
    )
    style.map(
        "CardGhost.TButton",
        background=[("active", palette.card_alt)],
        foreground=[("active", palette.accent)],
    )

    disabled_preset_fg = palette.disabled_fg
    preset_font = (ui_font, 9, "bold")
    style.configure(
        "Preset.TButton",
        background=palette.card_alt,
        foreground=palette.text_muted,
        bordercolor=palette.border,
        lightcolor=palette.card_alt,
        darkcolor=palette.card_alt,
        borderwidth=1,
        focusthickness=0,
        padding=(10, 6),
        font=preset_font,
    )
    style.map(
        "Preset.TButton",
        background=[("disabled", palette.card_alt), ("active", palette.accent_soft)],
        foreground=[("disabled", disabled_preset_fg), ("active", palette.accent)],
        bordercolor=[
            ("disabled", palette.border),
            ("active", palette.accent),
            ("focus", palette.text),
        ],
        lightcolor=[("disabled", palette.card_alt), ("active", palette.accent_soft)],
        darkcolor=[("disabled", palette.card_alt), ("active", palette.accent_soft)],
    )

    if palette.is_dark:
        active_bg = "#1D3B68"
        active_fg = "#EFF6FF"
        active_hover_bg = "#23477D"
        active_hover_fg = "#FFFFFF"
        active_border = "#60A5FA"
        active_focus_border = "#F8FAFC"
        active_disabled_bg = "#1B2E4B"
        active_disabled_fg = "#93C5FD"
        active_disabled_border = "#3B82F6"
    else:
        active_bg = "#D5E1F2"
        active_fg = "#1C46A3"
        active_hover_bg = "#C4D5EE"
        active_hover_fg = "#173A87"
        active_border = "#3B6FD4"
        active_focus_border = "#1E3A8A"
        active_disabled_bg = "#E2E6EC"
        active_disabled_fg = "#4F6B9E"
        active_disabled_border = "#93B0E0"
    style.configure(
        "PresetActive.TButton",
        background=active_bg,
        foreground=active_fg,
        bordercolor=active_border,
        lightcolor=active_bg,
        darkcolor=active_bg,
        borderwidth=1,
        focusthickness=0,
        padding=(10, 6),
        font=preset_font,
    )
    style.map(
        "PresetActive.TButton",
        background=[("disabled", active_disabled_bg), ("active", active_hover_bg)],
        foreground=[("disabled", active_disabled_fg), ("active", active_hover_fg)],
        bordercolor=[
            ("disabled", active_disabled_border),
            ("active", active_border),
            ("focus", active_focus_border),
        ],
        lightcolor=[("disabled", active_disabled_bg), ("active", active_hover_bg)],
        darkcolor=[("disabled", active_disabled_bg), ("active", active_hover_bg)],
    )

    style.configure(
        "Update.TButton",
        background=palette.warn_bg,
        foreground=palette.warn_text,
        bordercolor=palette.warn_border,
        borderwidth=1,
        focusthickness=0,
        padding=(10, 4),
        font=(ui_font, 8, "bold"),
    )
    update_hover_bg = palette.warn_border if palette.is_dark else "#E6D2A6"
    style.map(
        "Update.TButton",
        background=[("active", update_hover_bg)],
    )

    if palette.is_dark:
        guide_bg = "#1D3B68"
        guide_fg = "#93C5FD"
        guide_border = "#3B82F6"
        guide_hover_bg = "#23477D"
        guide_hover_fg = "#FFFFFF"
        guide_hover_border = "#60A5FA"
    else:
        guide_bg = "#DCE5F2"
        guide_fg = "#1C46A3"
        guide_border = "#8FB0E0"
        guide_hover_bg = "#CBD9EE"
        guide_hover_fg = "#173A87"
        guide_hover_border = "#2457C5"
    style.configure(
        "Guide.TButton",
        background=guide_bg,
        foreground=guide_fg,
        bordercolor=guide_border,
        lightcolor=guide_bg,
        darkcolor=guide_bg,
        borderwidth=1,
        focusthickness=0,
        padding=(10, 4),
        font=(ui_font, 8, "bold"),
    )
    style.map(
        "Guide.TButton",
        background=[("disabled", palette.card_alt), ("active", guide_hover_bg)],
        foreground=[("disabled", palette.text_subtle), ("active", guide_hover_fg)],
        bordercolor=[("disabled", palette.border), ("active", guide_hover_border)],
        lightcolor=[("disabled", palette.card_alt), ("active", guide_hover_bg)],
        darkcolor=[("disabled", palette.card_alt), ("active", guide_hover_bg)],
    )

    style.configure(
        "Success.TButton",
        background=palette.success_text if not palette.is_dark else "#059669",
        foreground="#FFFFFF",
        borderwidth=0,
        focusthickness=0,
        padding=(10, 5),
        font=(ui_font, 8, "bold"),
    )
    style.map(
        "Success.TButton",
        background=[("active", "#047857")],
    )

    # Inputs & Progressbar
    style.configure(
        "Studio.TEntry",
        fieldbackground=palette.input_bg,
        foreground=palette.text,
        bordercolor=palette.input_border,
        insertcolor=palette.text,
        padding=(6, 4),
    )
    style.map("Studio.TEntry", bordercolor=[("focus", palette.accent)])

    style.configure(
        "Studio.TCombobox",
        fieldbackground=palette.input_bg,
        background=palette.card_alt,
        foreground=palette.text,
        bordercolor=palette.input_border,
        arrowcolor=palette.text_muted,
        padding=(5, 4),
    )
    style.map(
        "Studio.TCombobox",
        fieldbackground=[("readonly", palette.input_bg), ("disabled", palette.card_alt)],
        foreground=[("readonly", palette.text), ("disabled", palette.text_subtle)],
        bordercolor=[("focus", palette.accent)],
    )

    style.configure(
        "Studio.TCheckbutton",
        background=palette.card,
        foreground=palette.text,
        indicatorbackground=palette.input_bg,
        indicatorforeground=palette.accent,
        font=(ui_font, 9),
    )
    style.map("Studio.TCheckbutton", background=[("active", palette.card)])

    style.configure(
        "Studio.TRadiobutton",
        background=palette.card,
        foreground=palette.text,
        indicatorbackground=palette.input_bg,
        indicatorforeground=palette.accent,
        font=(ui_font, 9),
    )
    style.map("Studio.TRadiobutton", background=[("active", palette.card)])

    style.configure(
        "Studio.Horizontal.TProgressbar",
        troughcolor=palette.pill_bg,
        background=palette.accent,
        borderwidth=0,
        thickness=8,
    )
    style.configure("Studio.TSeparator", background=palette.border)

    style.configure(
        "Studio.Vertical.TScrollbar",
        background=palette.border_strong,
        troughcolor=palette.log_bg,
        bordercolor=palette.log_bg,
        lightcolor=palette.border_strong,
        darkcolor=palette.border_strong,
        arrowcolor=palette.text_muted,
        gripcount=0,
    )
    style.map("Studio.Vertical.TScrollbar", background=[("active", palette.text_subtle)])


def format_transpose_label(semitones: int) -> str:
    """Format a musical interval hint for a transpose semitone offset (-24..+24)."""
    if not (-24 <= semitones <= 24):
        return "Out of range (-24..+24)"
    if semitones == 0:
        return "Original pitch"
    direction = "Up" if semitones > 0 else "Down"
    mag = abs(semitones)
    if mag in _INTERVAL_NAMES:
        interval = _INTERVAL_NAMES[mag]
    else:
        octaves, rem = divmod(mag, 12)
        interval = f"{octaves} oct + {_INTERVAL_NAMES[rem]}"
    inst = _COMMON_TRANSPOSE_INSTRUMENTS.get(semitones)
    sign = "+" if semitones > 0 else ""
    base = f"{sign}{semitones} ({direction} {interval}"
    if inst:
        return f"{base} · {inst})"
    return f"{base})"


def format_page_ranges(pages: Sequence[int]) -> str:
    """Format an arbitrary sequence of 1-based page numbers into compact ranges like ``'1-3, 5'``."""
    unique = sorted({int(p) for p in pages if int(p) >= 1})
    if not unique:
        return ""
    ranges: list[str] = []
    start = prev = unique[0]
    for p in unique[1:]:
        if p == prev + 1:
            prev = p
        else:
            ranges.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = p
    ranges.append(f"{start}-{prev}" if prev > start else str(start))
    return ", ".join(ranges)


def toggle_page_in_spec(current_spec: str, page: int, total_pages: int) -> str:
    """Toggle ``page`` in a page-range string against ``total_pages``.

    When ``current_spec`` means "all pages" (blank or ``'all'``), picking a specific page
    narrows the selection to just that page (unless the PDF only has 1 page).
    """
    if total_pages <= 0 or not (1 <= page <= total_pages):
        return (current_spec or "").strip()
    text = (current_spec or "").strip()
    if not text or text.lower() == "all":
        return "" if total_pages == 1 else str(page)

    current_pages = set(parse_page_spec(text, total_pages))
    if page in current_pages:
        current_pages.remove(page)
    else:
        current_pages.add(page)

    if not current_pages or len(current_pages) == total_pages:
        return ""
    return format_page_ranges(sorted(current_pages))


def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds as ``M:SS`` (clamped to >= 0)."""
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins}:{secs:02d}"
