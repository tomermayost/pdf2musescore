import sys
from tkinter import ttk
from types import SimpleNamespace

import pytest

from pdf2musescore import ui_theme
from pdf2musescore.ui_theme import (
    THEMES,
    apply_windows_titlebar_theme,
    configure_ttk_style,
    enable_high_dpi,
    flash_windows_taskbar,
    format_elapsed,
    format_page_ranges,
    format_transpose_label,
    get_assets_dir,
    get_monitor_work_area,
    get_theme,
    pick_font_family,
    toggle_page_in_spec,
)


def test_themes_and_get_theme():
    assert set(THEMES.keys()) == {"light", "dark"}
    light = get_theme("light")
    dark = get_theme("DARK")
    assert not light.is_dark
    assert dark.is_dark
    assert get_theme("unknown") == light
    assert get_theme(None) == light  # type: ignore[arg-type]


def test_get_assets_dir_dev_and_frozen(monkeypatch, tmp_path):
    dev_dir = get_assets_dir()
    assert (dev_dir / "icon.ico").is_file()
    assert (dev_dir / "icon.png").is_file()

    frozen_assets = tmp_path / "pdf2musescore" / "assets"
    frozen_assets.mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert get_assets_dir() == frozen_assets

    # If _MEIPASS doesn't have the folder, fallback cleanly to package directory
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "missing"), raising=False)
    assert get_assets_dir() == dev_dir


def test_pick_font_family():
    avail = ("Arial", "Segoe UI", "Consolas")
    assert pick_font_family(avail, ("Segoe UI Variable Text", "segoe ui"), "TkDefaultFont") == "Segoe UI"
    assert pick_font_family(avail, ("Cascadia Mono", "JetBrains Mono"), "Consolas") == "Consolas"


@pytest.mark.parametrize(
    "semitones,expected_substr",
    [
        (0, "Original pitch"),
        (2, "+2 (Up M2"),
        (-2, "-2 (Down M2)"),
        (7, "+7 (Up P5"),
        (9, "+9 (Up M6"),
        (12, "+12 (Up 1 octave)"),
        (-12, "-12 (Down 1 octave)"),
        (14, "+14 (Up 1 oct + M2)"),
        (-24, "-24 (Down 2 octaves)"),
        (30, "Out of range"),
    ],
)
def test_format_transpose_label(semitones, expected_substr):
    assert expected_substr in format_transpose_label(semitones)


def test_format_page_ranges_and_toggle():
    assert format_page_ranges([]) == ""
    assert format_page_ranges([3, 1, 2, 5, 7, 8, 5]) == "1-3, 5, 7-8"

    # When blank ("all pages"), picking page 2 selects just page 2 (unless 1-page PDF)
    assert toggle_page_in_spec("", 2, 5) == "2"
    assert toggle_page_in_spec("all", 3, 5) == "3"
    assert toggle_page_in_spec("", 1, 1) == ""
    # Adding / removing pages
    spec = toggle_page_in_spec("2", 3, 5)
    assert spec == "2-3"
    spec = toggle_page_in_spec(spec, 5, 5)
    assert spec == "2-3, 5"
    # Removing the last remaining page reverts to all ("")
    assert toggle_page_in_spec("2", 2, 5) == ""
    # Completing all pages also normalizes to ""
    assert toggle_page_in_spec("1-2", 3, 3) == ""
    # Out-of-range page leaves spec untouched
    assert toggle_page_in_spec("2-3", 9, 5) == "2-3"


def test_format_elapsed():
    assert format_elapsed(-5) == "0:00"
    assert format_elapsed(0) == "0:00"
    assert format_elapsed(9) == "0:09"
    assert format_elapsed(74.8) == "1:14"


def test_configure_ttk_style_on_root(root):
    style = ttk.Style(root)
    for name in ("light", "dark"):
        configure_ttk_style(style, get_theme(name), "Segoe UI")
        assert style.lookup("Primary.TButton", "background")
        assert style.lookup("CompactPrimary.TButton", "background")
        assert style.lookup("CompactPrimary.TButton", "foreground")
        # Selected PresetActive buttons must remain distinct from unselected Preset buttons in both idle and disabled states
        active_bg = style.lookup("PresetActive.TButton", "background")
        inactive_bg = style.lookup("Preset.TButton", "background")
        primary_bg = style.lookup("Primary.TButton", "background")
        assert active_bg and inactive_bg and active_bg != inactive_bg
        assert primary_bg and active_bg != primary_bg
        assert style.lookup("PresetActive.TButton", "foreground") != style.lookup("Preset.TButton", "foreground")

        active_dis_bg = style.lookup("PresetActive.TButton", "background", state=("disabled",))
        inactive_dis_bg = style.lookup("Preset.TButton", "background", state=("disabled",))
        active_dis_fg = style.lookup("PresetActive.TButton", "foreground", state=("disabled",))
        inactive_dis_fg = style.lookup("Preset.TButton", "foreground", state=("disabled",))
        assert active_dis_bg and inactive_dis_bg and active_dis_bg != inactive_dis_bg
        assert active_dis_fg != inactive_dis_fg

        guide_bg = style.lookup("Guide.TButton", "background")
        guide_fg = style.lookup("Guide.TButton", "foreground")
        sec_bg = style.lookup("Secondary.TButton", "background")
        assert guide_bg and guide_fg
        assert guide_bg != sec_bg and guide_bg != primary_bg
        assert style.lookup("InfoBannerText.TLabel", "background")
        assert style.lookup("InfoBannerText.TLabel", "foreground")


def test_windows_dpi_and_titlebar_helpers(monkeypatch):
    # Test non-win32 fast-exit path
    monkeypatch.setattr(ui_theme.sys, "platform", "linux")
    assert enable_high_dpi() is False
    assert apply_windows_titlebar_theme(SimpleNamespace(), True) is False

    # Test mocked win32 paths (primary, fallback, exception)
    monkeypatch.setattr(ui_theme.sys, "platform", "win32")

    calls = []
    fake_shcore = SimpleNamespace(SetProcessDpiAwareness=lambda mode: calls.append(("shcore", mode)))
    fake_user32_dpi = SimpleNamespace(SetProcessDPIAware=lambda: calls.append(("user32",)))
    monkeypatch.setattr(
        ui_theme.ctypes,
        "windll",
        SimpleNamespace(shcore=fake_shcore, user32=fake_user32_dpi),
        raising=False,
    )
    assert enable_high_dpi() is True
    assert calls == [("shcore", 1)]

    # Fallback when shcore raises
    def raise_err(_mode):
        raise OSError("no shcore")

    calls.clear()
    monkeypatch.setattr(
        ui_theme.ctypes,
        "windll",
        SimpleNamespace(shcore=SimpleNamespace(SetProcessDpiAwareness=raise_err), user32=fake_user32_dpi),
        raising=False,
    )
    assert enable_high_dpi() is True
    assert calls == [("user32",)]

    # DWM titlebar fallback & success
    dwm_attrs = []

    def fake_dwm(_hwnd, attr, _val, _size):
        dwm_attrs.append(attr)
        return 1 if attr == 20 else 0

    fake_win = SimpleNamespace(update_idletasks=lambda: None, winfo_id=lambda: 1234)
    monkeypatch.setattr(
        ui_theme.ctypes,
        "windll",
        SimpleNamespace(
            user32=SimpleNamespace(GetParent=lambda hwnd: hwnd),
            dwmapi=SimpleNamespace(DwmSetWindowAttribute=fake_dwm),
        ),
        raising=False,
    )
    assert apply_windows_titlebar_theme(fake_win, True) is True
    assert dwm_attrs == [20, 19]


def test_flash_windows_taskbar(monkeypatch):
    monkeypatch.setattr(ui_theme.sys, "platform", "linux")
    assert flash_windows_taskbar(SimpleNamespace()) is False

    monkeypatch.setattr(ui_theme.sys, "platform", "win32")
    flash_calls = []
    beeps = []

    fake_win = SimpleNamespace(update_idletasks=lambda: None, winfo_id=lambda: 5678)
    monkeypatch.setattr(
        ui_theme.ctypes,
        "windll",
        SimpleNamespace(
            user32=SimpleNamespace(
                GetParent=lambda hwnd: hwnd,
                FlashWindowEx=lambda ptr: flash_calls.append(ptr) or 1,
            ),
        ),
        raising=False,
    )
    import winsound

    monkeypatch.setattr(winsound, "MessageBeep", lambda kind: beeps.append(kind))

    assert flash_windows_taskbar(fake_win, play_sound=True) is True
    assert len(flash_calls) == 1 and len(beeps) == 1

    assert flash_windows_taskbar(fake_win, play_sound=False) is True
    assert len(flash_calls) == 2 and len(beeps) == 1

    # Exception resilience
    monkeypatch.setattr(
        ui_theme.ctypes,
        "windll",
        SimpleNamespace(
            user32=SimpleNamespace(
                GetParent=lambda hwnd: (_ for _ in ()).throw(OSError("boom")),
                FlashWindowEx=lambda ptr: 1,
            ),
        ),
        raising=False,
    )
    assert flash_windows_taskbar(fake_win, play_sound=False) is False


def test_get_monitor_work_area_secondary_monitor_and_fallbacks(monkeypatch):
    import ctypes

    # 1. Mocked Win32 returning secondary monitor with negative left/top coordinates
    monkeypatch.setattr(ui_theme.sys, "platform", "win32")

    def fake_get_monitor_info(_hmon, info_ptr):
        info = ctypes.cast(info_ptr, ctypes.POINTER(ui_theme._MONITORINFO)).contents
        info.rcWork.left = -1920
        info.rcWork.top = -120
        info.rcWork.right = 0
        info.rcWork.bottom = 920
        return 1

    monkeypatch.setattr(
        ui_theme.ctypes,
        "windll",
        SimpleNamespace(
            user32=SimpleNamespace(
                MonitorFromWindow=lambda _hwnd, _flags: 42,
                GetMonitorInfoW=fake_get_monitor_info,
            )
        ),
        raising=False,
    )
    widget_secondary = SimpleNamespace(
        winfo_id=lambda: 1001,
        winfo_screenwidth=lambda: 1920,
        winfo_screenheight=lambda: 1080,
        winfo_rootx=lambda: -800,
        winfo_rooty=lambda: 100,
    )
    assert get_monitor_work_area(widget_secondary) == (-1920, -120, 0, 920)

    # 2. Win32 returns invalid/empty rect -> falls back to primary screen when widget is inside it
    def fake_empty_monitor_info(_hmon, info_ptr):
        info = ctypes.cast(info_ptr, ctypes.POINTER(ui_theme._MONITORINFO)).contents
        info.rcWork.left = 0
        info.rcWork.top = 0
        info.rcWork.right = 0
        info.rcWork.bottom = 0
        return 1

    monkeypatch.setattr(
        ui_theme.ctypes,
        "windll",
        SimpleNamespace(
            user32=SimpleNamespace(
                MonitorFromWindow=lambda _hwnd, _flags: 42,
                GetMonitorInfoW=fake_empty_monitor_info,
            )
        ),
        raising=False,
    )
    widget_primary = SimpleNamespace(
        winfo_id=lambda: 1002,
        winfo_screenwidth=lambda: 1920,
        winfo_screenheight=lambda: 1080,
        winfo_rootx=lambda: 200,
        winfo_rooty=lambda: 150,
    )
    assert get_monitor_work_area(widget_primary) == (0, 0, 1920, 1080)

    # 3. Win32 raises and widget is outside primary screen -> returns None
    monkeypatch.setattr(
        ui_theme.ctypes,
        "windll",
        SimpleNamespace(
            user32=SimpleNamespace(
                MonitorFromWindow=lambda _hwnd, _flags: (_ for _ in ()).throw(OSError("win32 fail")),
                GetMonitorInfoW=fake_get_monitor_info,
            )
        ),
        raising=False,
    )
    assert get_monitor_work_area(widget_secondary) is None

    # 4. Non-win32 fallback path inside vs outside primary screen vs TclError
    monkeypatch.setattr(ui_theme.sys, "platform", "linux")
    assert get_monitor_work_area(widget_primary) == (0, 0, 1920, 1080)
    assert get_monitor_work_area(widget_secondary) is None

    broken_widget = SimpleNamespace(
        winfo_screenwidth=lambda: (_ for _ in ()).throw(RuntimeError("no display")),
        winfo_screenheight=lambda: 1080,
        winfo_rootx=lambda: 0,
        winfo_rooty=lambda: 0,
    )
    assert get_monitor_work_area(broken_widget) is None

    # 5. Win32 MonitorFromWindow returning 0 and GetMonitorInfoW returning 0 both fall back cleanly
    monkeypatch.setattr(ui_theme.sys, "platform", "win32")
    monkeypatch.setattr(
        ui_theme.ctypes,
        "windll",
        SimpleNamespace(
            user32=SimpleNamespace(
                MonitorFromWindow=lambda _hwnd, _flags: 0,
                GetMonitorInfoW=lambda _hmon, _ptr: 0,
            )
        ),
        raising=False,
    )
    assert get_monitor_work_area(widget_primary) == (0, 0, 1920, 1080)


def _relative_luminance(hex_color: str) -> float:
    color = hex_color.lstrip("#")
    assert len(color) == 6
    channels: list[float] = []
    for idx in (0, 2, 4):
        srgb = int(color[idx : idx + 2], 16) / 255.0
        channels.append(srgb / 12.92 if srgb <= 0.04045 else ((srgb + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def test_light_theme_warm_paper_luminance_and_wcag_aa_contrast():
    p = get_theme("light")

    # 1. No glaring near-white surfaces (relative luminance capped at <= 0.93)
    for field_name in ("bg", "card", "card_alt", "input_bg", "preview_bg"):
        lum = _relative_luminance(getattr(p, field_name))
        assert lum <= 0.93, f"light.{field_name}={getattr(p, field_name)} too bright (luminance={lum:.3f})"

    # 2. All active UI text/surface pairs meet WCAG AA (>= 4.5:1)
    pairs = [
        ("text/card", p.text, p.card),
        ("text/bg", p.text, p.bg),
        ("text_muted/card", p.text_muted, p.card),
        ("text_muted/bg", p.text_muted, p.bg),
        ("text_muted/card_alt", p.text_muted, p.card_alt),
        ("text_muted/preview_bg", p.text_muted, p.preview_bg),
        ("text_subtle/card", p.text_subtle, p.card),
        ("text_subtle/bg", p.text_subtle, p.bg),
        ("text_subtle/card_alt", p.text_subtle, p.card_alt),
        ("accent/card", p.accent, p.card),
        ("accent/card_alt", p.accent, p.card_alt),
        ("accent/accent_soft", p.accent, p.accent_soft),
        ("accent/preview_bg", p.accent, p.preview_bg),
        ("accent_text/accent", p.accent_text, p.accent),
        ("success_text/success_bg", p.success_text, p.success_bg),
        ("warn_text/warn_bg", p.warn_text, p.warn_bg),
        ("pill_text/pill_bg", p.pill_text, p.pill_bg),
        ("danger/danger_soft", p.danger, p.danger_soft),
        ("danger/card", p.danger, p.card),
    ]
    for label, fg, bg in pairs:
        ratio = _contrast_ratio(fg, bg)
        assert ratio >= 4.5, f"{label} ({fg} on {bg}) contrast {ratio:.2f} < 4.5"

    # 3. Light-mode PresetActive.TButton and Guide.TButton tints also meet WCAG AA
    configured: dict[str, dict[str, object]] = {}
    mapped: dict[str, dict[str, object]] = {}

    class FakeStyle:
        def theme_names(self):
            return ("clam",)

        def theme_use(self, _name):
            return None

        def configure(self, style_name, **kwargs):
            configured.setdefault(style_name, {}).update(kwargs)

        def map(self, style_name, **kwargs):
            mapped.setdefault(style_name, {}).update(kwargs)

    ui_theme.configure_ttk_style(FakeStyle(), p, ui_font="Segoe UI")  # type: ignore[arg-type]

    for btn_style in ("PresetActive.TButton", "Guide.TButton"):
        fg = str(configured[btn_style]["foreground"])
        bg = str(configured[btn_style]["background"])
        assert _contrast_ratio(fg, bg) >= 4.5, f"{btn_style} normal contrast too low"
        hover_bg = dict(mapped[btn_style]["background"])["active"]  # type: ignore[arg-type]
        hover_fg = dict(mapped[btn_style]["foreground"])["active"]  # type: ignore[arg-type]
        assert _contrast_ratio(str(hover_fg), str(hover_bg)) >= 4.5, f"{btn_style} hover contrast too low"

    upd_fg = str(configured["Update.TButton"]["foreground"])
    upd_bg = str(configured["Update.TButton"]["background"])
    upd_hover_bg = dict(mapped["Update.TButton"]["background"])["active"]  # type: ignore[arg-type]
    assert _contrast_ratio(upd_fg, upd_bg) >= 4.5
    assert _contrast_ratio(upd_fg, str(upd_hover_bg)) >= 4.5

