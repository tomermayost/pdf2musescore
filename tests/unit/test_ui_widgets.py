import gc
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from pdf2musescore.ui_theme import get_theme
from pdf2musescore.ui_widgets import (
    CollapsibleSection,
    PdfPreviewPane,
    ReleaseNotesTooltip,
    ToolTip,
    _point_in_widget,
    render_caption_image,
    render_pdf_page_image,
)
from pdf2musescore.updater import UpdateInfo

FIXTURE_PDF = Path(__file__).resolve().parents[1] / "fixtures" / "bach_cello_suite_2.pdf"


def test_tooltip_delayed_schedule_clamp_and_theme(root):
    btn = tk.Button(root, text="Target")
    btn.pack()
    root.update_idletasks()

    tip = ToolTip(btn, "Scan Quality\nLine 2 details", delay_ms=40)
    tip._schedule()
    assert tip._after_id is not None
    # Leaving cancels pending scheduled tooltip cleanly
    tip.hide()
    assert tip._after_id is None
    assert tip.tip_window is None

    # Delay 0 shows immediately on schedule (and stays withdrawn under withdrawn root)
    tip.delay_ms = 0
    tip._schedule()
    assert tip.tip_window is not None
    assert str(tip.tip_window.state()).lower() == "withdrawn"
    tip.set_palette(get_theme("dark"))
    tip.hide()
    assert tip.tip_window is None

    # No-op when text is empty
    empty_tip = ToolTip(btn, "")
    empty_tip._schedule()
    empty_tip.show()
    assert empty_tip.tip_window is None

    btn.destroy()


def test_tooltip_set_text_updates_and_refreshes_popup(root):
    btn = tk.Button(root, text="Target")
    btn.pack()
    root.update_idletasks()

    tip = ToolTip(btn, "Initial Title\nInitial body", delay_ms=0)
    # Updating while closed updates text without opening popup
    tip.set_text("Closed Title\nClosed body")
    assert tip.text == "Closed Title\nClosed body"
    assert tip.tip_window is None

    # Opening popup, calling set_text with same text keeps existing window
    tip.show()
    first_win = tip.tip_window
    assert first_win is not None
    tip.set_text("Closed Title\nClosed body")
    assert tip.tip_window is first_win

    # Updating while visible recreates popup with new copy
    tip.set_text("Updated Title\nUpdated body")
    assert tip.tip_window is not None and tip.tip_window is not first_win
    assert tip.text == "Updated Title\nUpdated body"

    # Setting empty text while visible hides the popup cleanly
    tip.set_text("")
    assert tip.tip_window is None

    btn.destroy()


def test_collapsible_section_toggle_badge_and_theme(root):
    toggles = []
    sec = CollapsibleSection(root, "Advanced Options", expanded=False, on_toggle=lambda v: toggles.append(v))
    sec.pack(fill="x")
    assert sec.is_expanded is False
    assert not sec.content.winfo_manager()

    sec._on_click()
    assert sec.is_expanded is True
    assert sec.content.winfo_manager()
    assert toggles == [True]

    sec.set_expanded(True)  # idempotent no-op
    assert toggles == [True]

    sec.set_badge("Customized", tone="accent")
    assert sec.badge_lbl.winfo_manager()
    sec.set_badge("1 warning", tone="warn")
    sec.set_badge("1 error", tone="danger")
    sec.set_badge("Customized", tone="accent")

    sec.apply_theme(get_theme("dark"))
    assert sec.badge_lbl.cget("background") == get_theme("dark").accent_soft
    sec.set_badge("")
    assert not sec.badge_lbl.winfo_manager()
    sec.destroy()


def test_render_pdf_page_image_real_fixture():
    img1 = render_pdf_page_image(FIXTURE_PDF, 1, max_size=(200, 260))
    assert img1.mode == "RGB"
    assert img1.width <= 200 and img1.height <= 260

    img2 = render_pdf_page_image(FIXTURE_PDF, 2, max_size=(200, 260))
    assert img2.mode == "RGB"

    with pytest.raises(ValueError, match="out of range"):
        render_pdf_page_image(FIXTURE_PDF, 99)


def test_render_pdf_page_image_huge_page_bounded(tmp_path):
    import pypdfium2 as pdfium

    huge_pdf = tmp_path / "huge.pdf"
    doc = pdfium.PdfDocument.new()
    try:
        doc.new_page(14400, 14400)
        doc.save(str(huge_pdf))
    finally:
        doc.close()

    img = render_pdf_page_image(huge_pdf, 1, max_size=(226, 296))
    assert img.mode == "RGB"
    assert 1 <= img.width <= 226 and 1 <= img.height <= 296


def test_render_pdf_page_image_ultra_huge_invalid_dims_and_cleanup(monkeypatch, tmp_path):
    import pypdfium2 as pdfium

    pdf_path = tmp_path / "mock.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    # 1) Ultra-huge /MediaBox (200_000 x 300_000 pt): scale < 0.05 (no 150 MP allocation) & bounded output
    events: list[str] = []
    seen_scales: list[float] = []

    class _TrackedPil:
        def __init__(self, img, *, fail_convert=False):
            self._img = img
            self._fail_convert = fail_convert
            self.width, self.height = img.size

        def convert(self, mode):
            if self._fail_convert:
                raise RuntimeError("convert boom")
            return self._img.convert(mode)

        def close(self):
            events.append("pil.close")

    class _TrackedBitmap:
        def __init__(self, size=(200, 300), *, fail_to_pil=False, fail_convert=False):
            self._size = size
            self._fail_to_pil = fail_to_pil
            self._fail_convert = fail_convert

        def to_pil(self):
            if self._fail_to_pil:
                raise RuntimeError("to_pil boom")
            return _TrackedPil(Image.new("RGBA", self._size, (255, 255, 255, 255)), fail_convert=self._fail_convert)

        def close(self):
            events.append("bitmap.close")

    class _MockPage:
        def __init__(self, size, bitmap_factory):
            self._size = size
            self._bitmap_factory = bitmap_factory

        def get_size(self):
            return self._size

        def render(self, scale=1.0):
            seen_scales.append(scale)
            return self._bitmap_factory()

        def close(self):
            events.append("page.close")

    class _MockDoc:
        def __init__(self, page):
            self._page = page

        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return self._page

        def close(self):
            events.append("doc.close")

    huge_page = _MockPage((200_000.0, 300_000.0), lambda: _TrackedBitmap((394, 592)))
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _p: _MockDoc(huge_page))
    thumb = render_pdf_page_image(pdf_path, 1, max_size=(226, 296))
    assert seen_scales and seen_scales[0] < 0.05
    assert 1 <= thumb.width <= 226 and 1 <= thumb.height <= 296
    assert events == ["pil.close", "bitmap.close", "page.close", "doc.close"]

    # 2) Non-positive, non-finite, or bool page.get_size() raises ValueError (no scale=1.5 fallback)
    for bad_size in (
        (0, 100),
        (-10, 100),
        (float("nan"), 100),
        (float("inf"), 100),
        (True, 100),
        (100, False),
    ):
        events.clear()
        seen_scales.clear()
        bad_page = _MockPage(bad_size, lambda: _TrackedBitmap())
        monkeypatch.setattr(pdfium, "PdfDocument", lambda _p, _pg=bad_page: _MockDoc(_pg))
        with pytest.raises(ValueError, match="Invalid PDF page dimensions"):
            render_pdf_page_image(pdf_path, 1)
        assert seen_scales == []
        assert events == ["page.close", "doc.close"]

    # 3) bitmap.close() and pil_img.close() run on to_pil() and convert() failures
    events.clear()
    fail_to_pil_page = _MockPage((612.0, 792.0), lambda: _TrackedBitmap(fail_to_pil=True))
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _p: _MockDoc(fail_to_pil_page))
    with pytest.raises(RuntimeError, match="to_pil boom"):
        render_pdf_page_image(pdf_path, 1)
    assert events == ["bitmap.close", "page.close", "doc.close"]

    events.clear()
    fail_convert_page = _MockPage((612.0, 792.0), lambda: _TrackedBitmap(fail_convert=True))
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _p: _MockDoc(fail_convert_page))
    with pytest.raises(RuntimeError, match="convert boom"):
        render_pdf_page_image(pdf_path, 1)
    assert events == ["pil.close", "bitmap.close", "page.close", "doc.close"]


def test_pdf_preview_pane_lifecycle(root, tmp_path):
    events = {"browse": 0, "picked": []}
    render_calls = []

    def fake_renderer(pdf: Path, page: int, max_size: tuple[int, int]) -> Image.Image:
        render_calls.append((pdf.name, page, max_size))
        if page == 3:
            raise RuntimeError("corrupt page")
        return Image.new("RGB", (120, 160), (255, 255, 255))

    pane = PdfPreviewPane(
        root,
        on_browse=lambda: events.__setitem__("browse", events["browse"] + 1),
        on_toggle_page=lambda p: events["picked"].append(p),
        page_renderer=fake_renderer,
    )
    pane.pack()

    # Empty state: clicking triggers browse, page nav/pick controls stay hidden, copy mentions batch
    assert "one or more" in pane.empty_sub_lbl.cget("text").lower()
    pane._handle_stage_click()
    assert events["browse"] == 1
    assert str(pane.prev_btn["state"]) == "disabled"
    assert str(pane.pick_btn["state"]) == "disabled"
    assert not pane._nav_frame.winfo_manager()
    assert not pane.pick_btn.winfo_manager()

    # set_pick_enabled(False) keeps nav visible on multipage PDFs while hiding pick_btn
    pane.set_pdf(sample_pdf if (sample_pdf := tmp_path / "etude.pdf") else tmp_path, total_pages=3)
    assert pane._nav_frame.winfo_manager()
    assert pane.pick_btn.winfo_manager()
    pane.set_pick_enabled(False)
    assert pane._nav_frame.winfo_manager()
    assert not pane.pick_btn.winfo_manager()
    pane.set_pick_enabled(True)
    pane.set_pdf(None, 0)

    # Load 1-page file -> renders p1 while keeping multi-page nav/pick controls hidden
    sample_pdf = tmp_path / "etude.pdf"
    pane.set_pdf(sample_pdf, total_pages=1)
    assert pane.current_page == 1
    assert pane._photo_ref is not None
    assert not pane._nav_frame.winfo_manager()
    assert not pane.pick_btn.winfo_manager()

    # Load 3-page PDF -> renders p1, caches p1, shows nav & pick controls
    render_calls.clear()
    pane.set_pdf(sample_pdf, total_pages=3)
    assert pane.current_page == 1
    assert pane.page_lbl.cget("text") == "Page 1 of 3"
    assert pane._photo_ref is not None
    assert len(render_calls) == 1
    assert pane._nav_frame.winfo_manager()
    assert pane.pick_btn.winfo_manager()

    # Boundary prev does nothing
    pane.go_prev()
    assert pane.current_page == 1

    # Navigate next -> p2
    pane.go_next()
    assert pane.current_page == 2
    assert len(render_calls) == 2

    # Navigate back -> hits cache (render_calls still 2)
    pane.go_prev()
    assert pane.current_page == 1
    assert len(render_calls) == 2

    # Navigate to p3 -> renderer raises -> clean text fallback without crash
    pane.goto_page(3)
    assert pane.current_page == 3
    assert pane._photo_ref is None
    assert "etude.pdf" in pane.image_lbl.cget("text")

    # Selection state updates button text
    pane.update_selection_state({3})
    assert "p.3 in custom range" in pane.pick_btn.cget("text")
    pane.pick_btn.invoke()
    assert events["picked"] == [3]

    # Busy disables navigation/pick
    pane.set_busy(True)
    assert str(pane.pick_btn["state"]) == "disabled"
    pane.set_busy(False)

    # Clear PDF & switch theme
    pane.set_pdf(None, 0)
    assert pane.page_lbl.cget("text") == "No PDF loaded"
    assert not pane._nav_frame.winfo_manager()
    assert not pane.pick_btn.winfo_manager()
    pane.apply_theme(get_theme("dark"))
    pane.destroy()
    gc.collect()


@pytest.mark.parametrize("total_pages", [0, 1])
def test_pdf_preview_pane_theme_switch_after_dropping_page_image(root, tmp_path, total_pages):
    """Regression for #141: the label must never keep referencing a freed PhotoImage."""
    pane = PdfPreviewPane(
        root,
        on_browse=lambda: None,
        on_toggle_page=lambda _p: None,
        page_renderer=lambda *_args: Image.new("RGB", (120, 160), (255, 255, 255)),
    )
    pane.set_pdf(tmp_path / "etude.pdf", total_pages=1)
    assert str(pane.image_lbl.cget("image"))

    pane.set_pdf(tmp_path / "etude.pdf" if total_pages else None, total_pages=total_pages)
    gc.collect()
    pane.apply_theme(get_theme("light"))
    pane.apply_theme(get_theme("dark"))

    assert bool(str(pane.image_lbl.cget("image"))) is bool(total_pages)
    pane.destroy()


def test_render_caption_image_transparency_icon_dpi_and_font_fallback(monkeypatch):
    from PIL import ImageFont

    dark = get_theme("dark")
    plain_1x = render_caption_image("One instrument", fg=dark.text_muted, dpi_scale=1.0)
    assert plain_1x.mode == "RGBA"
    assert plain_1x.width > 30 and 10 <= plain_1x.height <= 22
    # Outer top-left corner stays transparent so it blends onto any button fill
    assert plain_1x.getpixel((0, 0))[3] == 0

    warn_1x = render_caption_image(
        "Experimental",
        fg=dark.warn_text,
        dpi_scale=1.0,
        bold=True,
        icon="warning",
    )
    warn_no_icon = render_caption_image("Experimental", fg=dark.warn_text, dpi_scale=1.0, bold=True)
    assert warn_1x.mode == "RGBA"
    assert warn_1x.width > warn_no_icon.width

    warn_15x = render_caption_image(
        "Experimental",
        fg=dark.warn_text,
        dpi_scale=1.5,
        bold=True,
        icon="warning",
    )
    assert warn_15x.width > warn_1x.width
    assert warn_15x.height > warn_1x.height

    # Deterministic fallback when Windows TrueType font files cannot be loaded
    orig_truetype = ImageFont.truetype
    rejected_paths: list[str] = []

    def _raise_for_file(font, *args, **kwargs):
        if isinstance(font, (str, Path)):
            rejected_paths.append(str(font))
            raise OSError("font unavailable")
        return orig_truetype(font, *args, **kwargs)

    monkeypatch.setattr(ImageFont, "truetype", _raise_for_file)
    fallback = render_caption_image("Experimental", fg=dark.warn_text, dpi_scale=1.0, bold=True, icon="warning")
    assert rejected_paths
    assert fallback.mode == "RGBA"
    assert fallback.width > 20 and fallback.height >= 10


def _collect_label_texts(widget: tk.Misc) -> list[str]:
    texts: list[str] = []
    if isinstance(widget, tk.Label):
        texts.append(str(widget.cget("text")))
    for child in widget.winfo_children():
        texts.extend(_collect_label_texts(child))
    return texts


def _find_label(widget: tk.Misc, text: str) -> tk.Label:
    if isinstance(widget, tk.Label) and str(widget.cget("text")) == text:
        return widget
    for child in widget.winfo_children():
        try:
            return _find_label(child, text)
        except LookupError:
            continue
    raise LookupError(f"Label {text!r} not found")


def test_release_notes_tooltip_lifecycle_content_and_states(root):
    opened: list[str] = []
    top = tk.Toplevel(root)
    top.withdraw()
    try:
        btn = tk.Button(top, text="↑ Update v0.8.0")
        btn.pack()
        top.update_idletasks()

        rich_notes = (
            "### Highlights\n"
            "* First highlight\n"
            "### Bug Fixes\n"
            "* First fix\n"
            "* Second fix\n"
            "* Third fix\n"
            "* Fourth fix\n"
            "* Fifth fix\n"
            "* Sixth fix\n"
            "* Seventh fix\n"
            "* Eighth fix\n"
        )
        info_rich = UpdateInfo(
            version="0.8.0",
            download_url="https://github.com/tomermayost/pdf2musescore/releases/download/v0.8.0/setup.exe",
            release_url="https://github.com/tomermayost/pdf2musescore/releases/tag/v0.8.0",
            notes=rich_notes,
        )
        tip = ReleaseNotesTooltip(
            btn,
            current_version="0.7.3",
            update_info=info_rich,
            store_mode=False,
            delay_ms=0,
            hide_delay_ms=40,
            palette=get_theme("light"),
            on_open_url=opened.append,
        )
        assert "What's new in v0.8.0" in tip.text
        assert "Highlights" in tip.text
        assert "• First highlight" in tip.text
        assert "… and 1 more change" in tip.text
        assert "1 more changes" not in tip.text

        # Show renders headings, bullets, singular truncation note, install hint, and clickable link
        tip.show()
        assert tip.tip_window is not None
        assert str(tip.tip_window.state()).lower() == "withdrawn"
        texts = _collect_label_texts(tip.tip_window)
        assert "Highlights" in texts
        assert "Bug Fixes" in texts
        assert "… and 1 more change" in texts
        assert "Click badge to install" in texts
        assert "Release notes ↗" in texts

        # Clicking the link invokes on_open_url and hides the open card; hover toggles accent color
        link_lbl = _find_label(tip.tip_window, "Release notes ↗")
        # Map tip window invisibly offscreen so Tk dispatches crossing events reliably
        tip.tip_window.wm_attributes("-alpha", 0.0)
        tip.tip_window.wm_geometry("+-2000+-2000")
        tip.tip_window.deiconify()
        tip.tip_window.update()
        link_lbl.event_generate("<Enter>", when="now")
        assert link_lbl.cget("foreground") == get_theme("light").accent_hover
        link_lbl.event_generate("<Leave>", when="now")
        assert link_lbl.cget("foreground") == get_theme("light").accent
        tip._on_release_notes_link_clicked()
        assert opened == [info_rich.release_url]
        assert tip.tip_window is None

        # set_palette updates while closed and re-renders while open
        tip.set_palette(get_theme("dark"))
        assert tip.tip_window is None
        assert tip.palette.is_dark is True
        tip.show()
        first_win = tip.tip_window
        tip.set_palette(get_theme("light"))
        assert tip.tip_window is not None and tip.tip_window is not first_win
        assert tip.palette.is_dark is False

        # set_update_info updates while open and switches to Store mode + plural truncation
        plural_notes = "\n".join(f"* Change {i}" for i in range(1, 11))
        info_store = UpdateInfo(
            version="0.9.0",
            download_url="https://github.com/tomermayost/pdf2musescore/releases/tag/v0.9.0",
            release_url="https://github.com/tomermayost/pdf2musescore/releases/tag/v0.9.0",
            notes=plural_notes,
        )
        tip.set_update_info(info_store, store_mode=True)
        assert tip.tip_window is not None
        store_texts = _collect_label_texts(tip.tip_window)
        assert "Store v0.7.3 → v0.9.0" in store_texts
        assert "Click badge to open Store" in store_texts
        assert "… and 2 more changes" in store_texts

        # Disabled badge state shows disabled footer copy
        btn.configure(state="disabled")
        tip.hide()
        tip.show()
        assert "Available after current task finishes" in _collect_label_texts(tip.tip_window)

        # set_update_info while closed with empty notes + HTTPS URL shows actionable GitHub fallback
        tip.hide()
        btn.configure(state="normal")
        info_empty_link = UpdateInfo(
            version="0.9.1",
            download_url="https://github.com/tomermayost/pdf2musescore/releases/tag/v0.9.1",
            release_url="https://github.com/tomermayost/pdf2musescore/releases/tag/v0.9.1",
            notes="",
        )
        tip.set_update_info(info_empty_link, store_mode=False)
        assert tip.tip_window is None
        assert "View them on GitHub" in tip.text
        tip.show()
        empty_texts = _collect_label_texts(tip.tip_window)
        assert any("could not be loaded inline" in t for t in empty_texts)
        assert "Release notes ↗" in empty_texts

        # Unsafe/empty release_url hides link and shows no-link fallback
        info_unsafe = UpdateInfo(
            version="0.9.2",
            download_url="http://evil.example/setup.exe",
            release_url="javascript:alert(1)",
            notes="",
        )
        tip.set_update_info(info_unsafe)
        assert "No release notes available" in tip.text
        unsafe_texts = _collect_label_texts(tip.tip_window)
        assert "No release notes available for this release." in unsafe_texts
        assert "Release notes ↗" not in unsafe_texts
        # Direct invocation with unsafe URL is a safe no-op
        opened.clear()
        tip._on_release_notes_link_clicked()
        assert opened == []
        assert tip.tip_window is not None

        # Destroy on non-target event does not hide; destroy on badge cancels timers and hides
        tip._on_widget_destroy(SimpleNamespace(widget=top))
        assert tip.tip_window is not None
        tip._schedule_hide()
        assert tip._hide_after_id is not None
        btn.destroy()
        assert tip.tip_window is None
        assert tip._hide_after_id is None
    finally:
        top.destroy()


def test_release_notes_tooltip_hover_bridge_and_pointer_checks(root, monkeypatch):
    top = tk.Toplevel(root)
    top.withdraw()
    try:
        btn = tk.Button(top, text="Update")
        btn.pack()
        top.update_idletasks()

        info = UpdateInfo("0.8.0", "https://example.com/setup.exe", "https://example.com/rel", notes="* Item A")
        tip = ReleaseNotesTooltip(btn, current_version="0.7.3", update_info=info, delay_ms=50, hide_delay_ms=50)

        # Leave badge while show timer is pending cancels pending show timer
        tip._schedule()
        assert tip._after_id is not None
        tip._on_leave()
        assert tip._after_id is None
        assert tip.tip_window is None

        # Open card, leave badge while pointer is inside card -> stays open
        tip.show()
        assert tip.tip_window is not None
        card = tip.tip_window
        monkeypatch.setattr(
            "pdf2musescore.ui_widgets._point_in_widget",
            lambda widget, px, py: widget is card and (px, py) == (500, 500),
        )
        monkeypatch.setattr(btn, "winfo_pointerxy", lambda: (500, 500))
        tip._on_leave()
        assert tip._hide_after_id is not None
        tip._hide_if_pointer_outside()
        assert tip.tip_window is card

        # Enter badge while already open cancels pending hide timer
        tip._schedule_hide()
        assert tip._hide_after_id is not None
        tip._schedule()
        assert tip._hide_after_id is None
        assert tip.tip_window is card

        # Enter card cancels pending hide timer; leave card with pointer outside both closes card
        tip._schedule_hide()
        assert tip._hide_after_id is not None
        tip._cancel_hide()
        assert tip._hide_after_id is None
        monkeypatch.setattr(btn, "winfo_pointerxy", lambda: (9999, 9999))
        tip.hide_delay_ms = 0
        tip._schedule_hide()
        assert tip.tip_window is None

        # winfo_pointerxy TclError closes cleanly
        tip.show()
        monkeypatch.setattr(btn, "winfo_pointerxy", lambda: (_ for _ in ()).throw(tk.TclError("no pointer")))
        tip._hide_if_pointer_outside()
        assert tip.tip_window is None

        # Real _point_in_widget bounds check (inside, boundary, outside, TclError)
        box = SimpleNamespace(
            winfo_rootx=lambda: 100,
            winfo_rooty=lambda: 200,
            winfo_width=lambda: 50,
            winfo_height=lambda: 30,
        )
        assert _point_in_widget(box, 100, 200) is True
        assert _point_in_widget(box, 149, 229) is True
        assert _point_in_widget(box, 150, 229) is False
        assert _point_in_widget(box, 120, 230) is False
        broken = SimpleNamespace(winfo_rootx=lambda: (_ for _ in ()).throw(tk.TclError("destroyed")))
        assert _point_in_widget(broken, 10, 10) is False

        # _schedule_hide falls back to immediate hide if widget.after raises TclError
        tip.show()
        tip.hide_delay_ms = 50
        monkeypatch.setattr(btn, "after", lambda *_a, **_kw: (_ for _ in ()).throw(tk.TclError("closing")))
        tip._schedule_hide()
        assert tip.tip_window is None

        # ToolTip._on_leave hides immediately on base ToolTip
        base_tip = ToolTip(btn, "Plain tooltip", delay_ms=0)
        base_tip.show()
        assert base_tip.tip_window is not None
        base_tip._on_leave()
        assert base_tip.tip_window is None
    finally:
        top.destroy()


def test_release_notes_tooltip_escape_configure_unmap_focus_and_positioning(root, monkeypatch):
    top = tk.Toplevel(root)
    top.attributes("-alpha", 0.0)
    top.geometry("300x120+-2000+-2000")
    esc_hits: list[str] = []
    top.bind("<Escape>", lambda _e: esc_hits.append("root_esc"), add="+")
    try:
        btn = tk.Button(top, text="Update")
        btn.pack()
        entry = tk.Entry(top)
        entry.pack()
        top.deiconify()
        top.update()
        top.focus_force()
        top.update()

        info = UpdateInfo("0.8.0", "https://example.com/setup.exe", "https://example.com/rel", notes="* Fix A\n* Fix B")
        tip = ReleaseNotesTooltip(btn, current_version="0.7.3", update_info=info, delay_ms=0)

        # C1 regression: pre-existing <Escape> handler still fires across multiple show/hide cycles
        for _ in range(3):
            tip.show()
            assert tip.tip_window is not None
            before = len(esc_hits)
            top.event_generate("<Escape>")
            top.update()
            assert tip.tip_window is None
            assert len(esc_hits) == before + 1

        # Escape while already closed still lets pre-existing handler fire cleanly
        before = len(esc_hits)
        top.event_generate("<Escape>")
        top.update()
        assert len(esc_hits) == before + 1

        # Focused child <Escape> dismisses open card and still invokes pre-existing handler
        tip.show()
        entry.focus_set()
        top.update()
        before = len(esc_hits)
        entry.event_generate("<Escape>")
        top.update()
        assert tip.tip_window is None
        assert len(esc_hits) == before + 1

        # M1 regression: child <Configure> and child <FocusOut> keep the open card visible
        tip.show()
        tip._on_toplevel_configure(SimpleNamespace(widget=entry))
        tip._on_toplevel_focus_out(SimpleNamespace(widget=entry))
        assert tip.tip_window is not None

        # Toplevel <Configure> without geometry change keeps card open; geometry change dismisses it
        tip._on_toplevel_configure(SimpleNamespace(widget=top))
        assert tip.tip_window is not None
        orig_read_geom = tip._read_toplevel_geom
        geom_override: list[tuple[int, int, int, int] | None] = [(999, 999, 300, 120)]
        monkeypatch.setattr(
            tip,
            "_read_toplevel_geom",
            lambda: geom_override[0] if geom_override[0] is not None else orig_read_geom(),
        )
        tip._on_toplevel_configure(SimpleNamespace(widget=top))
        assert tip.tip_window is None

        # Restore geometry reader and verify <Unmap> on toplevel dismisses card
        geom_override[0] = None
        tip.show()
        tip._on_toplevel_unmap(SimpleNamespace(widget=entry))
        assert tip.tip_window is not None
        tip._on_toplevel_unmap(SimpleNamespace(widget=top))
        assert tip.tip_window is None

        # Toplevel <FocusOut> with focus remaining inside app keeps card open; None dismisses it
        tip.show()
        monkeypatch.setattr(top, "focus_displayof", lambda: entry)
        tip._on_toplevel_focus_out(SimpleNamespace(widget=top))
        tip._check_focus_lost()
        assert tip.tip_window is not None

        monkeypatch.setattr(top, "focus_displayof", lambda: None)
        tip._on_toplevel_focus_out(SimpleNamespace(widget=top))
        tip._check_focus_lost()
        assert tip.tip_window is None

        # focus_displayof() raising KeyError (Combobox popdown quirk) dismisses cleanly without crashing
        tip.show()
        monkeypatch.setattr(top, "focus_displayof", lambda: (_ for _ in ()).throw(KeyError("popdown")))
        tip._check_focus_lost()
        assert tip.tip_window is None

        # Flip-above positioning when near bottom of work area, clamped to work_top + margin
        monkeypatch.setattr("pdf2musescore.ui_widgets.get_monitor_work_area", lambda _w: (0, 100, 400, 220))
        monkeypatch.setattr(btn, "winfo_rootx", lambda: 350)
        monkeypatch.setattr(btn, "winfo_rooty", lambda: 200)
        monkeypatch.setattr(btn, "winfo_width", lambda: 40)
        monkeypatch.setattr(btn, "winfo_height", lambda: 20)
        tip.show()
        assert tip.tip_window is not None
        geom = tip.tip_window.wm_geometry()
        # Geometry format: WxH+X+Y
        parts = geom.split("+")
        pos_x, pos_y = int(parts[1]), int(parts[2])
        assert pos_x >= 8
        assert pos_y >= 108  # work_top (100) + margin (8)
        tip.hide()

        # When get_monitor_work_area returns None, positioning falls back cleanly without crashing
        monkeypatch.setattr("pdf2musescore.ui_widgets.get_monitor_work_area", lambda _w: None)
        tip.show()
        assert tip.tip_window is not None
        tip.hide()
    finally:
        top.destroy()

