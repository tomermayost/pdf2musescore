import gc
import tkinter as tk
from pathlib import Path

import pytest
from PIL import Image

from pdf2musescore.ui_theme import get_theme
from pdf2musescore.ui_widgets import (
    CollapsibleSection,
    PdfPreviewPane,
    ToolTip,
    render_caption_image,
    render_pdf_page_image,
)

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
