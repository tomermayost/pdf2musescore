"""Reusable studio desktop UI widgets: ToolTip, CollapsibleSection, and PdfPreviewPane."""

from __future__ import annotations

import logging
import math
import os
import tkinter as tk
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageDraw, ImageFont, ImageTk

from .engines.homr_engine import is_image_file, load_pil_image_rgb
from .release_notes import ReleaseNotesSummary, parse_release_notes
from .ui_theme import THEMES, ThemePalette, get_assets_dir, get_monitor_work_area
from .updater import UpdateInfo, is_https_url

log = logging.getLogger(__name__)


def _cancel_after(widget: tk.Misc, after_id: str | None) -> None:
    if after_id:
        try:
            widget.after_cancel(after_id)
        except Exception:
            pass


def _point_in_widget(widget: tk.Misc, px: int, py: int) -> bool:
    try:
        x0 = widget.winfo_rootx()
        y0 = widget.winfo_rooty()
        w = widget.winfo_width()
        h = widget.winfo_height()
    except tk.TclError:
        return False
    return x0 <= px < x0 + w and y0 <= py < y0 + h


def _load_ui_font(size_px: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp Windows UI font for rendered button captions, falling back to Pillow's default font."""
    fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates = ("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")
    for name in candidates:
        candidate = fonts_dir / name
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size=size_px)
            except Exception as exc:
                log.debug("UI caption font %s unavailable: %s", candidate, exc)
    try:
        return ImageFont.load_default(size=size_px)
    except TypeError:  # pragma: no cover - Pillow < 10.1
        return ImageFont.load_default()


def _draw_warning_triangle(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    size: float,
    fg: str,
    stroke: int,
) -> None:
    """Draw a crisp vector warning triangle with an exclamation mark inside ``(x0, y0, size)``."""
    cx = x0 + size / 2.0
    top = (cx, y0 + stroke * 0.5)
    bottom_left = (x0 + stroke * 0.5, y0 + size - stroke * 0.5)
    bottom_right = (x0 + size - stroke * 0.5, y0 + size - stroke * 0.5)
    draw.polygon([top, bottom_right, bottom_left], outline=fg, width=stroke)
    ex_top = y0 + size * 0.36
    ex_bot = y0 + size * 0.66
    draw.line([(cx, ex_top), (cx, ex_bot)], fill=fg, width=stroke)
    dot_r = max(1.0, stroke * 0.55)
    dot_cy = y0 + size * 0.80
    draw.ellipse((cx - dot_r, dot_cy - dot_r, cx + dot_r, dot_cy + dot_r), fill=fg)


def render_caption_image(
    text: str,
    *,
    fg: str,
    dpi_scale: float = 1.0,
    font_pt: float = 8.0,
    top_gap: int = 2,
    bold: bool = False,
    icon: str | None = None,
) -> Image.Image:
    """Render an antialiased RGBA subtitle line suitable for ``ttk.Button(..., compound='bottom')``."""
    scale = max(1.0, min(2.25, float(dpi_scale)))
    ss = 2  # 2x supersampling for crisp edges and text
    font_px = max(9, int(round(font_pt * (96.0 / 72.0) * scale)))
    font = _load_ui_font(font_px * ss, bold=bold)

    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1), (0, 0, 0, 0)))
    bbox = probe.textbbox((0, 0), text, font=font)
    ref_bbox = probe.textbbox((0, 0), "Agp", font=font)
    text_w = max(1, bbox[2] - bbox[0])
    line_h = max(1, ref_bbox[3] - ref_bbox[1])

    pad_x = max(2, int(round(2 * scale))) * ss
    top_pad = max(0, int(round(top_gap * scale))) * ss
    bot_pad = max(1, int(round(1 * scale))) * ss

    icon_size = 0
    icon_gap = 0
    if icon == "warning":
        icon_size = max(1, int(round(line_h * 0.86)))
        icon_gap = max(3, int(round(4 * scale))) * ss

    total_w = pad_x * 2 + icon_size + icon_gap + text_w
    total_h = top_pad + line_h + bot_pad

    canvas = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    cur_x = float(pad_x)
    if icon == "warning":
        iy = top_pad + (line_h - icon_size) / 2.0
        _draw_warning_triangle(draw, cur_x, iy, float(icon_size), fg, max(2, int(round(1.15 * scale * ss))))
        cur_x += icon_size + icon_gap

    tx = cur_x - bbox[0]
    ty = top_pad - ref_bbox[1]
    draw.text((tx, ty), text, font=font, fill=fg)

    out_w = max(1, int(round(total_w / ss)))
    out_h = max(1, int(round(total_h / ss)))
    return canvas.resize((out_w, out_h), Image.Resampling.LANCZOS)


def render_pdf_page_image(
    pdf: Path,
    page_number: int,
    max_size: tuple[int, int] = (240, 325),
) -> Image.Image:
    """Render a 1-based page from ``pdf`` (or image file) into a bounded RGB PIL Image."""
    path = Path(pdf)
    if is_image_file(path):
        rgb = load_pil_image_rgb(path, page_number=page_number)
        rgb.thumbnail(max_size, Image.Resampling.LANCZOS)
        return rgb

    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(path))
    page = None
    bitmap = None
    pil_img = None
    try:
        total = len(doc)
        if page_number < 1 or page_number > total:
            raise ValueError(f"Page {page_number} out of range (1..{total})")
        page = doc[page_number - 1]
        w_pt, h_pt = page.get_size()
        if (
            isinstance(w_pt, bool)
            or isinstance(h_pt, bool)
            or not math.isfinite(w_pt)
            or not math.isfinite(h_pt)
            or w_pt <= 0
            or h_pt <= 0
        ):
            raise ValueError(f"Invalid PDF page dimensions: {w_pt}x{h_pt} pt")
        max_w, max_h = max(1, int(max_size[0])), max(1, int(max_size[1]))
        raw_scale = 2.0 * min(max_w / w_pt, max_h / h_pt)
        scale = min(1.5, raw_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Invalid PDF preview render scale: {scale!r} for {w_pt}x{h_pt} pt")
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil()
        log.debug(
            "Preview rendered %s page %d/%d (%.1fx%.1f pt, scale=%.3f -> %dx%d px)",
            path.name,
            page_number,
            total,
            w_pt,
            h_pt,
            scale,
            pil_img.width,
            pil_img.height,
        )
        rgb = pil_img.convert("RGB")
        rgb.thumbnail(max_size, Image.Resampling.LANCZOS)
        return rgb
    finally:
        if pil_img is not None and hasattr(pil_img, "close"):
            try:
                pil_img.close()
            except Exception:
                pass
        if bitmap is not None and hasattr(bitmap, "close"):
            try:
                bitmap.close()
            except Exception:
                pass
        if page is not None:
            try:
                page.close()
            except Exception:
                pass
        try:
            doc.close()
        except Exception:
            pass


class ToolTip:
    """Modern delayed dark-slate hover tooltip with bold title, body copy, and screen clamping."""

    def __init__(
        self,
        widget: tk.Widget,
        text: str,
        delay_ms: int = 350,
        palette: ThemePalette | None = None,
    ) -> None:
        self.widget = widget
        self.text = text
        self.delay_ms = max(0, int(delay_ms))
        self.palette = palette or THEMES["light"]
        self.tip_window: tk.Toplevel | None = None
        self._after_id: str | None = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._on_leave, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")

    def _on_leave(self, _event: tk.Event | None = None) -> None:
        self.hide(_event)

    def set_palette(self, palette: ThemePalette) -> None:
        self.palette = palette

    def set_text(self, text: str) -> None:
        """Update tooltip copy cleanly, refreshing the popup if currently visible."""
        if self.text == text:
            return
        was_open = self.tip_window is not None
        if was_open:
            self.hide()
        self.text = text
        if was_open and self.text:
            self.show()

    def _schedule(self, _event: tk.Event | None = None) -> None:
        if self.tip_window is not None or not self.text:
            return
        _cancel_after(self.widget, self._after_id)
        if self.delay_ms <= 0:
            self.show()
        else:
            self._after_id = self.widget.after(self.delay_ms, self.show)

    def show(self, _event: tk.Event | None = None) -> None:
        _cancel_after(self.widget, self._after_id)
        self._after_id = None
        if self.tip_window is not None or not self.text:
            return
        try:
            x = self.widget.winfo_rootx() + 14
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        except tk.TclError:
            return

        tw = tk.Toplevel(self.widget)
        parent_withdrawn = False
        try:
            parent_withdrawn = str(self.widget.winfo_toplevel().state()).lower() == "withdrawn"
        except Exception:
            parent_withdrawn = False
        if parent_withdrawn:
            tw.withdraw()
            log.debug("Withdrawing tooltip window while parent toplevel is withdrawn")
        tw.wm_overrideredirect(True)

        p = self.palette
        outer = tk.Frame(
            tw,
            background=p.tooltip_bg,
            highlightbackground=p.border_strong,
            highlightthickness=1,
            padx=10,
            pady=8,
        )
        outer.pack()

        lines = self.text.split("\n", 1)
        title_text = lines[0].strip()
        body_text = lines[1].strip() if len(lines) > 1 else ""

        tk.Label(
            outer,
            text=title_text,
            justify="left",
            background=p.tooltip_bg,
            foreground=p.tooltip_fg,
            font=("Segoe UI", 9, "bold"),
            wraplength=360,
            anchor="w",
        ).pack(anchor="w")

        if body_text:
            tk.Label(
                outer,
                text=body_text,
                justify="left",
                background=p.tooltip_bg,
                foreground=p.tooltip_muted,
                font=("Segoe UI", 8),
                wraplength=360,
                anchor="w",
                pady=2,
            ).pack(anchor="w", pady=(3, 0))

        # Clamp tooltip inside current screen bounds so edges are never cut off
        tw.update_idletasks()
        try:
            req_w = max(tw.winfo_reqwidth(), 120)
            req_h = max(tw.winfo_reqheight(), 40)
            scr_w = self.widget.winfo_screenwidth()
            scr_h = self.widget.winfo_screenheight()
            if scr_w > 0:
                x = max(8, min(x, scr_w - req_w - 8))
            if scr_h > 0 and y + req_h > scr_h - 8:
                y = max(8, self.widget.winfo_rooty() - req_h - 6)
        except tk.TclError:
            pass

        tw.wm_geometry(f"+{x}+{y}")
        self.tip_window = tw

    def hide(self, _event: tk.Event | None = None) -> None:
        _cancel_after(self.widget, self._after_id)
        self._after_id = None
        if self.tip_window is not None:
            try:
                self.tip_window.destroy()
            except Exception:
                pass
            self.tip_window = None


class ReleaseNotesTooltip(ToolTip):
    """Interactive T3-Code-inspired release notes hover card anchored to the Update badge."""

    def __init__(
        self,
        widget: tk.Widget,
        *,
        current_version: str,
        update_info: UpdateInfo,
        store_mode: bool = False,
        delay_ms: int = 280,
        hide_delay_ms: int = 240,
        palette: ThemePalette | None = None,
        ui_font: str = "Segoe UI",
        on_open_url: Callable[[str], None] | None = None,
    ) -> None:
        self.current_version = current_version
        self.update_info = update_info
        self.store_mode = bool(store_mode)
        self.hide_delay_ms = max(0, int(hide_delay_ms))
        self.ui_font = ui_font
        self._on_open_url = on_open_url
        self._hide_after_id: str | None = None
        self._focus_check_after_id: str | None = None
        self._shown_toplevel_geom: tuple[int, int, int, int] | None = None
        self._summary: ReleaseNotesSummary = parse_release_notes(update_info.notes)

        super().__init__(widget, self._format_plain_text(), delay_ms=delay_ms, palette=palette)

        widget.bind("<Destroy>", self._on_widget_destroy, add="+")
        self._toplevel: tk.Misc | None = None
        try:
            self._toplevel = widget.winfo_toplevel()
        except tk.TclError:
            self._toplevel = None
        if self._toplevel is not None:
            self._toplevel.bind("<Configure>", self._on_toplevel_configure, add="+")
            self._toplevel.bind("<Unmap>", self._on_toplevel_unmap, add="+")
            self._toplevel.bind("<FocusOut>", self._on_toplevel_focus_out, add="+")
            self._toplevel.bind("<Escape>", self._on_escape, add="+")

    def _format_plain_text(self) -> str:
        info = self.update_info
        version_span = (
            f"Store v{self.current_version} → v{info.version}"
            if self.store_mode
            else f"v{self.current_version} → v{info.version}"
        )
        lines = [f"What's new in v{info.version} ({version_span})"]
        if self._summary.sections:
            for section in self._summary.sections:
                if section.heading:
                    lines.append(section.heading)
                for item in section.items:
                    lines.append(f"• {item}")
            if self._summary.truncated_count > 0:
                suffix = "s" if self._summary.truncated_count != 1 else ""
                lines.append(f"… and {self._summary.truncated_count} more change{suffix}")
        elif is_https_url(info.release_url) and self._on_open_url is not None:
            lines.append("Release notes could not be loaded inline. View them on GitHub.")
        else:
            lines.append("No release notes available for this release.")
        return "\n".join(lines)

    def set_update_info(self, update_info: UpdateInfo, *, store_mode: bool | None = None) -> None:
        self.update_info = update_info
        if store_mode is not None:
            self.store_mode = bool(store_mode)
        self._summary = parse_release_notes(update_info.notes)
        self.text = self._format_plain_text()
        if self.tip_window is not None:
            self.hide()
            self.show()

    def set_palette(self, palette: ThemePalette) -> None:
        self.palette = palette
        if self.tip_window is not None:
            self.hide()
            self.show()

    def _cancel_hide(self, _event: tk.Event | None = None) -> None:
        _cancel_after(self.widget, self._hide_after_id)
        self._hide_after_id = None

    def _schedule(self, _event: tk.Event | None = None) -> None:
        self._cancel_hide()
        if self.tip_window is not None or not self.text:
            return
        _cancel_after(self.widget, self._after_id)
        self._after_id = None
        if self.delay_ms <= 0:
            self.show()
        else:
            self._after_id = self.widget.after(self.delay_ms, self.show)

    def _on_leave(self, _event: tk.Event | None = None) -> None:
        _cancel_after(self.widget, self._after_id)
        self._after_id = None
        if self.tip_window is not None:
            self._schedule_hide()

    def _schedule_hide(self, _event: tk.Event | None = None) -> None:
        self._cancel_hide()
        if self.hide_delay_ms <= 0:
            self._hide_if_pointer_outside()
        else:
            try:
                self._hide_after_id = self.widget.after(self.hide_delay_ms, self._hide_if_pointer_outside)
            except tk.TclError:
                self.hide()

    def _hide_if_pointer_outside(self) -> None:
        self._hide_after_id = None
        if self.tip_window is None:
            return
        try:
            px, py = self.widget.winfo_pointerxy()
        except tk.TclError:
            self.hide()
            return
        if _point_in_widget(self.widget, px, py) or _point_in_widget(self.tip_window, px, py):
            return
        self.hide()

    def _read_toplevel_geom(self) -> tuple[int, int, int, int] | None:
        if self._toplevel is None:
            return None
        try:
            return (
                self._toplevel.winfo_rootx(),
                self._toplevel.winfo_rooty(),
                self._toplevel.winfo_width(),
                self._toplevel.winfo_height(),
            )
        except tk.TclError:
            return None

    def _on_widget_destroy(self, event: tk.Event | None = None) -> None:
        if event is None or event.widget is self.widget:
            self.hide()

    def _on_toplevel_configure(self, event: tk.Event | None = None) -> None:
        if self.tip_window is None or event is None or event.widget is not self._toplevel:
            return
        current = self._read_toplevel_geom()
        if current is not None and self._shown_toplevel_geom is not None and current != self._shown_toplevel_geom:
            self.hide()

    def _on_toplevel_unmap(self, event: tk.Event | None = None) -> None:
        if self.tip_window is None or event is None or event.widget is not self._toplevel:
            return
        self.hide()

    def _on_toplevel_focus_out(self, event: tk.Event | None = None) -> None:
        if self.tip_window is None or event is None or event.widget is not self._toplevel:
            return
        if self._toplevel is None:
            return
        _cancel_after(self._toplevel, self._focus_check_after_id)
        try:
            self._focus_check_after_id = self._toplevel.after_idle(self._check_focus_lost)
        except tk.TclError:
            self._focus_check_after_id = None

    def _check_focus_lost(self) -> None:
        self._focus_check_after_id = None
        if self.tip_window is None or self._toplevel is None:
            return
        try:
            focused = self._toplevel.focus_displayof()
        except (KeyError, tk.TclError):
            focused = None
        if focused is None:
            self.hide()

    def _on_escape(self, _event: tk.Event | None = None) -> None:
        if self.tip_window is not None:
            self.hide()
        return None

    def _on_release_notes_link_clicked(self, _event: tk.Event | None = None) -> None:
        url = self.update_info.release_url
        callback = self._on_open_url
        if callback is None or not is_https_url(url):
            return
        self.hide()
        log.debug("Opening release notes URL from tooltip: %s", url)
        callback(url)

    def show(self, _event: tk.Event | None = None) -> None:
        _cancel_after(self.widget, self._after_id)
        self._after_id = None
        self._cancel_hide()
        if self.tip_window is not None or not self.text:
            return
        try:
            btn_x = self.widget.winfo_rootx()
            btn_y = self.widget.winfo_rooty()
            btn_w = self.widget.winfo_width()
            btn_h = self.widget.winfo_height()
        except tk.TclError:
            return

        try:
            dpi_scale = max(1.0, min(2.25, float(self.widget.winfo_fpixels("1i")) / 96.0))
        except Exception:
            dpi_scale = 1.0

        def _px(value: float) -> int:
            return max(1, int(round(value * dpi_scale)))

        tw = tk.Toplevel(self.widget)
        parent_withdrawn = False
        try:
            parent_withdrawn = str(self.widget.winfo_toplevel().state()).lower() == "withdrawn"
        except Exception:
            parent_withdrawn = False
        if parent_withdrawn:
            tw.withdraw()
            log.debug("Withdrawing release notes tooltip while parent toplevel is withdrawn")
        tw.wm_overrideredirect(True)
        try:
            tw.wm_attributes("-topmost", True)
        except tk.TclError:
            pass

        tw.bind("<Enter>", self._cancel_hide, add="+")
        tw.bind("<Leave>", self._schedule_hide, add="+")

        p = self.palette
        info = self.update_info
        has_link = is_https_url(info.release_url) and self._on_open_url is not None
        wrap_px = _px(340)

        outer = tk.Frame(
            tw,
            background=p.card,
            highlightbackground=p.border_strong,
            highlightthickness=1,
        )
        outer.pack(fill="both", expand=True)

        tk.Frame(outer, background=p.warn_text, height=max(3, _px(3))).pack(fill="x")

        header = tk.Frame(outer, background=p.card, padx=_px(12), pady=_px(10))
        header.pack(fill="x")
        tk.Label(
            header,
            text=f"✦ What's new in v{info.version}",
            background=p.card,
            foreground=p.text,
            font=(self.ui_font, 9, "bold"),
            anchor="w",
        ).pack(side="left")

        pill_text = (
            f"Store v{self.current_version} → v{info.version}"
            if self.store_mode
            else f"v{self.current_version} → v{info.version}"
        )
        tk.Label(
            header,
            text=pill_text,
            background=p.pill_bg,
            foreground=p.pill_text,
            font=(self.ui_font, 8, "bold"),
            padx=_px(7),
            pady=_px(2),
        ).pack(side="right", padx=(_px(12), 0))

        tk.Frame(outer, background=p.border, height=1).pack(fill="x")

        body = tk.Frame(outer, background=p.card, padx=_px(12), pady=_px(10))
        body.pack(fill="x")

        if self._summary.sections:
            for sec_idx, section in enumerate(self._summary.sections):
                if section.heading:
                    tk.Label(
                        body,
                        text=section.heading,
                        background=p.card,
                        foreground=p.text_muted,
                        font=(self.ui_font, 8, "bold"),
                        justify="left",
                        anchor="w",
                        wraplength=wrap_px,
                    ).pack(anchor="w", pady=(_px(6) if sec_idx > 0 else 0, _px(3)))
                for item in section.items:
                    row = tk.Frame(body, background=p.card)
                    row.pack(fill="x", anchor="w", pady=(0, _px(3)))
                    tk.Label(
                        row,
                        text="•",
                        background=p.card,
                        foreground=p.warn_text,
                        font=(self.ui_font, 8, "bold"),
                        anchor="nw",
                    ).pack(side="left", padx=(0, _px(6)))
                    tk.Label(
                        row,
                        text=item,
                        background=p.card,
                        foreground=p.text,
                        font=(self.ui_font, 8),
                        justify="left",
                        anchor="w",
                        wraplength=max(120, wrap_px - _px(16)),
                    ).pack(side="left", fill="x", expand=True)
            if self._summary.truncated_count > 0:
                suffix = "s" if self._summary.truncated_count != 1 else ""
                tk.Label(
                    body,
                    text=f"… and {self._summary.truncated_count} more change{suffix}",
                    background=p.card,
                    foreground=p.text_subtle,
                    font=(self.ui_font, 8, "italic"),
                    anchor="w",
                ).pack(anchor="w", pady=(_px(3), 0))
        else:
            empty_msg = (
                "Release notes could not be loaded inline.\nClick 'Release notes ↗' below to view them on GitHub."
                if has_link
                else "No release notes available for this release."
            )
            tk.Label(
                body,
                text=empty_msg,
                background=p.card,
                foreground=p.text_muted,
                font=(self.ui_font, 8),
                justify="left",
                anchor="w",
                wraplength=wrap_px,
            ).pack(anchor="w")

        tk.Frame(outer, background=p.border, height=1).pack(fill="x")

        footer = tk.Frame(outer, background=p.card_alt, padx=_px(12), pady=_px(8))
        footer.pack(fill="x")

        try:
            is_disabled = str(self.widget.cget("state")) == "disabled"
        except tk.TclError:
            is_disabled = False

        if is_disabled:
            hint_text = "Available after current task finishes"
        elif self.store_mode:
            hint_text = "Click badge to open Store"
        else:
            hint_text = "Click badge to install"

        tk.Label(
            footer,
            text=hint_text,
            background=p.card_alt,
            foreground=p.text_subtle,
            font=(self.ui_font, 8),
            anchor="w",
        ).pack(side="left")

        if has_link:
            link_lbl = tk.Label(
                footer,
                text="Release notes ↗",
                background=p.card_alt,
                foreground=p.accent,
                font=(self.ui_font, 8, "underline"),
                cursor="hand2",
                takefocus=0,
            )
            link_lbl.pack(side="right", padx=(_px(12), 0))

            def _on_link_enter(_event: tk.Event) -> None:
                link_lbl.configure(foreground=p.accent_hover)

            def _on_link_leave(_event: tk.Event) -> None:
                link_lbl.configure(foreground=p.accent)

            link_lbl.bind("<Enter>", _on_link_enter, add="+")
            link_lbl.bind("<Leave>", _on_link_leave, add="+")
            link_lbl.bind("<Button-1>", self._on_release_notes_link_clicked, add="+")

        tw.update_idletasks()
        gap = max(4, _px(4))
        margin = max(8, _px(8))
        try:
            req_w = max(tw.winfo_reqwidth(), _px(260))
            req_h = max(tw.winfo_reqheight(), _px(80))
            x = btn_x + btn_w - req_w
            y = btn_y + btn_h + gap
            work = get_monitor_work_area(self.widget)
            if work is not None:
                work_left, work_top, work_right, work_bottom = work
                x = max(work_left + margin, min(x, work_right - req_w - margin))
                if y + req_h > work_bottom - margin:
                    y = btn_y - req_h - gap
                y = max(work_top + margin, y)
        except tk.TclError:
            x = btn_x + btn_w
            y = btn_y + btn_h + gap

        tw.wm_geometry(f"+{x}+{y}")
        self.tip_window = tw
        self._shown_toplevel_geom = self._read_toplevel_geom()
        log.debug(
            "ReleaseNotesTooltip shown for v%s at +%d+%d (%d item(s), %d truncated)",
            info.version,
            x,
            y,
            sum(len(s.items) for s in self._summary.sections),
            self._summary.truncated_count,
        )

    def hide(self, _event: tk.Event | None = None) -> None:
        _cancel_after(self.widget, self._after_id)
        self._after_id = None
        _cancel_after(self.widget, self._hide_after_id)
        self._hide_after_id = None
        if self._toplevel is not None:
            _cancel_after(self._toplevel, self._focus_check_after_id)
        self._focus_check_after_id = None
        self._shown_toplevel_geom = None
        if self.tip_window is not None:
            try:
                self.tip_window.destroy()
            except Exception:
                pass
            self.tip_window = None
            log.debug("ReleaseNotesTooltip hidden for v%s", self.update_info.version)


class CollapsibleSection(ttk.Frame):
    """Studio accordion drawer with chevron toggle, optional badge pill, and theme support."""

    def __init__(
        self,
        master: tk.Misc,
        title: str,
        expanded: bool = False,
        palette: ThemePalette | None = None,
        card_surface: bool = True,
        on_toggle: Callable[[bool], None] | None = None,
    ) -> None:
        self.palette = palette or THEMES["light"]
        self._card_surface = card_surface
        super().__init__(master, style="Card.TFrame" if card_surface else "App.TFrame")
        self._title = title
        self._expanded = bool(expanded)
        self._on_toggle = on_toggle
        self._badge_text: str = ""
        self._badge_tone: str = "accent"

        bg = self.palette.card if card_surface else self.palette.bg
        self.header_frame = tk.Frame(self, background=bg, cursor="hand2")
        self.header_frame.pack(fill="x")

        self.chevron_lbl = tk.Label(
            self.header_frame,
            text="▾" if self._expanded else "▸",
            background=bg,
            foreground=self.palette.text_muted,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.chevron_lbl.pack(side="left", padx=(0, 6))

        self.title_lbl = tk.Label(
            self.header_frame,
            text=title,
            background=bg,
            foreground=self.palette.text,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.title_lbl.pack(side="left")

        self.badge_lbl = tk.Label(
            self.header_frame,
            text="",
            background=self.palette.accent_soft,
            foreground=self.palette.accent,
            font=("Segoe UI", 8, "bold"),
            padx=7,
            pady=1,
            cursor="hand2",
        )

        for w in (self.header_frame, self.chevron_lbl, self.title_lbl, self.badge_lbl):
            w.bind("<Button-1>", self._on_click, add="+")

        self.content = ttk.Frame(self, style="Card.TFrame" if card_surface else "App.TFrame")
        if self._expanded:
            self.content.pack(fill="both", expand=True, pady=(8, 0))

    @property
    def is_expanded(self) -> bool:
        return self._expanded

    def _on_click(self, _event: tk.Event | None = None) -> None:
        self.toggle()

    def set_expanded(self, expanded: bool) -> None:
        want = bool(expanded)
        if want == self._expanded:
            return
        self._expanded = want
        self.chevron_lbl.configure(text="▾" if self._expanded else "▸")
        if self._expanded:
            self.content.pack(fill="both", expand=True, pady=(8, 0))
        else:
            self.content.pack_forget()
        if self._on_toggle is not None:
            self._on_toggle(self._expanded)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def set_badge(self, text: str, tone: str = "accent") -> None:
        cleaned = (text or "").strip()
        self._badge_text = cleaned
        self._badge_tone = tone
        if not cleaned:
            self.badge_lbl.pack_forget()
            return
        p = self.palette
        if tone == "danger":
            bg, fg = p.danger_soft, p.danger
        elif tone == "warn":
            bg, fg = p.warn_bg, p.warn_text
        else:
            bg, fg = p.accent_soft, p.accent
        self.badge_lbl.configure(text=cleaned, background=bg, foreground=fg)
        if not self.badge_lbl.winfo_manager():
            self.badge_lbl.pack(side="left", padx=(8, 0))

    def apply_theme(self, palette: ThemePalette) -> None:
        self.palette = palette
        bg = palette.card if self._card_surface else palette.bg
        self.configure(style="Card.TFrame" if self._card_surface else "App.TFrame")
        self.content.configure(style="Card.TFrame" if self._card_surface else "App.TFrame")
        self.header_frame.configure(background=bg)
        self.chevron_lbl.configure(background=bg, foreground=palette.text_muted)
        self.title_lbl.configure(background=bg, foreground=palette.text)
        if self._badge_text:
            self.set_badge(self._badge_text, tone=self._badge_tone)


class PdfPreviewPane(tk.Frame):
    """Elevated left-column card displaying live sheet-music page previews and page picking."""

    PREVIEW_W = 240
    PREVIEW_H = 310
    CACHE_LIMIT = 16

    def __init__(
        self,
        master: tk.Misc,
        on_browse: Callable[[], None],
        on_toggle_page: Callable[[int], None],
        page_renderer: Callable[[Path, int, tuple[int, int]], Image.Image] = render_pdf_page_image,
        palette: ThemePalette | None = None,
    ) -> None:
        self.palette = palette or THEMES["light"]
        super().__init__(
            master,
            background=self.palette.card,
            highlightbackground=self.palette.border,
            highlightthickness=1,
            padx=14,
            pady=12,
        )
        self.on_browse = on_browse
        self.on_toggle_page = on_toggle_page
        self.page_renderer = page_renderer

        self.pdf: Path | None = None
        self.total_pages: int = 0
        self.current_page: int = 1
        self._busy = False
        self._pick_enabled = True
        self._selected_pages: set[int] | None = None
        self._nav_visible: bool | None = None
        self._cache: OrderedDict[tuple[Path, int], Image.Image] = OrderedDict()
        self._photo_ref: ImageTk.PhotoImage | None = None
        self._emblem_ref: ImageTk.PhotoImage | None = None

        self._build()
        self.apply_theme(self.palette)

    def _build(self) -> None:
        self.header_lbl = ttk.Label(self, text="SHEET MUSIC PREVIEW", style="SectionHeader.TLabel")
        self.header_lbl.pack(anchor="w", pady=(0, 8))

        self.stage = tk.Frame(
            self,
            width=self.PREVIEW_W,
            height=self.PREVIEW_H,
            highlightthickness=1,
            cursor="hand2",
        )
        self.stage.pack_propagate(False)
        self.stage.pack(fill="both", expand=True)

        # Empty dropzone frame
        self.empty_frame = tk.Frame(self.stage, cursor="hand2")
        self.empty_center = tk.Frame(self.empty_frame, cursor="hand2")
        self.empty_center.pack(expand=True)
        self.empty_icon_lbl = tk.Label(self.empty_center, text="♪", font=("Segoe UI", 26, "bold"), cursor="hand2")
        try:
            png = get_assets_dir() / "icon.png"
            if png.is_file():
                emblem = Image.open(png).convert("RGBA")
                emblem.thumbnail((52, 52), Image.Resampling.LANCZOS)
                self._emblem_ref = ImageTk.PhotoImage(emblem, master=self)  # type: ignore[call-arg]
                self.empty_icon_lbl.configure(image=self._emblem_ref, text="")
        except Exception as exc:  # pragma: no cover - defensive icon fallback
            log.debug("Preview emblem fallback: %s", exc)
        self.empty_icon_lbl.pack(pady=(0, 10))

        self.empty_title_lbl = tk.Label(
            self.empty_center,
            text="Select or Drop Sheet Music",
            font=("Segoe UI", 9, "bold"),
            justify="center",
            wraplength=self.PREVIEW_W - 24,
            cursor="hand2",
        )
        self.empty_title_lbl.pack()

        self.empty_sub_lbl = tk.Label(
            self.empty_center,
            text="Drop one or more PDFs / photos here,\nclick, or press Ctrl+O\n(single part or batch of parts)",
            font=("Segoe UI", 8),
            justify="center",
            wraplength=self.PREVIEW_W - 20,
            cursor="hand2",
        )
        self.empty_sub_lbl.pack(pady=(6, 0))

        for w in (
            self.stage,
            self.empty_frame,
            self.empty_center,
            self.empty_icon_lbl,
            self.empty_title_lbl,
            self.empty_sub_lbl,
        ):
            w.bind("<Button-1>", self._handle_stage_click, add="+")

        # Image / fallback label for loaded PDFs
        self.image_lbl = tk.Label(self.stage, cursor="arrow", justify="center", wraplength=self.PREVIEW_W - 24)

        # Bottom navigation bar (packed only for multi-page documents)
        nav = ttk.Frame(self, style="Card.TFrame")
        self._nav_frame = nav
        self.prev_btn = ttk.Button(nav, text="◀", width=3, style="Secondary.TButton", command=self.go_prev)
        self.prev_btn.pack(side="left")
        self.page_lbl = ttk.Label(nav, text="No PDF loaded", style="Muted.TLabel", anchor="center")
        self.page_lbl.pack(side="left", fill="x", expand=True, padx=4)
        self.next_btn = ttk.Button(nav, text="▶", width=3, style="Secondary.TButton", command=self.go_next)
        self.next_btn.pack(side="right")

        self.pick_btn = ttk.Button(
            self,
            text="Include page in range",
            style="Secondary.TButton",
            command=lambda: self.on_toggle_page(self.current_page),
        )

        self._show_empty()
        self._sync_controls()

    def _handle_stage_click(self, _event: tk.Event | None = None) -> None:
        if not self._busy and self.pdf is None:
            self.on_browse()

    def _show_empty(self) -> None:
        self.image_lbl.pack_forget()
        self.empty_frame.pack(fill="both", expand=True)
        self.stage.configure(cursor="hand2")

    def _show_loaded(self) -> None:
        self.empty_frame.pack_forget()
        self.image_lbl.pack(fill="both", expand=True, padx=4, pady=4)
        self.stage.configure(cursor="arrow")

    def set_pdf(self, pdf: Path | None, total_pages: int = 0) -> None:
        self.pdf = pdf
        self.total_pages = max(0, int(total_pages))
        self.current_page = 1
        self._cache.clear()
        # Detach before dropping the reference: Tk raises on any later configure()
        # of a label that still names a deleted image (#141).
        self.image_lbl.configure(image="")
        self._photo_ref = None
        if pdf is None or self.total_pages <= 0:
            self._show_empty()
            self.page_lbl.configure(text="No PDF loaded")
        else:
            self._show_loaded()
            self._render_current_page()
        self._sync_controls()

    def _render_current_page(self) -> None:
        if self.pdf is None or self.total_pages <= 0:
            return
        self.page_lbl.configure(text=f"Page {self.current_page} of {self.total_pages}")
        key = (self.pdf, self.current_page)
        pil_img = self._cache.get(key)
        if pil_img is None:
            try:
                pil_img = self.page_renderer(
                    self.pdf,
                    self.current_page,
                    (self.PREVIEW_W - 14, self.PREVIEW_H - 14),
                )
                self._cache[key] = pil_img
                while len(self._cache) > self.CACHE_LIMIT:
                    self._cache.popitem(last=False)
            except Exception as exc:
                log.warning(
                    "Preview render fallback for %s page %s: %s",
                    self.pdf,
                    self.current_page,
                    exc,
                    exc_info=True,
                )
                self._photo_ref = None
                self.image_lbl.configure(
                    image="",
                    text=f"{self.pdf.name}\n\nPage {self.current_page} of {self.total_pages}",
                    font=("Segoe UI", 9, "bold"),
                )
                return
        else:
            self._cache.move_to_end(key)

        photo = ImageTk.PhotoImage(pil_img, master=self)  # type: ignore[call-arg]
        self._photo_ref = photo
        self.image_lbl.configure(image=photo, text="")

    def goto_page(self, page: int) -> None:
        if self.pdf is None or self.total_pages <= 0:
            return
        clamped = max(1, min(self.total_pages, int(page)))
        if clamped != self.current_page:
            self.current_page = clamped
            self._render_current_page()
            self._sync_controls()

    def go_prev(self) -> None:
        if self.pdf is not None and self.current_page > 1:
            self.goto_page(self.current_page - 1)

    def go_next(self) -> None:
        if self.pdf is not None and self.current_page < self.total_pages:
            self.goto_page(self.current_page + 1)

    def update_selection_state(self, selected_pages: set[int] | None) -> None:
        self._selected_pages = set(selected_pages) if selected_pages is not None else None
        self._sync_controls()

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._sync_controls()

    def set_pick_enabled(self, enabled: bool) -> None:
        self._pick_enabled = bool(enabled)
        self._sync_controls()

    def _sync_controls(self) -> None:
        has_pdf = self.pdf is not None and self.total_pages > 0
        is_multipage = has_pdf and self.total_pages > 1
        if is_multipage:
            if not self._nav_frame.winfo_manager():
                self._nav_frame.pack(fill="x", pady=(10, 4))
            if self._pick_enabled:
                if not self.pick_btn.winfo_manager():
                    self.pick_btn.pack(fill="x", pady=(4, 0))
            elif self.pick_btn.winfo_manager():
                self.pick_btn.pack_forget()
        else:
            if self._nav_frame.winfo_manager():
                self._nav_frame.pack_forget()
            if self.pick_btn.winfo_manager():
                self.pick_btn.pack_forget()
        if self._nav_visible != is_multipage:
            self._nav_visible = is_multipage
            log.debug(
                "Preview pane page controls %s (total_pages=%d)",
                "shown" if is_multipage else "hidden",
                self.total_pages,
            )

        nav_prev = "normal" if (has_pdf and not self._busy and self.current_page > 1) else "disabled"
        nav_next = "normal" if (has_pdf and not self._busy and self.current_page < self.total_pages) else "disabled"
        self.prev_btn.configure(state=nav_prev)
        self.next_btn.configure(state=nav_next)

        if not has_pdf:
            self.pick_btn.configure(text="Include page in range", style="Secondary.TButton", state="disabled")
            return

        pick_state = "disabled" if self._busy else "normal"
        if self._selected_pages is not None and self.current_page in self._selected_pages:
            self.pick_btn.configure(
                text=f"✓ p.{self.current_page} in custom range",
                style="PresetActive.TButton",
                state=pick_state,
            )
        else:
            self.pick_btn.configure(
                text=f"+ Pick p.{self.current_page} only" if self._selected_pages is None else f"+ Include p.{self.current_page}",
                style="Secondary.TButton",
                state=pick_state,
            )

    def apply_theme(self, palette: ThemePalette) -> None:
        self.palette = palette
        self.configure(background=palette.card, highlightbackground=palette.border)
        self.stage.configure(background=palette.preview_bg, highlightbackground=palette.border)
        self.empty_frame.configure(background=palette.preview_bg)
        self.empty_center.configure(background=palette.preview_bg)
        self.empty_icon_lbl.configure(background=palette.preview_bg, foreground=palette.accent)
        self.empty_title_lbl.configure(background=palette.preview_bg, foreground=palette.text)
        self.empty_sub_lbl.configure(background=palette.preview_bg, foreground=palette.text_muted)
        self.image_lbl.configure(background=palette.preview_bg, foreground=palette.text_muted)

    def destroy(self) -> None:
        self._photo_ref = None
        self._emblem_ref = None
        self._cache.clear()
        super().destroy()
