"""Themed in-app 'Best Results & Known Limitations' guide dialog and single-source copy."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Optional

from .ui_theme import ThemePalette, apply_windows_titlebar_theme, get_assets_dir

log = logging.getLogger(__name__)

GUIDE_DOCS_URL = "https://tomermayost.github.io/pdf2musescore/#expectations"

FULL_SCORE_BANNER_TEXT = (
    "✦  Full Score tip: Best on 5-line printed staves — scores with single-line percussion, "
    "hairpins, or fermatas still convert normally; those symbols are just skipped for now."
)

GUIDE_BUTTON_TOOLTIP = (
    "Best Results & Known Limitations (F1)\n"
    "See what homr AI reads best, what is currently skipped during scanning "
    "(single-line percussion, hairpins, fermatas), and tips for clean scores."
)


@dataclass(frozen=True)
class GuideItem:
    """Single bullet item displayed in a guide section."""

    title: str
    detail: str


@dataclass(frozen=True)
class GuideSection:
    """Column card section inside the in-app guide dialog."""

    key: str
    badge: str
    heading: str
    tone: str  # "success" | "warn"
    intro: str
    items: tuple[GuideItem, ...]


@dataclass(frozen=True)
class GuideContent:
    """Complete structured copy for the in-app Best Results & Known Limitations guide."""

    title: str
    subtitle: str
    sections: tuple[GuideSection, ...]
    expectations_badge: str
    expectations_text: str
    full_score_banner_text: str = FULL_SCORE_BANNER_TEXT


def get_guide_content() -> GuideContent:
    """Return the canonical in-app guide copy."""
    works_best = GuideSection(
        key="works_best",
        badge="✓  WORKS BEST ON",
        heading="Printed 5-Line Scores & Core Notation",
        tone="success",
        intro="",
        items=(
            GuideItem(
                title="5-line printed staves",
                detail=(
                    "Crisp digital PDFs, solo/piano parts, Multiple Parts (Batch) queues, and multi-staff "
                    "band & orchestral scores in Full Score (Conductor) mode."
                ),
            ),
            GuideItem(
                title="Core music notation",
                detail=(
                    "Notes, rhythms, beams, ties, slurs, repeats & voltas, dynamics, clefs, and key/time signatures."
                ),
            ),
            GuideItem(
                title="Smart score extras",
                detail=(
                    "Automatic instrument detection, playback transpositions (preserving keyless Timpani), "
                    "mid-page section titles, OCR tempo markings, and boxed/unboxed rehearsal marks."
                ),
            ),
            GuideItem(
                title="Scan presets",
                detail=(
                    "Clean PDF renders at crisp 400 DPI (500 DPI in Full Score); "
                    "use Faded Scan for light photocopies and Phone Photo for clear smartphone shots."
                ),
            ),
        ),
    )

    limitations = GuideSection(
        key="limitations",
        badge="⚠  CURRENT HOMR AI LIMITS",
        heading="Skipped During Scan or Unsupported",
        tone="warn",
        intro=(
            "It's completely fine if your score includes hairpins, fermatas, or single-line percussion — "
            "the rest of the score still converts normally; those items are simply not transcribed yet "
            "and can be added in MuseScore 4:"
        ),
        items=(
            GuideItem(
                title="Single-line percussion staves",
                detail=(
                    "Currently skipped by homr (e.g., Bass Drum, Cymbals, Tam-tam) — "
                    "5-line percussion staves still convert."
                ),
            ),
            GuideItem(
                title="Hairpins (cresc. / decresc.)",
                detail=(
                    "Crescendo (<) and decrescendo (>) wedges are safely ignored during scanning "
                    "and can be added in MuseScore afterward."
                ),
            ),
            GuideItem(
                title="Fermatas / pauses",
                detail=(
                    "Fermata symbols are skipped during scanning without affecting surrounding notes; "
                    "add them back in MuseScore."
                ),
            ),
            GuideItem(
                title="Handwritten sheet music",
                detail=(
                    "Not supported — handwritten manuscripts and blurry, low-contrast photos "
                    "cannot be read reliably."
                ),
            ),
        ),
    )

    return GuideContent(
        title="Best Results & Known Limitations",
        subtitle=(
            "PDF to MuseScore runs homr AI locally on your PC. Knowing what the model reads best — "
            "and which symbols are currently skipped — helps you get clean results fast."
        ),
        sections=(works_best, limitations),
        expectations_badge="ℹ  QUICK EXPECTATIONS",
        expectations_text=(
            "Dense full scores may still need minor touch-ups in MuseScore 4 after import "
            "(such as intricate divisi passages, ornaments, or dense ledger-line chords). "
            "Tip: test 1–2 pages first using the Pages box or preview picker."
        ),
        full_score_banner_text=FULL_SCORE_BANNER_TEXT,
    )


class GuideDialog:
    """Studio-themed modal/floating dialog displaying Best Results & Known Limitations."""

    def __init__(
        self,
        master: tk.Misc,
        palette: ThemePalette,
        ui_font: str,
        *,
        engine_version: str = "",
        content: Optional[GuideContent] = None,
        on_close: Optional[Callable[[], None]] = None,
        on_feedback: Optional[Callable[[], None]] = None,
        on_open_docs: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.master = master
        self.palette = palette
        self.ui_font = ui_font
        self.engine_version = (engine_version or "").strip()
        self.content = content if content is not None else get_guide_content()
        self._on_close = on_close
        self._on_feedback = on_feedback
        self._on_open_docs = on_open_docs
        self._closed = False

        self.cards: list[dict[str, Any]] = []
        self._bullet_labels: list[tk.Label] = []
        self._item_title_labels: list[tk.Label] = []
        self._item_detail_labels: list[tk.Label] = []

        self.window = tk.Toplevel(master)
        self.window.withdraw()
        self.window.title(f"{self.content.title} — PDF to MuseScore")
        self.window.resizable(False, False)

        try:
            ico_path = get_assets_dir() / "icon.ico"
            if ico_path.is_file():
                self.window.iconbitmap(default=str(ico_path))
        except Exception:
            pass

        self._build_ui()
        self.apply_theme(palette)
        self._position_and_show()
        log.info("Opened Tips & Limits guide dialog (homr=%s)", self.engine_version or "unknown")

    def _build_ui(self) -> None:
        p = self.palette
        c = self.content

        self.accent_bar = tk.Frame(self.window, bg=p.accent, height=4)
        self.accent_bar.pack(fill="x")

        self.body = ttk.Frame(self.window, style="Card.TFrame", padding=(20, 14, 20, 16))
        self.body.pack(fill="both", expand=True)

        hdr = ttk.Frame(self.body, style="Card.TFrame")
        hdr.pack(fill="x")

        self.title_lbl = tk.Label(
            hdr,
            text=f"✦  {c.title}",
            font=(self.ui_font, 12, "bold"),
            anchor="w",
        )
        self.title_lbl.pack(side="left")

        self.version_pill_lbl: Optional[tk.Label] = None
        if self.engine_version:
            self.version_pill_lbl = tk.Label(
                hdr,
                text=f"homr {self.engine_version}",
                font=(self.ui_font, 8, "bold"),
                padx=8,
                pady=2,
            )
            self.version_pill_lbl.pack(side="right", padx=(12, 0))

        self.subtitle_lbl = ttk.Label(
            self.body,
            text=c.subtitle,
            style="Muted.TLabel",
            wraplength=600,
            justify="left",
        )
        self.subtitle_lbl.pack(anchor="w", pady=(6, 12))

        columns = ttk.Frame(self.body, style="Card.TFrame")
        columns.pack(fill="both", expand=True)
        columns.columnconfigure(0, weight=1, uniform="guide")
        columns.columnconfigure(1, weight=1, uniform="guide")

        for idx, section in enumerate(c.sections):
            card_frame = tk.Frame(
                columns,
                highlightthickness=1,
                padx=12,
                pady=10,
            )
            pad_x = (0, 8) if idx == 0 else (8, 0)
            card_frame.grid(row=0, column=idx, sticky="nsew", padx=pad_x)

            badge_lbl = tk.Label(
                card_frame,
                text=section.badge,
                font=(self.ui_font, 8, "bold"),
                padx=8,
                pady=2,
            )
            badge_lbl.pack(anchor="w")

            heading_lbl = tk.Label(
                card_frame,
                text=section.heading,
                font=(self.ui_font, 10, "bold"),
                wraplength=275,
                justify="left",
                anchor="w",
            )
            heading_lbl.pack(anchor="w", pady=(6, 4))

            intro_lbl: Optional[tk.Label] = None
            if section.intro:
                intro_lbl = tk.Label(
                    card_frame,
                    text=section.intro,
                    font=(self.ui_font, 8),
                    wraplength=275,
                    justify="left",
                    anchor="w",
                )
                intro_lbl.pack(anchor="w", pady=(0, 6))

            items_frame = tk.Frame(card_frame)
            items_frame.pack(fill="both", expand=True, pady=(2, 0))

            for item in section.items:
                row = tk.Frame(items_frame)
                row.pack(fill="x", anchor="w", pady=(0, 6))

                dot_lbl = tk.Label(
                    row,
                    text="•",
                    font=(self.ui_font, 9, "bold"),
                    anchor="n",
                )
                dot_lbl.pack(side="left", anchor="n", padx=(0, 6))

                text_col = tk.Frame(row)
                text_col.pack(side="left", fill="x", expand=True)

                item_title = tk.Label(
                    text_col,
                    text=item.title,
                    font=(self.ui_font, 9, "bold"),
                    wraplength=260,
                    justify="left",
                    anchor="w",
                )
                item_title.pack(anchor="w")

                item_detail = tk.Label(
                    text_col,
                    text=item.detail,
                    font=(self.ui_font, 8),
                    wraplength=260,
                    justify="left",
                    anchor="w",
                )
                item_detail.pack(anchor="w", pady=(1, 0))

                self._bullet_labels.append(dot_lbl)
                self._item_title_labels.append(item_title)
                self._item_detail_labels.append(item_detail)

            self.cards.append(
                {
                    "section": section,
                    "frame": card_frame,
                    "badge": badge_lbl,
                    "heading": heading_lbl,
                    "intro": intro_lbl,
                    "items_frame": items_frame,
                    "bullet_rows": [
                        (dot, tc, tc.winfo_children()[0], tc.winfo_children()[1], row)
                        for row in items_frame.winfo_children()
                        for dot, tc in [row.winfo_children()]
                    ],
                }
            )

        self.expectations_frame = tk.Frame(
            self.body,
            highlightthickness=1,
            padx=12,
            pady=9,
        )
        self.expectations_frame.pack(fill="x", pady=(12, 14))

        self.expectations_title_lbl = tk.Label(
            self.expectations_frame,
            text=c.expectations_badge,
            font=(self.ui_font, 8, "bold"),
            anchor="w",
        )
        self.expectations_title_lbl.pack(anchor="w")

        self.expectations_body_lbl = tk.Label(
            self.expectations_frame,
            text=c.expectations_text,
            font=(self.ui_font, 8),
            wraplength=590,
            justify="left",
            anchor="w",
        )
        self.expectations_body_lbl.pack(anchor="w", pady=(3, 0))

        btn_row = ttk.Frame(self.body, style="Card.TFrame")
        btn_row.pack(fill="x")

        self.feedback_btn = ttk.Button(
            btn_row,
            text="Send Feedback",
            style="Secondary.TButton",
            command=self._handle_feedback,
        )
        self.feedback_btn.pack(side="left", padx=(0, 8))

        self.docs_btn = ttk.Button(
            btn_row,
            text="Online Docs",
            style="Secondary.TButton",
            command=self._handle_open_docs,
        )
        self.docs_btn.pack(side="left")

        self.got_it_btn = ttk.Button(
            btn_row,
            text="Got it",
            style="Primary.TButton",
            command=self.close,
        )
        self.got_it_btn.pack(side="right")

        self.window.got_it_btn = self.got_it_btn  # type: ignore[attr-defined]
        self.window.feedback_btn = self.feedback_btn  # type: ignore[attr-defined]
        self.window.docs_btn = self.docs_btn  # type: ignore[attr-defined]

        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Escape>", lambda _e: self.close())
        self.window.bind("<Return>", lambda _e: self.close())

    def _position_and_show(self) -> None:
        self.window.update_idletasks()
        w = max(640, self.window.winfo_reqwidth())
        h = self.window.winfo_reqheight()
        sw = max(w, self.window.winfo_screenwidth())
        sh = max(h, self.window.winfo_screenheight())
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 3)
        self.window.geometry(f"{w}x{h}+{x}+{y}")

        master_state = "normal"
        try:
            master_state = str(self.master.state()).lower()
        except Exception:
            pass
        if master_state != "withdrawn":
            apply_windows_titlebar_theme(self.window, self.palette.is_dark)
            self.window.deiconify()
            self.lift_and_focus()

    def is_open(self) -> bool:
        """Return True if the dialog window still exists."""
        if self._closed:
            return False
        try:
            return bool(self.window.winfo_exists())
        except Exception:
            return False

    def lift_and_focus(self) -> None:
        """Bring an existing guide dialog to the foreground and focus it."""
        if not self.is_open():
            return
        try:
            self.window.deiconify()
            self.window.lift()
            self.window.focus_force()
            log.debug("Focused existing Tips & Limits guide dialog")
        except Exception:
            pass

    def apply_theme(self, palette: ThemePalette) -> None:
        """Restyle every surface and label inside the guide dialog to match ``palette``."""
        self.palette = palette
        if self._closed:
            return
        try:
            if not self.window.winfo_exists():
                return
        except Exception:
            return

        self.window.configure(bg=palette.card)
        self.accent_bar.configure(bg=palette.accent)
        self.title_lbl.configure(background=palette.card, foreground=palette.text)
        if self.version_pill_lbl is not None:
            self.version_pill_lbl.configure(background=palette.pill_bg, foreground=palette.pill_text)

        for card_info in self.cards:
            section: GuideSection = card_info["section"]
            card_frame: tk.Frame = card_info["frame"]
            badge_lbl: tk.Label = card_info["badge"]
            heading_lbl: tk.Label = card_info["heading"]
            intro_lbl: Optional[tk.Label] = card_info["intro"]
            items_frame: tk.Frame = card_info["items_frame"]

            card_frame.configure(background=palette.card_alt, highlightbackground=palette.border)
            items_frame.configure(background=palette.card_alt)

            if section.tone == "warn":
                badge_bg, badge_fg = palette.warn_bg, palette.warn_text
                dot_fg = palette.warn_text
            else:
                badge_bg, badge_fg = palette.success_bg, palette.success_text
                dot_fg = palette.success_text if not palette.is_dark else "#34D399"

            badge_lbl.configure(background=badge_bg, foreground=badge_fg)
            heading_lbl.configure(background=palette.card_alt, foreground=palette.text)
            if intro_lbl is not None:
                intro_lbl.configure(background=palette.card_alt, foreground=palette.text_muted)

            for dot, tc, item_title, item_detail, row in card_info["bullet_rows"]:
                row.configure(background=palette.card_alt)
                tc.configure(background=palette.card_alt)
                dot.configure(background=palette.card_alt, foreground=dot_fg)
                item_title.configure(background=palette.card_alt, foreground=palette.text)
                item_detail.configure(background=palette.card_alt, foreground=palette.text_muted)

        exp_fg = "#DBEAFE" if palette.is_dark else "#1E40AF"
        self.expectations_frame.configure(background=palette.accent_soft, highlightbackground=palette.accent)
        self.expectations_title_lbl.configure(background=palette.accent_soft, foreground=exp_fg)
        self.expectations_body_lbl.configure(
            background=palette.accent_soft,
            foreground=palette.text if palette.is_dark else palette.text_muted,
        )

        try:
            if str(self.master.state()).lower() != "withdrawn":
                apply_windows_titlebar_theme(self.window, palette.is_dark)
        except Exception:
            pass
        log.debug("Applied %s theme to Tips & Limits guide dialog", palette.name)

    def _handle_feedback(self) -> None:
        log.debug("Guide dialog 'Send Feedback' clicked")
        cb = self._on_feedback
        self.close()
        if cb is not None:
            cb()

    def _handle_open_docs(self) -> None:
        log.info("Opening online expectations guide: %s", GUIDE_DOCS_URL)
        if self._on_open_docs is not None:
            self._on_open_docs(GUIDE_DOCS_URL)

    def close(self) -> None:
        """Close the guide dialog cleanly and invoke ``on_close`` once."""
        if self._closed:
            return
        self._closed = True
        try:
            if self.window.winfo_exists():
                self.window.destroy()
        except Exception:
            pass
        log.debug("Closed Tips & Limits guide dialog")
        if self._on_close is not None:
            self._on_close()
