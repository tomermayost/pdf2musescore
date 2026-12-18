"""Conversion parameters (Section 2: Engine/Preprocessing & Section 3: Score Post-Processing)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

PREPROCESS_MODES = ("auto", "faded", "binarize", "none")
CLEF_CHOICES = ("auto", "treble", "bass", "alto", "tenor")
INSTRUMENT_PRESETS = ("auto", "Piano", "Trombone", "Violin", "Flute", "Trumpet", "Cello", "Clarinet", "Guitar")
DEFAULT_RENDER_DPI = 400
FULL_SCORE_DEFAULT_DPI = 500
FULL_SCORE_DEFAULT_WIDTH = 3840
FULL_SCORE_MIN_WIDTH = 1920
FULL_SCORE_MAX_WIDTH = 4800


@dataclass(frozen=True)
class ScanPreset:
    key: str
    label: str
    subtitle: str
    render_dpi: int
    preprocess_mode: str
    deskew: bool
    segnet_step_size: int
    min_notehead_size: int


SCAN_PRESETS: tuple[ScanPreset, ...] = (
    ScanPreset(
        key="clean",
        label="Clean PDF",
        subtitle="Digital & crisp scans",
        render_dpi=DEFAULT_RENDER_DPI,
        preprocess_mode="auto",
        deskew=False,
        segnet_step_size=320,
        min_notehead_size=4,
    ),
    ScanPreset(
        key="faded",
        label="Faded Scan",
        subtitle="Light ink & old copies",
        render_dpi=DEFAULT_RENDER_DPI,
        preprocess_mode="faded",
        deskew=True,
        segnet_step_size=240,
        min_notehead_size=4,
    ),
    ScanPreset(
        key="photo",
        label="Phone Photo",
        subtitle="Camera shots & shadows",
        render_dpi=DEFAULT_RENDER_DPI,
        preprocess_mode="binarize",
        deskew=True,
        segnet_step_size=240,
        min_notehead_size=5,
    ),
)


@dataclass(frozen=True)
class ParameterDoc:
    key: str
    section: str
    label: str
    default: str
    examples: str
    description: str


PARAMETER_DOCS: tuple[ParameterDoc, ...] = (
    # Section 2: PDF Rendering, Image Preprocessing & AI Engine
    ParameterDoc(
        key="render_dpi",
        section="2. PDF Rendering & AI Engine",
        label="Scan Quality (DPI)",
        default="400",
        examples="200 (faster / low RAM), 300 (lighter), 400 (recommended default), 500 (Full Score / tiny print)",
        description=(
            "Controls how closely the app zooms in on each PDF page (100-600). "
            "Keep at 400 for crisp accuracy on standard and dense sheet music "
            "(Full Score mode switches to 500 automatically). "
            "Lower to 300 or 200 if you want a faster conversion or lower memory use, "
            "or try 500 for very tiny print."
        ),
    ),
    ParameterDoc(
        key="preprocess_mode",
        section="2. PDF Rendering & AI Engine",
        label="Page Cleanup",
        default="auto",
        examples="auto, faded, binarize, none",
        description=(
            "Helps the app read difficult scans:\n"
            "  - auto: Best for normal, clean PDFs.\n"
            "  - faded: Darkens light or washed-out ink (great for old photocopies or faded scans).\n"
            "  - binarize: Turns the page pure black & white (great for phone camera photos with shadows).\n"
            "  - none: Uses the page picture as-is without any cleanup."
        ),
    ),
    ParameterDoc(
        key="deskew",
        section="2. PDF Rendering & AI Engine",
        label="Straighten Tilted Page",
        default="False",
        examples="Off (normal), On (straighten crooked scans)",
        description=(
            "Check this box if the sheet music was scanned or photographed slightly crooked. "
            "The app will automatically straighten the staff lines before reading the notes."
        ),
    ),
    ParameterDoc(
        key="segnet_step_size",
        section="2. PDF Rendering & AI Engine",
        label="Reading Thoroughness (px)",
        default="320",
        examples="320 (normal speed), 240 (more careful), 160 (most careful, slower)",
        description=(
            "The app reads the page in overlapping squares (80-320). Lower numbers (240 or 160) make the "
            "squares overlap more so notes near the edges aren't missed - helpful on crowded pages, though "
            "it takes a little longer."
        ),
    ),
    ParameterDoc(
        key="min_notehead_size",
        section="2. PDF Rendering & AI Engine",
        label="Smallest Note Size (px)",
        default="4",
        examples="3 (keep tiny grace notes), 4 (normal), 6 (ignore paper dust/specks)",
        description=(
            "Controls the smallest black dot (2-12) the app treats as a musical note. "
            "Lower to 3 if small grace notes are being missed; raise to 6 if dusty spots on the paper "
            "are turning into extra fake notes."
        ),
    ),
    # Section 3: Score Post-Processing (MusicXML / MuseScore)
    ParameterDoc(
        key="transpose_semitones",
        section="3. Score Post-Processing",
        label="Transpose (Half-Steps)",
        default="0",
        examples="0 (keep original), +2 (for Bb Trumpet/Clarinet/Tenor Sax), -12 (down 1 octave), +12 (up 1 octave)",
        description=(
            "Moves every note and the key signature up or down by the number of half-steps (semitones, -24 to +24) "
            "you enter."
        ),
    ),
    ParameterDoc(
        key="clef_override",
        section="3. Score Post-Processing",
        label="Clef",
        default="auto",
        examples="auto, treble, bass, alto, tenor",
        description=(
            "Keep at auto to use whatever clef is printed on the page, or pick a clef (bass or tenor for "
            "Trombone/Cello, treble for Violin/Flute, alto for Viola) if the scan misread the clef sign."
        ),
    ),
    ParameterDoc(
        key="instrument_name",
        section="3. Score Post-Processing",
        label="Instrument",
        default="auto",
        examples="auto, Piano, Trombone, Violin, Flute, Trumpet, Cello",
        description=(
            "Sets the instrument name and playback sound in MuseScore. Pick one from the list or type any "
            "instrument name you like."
        ),
    ),
    ParameterDoc(
        key="keep_line_breaks",
        section="3. Score Post-Processing",
        label="Keep Original Line Breaks",
        default="False",
        examples="Off (let MuseScore arrange lines automatically), On (lock line/page breaks to the PDF)",
        description=(
            "When turned off (recommended), removes forced system and page breaks so MuseScore flows "
            "measures neatly across lines and pages. Turn on only if you want every line and page to break "
            "in the exact same places as the original PDF."
        ),
    ),
    ParameterDoc(
        key="full_score",
        section="3. Score Post-Processing",
        label="Full Score (Conductor) — Experimental",
        default="False",
        examples="Off (Single Part / Multiple Parts Batch — recommended), On (Full Score — Experimental)",
        description=(
            "Experimental (still in development and may be unstable): Multi-staff mode for large band "
            "or orchestra conductor scores. Renders at 500 DPI, attempts to unify staves per page into "
            "one system, extract instrument names & abbreviations from the left margin, synchronize time "
            "signatures & measure counts, and preserve original pitch. Results on dense or complex scores "
            "may have alignment or recognition issues and require manual cleanup in MuseScore 4 — use "
            "Single Part or Multiple Parts (Batch) for the most reliable results."
        ),
    ),
    ParameterDoc(
        key="full_score_target_width",
        section="2. PDF Rendering & AI Engine",
        label="Full Score Width (px)",
        default="3840",
        examples="3840 (recommended for 20-35 staves), 2880 (faster, fewer staves), 4400 (very dense scores)",
        description=(
            "Target image width (1920-4800 px) fed to the AI engine in Full Score Mode (Experimental). "
            "Higher values keep dense multi-staff systems sharp; lower values use less RAM and convert faster."
        ),
    ),
)


class OptionsError(ValueError):
    """Raised when a conversion option is outside its valid range."""


@dataclass(frozen=True)
class ConversionOptions:
    # Section 2: PDF Rendering, Image Preprocessing & AI Engine
    render_dpi: int = DEFAULT_RENDER_DPI
    preprocess_mode: str = "auto"
    deskew: bool = False
    segnet_step_size: int = 320
    min_notehead_size: int = 4
    # Section 3: Score Post-Processing
    transpose_semitones: int = 0
    clef_override: str = "auto"
    instrument_name: str = "auto"
    keep_line_breaks: bool = False
    full_score: bool = False
    full_score_target_width: int = FULL_SCORE_DEFAULT_WIDTH

    def __post_init__(self) -> None:
        if not (100 <= int(self.render_dpi) <= 600):
            raise OptionsError(f"Render DPI must be between 100 and 600 (got {self.render_dpi})")
        mode = (self.preprocess_mode or "auto").strip().lower()
        if mode not in PREPROCESS_MODES:
            raise OptionsError(f"preprocess_mode must be one of {PREPROCESS_MODES} (got {self.preprocess_mode!r})")
        object.__setattr__(self, "preprocess_mode", mode)

        if not (80 <= int(self.segnet_step_size) <= 320):
            raise OptionsError(f"SegNet Tile Step must be between 80 and 320 px (got {self.segnet_step_size})")
        if not (2 <= int(self.min_notehead_size) <= 12):
            raise OptionsError(f"Min Notehead Size must be between 2 and 12 px (got {self.min_notehead_size})")
        if not (-24 <= int(self.transpose_semitones) <= 24):
            raise OptionsError(
                f"Transpose semitones must be between -24 and +24 (got {self.transpose_semitones})"
            )

        clef = (self.clef_override or "auto").strip().lower()
        if clef not in CLEF_CHOICES:
            raise OptionsError(f"Clef override must be one of {CLEF_CHOICES} (got {self.clef_override!r})")
        object.__setattr__(self, "clef_override", clef)

        inst = (self.instrument_name or "auto").strip()
        object.__setattr__(self, "instrument_name", inst if inst else "auto")

        object.__setattr__(self, "full_score", bool(self.full_score))
        if not (FULL_SCORE_MIN_WIDTH <= int(self.full_score_target_width) <= FULL_SCORE_MAX_WIDTH):
            raise OptionsError(
                f"Full Score Width must be between {FULL_SCORE_MIN_WIDTH} and {FULL_SCORE_MAX_WIDTH} px "
                f"(got {self.full_score_target_width})"
            )
        object.__setattr__(self, "full_score_target_width", int(self.full_score_target_width))


def get_parameter_tooltip(key: str, *, full_score: bool = False) -> str:
    """Return a formatted tooltip string (title, default, examples, description) for ``key``."""
    for doc in PARAMETER_DOCS:
        if doc.key == key:
            if full_score and key == "render_dpi":
                return (
                    f"{doc.label}  (Default: {FULL_SCORE_DEFAULT_DPI} in Full Score)\n"
                    f"Examples: {FULL_SCORE_DEFAULT_DPI} (Full Score normal), 400 (faster / less RAM), "
                    "600 (tiny orchestral print)\n\n"
                    "Controls how closely the app zooms in on each PDF page (100-600). "
                    f"Full Score mode defaults to {FULL_SCORE_DEFAULT_DPI} DPI so dense multi-staff conductor pages stay crisp "
                    f"(Single/Batch parts default to {doc.default} DPI). "
                    "Lower to 400 or 300 if you want a faster conversion or lower memory use."
                )
            default_disp = doc.default if doc.default != "" else "(blank / auto)"
            return (
                f"{doc.label}  (Default: {default_disp})\n"
                f"Examples: {doc.examples}\n\n"
                f"{doc.description}"
            )
    raise KeyError(f"Unknown parameter key: {key!r}")


def format_parameter_guide() -> str:
    """Return a human-readable guide covering all parameters, defaults, examples, and explanations."""
    lines: list[str] = []
    current_section = ""
    for doc in PARAMETER_DOCS:
        if doc.section != current_section:
            if lines:
                lines.append("")
            lines.append(f"=== {doc.section} ===")
            current_section = doc.section
        default_disp = doc.default if doc.default != "" else "(blank / auto)"
        lines.append(f"\n• {doc.label}  [Default: {default_disp}]")
        lines.append(f"  Examples: {doc.examples}")
        lines.append(f"  {doc.description}")
    return "\n".join(lines)


def get_scan_preset(key: str) -> ScanPreset:
    """Return the :class:`ScanPreset` matching ``key`` (raises ``KeyError`` if unknown)."""
    for preset in SCAN_PRESETS:
        if preset.key == key:
            return preset
    raise KeyError(f"Unknown scan preset: {key!r}")


def detect_scan_preset(options: ConversionOptions) -> Optional[str]:
    """Return matching preset key for ``options``'s engine fields, or ``None`` if customized."""
    for preset in SCAN_PRESETS:
        expected_dpi = max(preset.render_dpi, FULL_SCORE_DEFAULT_DPI) if options.full_score else preset.render_dpi
        if (
            options.render_dpi == expected_dpi
            and options.preprocess_mode == preset.preprocess_mode
            and options.deskew == preset.deskew
            and options.segnet_step_size == preset.segnet_step_size
            and options.min_notehead_size == preset.min_notehead_size
        ):
            return preset.key
    return None
