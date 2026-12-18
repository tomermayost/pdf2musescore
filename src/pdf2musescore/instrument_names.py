"""Pure instrument-name normalization, recognition, and MusicXML playback profile wrappers."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from musicxml_instruments import (
    ResolvedInstrument,
    abbreviate_label,
    clean_ocr_label,
    expand_label,
    is_unpitched_percussion_label,
    resolve_instrument,
)
from musicxml_instruments import (
    is_recognized_instrument_label as _lib_is_recognized_instrument_label,
)
from musicxml_instruments import (
    looks_abbreviated_label as _lib_looks_abbreviated_label,
)
from musicxml_instruments import (
    looks_low_quality_label as _lib_looks_low_quality_label,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class InstrumentPlaybackProfile:
    """Playback sound ID, written-to-sounding transposition parameters, and 1-based GM MIDI program."""

    sound_id: str
    diatonic: int = 0
    chromatic: int = 0
    octave_change: int = 0
    fifths_shift: int = 0
    midi_program: int = 1

    @property
    def is_transposing(self) -> bool:
        """Return True if this instrument sounds at a different pitch than written."""
        return self.diatonic != 0 or self.chromatic != 0 or self.octave_change != 0

    @classmethod
    def from_resolved(cls, resolved: ResolvedInstrument) -> InstrumentPlaybackProfile:
        """Build an ``InstrumentPlaybackProfile`` from a ``musicxml_instruments.ResolvedInstrument``."""
        return cls(
            sound_id=resolved.sound_id,
            diatonic=resolved.diatonic,
            chromatic=resolved.chromatic,
            octave_change=resolved.octave_change,
            fifths_shift=resolved.fifths_shift,
            midi_program=resolved.midi_program,
        )


def clean_instrument_label(raw: str) -> str:
    """Normalize common RapidOCR misreads in conductor-score left-margin instrument labels."""
    return clean_ocr_label(raw)


def abbreviate_instrument_name(full_name: str) -> str:
    """Convert a full instrument label into a compact MusicXML <part-abbreviation>."""
    raw_abbr = abbreviate_label(full_name)
    norm_abbr = re.sub(r"\.{2,}", ".", raw_abbr)
    if norm_abbr != raw_abbr:
        log.debug(
            "Normalized consecutive periods in instrument abbreviation: %r -> %r (source=%r)",
            raw_abbr,
            norm_abbr,
            full_name,
        )
    return norm_abbr


def expand_abbreviated_name(label: str) -> str:
    """Expand standard score abbreviations (e.g. ``'Ob. 1, 2'``) into full instrument names."""
    return expand_label(label)


def looks_abbreviated_label(label: str) -> bool:
    """Return True if ``label`` appears to use abbreviated instrument tokens rather than full names."""
    return _lib_looks_abbreviated_label(label)


def looks_low_quality_label(label: str) -> bool:
    """Return True if OCR output looks garbled (e.g. ``'DG'``, ``'B2'``, ``'B13 / B1 3'``)."""
    return _lib_looks_low_quality_label(label)


def is_recognized_instrument_label(label: str) -> bool:
    """Return True if ``label`` is a plausible, recognized instrument name rather than a title or stray text."""
    return _lib_is_recognized_instrument_label(label)


def is_percussion_instrument(name: str) -> bool:
    """Return True ONLY for unpitched percussion (Channel 10); pitched percussion (Timpani/Mallets) stays False."""
    return is_unpitched_percussion_label(name)


def is_keyless_notation_instrument(
    label: str,
    clef: tuple[str, str] | None = None,
) -> bool:
    """Return True if ``label`` conventionally uses keyless notation (``fifths=0``).

    Includes pitched instruments engraved without a key signature (such as
    ``Timpani``, ``Pauken``, ``Timbales``) as well as unpitched percussion
    instruments (or staves carrying a ``percussion`` clef). Returns False for
    pitched mallet percussion (``Marimba``, ``Xylophone``, ``Glockenspiel``,
    ``Vibraphone``, ``Tubular Bells``) and standard key-signature instruments.
    """
    if clef is not None and len(clef) >= 1 and (clef[0] or "").strip().lower() in ("percussion", "perc"):
        return True
    text = (label or "").strip()
    if not text:
        return False
    if is_percussion_instrument(text):
        return True
    return bool(resolve_instrument(text, clef=clef).keyless_notation)


def infer_instrument_profile(
    name: str,
    clef: tuple[str, str] | None = None,
    *,
    section_strings: bool = False,
) -> InstrumentPlaybackProfile:
    """Infer MusicXML ``<instrument-sound>``, transposition intervals, and 1-based GM MIDI program."""
    resolved = resolve_instrument(name, clef=clef, section_strings=section_strings)
    return InstrumentPlaybackProfile.from_resolved(resolved)
