"""Low-level MusicXML I/O, schema child-order helpers, shared constants, and layout-break utilities."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction
from pathlib import Path

from ..xml_common import insert_child_in_order

log = logging.getLogger(__name__)


class MergeError(ValueError):
    pass


_ATTR_CHILD_ORDER: tuple[str, ...] = (
    "footnote",
    "level",
    "divisions",
    "key",
    "time",
    "staves",
    "part-symbol",
    "instruments",
    "clef",
    "staff-details",
    "transpose",
    "directive",
    "measure-style",
)
_ATTR_CHILD_ORDER_IDX: dict[str, int] = {tag: i for i, tag in enumerate(_ATTR_CHILD_ORDER)}
_DEFAULTS_CHILD_ORDER: tuple[str, ...] = (
    "scaling",
    "concert-score",
    "page-layout",
    "system-layout",
    "staff-layout",
    "appearance",
    "music-font",
    "word-font",
    "lyric-font",
    "lyric-language",
)
_DEFAULTS_CHILD_ORDER_IDX: dict[str, int] = {tag: i for i, tag in enumerate(_DEFAULTS_CHILD_ORDER)}
_DEFAULT_PAGE_WIDTH_TENTHS = 1233.71
_DEFAULT_PAGE_HEIGHT_TENTHS = 1596.57
_DEFAULT_PAGE_MARGIN_TENTHS = 85.7143
TYPE_TO_QUARTERS: dict[str, Fraction] = {
    "breve": Fraction(8),
    "whole": Fraction(4),
    "half": Fraction(2),
    "quarter": Fraction(1),
    "eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
}


def duration_to_type_and_dots(dur: int, div: int) -> tuple[str, int] | None:
    """Map an integer MusicXML duration at ``div`` divisions/quarter to ``(type, dots)`` if standard."""
    if dur <= 0:
        return None
    q = Fraction(dur, max(1, div))
    for note_type, base_q in TYPE_TO_QUARTERS.items():
        if q == base_q:
            return (note_type, 0)
        if q == base_q * Fraction(3, 2):
            return (note_type, 1)
        if q == base_q * Fraction(7, 4):
            return (note_type, 2)
    return None


def _insert_attr_child_in_order(attrs: ET.Element, child: ET.Element) -> None:
    """Insert ``child`` into ``<attributes>`` following MusicXML 4.0 XSD element ordering."""
    insert_child_in_order(attrs, child, _ATTR_CHILD_ORDER_IDX)


def _note_duration(note: ET.Element) -> int:
    txt = (note.findtext("duration") or "").strip()
    return int(txt) if txt.isdigit() else 0


def strip_layout_breaks(
    root: ET.Element,
    *,
    preserve_measure_indices: set[int] | None = None,
) -> ET.Element:
    """Remove forced <print new-system=... / new-page=...> breaks except preserved section starts."""
    if not preserve_measure_indices:
        for measure in root.findall(".//measure"):
            for pr in list(measure.findall("print")):
                pr.attrib.pop("new-system", None)
                pr.attrib.pop("new-page", None)
                if not pr.attrib and len(pr) == 0:
                    measure.remove(pr)
        return root

    for part in root.findall("part"):
        for mi, measure in enumerate(part.findall("measure")):
            if mi > 0 and mi in preserve_measure_indices:
                prints = list(measure.findall("print"))
                if prints:
                    prints[0].attrib.pop("new-page", None)
                    prints[0].set("new-system", "yes")
                    for extra_pr in prints[1:]:
                        extra_pr.attrib.pop("new-system", None)
                        extra_pr.attrib.pop("new-page", None)
                        if not extra_pr.attrib and len(extra_pr) == 0:
                            measure.remove(extra_pr)
                else:
                    measure.insert(0, ET.Element("print", {"new-system": "yes"}))
            else:
                for pr in list(measure.findall("print")):
                    pr.attrib.pop("new-system", None)
                    pr.attrib.pop("new-page", None)
                    if not pr.attrib and len(pr) == 0:
                        measure.remove(pr)
    return root


def read_score(path: Path) -> ET.Element:
    """Return the sanitized <score-partwise> root of a .mxl or .musicxml/.xml file."""
    path = Path(path)
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path) as z:
            container = ET.fromstring(z.read("META-INF/container.xml"))
            rootfile = container.find(".//{*}rootfile")
            if rootfile is None:
                raise MergeError(f"{path}: no rootfile in container.xml")
            root = ET.fromstring(z.read(rootfile.get("full-path")))
    else:
        root = ET.parse(path).getroot()
    if root.tag != "score-partwise":
        raise MergeError(f"{path}: unsupported root <{root.tag}> (only score-partwise)")
    from .sanitize import sanitize_score

    return sanitize_score(root)


def write_musicxml(root: ET.Element, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)
    log.info("Wrote MusicXML %s", path)
    return path
