"""Full Score per-page sidecar metadata serialization and lookup."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from ...rehearsal import PositionedRehearsal
from ...tempo import PositionedTempo, TempoMarking
from ..instruments import InstrumentLabel

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PageSidecar:
    """Per-page full-score geometry and OCR labels persisted beside each page's MusicXML."""

    page_number: int
    staff_count: int
    staff_cys: list[float]
    staff_y_norms: list[float]
    labels: list[InstrumentLabel]
    sys_min_x: int = 0
    sys_max_x: int = 0
    crop_x: int = 0
    tempo: Optional[TempoMarking] = None
    positioned_tempos: tuple[PositionedTempo, ...] = ()
    rehearsal_marks: tuple[PositionedRehearsal, ...] = ()
    barline_xs: tuple[int, ...] = ()

    def effective_tempos(self) -> tuple[PositionedTempo, ...]:
        """Return positioned tempos, wrapping a legacy single ``tempo`` at system start when needed."""
        if self.positioned_tempos:
            return self.positioned_tempos
        if self.tempo is not None:
            return (
                PositionedTempo(
                    tempo=self.tempo,
                    x_left=float(self.sys_min_x),
                    x_right=float(self.sys_min_x),
                    y_top=0.0,
                    y_bottom=0.0,
                    u_norm=0.0,
                ),
            )
        return ()


def sidecar_path_for(xml_path: Path) -> Path:
    """Return the ``.fullscore.json`` sidecar path paired with ``xml_path``."""
    return Path(xml_path).with_suffix(".fullscore.json")


def write_page_sidecar(sidecar: PageSidecar, xml_path: Path) -> Path:
    """Persist ``sidecar`` JSON alongside ``xml_path``."""
    path = sidecar_path_for(xml_path)
    payload: dict[str, object] = {
        "page_number": sidecar.page_number,
        "staff_count": sidecar.staff_count,
        "staff_cys": list(sidecar.staff_cys),
        "staff_y_norms": list(sidecar.staff_y_norms),
        "labels": [asdict(lbl) for lbl in sidecar.labels],
        "sys_min_x": sidecar.sys_min_x,
        "sys_max_x": sidecar.sys_max_x,
        "crop_x": sidecar.crop_x,
    }
    if sidecar.tempo is not None:
        payload["tempo"] = sidecar.tempo.to_dict()
    if sidecar.positioned_tempos:
        payload["positioned_tempos"] = [pt.to_dict() for pt in sidecar.positioned_tempos]
    if sidecar.rehearsal_marks:
        payload["rehearsal_marks"] = [r.to_dict() for r in sidecar.rehearsal_marks]
    if sidecar.barline_xs:
        payload["barline_xs"] = [int(x) for x in sidecar.barline_xs]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log.debug("Wrote full-score sidecar %s (%d staves)", path.name, sidecar.staff_count)
    return path


def read_page_sidecar(xml_path: Path) -> Optional[PageSidecar]:
    """Read sibling ``.fullscore.json`` sidecar if present and valid; otherwise return None."""
    path = sidecar_path_for(xml_path)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        labels = [
            InstrumentLabel(
                full_name=str(item["full_name"]),
                abbreviation=str(item["abbreviation"]),
                raw_ocr=str(item.get("raw_ocr", "")),
                is_fallback=bool(item.get("is_fallback", False)),
                is_abbreviated_source=bool(item.get("is_abbreviated_source", False)),
            )
            for item in raw.get("labels", [])
        ]
        positioned_tempos = tuple(
            pt
            for item in raw.get("positioned_tempos", [])
            if (pt := PositionedTempo.from_dict(item)) is not None
        )
        rehearsals = tuple(
            pr
            for item in raw.get("rehearsal_marks", [])
            if (pr := PositionedRehearsal.from_dict(item)) is not None
        )
        barline_xs = tuple(int(v) for v in raw.get("barline_xs", []))
        return PageSidecar(
            page_number=int(raw["page_number"]),
            staff_count=int(raw["staff_count"]),
            staff_cys=[float(v) for v in raw.get("staff_cys", [])],
            staff_y_norms=[float(v) for v in raw.get("staff_y_norms", [])],
            labels=labels,
            sys_min_x=int(raw.get("sys_min_x", 0)),
            sys_max_x=int(raw.get("sys_max_x", 0)),
            crop_x=int(raw.get("crop_x", 0)),
            tempo=TempoMarking.from_dict(raw.get("tempo")),
            positioned_tempos=positioned_tempos,
            rehearsal_marks=rehearsals,
            barline_xs=barline_xs,
        )
    except Exception as exc:
        log.warning("Could not read full-score sidecar %s (%s: %s) — falling back", path.name, type(exc).__name__, exc)
        return None
