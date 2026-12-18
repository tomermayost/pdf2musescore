"""Integration: Expanded Golden OMR Corpus across verified scans, phone photos, and OpenScore parts/quartets.

Downloads pinned, SHA-256-verified public-domain assets on demand into
``tmp/datasets/golden_corpus/`` (zero binary bloat in Git) and verifies:
  1. End-to-end Pipeline OMR-NED stays below conservative regression ceilings.
  2. Expected clefs, key signatures, and part counts are preserved where specified.
  3. MuseScore 4 exports every recognized score cleanly to ``.mscz`` without failure.

By default runs a balanced representative subset (~8 scores across all 4 categories)
so local runs finish in a few minutes (and repeat runs hit ``conftest.py``'s raw OMR
cache in seconds). Set ``PDF2MUSESCORE_FULL_GOLDEN=1`` to run all 17 corpus entries.
"""

from __future__ import annotations

import os
import shutil
import xml.etree.ElementTree as ET
import zipfile

import pytest

from pdf2musescore.config import AppConfig
from pdf2musescore.deps import MUSESCORE, find_tool
from pdf2musescore.exporters.musescore import MuseScoreExporter
from pdf2musescore.options import ConversionOptions
from pdf2musescore.pipeline import Pipeline
from tests.helpers.golden_corpus import (
    CorpusEntry,
    CorpusUnavailableError,
    ensure_asset,
    load_golden_corpus_entries,
    prepare_ground_truth_xml,
)
from tests.helpers.musicxml_eval import ScoreConfig, score_musicxml
from tests.helpers.paths import ROOT, resolve_local_models_dir

OUT = ROOT / "tmp" / "integration" / "golden_corpus"

pytestmark = pytest.mark.integration

_DEFAULT_REPRESENTATIVE_IDS = (
    # 2 human-verified historical scans (different pieces)
    "verified/gallagher_p1",
    "verified/taint_so_p1",
    # 2 real smartphone photos (flat + curved/tilted with deskew)
    "photo/goodbye_p3_flat",
    "photo/goodbye_p3_curved_tilted",
    # 3 solo parts across Treble (G2), Alto (C3), and Bass (F4) clefs + sharp/flat keys
    "openscore/andree_q1_violin1_p1",
    "openscore/andree_q1_viola_p1",
    "openscore/arriaga_q1_cello_p1",
    # 1 multi-staff 4-part quartet score (G/G/C/F)
    "openscore/andree_q1_quartet_p1",
)


def _selected_entries() -> list[CorpusEntry]:
    if os.environ.get("PDF2MUSESCORE_FULL_GOLDEN", "").strip() == "1":
        return load_golden_corpus_entries()
    entries = load_golden_corpus_entries(ids=_DEFAULT_REPRESENTATIVE_IDS)
    assert len(entries) == len(_DEFAULT_REPRESENTATIVE_IDS), (
        f"Missing representative Golden Corpus IDs: expected {len(_DEFAULT_REPRESENTATIVE_IDS)}, got {len(entries)}"
    )
    return entries


_ENTRIES = _selected_entries()


@pytest.mark.parametrize("entry", _ENTRIES, ids=[e.entry_id for e in _ENTRIES])
def test_golden_corpus_entry_end_to_end(entry: CorpusEntry) -> None:
    try:
        in_path = ensure_asset(entry.input_asset)
        gt_xml = prepare_ground_truth_xml(entry, work_dir=OUT)
    except CorpusUnavailableError as exc:
        if os.environ.get("PDF2MUSESCORE_REQUIRE_GOLDEN", "").strip() == "1":
            raise
        pytest.skip(f"Golden Corpus asset unavailable offline: {exc}")

    safe_slug = entry.entry_id.replace("/", "__")
    work_dir = OUT / "work" / safe_slug
    shutil.rmtree(work_dir, ignore_errors=True)

    models_dir = resolve_local_models_dir()
    cfg = AppConfig(work_dir=work_dir, models_dir=models_dir, render_dpi=entry.dpi)
    opts = ConversionOptions(render_dpi=entry.dpi, deskew=entry.deskew)

    pred_xml = OUT / "outputs" / f"{safe_slug}.musicxml"
    pred_xml.parent.mkdir(parents=True, exist_ok=True)

    result_path = Pipeline(cfg).convert(
        in_path,
        pred_xml,
        pages_spec=entry.pages_spec,
        options=opts,
    )
    assert result_path.is_file()

    ms_exe = find_tool(MUSESCORE)
    if ms_exe is not None:
        out_mscz = OUT / "outputs" / f"{safe_slug}.mscz"
        MuseScoreExporter(ms_exe).export(pred_xml, out_mscz)
        assert zipfile.is_zipfile(out_mscz), (
            f"MuseScore did not produce valid .mscz for {entry.entry_id}"
        )

    pred_root = ET.parse(pred_xml).getroot()
    parts = pred_root.findall("part")
    assert len(parts) >= 1, f"{entry.entry_id} produced 0 parts"
    if entry.expected_parts is not None:
        assert len(parts) == entry.expected_parts, (
            f"{entry.entry_id}: expected {entry.expected_parts} parts, got {len(parts)}"
        )

    if entry.expected_clefs is not None:
        actual_clefs: list[str] = []
        for p in parts:
            m1_clefs = p.findall("./measure[1]/attributes/clef")
            m1_clefs.sort(key=lambda el: int(el.get("number") or "1"))
            for clef_el in m1_clefs:
                sign = (clef_el.findtext("sign") or "").strip().upper()
                if sign:
                    actual_clefs.append(sign)
        assert tuple(actual_clefs[: len(entry.expected_clefs)]) == entry.expected_clefs, (
            f"{entry.entry_id}: expected initial clefs {entry.expected_clefs}, got {actual_clefs}"
        )

    if entry.expected_fifths is not None:
        actual_fifths = [
            (p.findtext("./measure[1]/attributes/key/fifths") or "").strip() for p in parts
        ]
        assert actual_fifths and all(f == str(entry.expected_fifths) for f in actual_fifths), (
            f"{entry.entry_id}: expected fifths {entry.expected_fifths}, got {actual_fifths}"
        )

    ned_res, _events = score_musicxml(
        gt_xml,
        pred_xml,
        ScoreConfig(notes_and_rests_only=True, ignore_unreliable_articulation=True),
    )
    assert ned_res.actual_len >= 20, f"{entry.entry_id} recognized too few tokens ({ned_res.actual_len})"
    assert ned_res.ned <= entry.max_ned, (
        f"{entry.entry_id} OMR-NED {ned_res.ned:.2%} exceeded ceiling {entry.max_ned:.2%} ({ned_res})"
    )
