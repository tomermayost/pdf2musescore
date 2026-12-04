"""Integration: Single Part batch & chained conversion E2E (separate files + combined part)."""

from __future__ import annotations

import gc
import shutil
import time
import tkinter as tk
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from pdf2musescore.config import AppConfig
from pdf2musescore.deps import MUSESCORE, find_tool
from pdf2musescore.engines.base import OmrEngine, OmrError
from pdf2musescore.exporters.musescore import MuseScoreExporter
from pdf2musescore.gui import App
from pdf2musescore.musicxml import read_score
from pdf2musescore.options import ConversionOptions
from pdf2musescore.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "integration" / "batch_single_parts"

pytestmark = pytest.mark.integration


def _make_score_mxl(step: str, path: Path, measures: int = 2) -> Path:
    root = ET.Element("score-partwise", version="4.0")
    pl = ET.SubElement(root, "part-list")
    ET.SubElement(pl, "score-part", id="P1")
    part = ET.SubElement(root, "part", id="P1")
    for i in range(measures):
        m = ET.SubElement(part, "measure", number=str(i + 1))
        if i == 0:
            attrs = ET.SubElement(m, "attributes")
            ET.SubElement(attrs, "divisions").text = "4"
            key = ET.SubElement(attrs, "key")
            ET.SubElement(key, "fifths").text = "0"
            t = ET.SubElement(attrs, "time")
            ET.SubElement(t, "beats").text = "4"
            ET.SubElement(t, "beat-type").text = "4"
            clef = ET.SubElement(attrs, "clef")
            ET.SubElement(clef, "sign").text = "G"
            ET.SubElement(clef, "line").text = "2"
        note = ET.SubElement(m, "note")
        pitch = ET.SubElement(note, "pitch")
        ET.SubElement(pitch, "step").text = step
        ET.SubElement(pitch, "octave").text = "4"
        ET.SubElement(note, "duration").text = "16"
        ET.SubElement(note, "voice").text = "1"
        ET.SubElement(note, "type").text = "whole"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="score.xml"/></rootfiles></container>',
        )
        z.writestr("score.xml", ET.tostring(root))
    return path


class _DeterministicBatchEngine(OmrEngine):
    def __init__(self, pitch_map: dict[bytes, str], fail_marker: bytes = b"%CORRUPT") -> None:
        self.pitch_map = pitch_map
        self.fail_marker = fail_marker

    def recognize(self, pdf: Path, out_dir: Path) -> list[Path]:
        raw = pdf.read_bytes()
        if raw == self.fail_marker:
            raise OmrError("Corrupted sheet music scan")
        step = self.pitch_map.get(raw, "C")
        out_dir.mkdir(parents=True, exist_ok=True)
        return [_make_score_mxl(step, out_dir / "page_001.mxl", measures=2)]


def _reset_dir(path: Path) -> Path:
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_batch_separate_parts_e2e():
    base = _reset_dir(OUT / "separate")
    in_a = base / "inputs_a"
    in_b = base / "inputs_b"
    in_a.mkdir()
    in_b.mkdir()

    flute = in_a / "Flute.pdf"
    flute_dup = in_b / "Flute.pdf"
    bad_scan = in_a / "Corrupt.pdf"
    trumpet_img = in_b / "Trumpet.png"

    flute.write_bytes(b"%PDF-FLUTE")
    flute_dup.write_bytes(b"%PDF-FLUTE2")
    bad_scan.write_bytes(b"%CORRUPT")
    Image.new("RGB", (60, 80), (255, 255, 255)).save(trumpet_img, format="PNG")

    pitch_map = {
        flute.read_bytes(): "C",
        flute_dup.read_bytes(): "D",
        trumpet_img.read_bytes(): "G",
    }
    ms = find_tool(MUSESCORE)
    fmt = ".mscz" if ms else ".musicxml"
    out_dir = base / "outputs"

    pipe = Pipeline(
        AppConfig(work_dir=base / "work", log_level="INFO"),
        ensure=lambda *_a: ms or Path("MuseScore4.exe"),
        engine_factory=lambda *_a, **_kw: _DeterministicBatchEngine(pitch_map),
        exporter_factory=MuseScoreExporter,
    )
    res = pipe.convert_batch(
        [flute, flute_dup, bad_scan, trumpet_img],
        output_dir=out_dir,
        output_format=fmt,
        combine_into_one=False,
        options=ConversionOptions(instrument_name="Clarinet", transpose_semitones=2),
    )

    assert res.total == 4
    assert len(res.succeeded) == 3
    assert len(res.failed) == 1
    assert res.failed[0].source == bad_scan
    assert [it.output.name for it in res.succeeded] == [
        f"Flute{fmt}",
        f"Flute (2){fmt}",
        f"Trumpet{fmt}",
    ]
    assert all(it.output.is_file() for it in res.succeeded)
    if fmt == ".mscz":
        assert all(zipfile.is_zipfile(it.output) for it in res.succeeded)
    else:
        parsed = read_score(out_dir / "Trumpet.musicxml")
        assert parsed.findtext("work/work-title") == "Trumpet"
        assert [el.text for el in parsed.findall(".//note/pitch/step")] == ["A", "A"]


def test_batch_combine_into_one_part_preserves_order_e2e():
    base = _reset_dir(OUT / "combined")
    z_first = base / "z_first.png"
    a_second = base / "a_second.pdf"
    m_third = base / "m_third.png"

    Image.new("RGB", (50, 70), (255, 255, 255)).save(z_first, format="PNG")
    a_second.write_bytes(b"%PDF-SECOND")
    Image.new("RGB", (50, 70), (250, 250, 250)).save(m_third, format="PNG")

    pitch_map = {
        z_first.read_bytes(): "C",
        a_second.read_bytes(): "E",
        m_third.read_bytes(): "G",
    }
    pipe = Pipeline(
        AppConfig(work_dir=base / "work", log_level="INFO"),
        ensure=lambda *_a: Path("MuseScore4.exe"),
        engine_factory=lambda *_a, **_kw: _DeterministicBatchEngine(pitch_map),
    )

    out_xml = base / "Combined Solo Part.musicxml"
    res = pipe.convert_batch(
        [z_first, a_second, m_third],
        combine_into_one=True,
        combined_output=out_xml,
        options=ConversionOptions(instrument_name="Violin"),
    )
    assert res.combine_into_one is True
    assert res.combined_output == out_xml
    assert out_xml.is_file()

    root = read_score(out_xml)
    assert root.findtext("work/work-title") == "Combined Solo Part"
    assert [m.get("number") for m in root.findall(".//measure")] == ["1", "2", "3", "4", "5", "6"]
    assert [el.text for el in root.findall(".//note/pitch/step")] == ["C", "C", "E", "E", "G", "G"]
    assert root.findtext("./part-list/score-part/part-name") == "Violin"

    ms = find_tool(MUSESCORE)
    if ms:
        out_mscz = base / "Combined Solo Part.mscz"
        pipe_ms = Pipeline(
            AppConfig(work_dir=base / "work_ms"),
            ensure=lambda *_a: ms,
            engine_factory=lambda *_a, **_kw: _DeterministicBatchEngine(pitch_map),
            exporter_factory=MuseScoreExporter,
        )
        res_ms = pipe_ms.convert_batch(
            [z_first, a_second, m_third],
            combine_into_one=True,
            combined_output=out_mscz,
        )
        assert res_ms.combined_output == out_mscz and zipfile.is_zipfile(out_mscz)


def test_batch_gui_to_pipeline_e2e():
    base = _reset_dir(OUT / "gui_e2e")
    z_part = base / "z_part.png"
    a_part = base / "a_part.pdf"
    m_part = base / "m_part.png"
    Image.new("RGB", (40, 60), (255, 255, 255)).save(z_part, format="PNG")
    a_part.write_bytes(b"%PDF-A")
    Image.new("RGB", (40, 60), (240, 240, 240)).save(m_part, format="PNG")

    pitch_map = {
        z_part.read_bytes(): "C",
        a_part.read_bytes(): "D",
        m_part.read_bytes(): "F",
    }

    def _real_pipeline_factory(**kw):
        return Pipeline(
            config=kw["config"],
            confirm=kw["confirm"],
            progress=kw["progress"],
            is_cancelled=kw["is_cancelled"],
            ensure=lambda *_a: Path("MuseScore4.exe"),
            engine_factory=lambda *_a, **_kw: _DeterministicBatchEngine(pitch_map),
            model_manager=None,
        )

    root = tk.Tk()
    root.withdraw()
    sep_out_dir = base / "separate_out"
    comb_out = base / "chained_out.musicxml"
    app = App(
        root,
        AppConfig(log_dir=base / "logs", work_dir=base / "work", check_updates=False),
        pipeline_factory=_real_pipeline_factory,
        musescore_available=lambda: False,
        page_counter=lambda _p: 1,
        ask_dir=lambda **_k: str(sep_out_dir),
        ask_save=lambda **_k: str(comb_out),
        prefs_path=base / "preferences.json",
        enable_dnd=False,
        prefetch_models=False,
    )
    try:
        # 1. Drop 3 files -> auto-switches to Multiple Parts (Batch)
        app.on_drop_files([z_part, a_part, m_part])
        assert app.score_mode_var.get() == "batch"
        assert app.batch_files == [z_part, a_part, m_part]

        # 2. Move last item (m_part) up -> order becomes [z_part, m_part, a_part]
        app.batch_listbox.selection_clear(0, "end")
        app.batch_listbox.selection_set(2)
        app.move_batch_selected(-1)
        assert app.batch_files == [z_part, m_part, a_part]

        # 3. Separate files conversion (default) -> produces 3 .musicxml files
        app.on_convert()
        deadline = time.time() + 10
        while time.time() < deadline and app._completion_popup is None:
            app.process_queue()
            root.update()
            time.sleep(0.02)
        assert app._completion_popup is not None
        assert (sep_out_dir / "z_part.musicxml").is_file()
        assert (sep_out_dir / "m_part.musicxml").is_file()
        assert (sep_out_dir / "a_part.musicxml").is_file()
        app._completion_popup.close_btn.invoke()

        # 4. Combine into one part -> produces 1 .musicxml preserving z -> m -> a order
        app.batch_output_mode_var.set("combine")
        app.on_convert()
        deadline = time.time() + 10
        while time.time() < deadline and app._completion_popup is None:
            app.process_queue()
            root.update()
            time.sleep(0.02)
        assert app._completion_popup is not None
        assert comb_out.is_file()
        combined_root = read_score(comb_out)
        assert [el.text for el in combined_root.findall(".//note/pitch/step")] == ["C", "C", "F", "F", "D", "D"]
        app._completion_popup.close_btn.invoke()
    finally:
        if app.worker is not None and app.worker.is_alive():
            app.worker.join(timeout=2)
        app.destroy()
        for name in list(app.__dict__):
            if name.endswith("_var"):
                delattr(app, name)
        root.destroy()
        gc.collect()
