"""Unit and integration tests for prepare_visual_qa.py (>= 85% branch coverage)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import zipfile
from pathlib import Path
from typing import ClassVar

import prepare_visual_qa as pvq
import pytest
from PIL import Image, ImageDraw


def _workspace_root() -> Path:
    env_ws = os.environ.get("PDF2MUSESCORE_WORKSPACE", "").strip()
    if env_ws:
        return Path(env_ws).resolve()
    return Path.cwd().resolve()


def _make_sample_png(path: Path, size: tuple[int, int] = (400, 600), color: tuple[int, int, int] = (255, 255, 255)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(im)
    draw.rectangle((40, 60, size[0] - 40, size[1] - 60), outline=(20, 20, 20), width=4)
    draw.line((40, size[1] // 2, size[0] - 40, size[1] // 2), fill=(0, 0, 0), width=3)
    im.save(path, format="PNG")
    return path


def _make_sample_musicxml(path: Path, *, with_breaks: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    brk = '<print new-system="yes"/>' if with_breaks else ""
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1">
      <part-name>Violoncello</part-name>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>-1</fifths></key>
        <time><beats>3</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction>
        <direction-type><rehearsal>A</rehearsal></direction-type>
        <direction-type><words>Andante</words></direction-type>
        <direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>76</per-minute></metronome></direction-type>
      </direction>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>12</duration><type>half</type><dot/></note>
    </measure>
    <measure number="2">
      {brk}
      <note><rest/><duration>12</duration><type>half</type><dot/></note>
    </measure>
  </part>
</score-partwise>
"""
    path.write_text(xml, encoding="utf-8")
    return path


def _make_sample_mscz(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mscx = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.40">
  <Score>
    <Part>
      <trackName>Cello</trackName>
      <Instrument><longName>Cello</longName></Instrument>
    </Part>
    <Staff id="1">
      <Measure>
        <voice>
          <Tempo><text>Andante = 76</text></Tempo>
          <RehearsalMark><text>A</text></RehearsalMark>
          <Chord><Note><pitch>50</pitch></Note></Chord>
        </voice>
      </Measure>
      <Measure><voice><Rest/></voice></Measure>
    </Staff>
  </Score>
</museScore>
"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("score.mscx", mscx)
    return path


def test_configure_logging_levels_and_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_file = tmp_path / "tmp" / "run.log"
    logger = pvq.configure_logging("DEBUG", log_file=log_file)
    assert logger.level == logging.DEBUG
    logger.info("hello visual qa")
    for h in list(logger.handlers):
        h.flush()
    assert "hello visual qa" in log_file.read_text(encoding="utf-8")

    monkeypatch.setenv("PDF2MSCZ_LOG_LEVEL", "WARNING")
    logger2 = pvq.configure_logging(None)
    assert logger2.level == logging.WARNING

    with pytest.raises(ValueError, match="Invalid log level"):
        pvq.configure_logging("VERBOSE")


def test_validate_tmp_output_dir(tmp_path: Path) -> None:
    non_tmp = tmp_path / "outside_dir"
    with pytest.raises(ValueError, match="outside a 'tmp' directory"):
        pvq.validate_tmp_output_dir(non_tmp)

    assert pvq.validate_tmp_output_dir(non_tmp, allow_non_tmp=True) == non_tmp.resolve()
    ok_tmp = tmp_path / "tmp" / "visual_qa" / "run1"
    assert pvq.validate_tmp_output_dir(ok_tmp) == ok_tmp.resolve()


def test_resolve_models_dir_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "custom_models"
    monkeypatch.setenv("PDF2MUSESCORE_MODELS_DIR", str(custom))
    assert pvq.resolve_models_dir(tmp_path) == custom

    monkeypatch.delenv("PDF2MUSESCORE_MODELS_DIR", raising=False)
    local_app = tmp_path / "localapp"
    expected_local = local_app / "pdf2musescore" / "models"
    expected_local.mkdir(parents=True)
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    assert pvq.resolve_models_dir(tmp_path) == expected_local

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "missing"))
    assert pvq.resolve_models_dir(tmp_path) == tmp_path.resolve() / "tmp" / "models"


def test_parse_crop_box_normalized_pixels_and_errors() -> None:
    assert pvq.parse_crop_box("0.1, 0.2, 0.9, 0.8", 1000, 500) == (100, 100, 900, 400)
    assert pvq.parse_crop_box("10,20,300,400", 500, 500) == (10, 20, 300, 400)

    with pytest.raises(ValueError, match="4 comma-separated"):
        pvq.parse_crop_box("0.1,0.2,0.3", 100, 100)
    with pytest.raises(ValueError, match="non-numeric"):
        pvq.parse_crop_box("a,b,c,d", 100, 100)
    with pytest.raises(ValueError, match="Invalid crop box"):
        pvq.parse_crop_box("0.8,0.2,0.4,0.6", 100, 100)


def test_trim_compose_and_strips(tmp_path: Path) -> None:
    blank = Image.new("RGB", (100, 100), (255, 255, 255))
    assert pvq.trim_whitespace(blank).size == (100, 100)

    left_p = _make_sample_png(tmp_path / "tmp" / "left.png", size=(1300, 900))
    right_p = _make_sample_png(tmp_path / "tmp" / "right.png", size=(600, 900))

    with Image.open(left_p) as lim, Image.open(right_p) as rim:
        out_both = pvq.compose_side_by_side(lim, rim, tmp_path / "tmp" / "both.png", title="Compare")
        assert out_both.is_file()
        out_left_only = pvq.compose_side_by_side(lim, None, tmp_path / "tmp" / "left_only.png")
        assert out_left_only.is_file()
        out_right_only = pvq.compose_side_by_side(None, rim, tmp_path / "tmp" / "right_only.png")
        assert out_right_only.is_file()

    with pytest.raises(ValueError, match="At least one"):
        pvq.compose_side_by_side(None, None, tmp_path / "tmp" / "none.png")

    assert pvq.slice_horizontal_strips(left_p, right_p, tmp_path / "tmp" / "strips0", page_index=1, num_strips=0) == []
    assert pvq.slice_horizontal_strips(None, None, tmp_path / "tmp" / "strips_none", page_index=1, num_strips=2) == []

    strips = pvq.slice_horizontal_strips(left_p, right_p, tmp_path / "tmp" / "strips", page_index=1, num_strips=3)
    assert len(strips) == 3
    assert all(Path(s["path"]).is_file() for s in strips)
    assert strips[0]["y_range"][1] > strips[1]["y_range"][0]  # overlap verified


def test_summarize_musicxml_and_mscz(tmp_path: Path) -> None:
    xml_path = _make_sample_musicxml(tmp_path / "tmp" / "score.musicxml")
    summary = pvq.summarize_musicxml(xml_path)
    assert summary["format"] == "musicxml"
    assert summary["parts"] == 1
    assert summary["part_names"] == ["Violoncello"]
    assert summary["measures"] == 2
    assert summary["notes"] == 1
    assert summary["time_signatures"] == ["M1:3/4"]
    assert summary["keys"] == ["M1:fifths=-1"]
    assert summary["clefs"] == ["M1:F4"]
    assert summary["rehearsal_marks"] == ["M1:A"]
    assert any("Andante" in t and "76" in t for t in summary["tempos"])

    mscz_path = _make_sample_mscz(tmp_path / "tmp" / "score.mscz")
    ms_summary = pvq.summarize_musicxml(mscz_path)
    assert ms_summary["format"] == "mscz"
    assert ms_summary["parts"] == 1
    assert ms_summary["part_names"] == ["Cello"]
    assert ms_summary["measures"] == 2
    assert ms_summary["notes"] == 1
    assert ms_summary["rehearsal_marks"] == ["A"]

    bad_zip = tmp_path / "tmp" / "empty.mscz"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("readme.txt", "no mscx")
    with pytest.raises(ValueError, match=r"No \.mscx entry"):
        pvq.summarize_musicxml(bad_zip)

    with pytest.raises(FileNotFoundError):
        pvq.summarize_musicxml(tmp_path / "tmp" / "missing.musicxml")


def test_render_mscz_pages_mocked_and_errors(tmp_path: Path) -> None:
    fake_mscz = _make_sample_mscz(tmp_path / "tmp" / "in.mscz")
    fake_exe = tmp_path / "tmp" / "MuseScore4.exe"
    fake_exe.write_bytes(b"exe")
    out_dir = tmp_path / "tmp" / "rendered"

    def _ok_runner(cmd, **kwargs):
        out_png = Path(cmd[cmd.index("-o") + 1])
        _make_sample_png(out_png.with_name("aligned-1.png"), size=(300, 400))
        _make_sample_png(out_png.with_name("aligned-2.png"), size=(300, 400))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    pages = pvq.render_mscz_pages(fake_mscz, out_dir, musescore_exe=fake_exe, prefix="aligned", runner=_ok_runner)
    assert [p["page"] for p in pages] == [1, 2]
    assert Path(pages[0]["path"]).name == "aligned_p001.png"
    assert Path(pages[1]["path"]).name == "aligned_p002.png"

    with pytest.raises(RuntimeError, match="MuseScore CLI failed"):
        pvq.render_mscz_pages(
            fake_mscz,
            out_dir,
            musescore_exe=fake_exe,
            runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "boom"),
        )

    with pytest.raises(RuntimeError, match="produced no PNG"):
        pvq.render_mscz_pages(
            fake_mscz,
            out_dir,
            musescore_exe=fake_exe,
            runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
        )

    with pytest.raises(FileNotFoundError):
        pvq.render_mscz_pages(tmp_path / "tmp" / "nope.mscz", out_dir, musescore_exe=fake_exe)
    with pytest.raises(FileNotFoundError):
        pvq.render_mscz_pages(fake_mscz, out_dir, musescore_exe=tmp_path / "tmp" / "nope.exe")


def test_run_prepare_mocked_single_and_fullscore_and_cli(tmp_path: Path) -> None:
    ws = _workspace_root()
    pvq.ensure_workspace_on_sys_path(ws)

    src_img = _make_sample_png(tmp_path / "tmp" / "input_score.png", size=(500, 700))
    fake_exe = tmp_path / "tmp" / "MuseScore4.exe"
    fake_exe.write_bytes(b"exe")

    class _FakePipeline:
        calls: ClassVar[list[dict]] = []

        def __init__(self, cfg):
            self.cfg = cfg

        def convert(self, src, out_mscz, pages_spec=None, options=None):
            _FakePipeline.calls.append({"src": src, "out": out_mscz, "options": options})
            job_dir = Path(self.cfg.work_dir) / "job-001"
            _make_sample_musicxml(job_dir / "score.musicxml", with_breaks=True)
            _make_sample_mscz(out_mscz)
            return out_mscz

    class _FakeExporter:
        def __init__(self, exe):
            self.exe = exe

        def export(self, xml_path, dst_mscz):
            _make_sample_mscz(dst_mscz)
            return dst_mscz

    def _fake_ms_runner(cmd, **kwargs):
        out_png = Path(cmd[cmd.index("-o") + 1])
        stem = out_png.stem
        _make_sample_png(out_png.with_name(f"{stem}-1.png"), size=(500, 700))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    # 1. Single-part conversion: OMR runs ONCE, reflow derived via strip_layout_breaks
    out_single = tmp_path / "tmp" / "run_single"
    manifest = pvq.run_prepare(
        source=src_img,
        workspace=ws,
        out_dir=out_single,
        mode="single",
        strips=2,
        musescore_exe=fake_exe,
        log_level="DEBUG",
        pipeline_factory=_FakePipeline,
        musescore_runner=_fake_ms_runner,
        exporter_factory=_FakeExporter,
    )
    assert len(_FakePipeline.calls) == 1
    assert _FakePipeline.calls[0]["options"].keep_line_breaks is True
    assert manifest["options"]["reflow_same_as_aligned"] is False
    assert (out_single / "manifest.json").is_file()
    assert len(manifest["strips"]) == 2
    reflow_xml_text = Path(manifest["scores"]["reflow_musicxml"]).read_text(encoding="utf-8")
    assert 'new-system="yes"' not in reflow_xml_text

    # 2. Full score mode: reflow_same_as_aligned is True
    out_fs = tmp_path / "tmp" / "run_fullscore"
    manifest_fs = pvq.run_prepare(
        source=src_img,
        workspace=ws,
        out_dir=out_fs,
        mode="fullscore",
        strips=0,
        musescore_exe=fake_exe,
        pipeline_factory=_FakePipeline,
        musescore_runner=_fake_ms_runner,
    )
    assert manifest_fs["options"]["reflow_same_as_aligned"] is True
    assert manifest_fs["options"]["render_dpi"] == 500

    # 3. Crop CLI (both single and pair)
    crop_single = tmp_path / "tmp" / "crops" / "single.png"
    assert pvq.main(["crop", "--left", str(src_img), "--left-box", "0.1,0.1,0.9,0.5", "--out", str(crop_single)]) == 0
    assert crop_single.is_file()

    crop_pair = tmp_path / "tmp" / "crops" / "pair.png"
    assert (
        pvq.main(
            [
                "crop",
                "--left",
                str(src_img),
                "--right",
                str(src_img),
                "--left-box",
                "0.05,0.1,0.95,0.4",
                "--title",
                "Finding #1",
                "--out",
                str(crop_pair),
            ]
        )
        == 0
    )
    assert crop_pair.is_file()

    with pytest.raises(FileNotFoundError):
        pvq.run_crop(left=tmp_path / "tmp" / "missing.png", left_box="0,0,1,1", out=tmp_path / "tmp" / "x.png")
    with pytest.raises(FileNotFoundError):
        pvq.run_crop(
            left=src_img,
            right=tmp_path / "tmp" / "missing.png",
            left_box="0,0,1,1",
            out=tmp_path / "tmp" / "x.png",
        )


def test_derive_reflow_mscz_strips_plain_key_time_repeat_breaks_and_keeps_section_headings(tmp_path: Path) -> None:
    ws = _workspace_root()
    pvq.ensure_workspace_on_sys_path(ws)
    import xml.etree.ElementTree as ET

    aligned_xml = tmp_path / "tmp" / "aligned.musicxml"
    aligned_xml.parent.mkdir(parents=True, exist_ok=True)
    aligned_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
        <score-partwise version="4.0">
          <part-list><score-part id="P1"><part-name>Euphonium</part-name></score-part></part-list>
          <part id="P1">
            <measure number="1">
              <attributes><divisions>4</divisions><key><fifths>-1</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
              <note><pitch><step>D</step><octave>3</octave></pitch><duration>16</duration><type>whole</type></note>
              <barline location="right"><bar-style>light-light</bar-style></barline>
            </measure>
            <measure number="2">
              <print new-system="yes"/>
              <attributes><key><fifths>2</fifths></key></attributes>
              <note><pitch><step>D</step><octave>3</octave></pitch><duration>16</duration><type>whole</type></note>
              <barline location="right"><bar-style>light-heavy</bar-style><repeat direction="backward"/></barline>
            </measure>
            <measure number="3">
              <print new-system="yes"/>
              <attributes><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
              <note><pitch><step>D</step><octave>3</octave></pitch><duration>12</duration><type>half</type><dot/></note>
            </measure>
            <measure number="4">
              <print new-page="yes"/>
              <direction placement="above"><direction-type><words font-weight="bold" font-size="14">II. Andante</words></direction-type></direction>
              <note><pitch><step>D</step><octave>3</octave></pitch><duration>12</duration><type>half</type><dot/></note>
            </measure>
          </part>
        </score-partwise>""",
        encoding="utf-8",
    )

    class _FakeExporter:
        def __init__(self, exe: Path) -> None:
            self.exe = exe

        def export(self, xml_path: Path, dst_mscz: Path) -> Path:
            _make_sample_mscz(dst_mscz)
            return dst_mscz

    reflow_xml = tmp_path / "tmp" / "reflow.musicxml"
    reflow_mscz = tmp_path / "tmp" / "reflow.mscz"
    pvq.derive_reflow_mscz(
        aligned_xml,
        reflow_xml,
        reflow_mscz,
        musescore_exe=tmp_path / "tmp" / "MuseScore4.exe",
        exporter_factory=_FakeExporter,
    )
    measures = ET.parse(reflow_xml).getroot().findall("./part/measure")
    # Plain key change + light-light barline (M2) and time change + repeat (M3) lose forced breaks.
    assert measures[1].find("print") is None
    assert measures[2].find("print") is None
    # Explicit section heading (M4) preserves new-system="yes".
    assert measures[3].find("print") is not None
    assert measures[3].find("print").get("new-system") == "yes"


def test_prepare_and_crop_integration_real_musescore() -> None:
    """Real integration test rendering Bach PDF + MuseScore 4 .mscz into workspace tmp/."""
    ws = _workspace_root()
    pvq.ensure_workspace_on_sys_path(ws)
    from pdf2musescore.deps import MUSESCORE, find_tool

    ms_exe = find_tool(MUSESCORE)
    pdf_fixture = ws / "tests" / "fixtures" / "bach_cello_suite_2.pdf"
    mscz_fixture = ws / "tests" / "fixtures" / "bach_cello_suite_2.mscz"
    if not ms_exe or not pdf_fixture.is_file() or not mscz_fixture.is_file():
        pytest.skip("Real MuseScore 4 or Bach fixture missing")

    out_dir = ws / "tmp" / "visual_qa_tests" / "integration_run"
    rc = pvq.main(
        [
            "prepare",
            "--source",
            str(pdf_fixture),
            "--existing-mscz",
            str(mscz_fixture),
            "--workspace",
            str(ws),
            "--out-dir",
            str(out_dir),
            "--pages",
            "1",
            "--preview-dpi",
            "150",
            "--strips",
            "2",
            "--log-level",
            "INFO",
        ]
    )
    assert rc == 0
    manifest_path = out_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["source_pages"]) == 1
    assert len(manifest["aligned_pages"]) >= 1
    assert len(manifest["compare_pages"]) >= 1
    assert len(manifest["strips"]) >= 2
    assert manifest["score_summary"]["parts"] >= 1
    assert manifest["score_summary"]["measures"] >= 1

    crop_out = out_dir / "crops" / "integration_crop.png"
    pvq.run_crop(
        left=Path(manifest["source_pages"][0]["path"]),
        right=Path(manifest["aligned_pages"][0]["path"]),
        left_box="0.02,0.08,0.98,0.35",
        out=crop_out,
        title="Integration Crop Check",
    )
    assert crop_out.is_file()
