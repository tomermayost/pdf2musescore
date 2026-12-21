"""Unit tests for the JSONL OMR-NED benchmark store, comparator, diff viewer, HTML report, and runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts.omr_benchmark import __main__ as bench_cli
from scripts.omr_benchmark.compare import compare_files, main as compare_main
from scripts.omr_benchmark.report import compute_report_data, generate_html_report, main as report_main
from scripts.omr_benchmark.runner import (
    BenchmarkSample,
    load_local_samples,
    load_polish_scores_samples,
    load_sheet_music_photos_samples,
    main as runner_main,
    run_benchmark,
    update_scores,
)
from scripts.omr_benchmark.show_diff import format_sample_diff, format_sample_list, main as diff_main, resolve_record
from scripts.omr_benchmark.store import (
    JsonlBenchmarkStore,
    build_failure_record,
    build_success_record,
)
from tests.helpers.musicxml_eval import ScoreConfig, score_musicxml


def _xml(notes_xml: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time>
    <clef><sign>G</sign><line>2</line></clef></attributes>
    {notes_xml}
  </measure></part>
</score-partwise>"""


def _note(step: str, octave: int = 4, alter: int | None = None, ntype: str = "quarter") -> str:
    alt = f"<alter>{alter}</alter>" if alter is not None else ""
    return (
        f"<note><pitch><step>{step}</step>{alt}<octave>{octave}</octave></pitch>"
        f"<duration>4</duration><type>{ntype}</type></note>"
    )


def test_store_round_trip_dedup_and_malformed_lines(tmp_path: Path) -> None:
    exp = _xml(_note("C") + _note("D") + _note("E"))
    act = _xml(_note("C") + _note("F", alter=1) + _note("E"))
    res, events = score_musicxml(exp, act, ScoreConfig(notes_and_rests_only=True))

    p = tmp_path / "bench.jsonl"
    store = JsonlBenchmarkStore(p)
    assert store.load_records() == {}
    store.reset()
    store.append(build_failure_record("s1", "local", "initial crash"))
    store.append(build_success_record("s1", "local", res, events, elapsed_s=1.25))
    # Inject truncated line without trailing newline + append new record (crash recovery test)
    with p.open("a", encoding="utf-8") as fh:
        fh.write('{"sample_id": "partial_crash')
    store.append(build_success_record("s2", "local", res, events, elapsed_s=0.5))

    loaded = store.load_records()
    assert set(loaded) == {"s1", "s2"}
    assert loaded["s1"].error is None
    assert loaded["s1"].ned == pytest.approx(res.ned)
    assert loaded["s1"].match_count == 2
    assert len(loaded["s1"].diff_events) == 1
    assert store.already_processed_ids() == {"s1", "s2"}


def test_compare_detects_regressions_improvements_and_failures(tmp_path: Path, capsys) -> None:
    exp = _xml(_note("C") + _note("D") + _note("E") + _note("F"))
    good = _xml(_note("C") + _note("D") + _note("E") + _note("F"))
    mid = _xml(_note("C") + _note("G") + _note("E") + _note("F"))
    worse = _xml(_note("A") + _note("B") + _note("E") + _note("F"))

    cfg = ScoreConfig(notes_and_rests_only=True)
    r_good, e_good = score_musicxml(exp, good, cfg)
    r_mid, e_mid = score_musicxml(exp, mid, cfg)
    r_worse, e_worse = score_musicxml(exp, worse, cfg)

    base_p = tmp_path / "base.jsonl"
    head_p = tmp_path / "head.jsonl"
    base_store = JsonlBenchmarkStore(base_p)
    head_store = JsonlBenchmarkStore(head_p)

    base_store.append(build_success_record("s_same", "d", r_good, e_good))
    base_store.append(build_success_record("s_reg", "d", r_mid, e_mid))
    base_store.append(build_success_record("s_crash", "d", r_good, e_good))
    base_store.append(build_failure_record("s_fixed", "d", "old err"))
    base_store.append(build_success_record("only_base", "d", r_good, e_good))

    head_store.append(build_success_record("s_same", "d", r_good, e_good))
    head_store.append(build_success_record("s_reg", "d", r_worse, e_worse))
    head_store.append(build_failure_record("s_crash", "d", "new err"))
    head_store.append(build_success_record("s_fixed", "d", r_good, e_good))

    summary_only, regs_none = compare_files(head_p)
    assert "| head |" in summary_only
    assert regs_none == []

    md, regs = compare_files(head_p, base_p, max_regression_pp=0.5)
    # Regressions: s_reg (worse NED), s_crash (newly failed), only_base (missing from head)
    assert len(regs) == 3
    assert "REGRESSED (failed)" in md
    assert "FIXED" in md
    assert "only_base" in md

    assert compare_main([str(head_p), "--base", str(base_p), "--fail-on-regression"]) == 1
    assert "Mean NED change:" in capsys.readouterr().out
    assert compare_main([str(base_p), "--base", str(base_p), "--fail-on-regression"]) == 0


def test_show_diff_and_html_report_end_to_end(tmp_path: Path, capsys) -> None:
    exp = _xml(_note("C") * 6 + _note("D") + _note("E"))
    act = _xml(_note("C") * 5 + _note("G", alter=1) + _note("E") + _note("A"))
    res, evs = score_musicxml(exp, act, ScoreConfig(notes_and_rests_only=True))

    jsonl_p = tmp_path / "run.jsonl"
    store = JsonlBenchmarkStore(jsonl_p)
    store.append(build_success_record("sample_a", "local", res, evs, elapsed_s=2.5))
    store.append(build_success_record("sample_exact", "local", *score_musicxml(exp, exp, ScoreConfig(notes_and_rests_only=True))))
    store.append(build_failure_record("sample_err", "local", "RuntimeError('boom')"))

    recs = store.load_records()
    listing = format_sample_list(recs)
    assert "sample_err" in listing and "FAILED" in listing
    assert format_sample_list({}) == "No samples in benchmark file."
    assert resolve_record(recs, "sample_a").sample_id == "sample_a"
    # Index 0 must match row 0 of --list (worst-first: failures first, then highest NED).
    assert resolve_record(recs, "0").sample_id == "sample_err"
    assert resolve_record(recs, "1").sample_id == "sample_a"
    assert resolve_record(recs, "2").sample_id == "sample_exact"
    with pytest.raises(KeyError):
        resolve_record(recs, "unknown_id")

    assert "Exact match" in format_sample_diff(recs["sample_exact"])
    assert "ERROR:" in format_sample_diff(recs["sample_err"])
    assert "Summary:" in format_sample_diff(recs["sample_a"])

    assert diff_main([str(jsonl_p), "--list"]) == 0
    assert diff_main([str(jsonl_p), "--sample", "sample_a"]) == 0
    assert diff_main([str(jsonl_p), "--sample", "missing"]) == 1

    data = compute_report_data(recs, min_error_rate_count=1)
    assert data["total"] == 3 and data["succeeded"] == 2 and data["failed"] == 1
    assert data["top_substitutions"]["pitch"]
    html_out = generate_html_report(jsonl_p, tmp_path / "out.html")
    html_txt = html_out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_txt
    assert "sample_a" in html_txt
    assert "sample_err" in html_txt
    assert report_main([str(jsonl_p), "--output", str(tmp_path / "cli.html")]) == 0
    assert "Wrote HTML report" in capsys.readouterr().out


def test_runner_continue_update_sheet_photos_and_cli(monkeypatch, tmp_path: Path, capsys) -> None:
    exp_xml = _xml(_note("C") + _note("D"))
    act_xml = _xml(_note("C") + _note("E"))
    exp_path = tmp_path / "gt.musicxml"
    exp_path.write_text(exp_xml, encoding="utf-8")
    img_path = tmp_path / "in.png"
    img_path.write_bytes(b"png")

    s1 = BenchmarkSample("s1", "local", img_path, exp_path)
    s2 = BenchmarkSample("s2", "local", img_path, exp_path)

    calls: list[str] = []

    def _conv(sample: BenchmarkSample, out_xml: Path) -> Path:
        calls.append(sample.sample_id)
        if sample.sample_id == "s2":
            raise RuntimeError("synthetic omr failure")
        out_xml.parent.mkdir(parents=True, exist_ok=True)
        out_xml.write_text(act_xml, encoding="utf-8")
        return out_xml

    # Pre-seed stale XML for s2 to verify failed conversion clears it and update_scores keeps error
    stale_xml = tmp_path / "bench_xml" / "s2_actual.musicxml"
    stale_xml.parent.mkdir(parents=True, exist_ok=True)
    stale_xml.write_text(exp_xml, encoding="utf-8")

    out_jsonl = tmp_path / "bench.jsonl"
    recs = run_benchmark([s1, s2], out_jsonl, converter=_conv, save_xml=True)
    assert recs["s1"].error is None and recs["s1"].ned > 0
    assert recs["s2"].error is not None
    assert recs["s2"].actual_xml_rel is None
    assert not stale_xml.exists()
    assert calls == ["s1", "s2"]

    # Continue mode skips both already-recorded samples.
    run_benchmark([s1, s2], out_jsonl, converter=_conv, continue_run=True)
    assert calls == ["s1", "s2"]

    # Update mode rescored s1 from saved companion XML without turning s2 failure into success.
    updated = update_scores(out_jsonl, score_config=ScoreConfig(notes_and_rests_only=True, ignore_slur=True))
    assert updated["s1"].ned == pytest.approx(recs["s1"].ned)
    assert updated["s2"].error is not None

    # Test sheet-music-photos dataset discovery (both upstream scans/<id>/photos/photos.json and legacy photos/).
    ds_dir = tmp_path / "sheet-music-photos"
    scan_dir = ds_dir / "scans" / "mozart_01"
    scan_dir.mkdir(parents=True)
    (scan_dir / "page.pdf").write_bytes(b"%PDF")
    (scan_dir / "page.musicxml").write_text(exp_xml, encoding="utf-8")
    scan_photos = scan_dir / "photos"
    scan_photos.mkdir()
    (scan_photos / "01.jpg").write_bytes(b"jpg")
    (scan_photos / "photos.json").write_text(
        json.dumps({"photos": [{"file": "01.jpg", "conditions": ["flat"]}]}),
        encoding="utf-8",
    )
    photo_dir = ds_dir / "photos" / "set1"
    photo_dir.mkdir(parents=True)
    (photo_dir / "p1.jpg").write_bytes(b"jpg")
    (photo_dir / "p1.json").write_text(json.dumps({"scan": "mozart_01"}), encoding="utf-8")

    monkeypatch.setattr(
        "scripts.omr_benchmark.runner._rasterize_first_page",
        lambda pdf, out, dpi=200: (out.parent.mkdir(parents=True, exist_ok=True) or out.write_bytes(b"png") or out),
    )
    loaded_all = load_sheet_music_photos_samples(ds_dir, tmp_path / "work", only="all", verified_only=True)
    assert [s.sample_id for s in loaded_all] == [
        "scan/mozart_01",
        "photo/mozart_01/01",
        "photo/set1/p1",
    ]

    # Test local samples with PDF2MUSESCORE_TEST_SCORES_DIR
    scores_dir = tmp_path / "scores"
    scores_dir.mkdir()
    (scores_dir / "etude.musicxml").write_text(exp_xml, encoding="utf-8")
    (scores_dir / "etude.png").write_bytes(b"png")
    monkeypatch.setenv("PDF2MUSESCORE_TEST_SCORES_DIR", str(scores_dir))
    monkeypatch.setattr(
        "scripts.omr_benchmark.runner.extract_mscz_musicxml",
        lambda mscz, out_dir: (out_dir.mkdir(parents=True, exist_ok=True) or (out_dir / "bach_cello_suite_2.musicxml").write_text(exp_xml, encoding="utf-8") or (out_dir / "bach_cello_suite_2.musicxml")),
    )
    local_samples = load_local_samples(tmp_path / "local_work")
    assert any(s.sample_id == "etude" for s in local_samples)

    # Missing optional extras for polish-scores raises a clear actionable RuntimeError.
    monkeypatch.setitem(sys.modules, "datasets", None)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match=r"\.\[benchmark\]"):
        load_polish_scores_samples(tmp_path / "polish_work")

    # Unified CLI dispatcher + runner --update
    assert bench_cli.main(["--help"]) == 0
    assert bench_cli.main(["unknown_cmd"]) == 2
    assert bench_cli.main(["run", "--update", "--output", str(out_jsonl), "--html-report", str(tmp_path / "u.html")]) == 0
    assert (tmp_path / "u.html").is_file()
    empty_ds = tmp_path / "empty_ds"
    (empty_ds / "scans").mkdir(parents=True)
    assert runner_main(["--dataset", "sheet-music-photos", "--dataset-dir", str(empty_ds), "--only", "scans"]) == 1
    capsys.readouterr()


def test_make_pipeline_converter_propagates_cpu_governor_env(monkeypatch, tmp_path: Path) -> None:
    import pdf2musescore.pipeline as pipeline_mod
    from scripts.omr_benchmark.runner import make_pipeline_converter

    captured_configs: list[object] = []

    class _SpyPipeline:
        def __init__(self, cfg) -> None:
            captured_configs.append(cfg)

        def convert(self, _in_path: Path, out_xml: Path, **_kwargs) -> Path:
            out_xml.write_text("<score-partwise/>", encoding="utf-8")
            return out_xml

    monkeypatch.setattr(pipeline_mod, "Pipeline", _SpyPipeline)
    sample = BenchmarkSample("s1", "local", tmp_path / "in.png", tmp_path / "gt.musicxml")

    monkeypatch.setenv("PDF2MSCZ_CPU_THREADS", "2")
    monkeypatch.setenv("PDF2MSCZ_BACKGROUND_PRIORITY", "1")
    conv_env = make_pipeline_converter(work_dir=tmp_path / "w1", models_dir=tmp_path / "models")
    conv_env(sample, tmp_path / "out1.musicxml")
    assert captured_configs[-1].cpu_threads == 2  # type: ignore[attr-defined]
    assert captured_configs[-1].background_priority is True  # type: ignore[attr-defined]

    monkeypatch.delenv("PDF2MSCZ_CPU_THREADS", raising=False)
    monkeypatch.delenv("PDF2MSCZ_BACKGROUND_PRIORITY", raising=False)
    conv_default = make_pipeline_converter(work_dir=tmp_path / "w2", models_dir=tmp_path / "models")
    conv_default(sample, tmp_path / "out2.musicxml")
    assert captured_configs[-1].cpu_threads == 0  # type: ignore[attr-defined]
    assert captured_configs[-1].background_priority is False  # type: ignore[attr-defined]


def test_omr_benchmark_workflow_scopes_baseline_cache_by_model_version() -> None:
    import yaml

    wf_path = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "omr-benchmark.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    steps = {s["name"]: s for s in wf["jobs"]["benchmark"]["steps"]}

    models_expr = "${{ steps.cache_keys.outputs.models }}"
    expected_prefix = f"omr-baseline-master-{models_expr}-"

    save_key = steps["Cache master baseline"]["with"]["key"]
    assert save_key.startswith(expected_prefix)

    restore_with = steps["Restore master baseline for comparison"]["with"]
    assert restore_with["key"].startswith(expected_prefix)
    restore_keys = [ln.strip() for ln in restore_with["restore-keys"].splitlines() if ln.strip()]
    assert len(restore_keys) >= 1
    assert all(k.startswith(expected_prefix) for k in restore_keys)

    compare_step = steps["Compare against baseline and write Job Summary"]
    assert compare_step["env"]["MODELS_VER"] == models_expr
    assert "omr-baseline-master-$($env:MODELS_VER)-" in compare_step["run"]
