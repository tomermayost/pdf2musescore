"""Unit tests for scripts/ocr_text_diff.py inventory extraction, diffing, and CLI."""

from __future__ import annotations

import copy
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ocr_text_diff as otd  # noqa: E402

from pdf2musescore.model_store import ModelStatus  # noqa: E402

_SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise xmlns="http://www.musicxml.org/ns/musicxml" version="4.0">
  <work>
    <work-title>  Symphony   No. 1\n  </work-title>
  </work>
  <movement-title>\tAllegro   con brio </movement-title>
  <credit page="1">
    <credit-words>Composer\n   Name</credit-words>
    <credit-words>   </credit-words>
  </credit>
  <part-list>
    <score-part id="P1">
      <part-name>  Violin   I </part-name>
      <part-abbreviation> Vln.  I </part-abbreviation>
      <score-instrument id="P1-I1">
        <instrument-name> Violin  Solo </instrument-name>
      </score-instrument>
    </score-part>
    <score-part id="P2">
      <part-name>   </part-name>
      <part-abbreviation>Vc.</part-abbreviation>
      <score-instrument id="P2-I1">
        <instrument-name>Violoncello</instrument-name>
      </score-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <direction placement="above">
        <direction-type>
          <rehearsal enclosure="square">  A  </rehearsal>
        </direction-type>
        <direction-type>
          <words>  Allegro\t molto </words>
        </direction-type>
        <sound tempo="120"/>
      </direction>
      <direction placement="above">
        <direction-type>
          <rehearsal>   </rehearsal>
          <words></words>
        </direction-type>
        <sound tempo="   "/>
      </direction>
      <sound tempo="96"/>
    </measure>
    <measure number="2">
      <print new-page="yes"/>
      <direction placement="above">
        <direction-type>
          <rehearsal>B</rehearsal>
        </direction-type>
      </direction>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <print new-page="yes"/>
      <direction placement="below">
        <direction-type>
          <words>pizz.</words>
        </direction-type>
      </direction>
    </measure>
  </part>
</score-partwise>
"""

_EXPECTED_INVENTORY: dict[str, Any] = {
    "work_title": ["Symphony No. 1"],
    "movement_title": ["Allegro con brio"],
    "credit_words": ["Composer Name"],
    "part_names": ["Violin I"],
    "part_abbreviations": ["Vln. I", "Vc."],
    "instrument_names": ["Violin Solo", "Violoncello"],
    "rehearsals": [
        {"part": "P1", "measure": "1", "enclosure": "square", "text": "A"},
        {"part": "P1", "measure": "2", "enclosure": "", "text": "B"},
    ],
    "words": [
        {"part": "P1", "measure": "1", "text": "Allegro molto"},
        {"part": "P2", "measure": "1", "text": "pizz."},
    ],
    "sound_tempos": [
        {"part": "P1", "measure": "1", "tempo": "120"},
        {"part": "P1", "measure": "1", "tempo": "96"},
    ],
    "page_count": 2,
    "measure_counts": {"P1": 2, "P2": 1},
}


def test_extract_musicxml_text_inventory_inputs_bom_namespace_and_categories(tmp_path: Path) -> None:
    xml_path = tmp_path / "score.musicxml"
    bom_bytes = b"\xef\xbb\xbf" + _SAMPLE_XML.encode("utf-8")
    xml_path.write_bytes(bom_bytes)

    inv_from_path = otd.extract_musicxml_text_inventory(xml_path)
    inv_from_bytes = otd.extract_musicxml_text_inventory(bom_bytes)
    inv_from_str = otd.extract_musicxml_text_inventory("\ufeff" + _SAMPLE_XML)

    assert inv_from_path == _EXPECTED_INVENTORY
    assert inv_from_bytes == _EXPECTED_INVENTORY
    assert inv_from_str == _EXPECTED_INVENTORY

    # No parts -> page_count == 0 and measure_counts == {}
    empty_inv = otd.extract_musicxml_text_inventory("<score-partwise/>")
    assert empty_inv["page_count"] == 0
    assert empty_inv["measure_counts"] == {}
    assert empty_inv["words"] == []

    # Invalid input type raises TypeError
    with pytest.raises(TypeError, match="Expected Path, bytes, or str"):
        otd.extract_musicxml_text_inventory(123)  # type: ignore[arg-type]


def test_compare_inventories_detects_recall_precision_order_and_structure_drifts() -> None:
    base = copy.deepcopy(_EXPECTED_INVENTORY)
    assert otd.compare_inventories(base, copy.deepcopy(base)) == []

    # Recall loss for each key category must fail with missing=[...]
    for category in ("words", "rehearsals", "work_title", "sound_tempos", "part_names"):
        head = copy.deepcopy(base)
        head[category] = head[category][1:]
        diffs = otd.compare_inventories(base, head)
        assert len(diffs) == 1
        assert diffs[0].startswith(f"{category}:")
        assert "missing=[" in diffs[0]

    # Precision loss (extra item)
    head_extra = copy.deepcopy(base)
    head_extra["words"].append({"part": "P2", "measure": "1", "text": "arco"})
    diffs_extra = otd.compare_inventories(base, head_extra)
    assert len(diffs_extra) == 1
    assert "extra=[" in diffs_extra[0]

    # Mutation (same count, changed text)
    head_mut = copy.deepcopy(base)
    head_mut["words"][0]["text"] = "Presto"
    diffs_mut = otd.compare_inventories(base, head_mut)
    assert len(diffs_mut) == 1
    assert "missing=[" in diffs_mut[0] and "extra=[" in diffs_mut[0]

    # Reordered list with identical multiset
    head_order = copy.deepcopy(base)
    head_order["words"].reverse()
    diffs_order = otd.compare_inventories(base, head_order)
    assert len(diffs_order) == 1
    assert "sequence order mismatch" in diffs_order[0]

    # Changed page_count
    head_pages = copy.deepcopy(base)
    head_pages["page_count"] = 3
    diffs_pages = otd.compare_inventories(base, head_pages)
    assert diffs_pages == ["page_count: baseline=2 head=3"]

    # Changed / missing / extra measure_counts
    head_mc = copy.deepcopy(base)
    head_mc["measure_counts"] = {"P1": 3, "P3": 1}
    diffs_mc = otd.compare_inventories(base, head_mc)
    assert len(diffs_mc) == 1
    assert 'missing_parts=["P2"]' in diffs_mc[0]
    assert 'extra_parts=["P3"]' in diffs_mc[0]
    assert 'changed={"P1": [2, 3]}' in diffs_mc[0]

    # Structural schema validation branches (missing keys and invalid types)
    bad_base = {"work_title": "not-a-list", "page_count": True, "measure_counts": []}
    bad_head = {"work_title": [], "page_count": 1, "measure_counts": {}}
    bad_diffs = otd.compare_inventories(bad_base, bad_head)
    assert any("work_title: expected list values" in d for d in bad_diffs)
    assert any("rehearsals: missing key in baseline and head" in d for d in bad_diffs)
    assert any("page_count: baseline=True head=1" in d for d in bad_diffs)
    assert any("measure_counts: expected dict values" in d for d in bad_diffs)


def test_compare_manifests_timing_missing_extra_and_validation() -> None:
    inv_a = copy.deepcopy(_EXPECTED_INVENTORY)
    base_manifest = {
        "total_wall_s": 10.0,
        "total_cpu_s": 8.0,
        "samples": {
            "s1": {"wall_s": 4.0, "cpu_s": 3.0, "inventory": inv_a},
            "s2": {"wall_s": 6.0, "cpu_s": 5.0, "inventory": inv_a},
        },
    }
    head_same = {
        "total_wall_s": 5.0,
        "total_cpu_s": 4.0,
        "samples": {
            "s1": {"wall_s": 2.0, "cpu_s": 1.5, "inventory": copy.deepcopy(inv_a)},
            "s2": {"wall_s": 3.0, "cpu_s": 2.5, "inventory": copy.deepcopy(inv_a)},
            "s3": {"wall_s": 1.0, "cpu_s": 0.5, "inventory": copy.deepcopy(inv_a)},
        },
    }
    diffs, summary = otd.compare_manifests(base_manifest, head_same)
    assert diffs == []
    assert summary["samples_checked"] == 2
    assert summary["samples_passed"] == 2
    assert summary["samples_failed"] == 0
    assert summary["extra_in_head"] == ["s3"]
    assert summary["wall_delta_s"] == -5.0
    assert summary["wall_speedup"] == 2.0
    assert summary["cpu_delta_s"] == -4.0
    assert summary["cpu_speedup"] == 2.0

    # Missing baseline sample in head and invalid inventory payload
    head_bad = {
        "samples": {
            "s1": {"inventory": "bad-payload"},
        },
    }
    diffs_bad, summary_bad = otd.compare_manifests(base_manifest, head_bad)
    assert summary_bad["samples_passed"] == 0
    assert summary_bad["samples_failed"] == 2
    assert summary_bad["missing_in_head"] == ["s2"]
    assert any("[s1] invalid inventory payload" in d for d in diffs_bad)
    assert any("[s2] missing from head manifest" in d for d in diffs_bad)

    with pytest.raises(ValueError, match="Baseline manifest"):
        otd.compare_manifests({}, head_same)
    with pytest.raises(ValueError, match="Head manifest"):
        otd.compare_manifests(base_manifest, {})


def test_cli_record_verify_compare_and_error_paths(tmp_path: Path, monkeypatch) -> None:
    root_logger = logging.getLogger()
    app_logger = logging.getLogger("pdf2musescore")
    saved_root_handlers = root_logger.handlers[:]
    saved_root_level = root_logger.level
    saved_app_level = app_logger.level
    try:
        _run_cli_cases(tmp_path, monkeypatch)
    finally:
        root_logger.handlers[:] = saved_root_handlers
        root_logger.setLevel(saved_root_level)
        app_logger.setLevel(saved_app_level)


def _run_cli_cases(tmp_path: Path, monkeypatch) -> None:
    import pdf2musescore.model_store as model_store_mod
    import pdf2musescore.pipeline as pipeline_mod
    import tests.helpers.paths as paths_mod

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr(paths_mod, "resolve_local_models_dir", lambda: models_dir)

    class _ReadyManager:
        def __init__(self, d: Path) -> None:
            self._d = d

        def status(self) -> ModelStatus:
            return ModelStatus(
                ready=True,
                missing=(),
                homr_dir=self._d / "homr",
                ocr_dir=self._d / "rapidocr",
            )

    monkeypatch.setattr(model_store_mod, "ModelManager", _ReadyManager)

    current_payload = {"xml": _SAMPLE_XML}

    class _FakePipeline:
        def __init__(self, _cfg: Any) -> None:
            pass

        def convert(self, _pdf: Path, out_xml: Path, _pages: str | None, _opts: Any) -> None:
            out_xml.parent.mkdir(parents=True, exist_ok=True)
            out_xml.write_text(current_payload["xml"], encoding="utf-8")

    monkeypatch.setattr(pipeline_mod, "Pipeline", _FakePipeline)

    baseline_json = tmp_path / "ocr_diff" / "baseline.json"
    head_json = tmp_path / "ocr_diff" / "head.json"

    assert (
        otd.main(
            [
                "record",
                "--only",
                "bach_bwv1008_p1",
                "--output",
                str(baseline_json),
                "--work-dir",
                str(tmp_path / "work_rec"),
            ]
        )
        == 0
    )
    assert baseline_json.is_file()
    manifest_text = baseline_json.read_text(encoding="utf-8")
    users_prefix_win = "c:" + "\\users\\"
    users_prefix_posix = "c:" + "/users/"
    assert users_prefix_win not in manifest_text.lower()
    assert users_prefix_posix not in manifest_text.lower()

    # Identical verify + compare pass with return code 0
    assert (
        otd.main(
            [
                "verify",
                "--only",
                "bach_bwv1008_p1",
                "--baseline",
                str(baseline_json),
                "--head-output",
                str(head_json),
                "--work-dir",
                str(tmp_path / "work_ver_ok"),
            ]
        )
        == 0
    )
    assert head_json.is_file()
    assert otd.main(["compare", "--baseline", str(baseline_json), "--head", str(head_json)]) == 0

    # Recall loss of a single word, sound tempo, or rehearsal fails both verify and compare
    mutations = [
        "<words>  Allegro\t molto </words>",
        '<sound tempo="96"/>',
        '<rehearsal enclosure="square">  A  </rehearsal>',
    ]
    for idx, snippet in enumerate(mutations):
        assert snippet in _SAMPLE_XML
        current_payload["xml"] = _SAMPLE_XML.replace(snippet, "")
        mut_head = tmp_path / "ocr_diff" / f"head_mut_{idx}.json"
        assert (
            otd.main(
                [
                    "verify",
                    "--only",
                    "bach_bwv1008_p1",
                    "--baseline",
                    str(baseline_json),
                    "--head-output",
                    str(mut_head),
                    "--work-dir",
                    str(tmp_path / f"work_ver_mut_{idx}"),
                ]
            )
            == 1
        )
        assert otd.main(["compare", "--baseline", str(baseline_json), "--head", str(mut_head)]) == 1

    # Unknown --only sample ID fails cleanly
    assert (
        otd.main(
            [
                "record",
                "--only",
                "nonexistent_sample_id",
                "--output",
                str(tmp_path / "ocr_diff" / "bad.json"),
                "--work-dir",
                str(tmp_path / "work_bad"),
            ]
        )
        == 1
    )

    # Missing baseline file fails cleanly
    assert otd.main(["verify", "--baseline", str(tmp_path / "missing.json")]) == 1
    assert (
        otd.main(
            [
                "compare",
                "--baseline",
                str(tmp_path / "missing.json"),
                "--head",
                str(head_json),
            ]
        )
        == 1
    )

    # Missing baseline sample in head fails compare cleanly
    base_with_extra = json.loads(baseline_json.read_text(encoding="utf-8"))
    base_with_extra["samples"]["extra_missing_in_head"] = copy.deepcopy(
        base_with_extra["samples"]["bach_bwv1008_p1"]
    )
    extra_base_path = tmp_path / "ocr_diff" / "baseline_extra.json"
    extra_base_path.write_text(json.dumps(base_with_extra), encoding="utf-8")
    assert otd.main(["compare", "--baseline", str(extra_base_path), "--head", str(head_json)]) == 1

    # Verify with --only subset of baseline still succeeds
    current_payload["xml"] = _SAMPLE_XML
    assert (
        otd.main(
            [
                "verify",
                "--only",
                "bach_bwv1008_p1",
                "--baseline",
                str(extra_base_path),
                "--work-dir",
                str(tmp_path / "work_ver_subset"),
            ]
        )
        == 0
    )

    # Verify where requested sample is missing from baseline fails cleanly
    base_other = tmp_path / "ocr_diff" / "baseline_other.json"
    other_payload = {"samples": {"other_sample": base_with_extra["samples"]["bach_bwv1008_p1"]}}
    base_other.write_text(json.dumps(other_payload), encoding="utf-8")
    assert (
        otd.main(
            [
                "verify",
                "--only",
                "bach_bwv1008_p1",
                "--baseline",
                str(base_other),
                "--work-dir",
                str(tmp_path / "work_ver_missing_in_base"),
            ]
        )
        == 1
    )
