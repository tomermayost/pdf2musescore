"""Unit tests for ``tests.helpers.rhythm_assertions`` and extracted measure excerpts."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from pdf2musescore.musicxml import merge_files
from pdf2musescore.options import ConversionOptions
from tests.helpers.paths import ROOT
from tests.helpers.rhythm_assertions import (
    _is_dyadic_ticks,
    _safe_int,
    _voice_sort_key,
    check_sanitization_idempotent,
    compute_coincidence_and_shift_metrics,
    inspect_musicxml_rhythm_defects,
    part_split_voices,
    scan_mscx_garbage_rests,
)

EXCERPTS_DIR = ROOT / "tests" / "fixtures" / "rhythm_stress_measures"

_POST_A2373C4_DETECTION_EXPECTATIONS = [
    ("gestillte_sehnsucht_m24_a2373c4.musicxml", "local-sanitize", ("intra_tuplet_gaps", "unpaired_or_nested_tuplets")),
    (
        "deux_ancolies_m1_a2373c4.musicxml",
        "local-sanitize",
        ("duration_type_mismatches", "intra_tuplet_gaps", "unpaired_or_nested_tuplets"),
    ),
    ("le_jet_d_eau_m8_a2373c4.musicxml", "local-sanitize", ("non_dyadic_measure_extents", "non_dyadic_primary_voice_gaps")),
    ("liebesglut_m2_a2373c4.musicxml", "local-sanitize", ("same_voice_overlaps",)),
    ("ia_b10310472_m6_a2373c4.musicxml", "upstream-homr", ("same_voice_overlaps",)),
    ("harmonie_du_soir_m10_a2373c4.musicxml", "upstream-homr+local-sanitize", ("non_dyadic_primary_voice_gaps",)),
]

_RAW_HOMR100_GUARD_EXPECTATIONS = [
    ("gestillte_sehnsucht_m24.musicxml", "local-sanitize", True),
    ("deux_ancolies_m1.musicxml", "local-sanitize", True),
    ("le_jet_d_eau_m8.musicxml", "local-sanitize", True),
    ("liebesglut_m2.musicxml", "local-sanitize", True),
    ("ia_b10310472_m6.musicxml", "upstream-homr", False),
    ("harmonie_du_soir_m10.musicxml", "upstream-homr+local-sanitize", False),
    ("slub_322782554_m8.musicxml", "upstream-homr+local-sanitize", False),
]

_HISTORICAL_071_EXPECTATIONS = [
    (
        "liebeszauber_m2_v071.musicxml",
        ("intra_tuplet_gaps", "non_dyadic_measure_extents", "non_dyadic_primary_voice_gaps"),
    ),
    ("le_balcon_m22_v071.musicxml", ("same_voice_overlaps", "unpaired_or_nested_tuplets")),
    (
        "an_die_tauben_m3_v071.musicxml",
        ("intra_tuplet_gaps", "non_dyadic_measure_extents", "non_dyadic_primary_voice_gaps"),
    ),
    ("ungeduld_m26_v071.musicxml", ("same_voice_overlaps",)),
    ("practische_klavier_m6_v071.musicxml", ("non_dyadic_measure_extents", "non_dyadic_primary_voice_gaps")),
    ("homr250_leading_fwd.musicxml", ("intra_tuplet_gaps",)),
]

_CLEAN_CONTROLS = [
    "clean_paired_5_4_quintuplet.musicxml",
    "clean_homr_measure_rest_breve.musicxml",
    "clean_cross_staff_triplet.musicxml",
    "clean_pickup_anacrusis_3_4.musicxml",
    "clean_mid_score_time_div_change.musicxml",
    "clean_chord_repeated_tuplet_notations.musicxml",
    "clean_numbered_nested_tuplet.musicxml",
]


def _wrap(body: str) -> ET.Element:
    return ET.fromstring(f'<score-partwise version="4.0">{body}</score-partwise>')


@pytest.mark.parametrize(
    ("filename", "_origin", "expected_fields"),
    _POST_A2373C4_DETECTION_EXPECTATIONS,
    ids=[row[0] for row in _POST_A2373C4_DETECTION_EXPECTATIONS],
)
def test_active_homr100_excerpts_detected_positively(
    filename: str, _origin: str, expected_fields: tuple[str, ...]
) -> None:
    rep = inspect_musicxml_rhythm_defects(ET.parse(EXCERPTS_DIR / filename).getroot())
    assert not rep.is_clean
    counts = rep.counts()
    for field_name in expected_fields:
        assert counts[field_name] > 0, f"{filename}: expected {field_name} > 0, got {rep}"


@pytest.mark.parametrize(
    ("filename", "expected_fields"),
    _HISTORICAL_071_EXPECTATIONS,
    ids=[row[0] for row in _HISTORICAL_071_EXPECTATIONS],
)
def test_historical_071_excerpts_detected_positively(
    filename: str, expected_fields: tuple[str, ...]
) -> None:
    rep = inspect_musicxml_rhythm_defects(ET.parse(EXCERPTS_DIR / filename).getroot())
    assert not rep.is_clean
    counts = rep.counts()
    for field_name in expected_fields:
        assert counts[field_name] > 0, f"{filename}: expected {field_name} > 0, got {rep}"


def _measure_max_cursor(measure: ET.Element) -> int:
    cur = 0
    max_cur = 0
    for el in measure:
        if el.tag == "note" and el.find("grace") is None and el.find("chord") is None:
            cur += _safe_int(el.findtext("duration"), 0)
            max_cur = max(max_cur, cur)
        elif el.tag == "forward":
            cur += _safe_int(el.findtext("duration"), 0)
            max_cur = max(max_cur, cur)
        elif el.tag == "backup":
            cur = max(0, cur - _safe_int(el.findtext("duration"), 0))
    return max_cur


@pytest.mark.parametrize(
    ("filename", "origin", "raw_clean"),
    _RAW_HOMR100_GUARD_EXPECTATIONS,
    ids=[row[0] for row in _RAW_HOMR100_GUARD_EXPECTATIONS],
)
def test_active_homr100_excerpts_clean_after_merge_files_guard(
    tmp_path: Path, filename: str, origin: str, raw_clean: bool
) -> None:
    """Strict reproduction guards executed through the real ``merge_files`` chain."""
    raw_rep = inspect_musicxml_rhythm_defects(ET.parse(EXCERPTS_DIR / filename).getroot())
    assert raw_rep.is_clean is raw_clean, f"{filename}: unexpected raw.is_clean={raw_rep.is_clean} ({raw_rep.summary()})"
    out_xml = tmp_path / filename
    merge_files(
        [EXCERPTS_DIR / filename],
        out_xml,
        options=ConversionOptions(),
        fallback_title="test",
    )
    post_root = ET.parse(out_xml).getroot()
    rep = inspect_musicxml_rhythm_defects(post_root)
    assert rep.is_clean, f"{filename} ({origin}) still has defects after merge_files: {rep.summary()}"
    ok, diff = check_sanitization_idempotent(ET.parse(EXCERPTS_DIR / filename).getroot())
    assert ok, f"{filename} sanitization not idempotent:\n{diff}"

    if filename == "deux_ancolies_m1.musicxml":
        p2_m = post_root.find("./part[@id='P2']/measure")
        assert p2_m is not None
        assert [t.get("type") for t in p2_m.findall(".//tuplet")] == ["start", "stop"] * 4
    elif filename == "gestillte_sehnsucht_m24.musicxml":
        p3_m = post_root.find("./part[@id='P3']/measure")
        assert p3_m is not None
        assert [t.get("type") for t in p3_m.findall(".//tuplet")] == ["start", "stop"] * 4
    elif filename == "liebesglut_m2.musicxml":
        p2_m = post_root.find("./part[@id='P2']/measure")
        assert p2_m is not None
        assert [f.findtext("duration") for f in p2_m.findall("forward")] == ["1"]
        assert _measure_max_cursor(p2_m) == 12
    elif filename == "le_jet_d_eau_m8.musicxml":
        p2_m = post_root.find("./part[@id='P2']/measure")
        assert p2_m is not None
        assert "26" in [f.findtext("duration") for f in p2_m.findall("forward")]
        assert _measure_max_cursor(p2_m) == 60
    elif filename == "harmonie_du_soir_m10.musicxml":
        p2_m = post_root.find("./part[@id='P2']/measure")
        assert p2_m is not None
        fwds = [f.findtext("duration") for f in p2_m.findall("forward")]
        assert "2" in fwds
        assert [t.get("type") for t in p2_m.findall(".//tuplet")] == ["start", "stop"] * 2
        v1_f_durs = [
            n.findtext("duration")
            for n in p2_m.findall("note")
            if n.findtext("voice") == "1" and n.findtext("pitch/step") == "F"
        ]
        assert v1_f_durs == ["4", "2"]
    elif filename == "ia_b10310472_m6.musicxml":
        p1_m = post_root.find("./part[@id='P1']/measure")
        assert p1_m is not None
        d_notes = [
            n for n in p1_m.findall("note")
            if n.find("chord") is None and n.findtext("pitch/step") == "D" and n.findtext("staff") == "2"
        ]
        assert [n.findtext("voice") for n in d_notes] == ["6"]
        assert "2" in [b.findtext("duration") for b in p1_m.findall("backup")]
        v5_first3 = [
            n for n in p1_m.findall("note")
            if n.find("chord") is None and n.findtext("voice") == "5"
        ][:3]
        assert [n.findtext("pitch/step") for n in v5_first3] == ["B", "E", "G"]
        assert [n.findtext("staff") for n in v5_first3] == ["2", "2", "1"]
        assert [[(b.get("number"), b.text) for b in n.findall("beam")] for n in v5_first3] == [
            [("1", "begin")],
            [("1", "continue")],
            [("1", "end")],
        ]
    elif filename == "slub_322782554_m8.musicxml":
        p2_m = post_root.find("./part[@id='P2']/measure")
        assert p2_m is not None
        assert p2_m.findtext("./attributes/divisions") == "6"
        untupled = [
            n for n in p2_m.findall("note")
            if n.find("time-modification") is None and n.findtext("type") == "eighth"
        ]
        assert len(untupled) == 6
        assert all(n.findtext("duration") == "3" for n in untupled)


@pytest.mark.parametrize("filename", _CLEAN_CONTROLS)
def test_clean_negative_control_excerpts_have_zero_defects(filename: str) -> None:
    rep = inspect_musicxml_rhythm_defects(ET.parse(EXCERPTS_DIR / filename).getroot())
    assert rep.is_clean, f"{filename} falsely reported: {rep}"
    assert rep.summary() == "clean"


def test_misc_edge_cases_for_rhythm_assertions() -> None:
    # _is_dyadic_ticks and _safe_int / _voice_sort_key edges
    assert _is_dyadic_ticks(0, 6) is True
    assert _is_dyadic_ticks(1, 0) is False
    assert _is_dyadic_ticks(3, 6) is True
    assert _is_dyadic_ticks(2, 6) is False
    assert _safe_int(None, 7) == 7
    assert _safe_int("bad", 9) == 9
    assert _voice_sort_key("alpha")[0] == 1
    assert _voice_sort_key("2") < _voice_sort_key("10")

    # Empty measure with non-dyadic trailing forward, senza-misura, grace/cue, stray stop, unclosed start,
    # non-integer type mismatch, dotted note, and typeless rest
    root = _wrap(
        '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        '<part id="P1">'
        '<measure number="1">'
        "<attributes><divisions>6</divisions><time><senza-misura/></time></attributes>"
        "<forward><duration>2</duration></forward>"
        "</measure>"
        '<measure number="2">'
        "<attributes><divisions>6</divisions></attributes>"
        '<note><grace/><pitch><step>C</step><octave>4</octave></pitch><type>16th</type></note>'
        '<note><cue/><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><type>16th</type></note>'
        '<note><rest/><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>9</duration><voice>1</voice><type>quarter</type><dot/><staff>1</staff>'
        '<notations><tuplet type="stop"/></notations></note>'
        '<note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff>'
        '<notations><tuplet type="start"/></notations></note>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff>'
        '<notations><tuplet type="start"/></notations></note>'
        '<note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>'
        "<backup><duration>100</duration></backup>"
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>'
        "</measure>"
        "</part>"
    )
    rep = inspect_musicxml_rhythm_defects(root)
    assert rep.non_dyadic_measure_extents
    assert rep.unpaired_or_nested_tuplets
    assert rep.same_voice_overlaps


def test_part_split_voices_and_trailing_forward_extent() -> None:
    root = _wrap(
        '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>6</divisions><staves>2</staves></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>'
        "<backup><duration>6</duration></backup>"
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>6</duration><voice>1</voice><type>quarter</type><staff>2</staff></note>'
        "<forward><duration>2</duration></forward>"
        "</measure></part>"
    )
    part = root.find("part")
    assert part is not None
    assert part_split_voices(part) == {"1"}
    rep = inspect_musicxml_rhythm_defects(root)
    assert any("trailing forward" in msg for msg in rep.non_dyadic_measure_extents)
    assert rep.same_voice_overlaps


def test_scan_mscx_garbage_rests_multipart_mapping_and_controls(tmp_path: Path) -> None:
    src_xml = _wrap(
        "<part-list>"
        '<score-part id="P1"><part-name>Voice</part-name></score-part>'
        '<score-part id="P2"><part-name>Piano</part-name></score-part>'
        "</part-list>"
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>4</divisions></attributes>"
        '<note><rest/><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>'
        "</measure></part>"
        '<part id="P2"><measure number="1">'
        "<attributes><divisions>4</divisions><staves>2</staves></attributes>"
        '<note><rest/><duration>1</duration><voice>1</voice><type>16th</type><dot/><dot/><staff>1</staff></note>'
        '<note><rest/><duration>12</duration><voice>1</voice><type>half</type><dot/><dot/><staff>2</staff></note>'
        "</measure></part>"
    )
    # Global staff mapping: P1 s1 -> S1, P2 s1 -> S2 (1 source 16th d=2), P2 s2 -> S3 (benign half d=2)
    mscx_clean = ET.fromstring(
        "<museScore><Score>"
        '<Staff id="1"><Measure><voice><Rest><durationType>half</durationType><dots>2</dots></Rest></voice></Measure></Staff>'
        '<Staff id="2"><Measure><voice><Rest><durationType>16th</durationType><dots>2</dots></Rest></voice></Measure></Staff>'
        '<Staff id="3"><Measure><voice><Rest><durationType>quarter</durationType><dots>2</dots></Rest></voice></Measure></Staff>'
        "</Score></museScore>"
    )
    clean_rep = scan_mscx_garbage_rests(src_xml, mscx_clean)
    assert clean_rep.is_clean
    assert clean_rep.source_flagged_count == 1
    assert clean_rep.mscx_flagged_count == 1

    # Add synthesized 128th, triple-dotted quarter, and extra double-dotted 32nd on S2/S3
    src_path = tmp_path / "src.musicxml"
    mscx_path = tmp_path / "bad.mscx"
    ET.ElementTree(src_xml).write(src_path, encoding="utf-8")
    mscx_bad = ET.fromstring(
        "<museScore><Score>"
        '<Staff id="1"><Measure><voice><Rest><durationType>quarter</durationType><dots>3</dots></Rest></voice></Measure></Staff>'
        '<Staff id="2"><Measure><voice>'
        "<Rest><durationType>16th</durationType><dots>2</dots></Rest>"
        "<Rest><durationType>32nd</durationType><dots>2</dots></Rest>"
        "</voice></Measure></Staff>"
        '<Staff id="3"><Measure><voice><Rest><durationType>128th</durationType></Rest></voice></Measure></Staff>'
        "</Score></museScore>"
    )
    ET.ElementTree(mscx_bad).write(mscx_path, encoding="utf-8")
    bad_rep = scan_mscx_garbage_rests(src_path, mscx_path)
    assert not bad_rep.is_clean
    assert len(bad_rep.synthesized_rests) == 3
    assert any("S1M1:quarter(d=3)" in s for s in bad_rep.synthesized_rests)
    assert any("S2M1:32nd(d=2)" in s for s in bad_rep.synthesized_rests)
    assert any("S3M1:128th(d=0)" in s for s in bad_rep.synthesized_rests)


def test_scan_mscx_garbage_rests_infers_staves_without_staves_tag() -> None:
    src_xml = _wrap(
        '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        '<note><rest/><duration>4</duration><voice>1</voice><staff>2</staff></note>'
        "</measure></part>"
    )
    mscx = ET.fromstring(
        "<museScore><Score>"
        '<Staff id="1"><Measure><voice><Rest><durationType>quarter</durationType></Rest></voice></Measure></Staff>'
        '<Staff id="2"><Measure><voice><Rest><durationType>128th</durationType></Rest></voice></Measure></Staff>'
        "</Score></museScore>"
    )
    rep = scan_mscx_garbage_rests(src_xml, mscx)
    assert rep.synthesized_rests == ["S2M1:128th(d=0)"]


def test_compute_coincidence_and_shift_metrics() -> None:
    orig = _wrap(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>4</divisions></attributes>"
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice></note>'
        '<note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice></note>'
        "<backup><duration>8</duration></backup>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice></note>'
        "</measure>"
        '<measure number="2"><note><rest/><duration>4</duration><voice>1</voice></note></measure>'
        "</part>"
    )
    # Shift v=2 second note by +2 ticks; drop measure 2 note to verify mismatch skip
    repaired = _wrap(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>4</divisions></attributes>"
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice></note>'
        '<note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice></note>'
        "<backup><duration>8</duration></backup>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration><voice>2</voice></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice></note>'
        "</measure>"
        '<measure number="2"></measure>'
        "</part>"
    )
    metrics = compute_coincidence_and_shift_metrics(orig, repaired)
    assert metrics.shifted_events == 1
    assert metrics.max_shift_ticks == 2
    assert metrics.coincident_total == 2
    assert metrics.coincident_kept == 1


def test_check_sanitization_idempotent_true_and_false(monkeypatch) -> None:
    clean = ET.parse(EXCERPTS_DIR / "clean_pickup_anacrusis_3_4.musicxml").getroot()
    ok, diff = check_sanitization_idempotent(clean)
    assert ok is True
    assert diff == ""

    # Force a non-idempotent second pass to test diff reporting branch
    counter = {"n": 0}

    def _flaky_sanitize(root: ET.Element) -> None:
        counter["n"] += 1
        m = root.find(".//measure")
        if m is not None and counter["n"] == 2:
            ET.SubElement(m, "direction")

    monkeypatch.setattr("tests.helpers.rhythm_assertions.sanitize_score", _flaky_sanitize)
    ok2, diff2 = check_sanitization_idempotent(clean)
    assert ok2 is False
    assert "sanitize_pass_1" in diff2 and "sanitize_pass_2" in diff2


def test_nested_tuplet_numeric_order_and_inner_span_accounting() -> None:
    """Verify nested tuplets use numeric sorting, accurate inner dur_sum, and no double-counting."""
    # Case 1: Incomplete inner tuplet#10 nested inside outer tuplet#2 (tests "10" vs "2" numeric sort
    # and accurate inner dur_sum after a non-dyadic leading gap -> homr#250 leading_gap flagged).
    # div=6 => 1/4=6 ticks, triplet-eighth=2 ticks (non-dyadic).
    incomplete_inner = _wrap(
        '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>6</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        "<forward><duration>2</duration></forward>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff>'
        '<notations><tuplet type="start" number="2"/><tuplet type="start" number="10"/></notations></note>'
        '<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff>'
        "</note>"
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff>'
        '<notations><tuplet type="stop" number="10"/></notations></note>'
        '<note><pitch><step>F</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff>'
        '<notations><tuplet type="stop" number="2"/></notations></note>'
        "</measure></part>"
    )
    rep_incomp = inspect_musicxml_rhythm_defects(incomplete_inner)
    # Inner tuplet#10 spanned 2 + 2 + 1 = 5 ticks (non-dyadic!) after non-dyadic leading gap 2.
    assert any("tuplet#10: leading_gap=0..2" in m and "span=5/24" in m for m in rep_incomp.intra_tuplet_gaps)
    # Outer tuplet#2 spanned 2 + 2 + 1 + 1 = 6 ticks (dyadic quarter), so it is NOT falsely flagged.
    assert not any("tuplet#2: leading_gap" in m for m in rep_incomp.intra_tuplet_gaps)

    # Case 2: Clean nested tuplets where outer#2 (paired 5:4, 4x1=4 ticks = 1/5 whole, non-dyadic)
    # contains inner#10 closing on the same final note; paired_tuplet_dur_sum must NOT double-count
    # inner notes. At div=5, quarter=5 ticks (dyadic), 5:4 16th = (5/4)*(4/5) = 1 tick exact!
    # non_tuplet_end = 9 - 4 = 5 (dyadic) => extent exempt; double-counting would give 9 - 6 = 3 (fail).
    clean_nested_paired = _wrap(
        '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>5</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>5</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>'
        '<note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type>'
        '<time-modification><actual-notes>5</actual-notes><normal-notes>4</normal-notes></time-modification><staff>1</staff>'
        '<notations><tuplet type="start" number="2"/></notations></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type>'
        '<time-modification><actual-notes>5</actual-notes><normal-notes>4</normal-notes></time-modification><staff>1</staff>'
        '<notations><tuplet type="start" number="10"/></notations></note>'
        '<note><pitch><step>F</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type>'
        '<time-modification><actual-notes>5</actual-notes><normal-notes>4</normal-notes></time-modification><staff>1</staff>'
        "</note>"
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type>'
        '<time-modification><actual-notes>5</actual-notes><normal-notes>4</normal-notes></time-modification><staff>1</staff>'
        '<notations><tuplet type="stop" number="10"/><tuplet type="stop" number="2"/></notations></note>'
        "</measure></part>"
    )
    rep_clean = inspect_musicxml_rhythm_defects(clean_nested_paired)
    assert rep_clean.is_clean, f"Expected clean nested paired tuplet, got {rep_clean}"


# --- Phase 2 (#110) unit regression tests for Round 2 & Round 3 invariants -----


def test_r2_m1_orphan_visual_resync_non_representable_and_beam_stripping(caplog) -> None:
    from pdf2musescore.fullscore.align.rhythm_repair import _reconcile_duration_type_mismatches
    from pdf2musescore.musicxml import duration_to_type_and_dots, sanitize_score

    # Shared helper check
    assert duration_to_type_and_dots(0, 6) is None
    assert duration_to_type_and_dots(3, 6) == ("eighth", 0)
    assert duration_to_type_and_dots(9, 6) == ("quarter", 1)
    assert duration_to_type_and_dots(21, 6) == ("half", 2)
    assert duration_to_type_and_dots(5, 6) is None

    # Disagreeing 3:2 orphan (div=6, dur=2, type=quarter -> dur=3, type=eighth, 0 dots, strip beam #2)
    # plus 3:2 quarter orphan -> half (strips all beams), plus non-representable 5:4 orphan (keeps type)
    root = _wrap(
        '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>6</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>'
        '<beam number="1">begin</beam><beam number="2">begin</beam></note>'
        '<note><pitch><step>D</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type><dot/>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>'
        '<beam number="1">end</beam></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type>'
        '<time-modification><actual-notes>5</actual-notes><normal-notes>4</normal-notes></time-modification></note>'
        "</measure></part>"
    )
    with caplog.at_level("DEBUG", logger="pdf2musescore.musicxml.tuplets"):
        sanitize_score(root)
    notes = root.findall(".//note")
    assert notes[0].findtext("duration") == "3"
    assert notes[0].findtext("type") == "eighth"
    assert len(notes[0].findall("dot")) == 0
    assert [(b.get("number"), b.text) for b in notes[0].findall("beam")] == [("1", "begin")]
    assert notes[1].findtext("duration") == "12"
    assert notes[1].findtext("type") == "half"
    assert len(notes[1].findall("dot")) == 0
    assert notes[1].findall("beam") == []
    # 5:4 orphan (dur=4 at div=6 -> 5 ticks, non-representable) keeps original <type> and logs DEBUG
    assert notes[2].findtext("duration") == "5"
    assert notes[2].findtext("type") == "eighth"
    assert "not a standard type/dots value" in caplog.text

    # Reconciling duration/type mismatches afterwards reports changed == False on the resynced 3:2 notes
    m = root.find("./part/measure")
    assert m is not None
    # Strip non-representable 5:4 note before asserting idempotent mismatch check on the 3:2 notes
    m.remove(notes[2])
    total_before = sum(int(n.findtext("duration") or "0") for n in m.findall("note"))
    assert _reconcile_duration_type_mismatches(m, 6) is False
    total_after = sum(int(n.findtext("duration") or "0") for n in m.findall("note"))
    assert total_before == total_after


def test_r2_1_zero_drift_forward_and_mid_triplet_anchor() -> None:
    from pdf2musescore.musicxml.sanitize import sanitize_non_dyadic_forwards

    # R2-1: div=3, N(1) | FWD(3) -> FWD(3) stays 3 because old_d % step == 0 and new_cursor == old_cursor
    r1 = _wrap(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>3</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>'
        "<forward><duration>3</duration></forward>"
        '<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice></note>'
        "</measure></part>"
    )
    sanitize_non_dyadic_forwards(r1)
    assert r1.findtext(".//forward/duration") == "3"

    # Mid-triplet anchor preservation: triplet N(1)+N(1)+N(1) | BAK(3) | DIR | FWD(1) keeps FWD(1)
    r2 = _wrap(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>3</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>'
        '<note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>'
        "<backup><duration>3</duration></backup>"
        '<direction><direction-type><words>p</words></direction-type></direction>'
        "<forward><duration>1</duration></forward>"
        '<note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice></note>'
        "</measure></part>"
    )
    sanitize_non_dyadic_forwards(r2)
    assert r2.findtext(".//forward/duration") == "1"


def test_r2_2_and_r2_6_voice_allocation_and_split_grand_staff_cap(caplog) -> None:
    from pdf2musescore.musicxml.sanitize import resolve_same_voice_overlaps

    # R2-2: staff 2 owns only v=7 -> overlap on staff 2 allocates 8 (> 7)
    p1 = ET.fromstring(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>4</divisions><staves>2</staves></attributes>"
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        "<backup><duration>4</duration></backup>"
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>7</voice><staff>2</staff></note>'
        "<backup><duration>4</duration></backup>"
        '<note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration><voice>7</voice><staff>2</staff></note>'
        "</measure></part>"
    )
    origin = resolve_same_voice_overlaps(p1)
    assert origin
    s2_voices = sorted(
        n.findtext("voice") for n in p1.findall(".//note") if n.findtext("staff") == "2"
    )
    assert s2_voices == ["7", "8"]

    # R2-6: exempt split grand-staff v=1 occupies staves 1 and 2, plus v=2, v=3, v=4 on staff 1 => cap=4 hit!
    p2 = ET.fromstring(
        '<part id="P1">'
        '<measure number="1">'
        "<attributes><divisions>4</divisions><staves>2</staves></attributes>"
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        "<backup><duration>4</duration></backup>"
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><staff>2</staff></note>'
        "</measure>"
        '<measure number="2">'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>2</voice><staff>1</staff></note>'
        "<backup><duration>4</duration></backup>"
        '<note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>3</voice><staff>1</staff></note>'
        "<backup><duration>4</duration></backup>"
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>4</voice><staff>1</staff></note>'
        "<backup><duration>4</duration></backup>"
        '<note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><voice>2</voice><staff>1</staff></note>'
        "</measure>"
        "</part>"
    )
    with caplog.at_level("WARNING", logger="pdf2musescore.musicxml.sanitize"):
        resolve_same_voice_overlaps(p2)
    assert "4-voice cap reached" in caplog.text
    m2_voices = [n.findtext("voice") for n in p2.findall("./measure[@number='2']/note")]
    assert m2_voices == ["2", "3", "4", "2"]


def test_r2_3_minor1_precomputed_plan_fallback_and_prescale_cap(caplog) -> None:
    from pdf2musescore.musicxml.tuplets import (
        _Plan,
        _sanitize_measure_tuplets,
        sanitize_part_tuplets,
    )

    # Mismatched precomputed plan triggers DEBUG log and recomputes safely
    m = ET.fromstring(
        '<measure number="1">'
        "<attributes><divisions>6</divisions></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>'
        '<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>'
        "</measure>"
    )
    first_note = m.find("note")
    assert first_note is not None
    bad_plans = {id(first_note): [_Plan(0, 0.0, 0, 99)]}
    with caplog.at_level("DEBUG", logger="pdf2musescore.musicxml.tuplets"):
        _sanitize_measure_tuplets(m, 6, precomputed_plans=bad_plans)
    assert "precomputed tuplet plan mismatch; recomputing" in caplog.text
    assert [t.get("type") for t in m.findall(".//tuplet")] == ["start", "stop"]

    # Pre-scale cap overflow (max_div * need_factor > 3840) logs WARNING and proceeds without scaling
    caplog.clear()
    cap_part = ET.fromstring(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>2000</divisions></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>'
        "</measure></part>"
    )
    with caplog.at_level("WARNING", logger="pdf2musescore.musicxml.tuplets"):
        sanitize_part_tuplets(cap_part)
    assert "exceeds cap" in caplog.text
    assert cap_part.findtext(".//attributes/divisions") == "2000"


def test_r2_4_minor2_compensating_backup_before_direction_and_duplet_forward() -> None:
    from pdf2musescore.musicxml.tuplets import sanitize_part_tuplets

    # Compensating <backup> inserted immediately after v=1 note BEFORE intervening <direction>
    p1 = ET.fromstring(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>6</divisions></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>'
        '<direction><direction-type><words>p</words></direction-type></direction>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>6</duration><voice>2</voice><type>quarter</type><staff>2</staff></note>'
        "</measure></part>"
    )
    sanitize_part_tuplets(p1)
    tags = [ch.tag for ch in p1.find("measure")]
    assert tags == ["attributes", "note", "backup", "direction", "note"]
    assert p1.findtext("./measure/backup/duration") == "1"

    # Round 3 Minor-2: 2:3 duplet orphan shrinks (dur=3 -> dur=2), inserting <forward> with <voice> and <staff>
    p2 = ET.fromstring(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>6</divisions></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>3</duration><voice>2</voice><type>eighth</type><staff>2</staff>'
        '<time-modification><actual-notes>2</actual-notes><normal-notes>3</normal-notes></time-modification></note>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>'
        "</measure></part>"
    )
    sanitize_part_tuplets(p2)
    fwd = p2.find("./measure/forward")
    assert fwd is not None
    assert fwd.findtext("duration") == "1"
    assert fwd.findtext("voice") == "2"
    assert fwd.findtext("staff") == "2"


def test_r2_5_minor3_and_r2_8_slur_cross_measure_idempotence_and_pruning(caplog) -> None:
    import copy

    from pdf2musescore.musicxml import sanitize_score, sanitize_slurs

    # End-to-end cross-measure slur survival across real overlap reassignment -> number="6", byte-identical on pass 2.
    # Measure 2 places non-slurred F first and slurred D second so D is reassigned to voice="2" while C stays voice="1".
    xml = _wrap(
        '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        '<part id="P1">'
        '<measure number="1">'
        "<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff>'
        '<notations><slur type="start" number="1"/></notations></note>'
        "<backup><duration>4</duration></backup>"
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>'
        "</measure>"
        '<measure number="2">'
        '<note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>'
        "<backup><duration>4</duration></backup>"
        '<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff>'
        '<notations><slur type="stop" number="1"/></notations></note>'
        "</measure>"
        "</part>"
    )
    pass1 = copy.deepcopy(xml)
    sanitize_score(pass1)
    c_note = next(n for n in pass1.findall(".//note") if n.findtext("pitch/step") == "C")
    d_note = next(n for n in pass1.findall(".//note") if n.findtext("pitch/step") == "D")
    assert c_note.findtext("voice") == "1"
    assert c_note.find("./notations/slur").get("number") == "6"
    assert d_note.findtext("voice") == "2"
    assert d_note.find("./notations/slur").get("number") == "6"
    ok, diff = check_sanitization_idempotent(xml)
    assert ok, f"Cross-voice slur sanitization not idempotent:\n{diff}"

    # Force cross-voice reassignment pairing via voice_origin_map -> number="6"
    slur_root = _wrap(
        '<part id="P1"><measure number="1">'
        '<note><pitch><step>C</step><octave>4</octave></pitch><voice>1</voice><staff>1</staff>'
        '<notations><slur type="start" number="1"/></notations></note>'
        '<note><pitch><step>D</step><octave>4</octave></pitch><voice>2</voice><staff>1</staff>'
        '<notations><slur type="stop" number="1"/></notations></note>'
        "</measure></part>"
    )
    notes = slur_root.findall(".//note")
    sanitize_slurs(slur_root, voice_origin_map={id(notes[1]): "1"})
    assert notes[0].find("./notations/slur").get("number") == "6"
    assert notes[1].find("./notations/slur").get("number") == "6"

    # Pass 2 (voice_origin_map=None): displaced number="6" logs DEBUG and same-voice number="6" normalizes to "1"
    slur_root2 = _wrap(
        '<part id="P1"><measure number="1">'
        '<note><pitch><step>E</step><octave>4</octave></pitch><voice>1</voice><staff>1</staff>'
        '<notations><slur type="start" number="6"/></notations></note>'
        '<note><pitch><step>F</step><octave>4</octave></pitch><voice>1</voice><staff>1</staff>'
        '<notations><slur type="start" number="6"/></notations></note>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><voice>1</voice><staff>1</staff>'
        '<notations><slur type="stop" number="6"/></notations></note>'
        "</measure></part>"
    )
    n2 = slur_root2.findall(".//note")
    caplog.clear()
    with caplog.at_level("DEBUG", logger="pdf2musescore.musicxml.sanitize"):
        sanitize_slurs(slur_root2)
    assert "displaced unclosed cross-voice slur number=6 start" in caplog.text
    assert n2[0].find("notations") is None  # displaced duplicate start pruned empty <notations>
    assert n2[1].find("./notations/slur").get("number") == "1"
    assert n2[2].find("./notations/slur").get("number") == "1"

    # R2-8: empty <notations> pruning across all 3 removal sites (orphan stop, duplicate start, trailing start)
    prune_root = _wrap(
        '<part id="P1"><measure number="1">'
        '<note><voice>1</voice><staff>1</staff><notations><slur type="stop" number="1"/></notations></note>'
        '<note><voice>1</voice><staff>1</staff><notations><slur type="start" number="1"/></notations></note>'
        '<note><voice>1</voice><staff>1</staff><notations><slur type="start" number="1"/></notations></note>'
        '<note><voice>1</voice><staff>1</staff><notations><articulations><staccato/></articulations></notations></note>'
        '<note><voice>1</voice><staff>1</staff><notations/></note>'
        "</measure></part>"
    )
    sanitize_slurs(prune_root)
    p_notes = prune_root.findall(".//note")
    assert p_notes[0].find("notations") is None  # orphan stop pruned
    assert p_notes[1].find("notations") is None  # displaced duplicate start pruned
    assert p_notes[2].find("notations") is None  # trailing unclosed start pruned
    assert p_notes[3].find("./notations/articulations/staccato") is not None
    assert p_notes[4].find("notations") is not None  # pre-existing empty <notations/> untouched


def test_r2_9_two_page_merge_only_page1_scales_divisions(tmp_path: Path) -> None:
    p1 = tmp_path / "p1.musicxml"
    p2 = tmp_path / "p2.musicxml"
    p1.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>3</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type>'
        '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>'
        '<note><pitch><step>D</step><octave>4</octave></pitch><duration>3</duration><voice>1</voice><type>quarter</type></note>'
        "</measure></part></score-partwise>",
        encoding="utf-8",
    )
    p2.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>3</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>3</duration><voice>1</voice><type>quarter</type></note>'
        '<note><pitch><step>F</step><octave>4</octave></pitch><duration>9</duration><voice>1</voice><type>half</type><dot/></note>'
        "</measure></part></score-partwise>",
        encoding="utf-8",
    )
    out = tmp_path / "merged.musicxml"
    merge_files([p1, p2], out, options=ConversionOptions(), fallback_title="test")
    ms = ET.parse(out).findall("./part/measure")
    assert len(ms) == 2
    # Page 1 scaled div=3 -> 6 (orphan eighth=3, quarter=6); Page 2 kept div=3 (quarter=3, dotted-half=9)
    assert ms[0].findtext("./attributes/divisions") == "6"
    assert [n.findtext("duration") for n in ms[0].findall("note")] == ["3", "6"]
    assert ms[1].findtext("./attributes/divisions") == "3"
    assert [n.findtext("duration") for n in ms[1].findall("note")] == ["3", "9"]


def test_scale_part_divisions_hardening_and_repair_missing_triplets() -> None:
    from pdf2musescore.musicxml.tuplets import _scale_part_divisions, repair_missing_triplets

    # Missing leading <divisions>, leading <print>, <figured-bass>, signed <offset> on direction/harmony
    part = ET.fromstring(
        '<part id="P1"><measure number="1">'
        '<print new-page="yes"/>'
        '<direction><direction-type><words>cresc.</words></direction-type><offset>-2</offset></direction>'
        '<harmony><root><root-step>C</root-step></root><offset>3</offset></harmony>'
        '<harmony><root><root-step>G</root-step></root><offset>bad</offset></harmony>'
        '<figured-bass><duration>4</duration></figured-bass>'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>'
        "</measure></part>"
    )
    divs = [4]
    _scale_part_divisions(part, 3, divs)
    assert divs == [12]
    m1 = part.find("measure")
    assert m1 is not None
    assert [ch.tag for ch in m1][:2] == ["print", "attributes"]
    assert m1.findtext("./attributes/divisions") == "12"
    assert m1.findtext("./direction/offset") == "-6"
    assert [h.findtext("offset") for h in m1.findall("harmony")] == ["9", "bad"]
    assert m1.findtext("./figured-bass/duration") == "12"
    assert m1.findtext("./note/duration") == "12"

    # Empty divs defaults base_div to 1
    part_empty = ET.fromstring('<part id="P1"><measure number="1"><note><duration>1</duration></note></measure></part>')
    _scale_part_divisions(part_empty, 3, [])
    assert part_empty.findtext("./measure/attributes/divisions") == "3"

    # repair_missing_triplets preserves and updates divs through _scale_part_divisions
    p_trip = ET.fromstring(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>4</divisions></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type></note>'
        '<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type></note>'
        '<note><pitch><step>F</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice><type>half</type><dot/></note>'
        "</measure></part>"
    )
    d_list = [4]
    assert repair_missing_triplets(p_trip, p_trip.findall("measure"), d_list, [("4", "4")]) == 1
    assert d_list == [12]
    assert p_trip.findtext("./measure/attributes/divisions") == "12"
    assert [n.findtext("duration") for n in p_trip.findall(".//note")] == ["4", "4", "4", "36"]


def test_resolve_same_voice_overlaps_musical_priority_and_beam_repair() -> None:
    from pdf2musescore.musicxml.sanitize import resolve_same_voice_overlaps

    # Rest vs pitched note: rest is reassigned off v=1; broken/lone beams & invalid hooks cleaned on touched voices
    part = ET.fromstring(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>4</divisions><staves>2</staves></attributes>"
        '<note><rest/><duration>4</duration><voice>1</voice><type>eighth</type><staff>1</staff>'
        '<beam number="1">begin</beam></note>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>16th</type><staff>1</staff>'
        '<beam number="1">end</beam><beam number="2">forward hook</beam></note>'
        "<backup><duration>6</duration></backup>"
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>16th</type><staff>1</staff>'
        '<beam number="1">begin</beam><beam number="2">backward hook</beam></note>'
        '<note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>16th</type><staff>1</staff>'
        '<beam number="1">end</beam><beam number="2">forward hook</beam></note>'
        "</measure></part>"
    )
    origin = resolve_same_voice_overlaps(part)
    assert origin
    notes = part.findall(".//note")
    # Rest (note 0) was reassigned off v=1 while pitched note (note 2) stayed on v=1
    assert notes[0].findtext("voice") != "1"
    assert notes[2].findtext("voice") == "1"
    # Rest had its beam stripped; invalid hooks stripped on note 2 (backward hook on begin) and note 3 (forward hook on end)
    assert notes[0].findall("beam") == []
    assert [(b.get("number"), b.text) for b in notes[2].findall("beam")] == [("1", "begin")]
    assert [(b.get("number"), b.text) for b in notes[3].findall("beam")] == [("1", "end")]

    # Fast-path returns {} immediately on clean part
    clean = ET.fromstring(
        '<part id="P1"><measure number="1">'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>'
        "</measure></part>"
    )
    assert resolve_same_voice_overlaps(clean) == {}


def test_repair_missing_triplets_skips_non_contiguous_windows() -> None:
    from pdf2musescore.musicxml.tuplets import repair_missing_triplets

    # L17 M18 pattern: C(3) | FWD(3) | B(3) | FWD(3) | E(3) in 2/4 div=6 (span=15, excess=+1/2 quarter).
    # Must NOT wrap <tuplet start/stop> across intervening <forward> gaps!
    part = ET.fromstring(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>6</divisions></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>3</duration><voice>2</voice><type>eighth</type></note>'
        "<forward><duration>3</duration></forward>"
        '<note><pitch><step>B</step><octave>3</octave></pitch><duration>3</duration><voice>2</voice><type>eighth</type></note>'
        "<forward><duration>3</duration></forward>"
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>3</duration><voice>2</voice><type>eighth</type></note>'
        "</measure></part>"
    )
    assert repair_missing_triplets(part, part.findall("measure"), [6], [("2", "4")]) == 0
    assert part.find(".//tuplet") is None
    assert part.find(".//time-modification") is None
    assert [n.findtext("duration") for n in part.findall(".//note")] == ["3", "3", "3"]

    # Contiguous 3-note window in the same 2/4 div=6 meter still gets repaired cleanly
    contig = ET.fromstring(
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>6</divisions></attributes>"
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>3</duration><voice>2</voice><type>eighth</type></note>'
        '<note><pitch><step>D</step><octave>4</octave></pitch><duration>3</duration><voice>2</voice><type>eighth</type></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>3</duration><voice>2</voice><type>eighth</type></note>'
        '<note><pitch><step>F</step><octave>4</octave></pitch><duration>6</duration><voice>2</voice><type>quarter</type></note>'
        "</measure></part>"
    )
    assert repair_missing_triplets(contig, contig.findall("measure"), [6], [("2", "4")]) == 1
    assert [t.get("type") for t in contig.findall(".//tuplet")] == ["start", "stop"]
    assert [n.findtext("duration") for n in contig.findall(".//note")] == ["2", "2", "2", "6"]
