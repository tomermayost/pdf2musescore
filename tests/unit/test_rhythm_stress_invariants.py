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
    ("gestillte_sehnsucht_m24.musicxml", "local-sanitize", True, "intra_tuplet_gaps=3, unpaired_or_nested_tuplets=2"),
    (
        "deux_ancolies_m1.musicxml",
        "local-sanitize",
        True,
        "duration_type_mismatches=3, intra_tuplet_gaps=1, unpaired_or_nested_tuplets=2",
    ),
    ("le_jet_d_eau_m8.musicxml", "local-sanitize", True, "non_dyadic_measure_extents=1, non_dyadic_primary_voice_gaps=1"),
    ("liebesglut_m2.musicxml", "local-sanitize", True, "same_voice_overlaps=1"),
    ("ia_b10310472_m6.musicxml", "upstream-homr", False, "same_voice_overlaps=2"),
    ("harmonie_du_soir_m10.musicxml", "upstream-homr+local-sanitize", False, "non_dyadic_primary_voice_gaps=1"),
    (
        "slub_322782554_m8.musicxml",
        "upstream-homr+local-sanitize",
        False,
        "duration_type_mismatches=6, non_dyadic_measure_extents=1",
    ),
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


@pytest.mark.parametrize(
    ("filename", "origin", "raw_clean", "_prefix_failure"),
    [
        pytest.param(
            fn,
            org,
            rc,
            pf,
            marks=pytest.mark.xfail(
                strict=True,
                reason=f"Issue #110 Step A red-before-green ({org}): {fn} -> {pf}",
            ),
        )
        for fn, org, rc, pf in _RAW_HOMR100_GUARD_EXPECTATIONS
    ],
    ids=[row[0] for row in _RAW_HOMR100_GUARD_EXPECTATIONS],
)
def test_active_homr100_excerpts_clean_after_merge_files_guard(
    tmp_path: Path, filename: str, origin: str, raw_clean: bool, _prefix_failure: str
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
    rep = inspect_musicxml_rhythm_defects(ET.parse(out_xml).getroot())
    assert rep.is_clean, f"{filename} ({origin}) still has defects after merge_files: {rep.summary()}"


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
