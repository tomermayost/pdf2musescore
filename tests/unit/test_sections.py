"""Unit tests for mid-page section/piece heading detection and validation."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from pdf2musescore.rehearsal import PositionedRehearsal, RehearsalMark
from pdf2musescore.sections import (
    SCORE_HEADER_ORDER_IDX,
    SectionHeading,
    _is_opening_movement_heading,
    _is_structural_system_boundary,
    _match_work_title_boxes,
    _merge_title_ocr_boxes,
    _select_centered_section_heading,
    _select_system0_movement_heading,
    _set_movement_title,
    _should_scan_inter_system_gap,
    apply_section_heading,
    detect_and_apply_page_sections,
    extract_section_title_in_band,
    fold_accents,
    has_section_heading,
    insert_score_header_child,
    is_garbled_page_title,
    is_section_heading_direction,
    is_valid_section_title,
    matches_running_part_name,
    validate_section_title_with_reason,
)


def _blank_img(w: int = 1600, h: int = 2200) -> np.ndarray:
    return np.full((h, w, 3), 255, dtype=np.uint8)


def test_is_section_heading_direction_and_has_section_heading():
    heading_dir = ET.fromstring(
        '<direction placement="above"><direction-type>'
        '<words font-weight="bold" font-size="14">2. I WILL NOT LEAVE THEE</words>'
        "</direction-type></direction>"
    )
    tempo_dir = ET.fromstring(
        '<direction placement="above"><direction-type>'
        '<words font-weight="bold" font-size="14">Allegro</words>'
        '</direction-type><sound tempo="120"/></direction>'
    )
    expr_dir = ET.fromstring(
        '<direction placement="above"><direction-type>'
        '<words font-style="italic">rit.</words>'
        "</direction-type></direction>"
    )
    reh_dir = ET.fromstring(
        '<direction placement="above"><direction-type>'
        '<rehearsal enclosure="square">5</rehearsal>'
        "</direction-type></direction>"
    )
    assert is_section_heading_direction(heading_dir) is True
    assert is_section_heading_direction(tempo_dir) is False
    assert is_section_heading_direction(expr_dir) is False
    assert is_section_heading_direction(reh_dir) is False
    assert is_section_heading_direction(ET.Element("note")) is False

    m1 = ET.Element("measure", number="1")
    m1.append(tempo_dir)
    assert has_section_heading(m1) is False
    m1.append(heading_dir)
    assert has_section_heading(m1) is True


def test_is_garbled_page_title():
    assert is_garbled_page_title("CHO  LR        )") is True
    assert is_garbled_page_title("CH  OR  AL  E") is True
    assert is_garbled_page_title("A  B  C  D") is True
    assert is_garbled_page_title("X Y Z W") is True
    # Music-glyph / ledger-line OCR gibberish (>=2 non-Roman ASCII tokens with 3+ identical-letter runs, >=1 with 4+)
    assert is_garbled_page_title("cB. ffffe cfcc ffefffeff fffff") is True
    assert is_garbled_page_title("fffff ffffe fffff") is True
    assert is_garbled_page_title("cccc cccc cccc") is True
    assert is_garbled_page_title("fff! ffff.") is True
    # False-positive guards: expressive words, German compounds, Roman numerals, Welsh, acronyms, multilingual scripts
    assert is_garbled_page_title("Shhhh") is False
    assert is_garbled_page_title("Brrrr!") is False
    assert is_garbled_page_title("Aaaaah Freedom") is False
    assert is_garbled_page_title("Schifffahrt") is False
    assert is_garbled_page_title("Schifffahrt Balletttruppe") is False
    assert is_garbled_page_title("III. VIII.") is False
    assert is_garbled_page_title("Symphony No. VIII") is False
    assert is_garbled_page_title("La La La La La La") is False
    assert is_garbled_page_title("BWV 244") is False
    assert is_garbled_page_title("Op. 10, No. 2") is False
    assert is_garbled_page_title("SATB") is False
    assert is_garbled_page_title("Crwth Cwm") is False
    assert is_garbled_page_title("Café 1930") is False
    assert is_garbled_page_title("שיר לערב") is False
    assert is_garbled_page_title("Лунная соната") is False
    assert is_garbled_page_title("月光") is False
    assert is_garbled_page_title("1. CHRIST, THOU ART MY LIFE") is False
    assert is_garbled_page_title("SUITE II.") is False
    assert is_garbled_page_title("WEST SIDE STORY") is False
    assert is_garbled_page_title("W") is False
    assert is_garbled_page_title("") is False


def test_is_valid_section_title_filters_non_titles_and_keeps_real_headings():
    assert is_valid_section_title("2. I WILL NOT LEAVE THEE, JESUS") is True
    assert is_valid_section_title("3. CHRIST THE LORD, GOD'S ONLY SON") is True
    assert is_valid_section_title("FINAL CHORUS, “ST. MATTHEW PASSION” (BWV 244)") is True
    assert is_valid_section_title("FINAL CHORUS") is True
    assert is_valid_section_title("CHORALE PRELUDE: WE ALL BELIEVE IN ONE GOD (BWV 680)") is True
    assert is_valid_section_title("1. Allegro") is True
    assert is_valid_section_title("II. Courante") is True

    assert is_valid_section_title("") is False
    assert is_valid_section_title("40") is False
    assert is_valid_section_title("15") is False
    assert is_valid_section_title("A") is False
    assert is_valid_section_title("X" * 120) is False
    assert is_valid_section_title("(Meinen Jesum lass' ich nicht)") is False
    assert is_valid_section_title("CHO  LR        )") is False

    assert is_valid_section_title("Copyright 1991 by Southern Music Company") is False
    assert is_valid_section_title("All rights reserved.") is False
    assert is_valid_section_title("B-474") is False

    assert is_valid_section_title("Allegro") is False
    assert is_valid_section_title("Andante maestoso") is False
    assert is_valid_section_title("rit.") is False
    assert is_valid_section_title("rall. al fine") is False
    assert is_valid_section_title("D.S. al Fine") is False
    assert is_valid_section_title("FINE") is False
    assert is_valid_section_title("Alleluia") is False
    assert is_valid_section_title("simile") is False
    assert is_valid_section_title("2nd time only") is False
    assert is_valid_section_title("arco") is False
    assert is_valid_section_title("arço") is False
    assert is_valid_section_title("pizz.") is False
    assert is_valid_section_title("pizzicato") is False
    assert is_valid_section_title("sempre pizz.") is False
    assert is_valid_section_title("Sostenuto.") is False
    assert is_valid_section_title("Piu animato.") is False
    assert is_valid_section_title("espr.") is False
    assert is_valid_section_title("appassionato") is False
    assert is_valid_section_title("scherzando") is False

    assert is_valid_section_title("Baritone T.C.", part_names_lower=["", "baritone"]) is False
    assert is_valid_section_title("Baritone", part_names_lower=["baritone"]) is False
    assert is_valid_section_title("Trombone", part_names_lower=["piano"]) is False


def test_merge_title_ocr_boxes_and_gap_gate():
    boxes = [
        [[180, 20], [520, 20], [520, 60], [180, 60]],
        [[545, 22], [900, 22], [900, 58], [545, 58]],
        [[120, 90], [450, 90], [450, 114], [120, 114]],
    ]
    txts = ["2. I WILL NOT", "LEAVE THEE, JESUS", "(Meinen Jesum)"]
    merged = _merge_title_ocr_boxes(boxes, txts)
    assert len(merged) == 2
    assert merged[0][4] == "2. I WILL NOT LEAVE THEE, JESUS"
    assert merged[1][4] == "(Meinen Jesum)"
    assert _merge_title_ocr_boxes(boxes, [" ", " ", " "]) == []

    assert _should_scan_inter_system_gap(180.0, 90.0, 90.0, 60.0, has_structural_boundary=False) is True
    assert _should_scan_inter_system_gap(95.0, 90.0, 90.0, 60.0, has_structural_boundary=False) is False
    assert _should_scan_inter_system_gap(95.0, 90.0, 90.0, 60.0, has_structural_boundary=True) is True
    assert _should_scan_inter_system_gap(60.0, 90.0, 90.0, 60.0, has_structural_boundary=True) is False


def test_extract_section_title_in_band_edge_cases():
    img = _blank_img(1600, 1200)

    # Too narrow band -> None
    assert extract_section_title_in_band(img, 400, 410, ocr_runner=lambda _c: ([], [])) is None
    # Empty OCR result -> None
    assert extract_section_title_in_band(img, 400, 600, ocr_runner=lambda _c: ([], [])) is None

    # All excluded -> None
    assert (
        extract_section_title_in_band(
            img,
            400,
            600,
            sys_min_x=160.0,
            sys_max_x=1440.0,
            avg_h=60.0,
            exclude_boxes=[(450.0, 430.0, 1150.0, 468.0)],
            ocr_runner=lambda _c: (
                [[[450, 50], [1150, 50], [1150, 88], [450, 88]]],
                ["2. I WILL NOT LEAVE THEE, JESUS"],
            ),
        )
        is None
    )

    def _ocr_mixed(_crop):
        return (
            [
                # Too small font height (< 16px)
                [[600, 60], [900, 60], [900, 70], [600, 70]],
                # Note/fermata bleed hugging top edge of band (page_top < 400 + 4.8)
                [[600, 21], [900, 21], [900, 45], [600, 45]],
                # Note/fermata bleed hugging bottom edge (page_bot > 600 - 6)
                [[600, 185], [900, 185], [900, 218], [600, 218]],
                # Left-aligned tempo -> rejected by centering & tempo check
                [[170, 145], [320, 145], [320, 175], [170, 175]],
                # Boxed rehearsal "40" at center -> excluded & rejected
                [[770, 140], [830, 140], [830, 175], [770, 175]],
                # Parenthesized subtitle -> rejected (primary title only)
                [[580, 100], [1020, 100], [1020, 128], [580, 128]],
                # Centered primary title
                [[450, 50], [1150, 50], [1150, 88], [450, 88]],
            ],
            [
                "TINY TEXT",
                "BLEED TOP",
                "BLEED BOT",
                "Andante",
                "40",
                "(Meinen Jesum lass' ich nicht)",
                "2. I WILL NOT LEAVE THEE, JESUS",
            ],
        )

    res = extract_section_title_in_band(
        img,
        400,
        600,
        sys_min_x=160.0,
        sys_max_x=1440.0,
        avg_h=60.0,
        exclude_boxes=[(770.0, 520.0, 830.0, 555.0)],
        ocr_runner=_ocr_mixed,
        source_name="page_001.png",
    )
    assert isinstance(res, SectionHeading)
    assert res.title == "2. I WILL NOT LEAVE THEE, JESUS"
    assert 425.0 <= res.y_top <= 435.0

    # Only non-valid lines -> None
    assert (
        extract_section_title_in_band(
            img,
            400,
            600,
            sys_min_x=160.0,
            sys_max_x=1440.0,
            avg_h=60.0,
            ocr_runner=lambda _c: (
                [[[650, 70], [950, 70], [950, 105], [650, 105]]],
                ["(Subtitle only)"],
            ),
        )
        is None
    )

    # Blank white image without ocr_runner short-circuits via ink check
    assert (
        extract_section_title_in_band(
            img, 400, 600, sys_min_x=160.0, sys_max_x=1440.0, avg_h=60.0
        )
        is None
    )


def test_apply_section_heading_and_detect_and_apply_page_sections():
    # Degenerate inputs
    assert detect_and_apply_page_sections(_blank_img(), ET.Element("score-partwise"), []) == []
    assert detect_and_apply_page_sections(_blank_img(), ET.Element("score-partwise"), [(0, 100, 50, 100)]) == []
    assert apply_section_heading(ET.Element("score-partwise"), "Title", measure_index=0) is False

    xml = """<score-partwise version="4.0">
      <work><work-title>CHO  LR        )</work-title></work>
      <part-list><score-part id="P1"><part-name>Baritone</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1"><attributes><key><fifths>1</fifths></key></attributes><note/></measure>
        <measure number="2"><note/><barline location="right"><bar-style>light-heavy</bar-style></barline></measure>
        <measure number="3"><print new-system="yes"/><attributes><key><fifths>2</fifths></key></attributes><note/></measure>
        <measure number="4"><note/></measure>
        <measure number="5"><print new-system="yes"/><note/></measure>
      </part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    img = _blank_img(1600, 2200)
    sys_boxes = [
        (160.0, 1440.0, 260.0, 320.0),   # top-of-page band [0..256)
        (160.0, 1440.0, 520.0, 580.0),   # gap = 200 (wide + light-heavy/key change -> scanned)
        (160.0, 1440.0, 670.0, 730.0),   # gap = 90 (normal continuation -> NOT scanned)
    ]

    calls: list[int] = []

    def _ocr(crop):
        calls.append(crop.shape[0])
        if len(calls) == 1:
            return (
                [[[320, 80], [1280, 80], [1280, 120], [320, 120]]],
                ["CHORALE PRELUDE: I CALL TO THEE (BWV 639)"],
            )
        return (
            [[[420, 70], [1180, 70], [1180, 110], [420, 110]]],
            ["2. I WILL NOT LEAVE THEE, JESUS"],
        )

    reh_0 = [PositionedRehearsal(RehearsalMark("5", "square"), 200, 240, 210, 245, 0.05)]
    section_sys = detect_and_apply_page_sections(
        img,
        root,
        sys_boxes,
        avg_h=60.0,
        part_names_lower=["baritone"],
        boxed_rehearsals_by_sys=[reh_0, [], []],
        ocr_runner=_ocr,
        source_name="page_001.png",
    )

    assert len(calls) == 2
    assert section_sys == [1]
    assert root.findtext("./work/work-title") == "CHORALE PRELUDE: I CALL TO THEE (BWV 639)"

    m3 = root.findall("./part/measure")[2]
    assert has_section_heading(m3) is True
    assert m3.findtext("./direction/direction-type/words") == "2. I WILL NOT LEAVE THEE, JESUS"
    # Idempotent apply_section_heading
    assert apply_section_heading(root, "Duplicate", measure_index=2) is False
    assert apply_section_heading(root, "", measure_index=4) is False
    assert apply_section_heading(root, "Out of range", measure_index=99) is False

    # Single-system page with clean movement-title does not trigger top-title OCR
    single_xml = """<score-partwise><movement-title>SUITE II.</movement-title>
      <part id="P1"><measure number="1"><note/></measure></part></score-partwise>"""
    single_root = ET.fromstring(single_xml)
    ocr_called = {"n": 0}
    assert (
        detect_and_apply_page_sections(
            img,
            single_root,
            [(160.0, 1440.0, 260.0, 320.0)],
            ocr_runner=lambda _c: (ocr_called.__setitem__("n", ocr_called["n"] + 1) or ([], [])),
        )
        == []
    )
    assert ocr_called["n"] == 0


def test_matches_running_part_name_normalization():
    assert matches_running_part_name("", ["baritone"]) is False
    assert matches_running_part_name("BARITONE", []) is False
    assert matches_running_part_name("BARITONE", ["Baritone."]) is True
    assert matches_running_part_name("Baritone   T.C.", ["baritone"]) is True
    assert matches_running_part_name("Horn in F", ["horn"]) is True
    assert matches_running_part_name("SUITE II.", ["violoncello", "baritone"]) is False


def test_score_header_order_and_movement_title_insertion():
    assert SCORE_HEADER_ORDER_IDX["work"] < SCORE_HEADER_ORDER_IDX["movement-number"]
    assert SCORE_HEADER_ORDER_IDX["movement-number"] < SCORE_HEADER_ORDER_IDX["movement-title"]
    assert SCORE_HEADER_ORDER_IDX["movement-title"] < SCORE_HEADER_ORDER_IDX["identification"]
    assert SCORE_HEADER_ORDER_IDX["identification"] < SCORE_HEADER_ORDER_IDX["defaults"]
    assert SCORE_HEADER_ORDER_IDX["defaults"] < SCORE_HEADER_ORDER_IDX["credit"]
    assert SCORE_HEADER_ORDER_IDX["credit"] < SCORE_HEADER_ORDER_IDX["part-list"]
    assert SCORE_HEADER_ORDER_IDX["part-list"] < SCORE_HEADER_ORDER_IDX["part"]

    # Insert right after <work> and before <identification>
    root = ET.fromstring(
        '<score-partwise version="4.0">'
        "<work><work-title>SUITE II.</work-title></work>"
        "<identification/>"
        "<defaults/>"
        "<part-list/>"
        "</score-partwise>"
    )
    mt_el = _set_movement_title(root, "Prélude.")
    assert [el.tag for el in root] == [
        "work",
        "movement-title",
        "identification",
        "defaults",
        "part-list",
    ]
    assert mt_el.text == "Prélude."

    # Insert right after <movement-number> when present
    root_num = ET.fromstring(
        '<score-partwise version="4.0">'
        "<work><work-title>SONATA</work-title></work>"
        "<movement-number>I</movement-number>"
        "<identification/>"
        "<part-list/>"
        "</score-partwise>"
    )
    _set_movement_title(root_num, "I. Allegro")
    assert [el.tag for el in root_num] == [
        "work",
        "movement-number",
        "movement-title",
        "identification",
        "part-list",
    ]

    # Reuse existing empty <movement-title/> without duplicating
    root_empty = ET.fromstring(
        '<score-partwise version="4.0">'
        "<work><work-title>SUITE II.</work-title></work>"
        "<movement-title/>"
        "<identification/>"
        "</score-partwise>"
    )
    existing_mt = root_empty.find("movement-title")
    returned_mt = _set_movement_title(root_empty, "Allemande")
    assert returned_mt is existing_mt
    assert len(root_empty.findall("movement-title")) == 1
    assert root_empty.findtext("movement-title") == "Allemande"

    # Appending when all existing children precede the target tag
    root_work_only = ET.fromstring("<score-partwise><work/></score-partwise>")
    insert_score_header_child(root_work_only, ET.Element("movement-title"))
    assert [el.tag for el in root_work_only] == ["work", "movement-title"]


def test_fold_accents():
    assert fold_accents("Prélude.") == "Prelude."
    assert fold_accents("Étude") == "Etude"
    assert fold_accents("Bourrée") == "Bourree"
    assert fold_accents("") == ""


@pytest.mark.parametrize(
    ("text", "part_names", "expected"),
    [
        # Valid accent-folded form words & positive cases
        ("Prélude.", (), (True, "valid")),
        ("Étude", (), (True, "valid")),
        ("Bourrée", (), (True, "valid")),
        ("I. ALLEMANDE", (), (True, "valid")),
        ("J. S. Bach", (), (True, "valid")),
        ("1. WORDS BY THE WAY", (), (True, "valid")),
        ("By the River", (), (True, "valid")),
        ("CHORALE PRELUDE", (), (True, "valid")),
        ("FINAL CHORUS", (), (True, "valid")),
        # Edition plates
        ("B. W. XXVII.(1)", (), (False, "edition-plate")),
        ("B.W. XXVII.(1)", (), (False, "edition-plate")),
        # Only 2 alpha chars ('B', 'H'), so alpha_count < 3 fires before _EDITION_PLATE_RE
        ("B. & H. 1234", (), (False, "too-few-alpha")),
        ("B. & H. XII", (), (False, "edition-plate")),
        ("Pl. Nr. 5678", (), (False, "edition-plate")),
        ("Ed. Peters 123", (), (False, "edition-plate")),
        ("Ed. No. 42", (), (False, "edition-plate")),
        # Anchored credit lines
        ("Arr. by Jay Bocook", (), (False, "credit")),
        ("Music by Leonard Bernstein", (), (False, "credit")),
        ("Words & Music by George Gershwin", (), (False, "credit")),
        ("Arr. J. Smith", (), (False, "credit")),
        ("Edited by Hans von Bülow", (), (False, "credit")),
        # Instrument guardrails
        ("Double Bass", (), (False, "instrument")),
        ("Trumpet Voluntary", (), (False, "instrument")),
        ("Piano", (), (False, "instrument")),
        ("Violoncello", (), (False, "instrument")),
        ("Cello", (), (False, "instrument")),
        # All remaining rejection reason codes
        ("", (), (False, "empty")),
        ("   ", (), (False, "empty")),
        ("CHO  LR        )", (), (False, "garbled")),
        ("A" * 111, (), (False, "too-long")),
        ("42", (), (False, "too-few-alpha")),
        ("ab", (), (False, "too-few-alpha")),
        ("(Christus, der ist mein Leben)", (), (False, "parenthesized-subtitle")),
        ("Copyright 2020 Music Co.", (), (False, "boilerplate")),
        # Only 1 alpha char ('B'), so alpha_count < 3 fires before _CATALOG_CODE_RE
        ("B-474", (), (False, "too-few-alpha")),
        ("ABC-1234", (), (False, "catalog-code")),
        ("D.S. al Fine", (), (False, "cue")),
        ("Allegro", (), (False, "tempo")),
        ("espr.", (), (False, "cue")),
        ("Sostenuto.", (), (False, "tempo")),
        ("molto rit.", (), (False, "expression")),
        ("sempre dolce", (), (False, "expression")),
        ("ritardando", (), (False, "expression")),
        ("Horn in F", ("horn",), (False, "running-part")),
    ],
)
def test_validate_section_title_with_reason_matrix(text, part_names, expected):
    assert validate_section_title_with_reason(text, part_names_lower=part_names) == expected


def _make_box(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_system0_left_aligned_opening_movement_heading_and_schema_order():
    # Coordinates mirror a real Bach Cello Suite page (page number 64, centered SUITE II., left Prélude.)
    xml = (
        '<score-partwise version="4.0">'
        "<work><work-title>SUITE II.</work-title></work>"
        "<identification/>"
        "<defaults/>"
        "<part-list/>"
        '<part id="P1">'
        '<measure number="1"><note/></measure>'
        '<measure number="2"><print new-system="yes"/><note/></measure>'
        "</part>"
        "</score-partwise>"
    )
    root = ET.fromstring(xml)
    img = _blank_img(2400, 3200)
    sys_boxes = [
        (412.0, 2200.0, 520.0, 600.0),
        (200.0, 2200.0, 720.0, 800.0),
    ]
    pad_y = 20

    def _ocr(_crop):
        return (
            [
                _make_box(142, 149 + pad_y, 220, 207 + pad_y),
                _make_box(1112, 159 + pad_y, 1750, 343 + pad_y),
                _make_box(412, 373 + pad_y, 707, 469 + pad_y),
            ],
            ["64", "SUITE II.", "Prélude."],
        )

    calls = 0

    def _counting_ocr(crop):
        nonlocal calls
        calls += 1
        return _ocr(crop)

    section_sys = detect_and_apply_page_sections(
        img,
        root,
        sys_boxes,
        avg_h=79.0,
        ocr_runner=_counting_ocr,
        source_name="suite_ii_p1.png",
    )

    assert calls == 1  # System-0 only (gap 120 < 1.9 * 79)
    assert section_sys == []
    assert root.findtext("./work/work-title") == "SUITE II."
    assert root.findtext("movement-title") == "Prélude."
    assert [el.tag for el in root] == [
        "work",
        "movement-title",
        "identification",
        "defaults",
        "part-list",
        "part",
    ]


def test_system0_centered_opening_movement_heading_and_moderate_height():
    xml = (
        '<score-partwise version="4.0">'
        "<work><work-title>SONATA IN C MAJOR</work-title></work>"
        '<part id="P1"><measure number="1"><note/></measure></part>'
        "</score-partwise>"
    )
    root = ET.fromstring(xml)
    img = _blank_img(1600, 1200)
    # Centered candidate with height 28px: >= 0.24 * 80 (19.2) and < 0.50 * 80 (40.0)
    # so centered moderate-height acceptance is verified.
    pad_y = 20

    def _ocr(_crop):
        return (
            [
                _make_box(420, 80 + pad_y, 1180, 160 + pad_y),
                _make_box(660, 210 + pad_y, 940, 238 + pad_y),
            ],
            ["SONATA IN C MAJOR", "I. Allegro"],
        )

    detect_and_apply_page_sections(
        img,
        root,
        [(160.0, 1440.0, 320.0, 400.0)],
        avg_h=80.0,
        ocr_runner=_ocr,
        source_name="sonata_p1.png",
    )
    assert root.findtext("./work/work-title") == "SONATA IN C MAJOR"
    assert root.findtext("movement-title") == "I. Allegro"


def test_system0_indented_system1_opening_movement_heading():
    # Two-system page: System 0 is indented right (x=420), System 1 starts at page_left_x=160.
    # Heading at x=200 (< sys0_min_x=420) aligns with System 2's page_left_x and is accepted.
    xml_two = (
        '<score-partwise version="4.0">'
        "<work><work-title>SUITE II.</work-title></work>"
        '<part id="P1">'
        '<measure number="1"><note/></measure>'
        '<measure number="2"><print new-system="yes"/><note/></measure>'
        "</part>"
        "</score-partwise>"
    )
    root_two = ET.fromstring(xml_two)
    pad_y = 20
    detect_and_apply_page_sections(
        _blank_img(1800, 1400),
        root_two,
        [
            (420.0, 1640.0, 360.0, 430.0),
            (160.0, 1640.0, 520.0, 590.0),
        ],
        avg_h=70.0,
        ocr_runner=lambda _c: (
            [
                _make_box(760, 60 + pad_y, 1300, 140 + pad_y),
                _make_box(200, 190 + pad_y, 440, 245 + pad_y),
            ],
            ["SUITE II.", "Prélude."],
        ),
        source_name="indented_2sys.png",
    )
    assert root_two.findtext("movement-title") == "Prélude."

    # Single-system page: indentation within 0.22 * sys_w left of x_left_bound is also accepted.
    xml_one = (
        '<score-partwise version="4.0">'
        "<work><work-title>SUITE II.</work-title></work>"
        '<part id="P1"><measure number="1"><note/></measure></part>'
        "</score-partwise>"
    )
    root_one = ET.fromstring(xml_one)
    detect_and_apply_page_sections(
        _blank_img(1800, 1400),
        root_one,
        [(420.0, 1640.0, 360.0, 430.0)],
        avg_h=70.0,
        ocr_runner=lambda _c: (
            [
                _make_box(760, 60 + pad_y, 1300, 140 + pad_y),
                _make_box(200, 190 + pad_y, 440, 245 + pad_y),
            ],
            ["SUITE II.", "Prélude."],
        ),
        source_name="indented_1sys.png",
    )
    assert root_one.findtext("movement-title") == "Prélude."


def test_system0_prelude_under_prelude_and_fugue_not_excluded():
    xml = (
        '<score-partwise version="4.0">'
        "<work><work-title>PRELUDE AND FUGUE IN C MINOR</work-title></work>"
        '<part id="P1"><measure number="1"><note/></measure></part>'
        "</score-partwise>"
    )
    root = ET.fromstring(xml)
    pad_y = 20
    detect_and_apply_page_sections(
        _blank_img(1800, 1200),
        root,
        [(160.0, 1640.0, 340.0, 410.0)],
        avg_h=70.0,
        ocr_runner=lambda _c: (
            [
                _make_box(400, 60 + pad_y, 1400, 140 + pad_y),
                _make_box(750, 180 + pad_y, 1050, 240 + pad_y),
            ],
            ["PRELUDE AND FUGUE IN C MINOR", "Prelude."],
        ),
        source_name="wtc_p1.png",
    )
    assert root.findtext("./work/work-title") == "PRELUDE AND FUGUE IN C MINOR"
    assert root.findtext("movement-title") == "Prelude."


def test_system0_single_system_detects_movement_heading_without_movement_title():
    xml = (
        '<score-partwise version="4.0">'
        "<work><work-title>SUITE II.</work-title></work>"
        '<part id="P1"><measure number="1"><note/></measure></part>'
        "</score-partwise>"
    )
    root = ET.fromstring(xml)
    pad_y = 20
    calls = 0

    def _ocr(_crop):
        nonlocal calls
        calls += 1
        return (
            [
                _make_box(650, 60 + pad_y, 950, 140 + pad_y),
                _make_box(680, 190 + pad_y, 920, 250 + pad_y),
            ],
            ["SUITE II.", "Prélude."],
        )

    assert (
        detect_and_apply_page_sections(
            _blank_img(1600, 1000),
            root,
            [(160.0, 1440.0, 320.0, 390.0)],
            avg_h=70.0,
            ocr_runner=_ocr,
            source_name="single_sys.png",
        )
        == []
    )
    assert calls == 1
    assert root.findtext("movement-title") == "Prélude."


def test_system0_single_pass_ocr_reuse_repairs_garbled_work_and_extracts_movement():
    pad_y = 20

    # Single-system page: 1 OCR call repairs garbled work-title AND sets movement-title
    single_xml = (
        '<score-partwise version="4.0">'
        "<work><work-title>CHO  LR        )</work-title></work>"
        '<part id="P1"><measure number="1"><note/></measure></part>'
        "</score-partwise>"
    )
    single_root = ET.fromstring(single_xml)
    single_calls = 0

    def _single_ocr(_crop):
        nonlocal single_calls
        single_calls += 1
        return (
            [
                _make_box(600, 60 + pad_y, 1000, 150 + pad_y),
                _make_box(660, 190 + pad_y, 940, 250 + pad_y),
            ],
            ["SUITE II.", "Prélude."],
        )

    detect_and_apply_page_sections(
        _blank_img(1600, 1200),
        single_root,
        [(160.0, 1440.0, 320.0, 390.0)],
        avg_h=70.0,
        ocr_runner=_single_ocr,
        source_name="single_reuse.png",
    )
    assert single_calls == 1
    assert single_root.findtext("./work/work-title") == "SUITE II."
    assert single_root.findtext("movement-title") == "Prélude."

    # Two-system page with wide mid-page section gap: 2 OCR calls total (1 System-0 + 1 mid-page)
    two_xml = (
        '<score-partwise version="4.0">'
        "<work><work-title>CHO  LR        )</work-title></work>"
        '<part id="P1">'
        '<measure number="1"><note/><barline location="right"><bar-style>light-heavy</bar-style></barline></measure>'
        '<measure number="2"><print new-system="yes"/><attributes><time><beats>3</beats><beat-type>4</beat-type></time></attributes><note/></measure>'
        "</part>"
        "</score-partwise>"
    )
    two_root = ET.fromstring(two_xml)
    two_calls = 0

    def _two_ocr(_crop):
        nonlocal two_calls
        two_calls += 1
        if two_calls == 1:
            return (
                [
                    _make_box(600, 60 + pad_y, 1000, 150 + pad_y),
                    _make_box(660, 190 + pad_y, 940, 250 + pad_y),
                ],
                ["SUITE II.", "Prélude."],
            )
        return (
            [_make_box(600, 60 + pad_y, 1000, 110 + pad_y)],
            ["II. Allemande"],
        )

    section_sys = detect_and_apply_page_sections(
        _blank_img(1600, 1400),
        two_root,
        [
            (160.0, 1440.0, 320.0, 390.0),
            (160.0, 1440.0, 560.0, 630.0),
        ],
        avg_h=70.0,
        ocr_runner=_two_ocr,
        source_name="two_reuse.png",
    )
    assert two_calls == 2
    assert two_root.findtext("./work/work-title") == "SUITE II."
    assert two_root.findtext("movement-title") == "Prélude."
    assert section_sys == [1]
    assert two_root.findall("./part/measure")[1].findtext("./direction/direction-type/words") == "II. Allemande"


def test_system0_existing_movement_title_skips_ocr():
    xml = (
        '<score-partwise version="4.0">'
        "<work><work-title>SUITE II.</work-title></work>"
        "<movement-title>Prélude.</movement-title>"
        '<part id="P1"><measure number="1"><note/></measure></part>'
        "</score-partwise>"
    )
    root = ET.fromstring(xml)
    ocr_calls = 0

    def _ocr(_crop):
        nonlocal ocr_calls
        ocr_calls += 1
        return ([], [])

    detect_and_apply_page_sections(
        _blank_img(1600, 1000),
        root,
        [(160.0, 1440.0, 320.0, 390.0)],
        avg_h=70.0,
        ocr_runner=_ocr,
    )
    assert ocr_calls == 0


def test_system0_deterministic_tie_breaking():
    # Equal score (same height, same y_top, both left-aligned): smaller x_left wins deterministically
    boxes_x = [
        (600.0, 50.0, 1000.0, 130.0, "SUITE II."),
        (260.0, 180.0, 500.0, 240.0, "Sarabande"),
        (180.0, 180.0, 420.0, 240.0, "Prélude."),
    ]
    winner_x = _select_system0_movement_heading(
        boxes_x,
        work_title="SUITE II.",
        y1=320,
        x_left_bound=160.0,
        sys_w=1280.0,
        sys_cx=800.0,
        page_left_x=160.0,
        n_systems=2,
        avg_h=70.0,
        part_names_lower=(),
        source_name="tie_x.png",
    )
    assert winner_x is not None
    assert winner_x.title == "Prélude."

    # Lower candidate with larger y_top wins when height and alignment match
    boxes_y = [
        (600.0, 50.0, 1000.0, 130.0, "SUITE II."),
        (180.0, 160.0, 420.0, 220.0, "Prélude."),
        (180.0, 220.0, 420.0, 280.0, "Allemande"),
    ]
    winner_y = _select_system0_movement_heading(
        boxes_y,
        work_title="SUITE II.",
        y1=320,
        x_left_bound=160.0,
        sys_w=1280.0,
        sys_cx=800.0,
        page_left_x=160.0,
        n_systems=2,
        avg_h=70.0,
        part_names_lower=(),
        source_name="tie_y.png",
    )
    assert winner_y is not None
    assert winner_y.title == "Allemande"


@pytest.mark.parametrize(
    ("candidate", "work_title", "expected"),
    [
        ("Valse lente", "THREE WALTZES", (False, "tempo-qualifier")),
        ("Alla Polacca", "SUITE", (False, "tempo-qualifier")),
        ("Mouvement de Menuet", "SONATINE", (False, "tempo-qualifier")),
        ("Minuet tempo", "SUITE", (False, "tempo-qualifier")),
        ("March 1923", "ALBUM", (False, "date-line")),
        ("Christus, der ist mein Leben", "CHORALE", (False, "not-movement-heading")),
        ("2. I WILL NOT LEAVE THEE", "1. CHRIST, THOU ART MY LIFE", (False, "numbered-under-numbered-work")),
        ("A" * 61, "SUITE", (False, "too-long-movement")),
        ("One two three four five six seven eight", "SUITE", (False, "too-long-movement")),
        ("No. 1 Prelude", "1. CHRIST, THOU ART MY LIFE", (True, "movement-prefix")),
        ("Prélude.", "SUITE II.", (True, "movement-lexicon")),
        ("I. Allegro", "SONATA", (True, "movement-prefix")),
        ("XXXIX. Finale", "SONATA", (True, "movement-prefix")),
        ("C. Debussy", "SUITE BERGAMASQUE", (False, "not-movement-heading")),
        ("L. van Beethoven", "SONATA", (False, "not-movement-heading")),
        ("M. Ravel", "SONATINE", (False, "not-movement-heading")),
        ("D. Scarlatti", "SONATA", (False, "not-movement-heading")),
    ],
)
def test_is_opening_movement_heading_guardrails(candidate, work_title, expected):
    assert _is_opening_movement_heading(candidate, work_title=work_title) == expected


def test_system0_negative_cases_and_debug_logging(caplog):
    caplog.set_level(logging.DEBUG, logger="pdf2musescore.sections")

    # 1. Fail-closed when no OCR box matches <work-title>
    res_missing = _select_system0_movement_heading(
        [(180.0, 180.0, 420.0, 240.0, "Prélude.")],
        work_title="SUITE II.",
        y1=320,
        x_left_bound=160.0,
        sys_w=1280.0,
        sys_cx=800.0,
        page_left_x=160.0,
        n_systems=2,
        avg_h=70.0,
        part_names_lower=(),
        source_name="missing_wt.png",
    )
    assert res_missing is None
    assert "reason=work-title-box-missing" in caplog.text

    # 2. All rejection paths in _select_system0_movement_heading
    mixed_boxes = [
        (600.0, 100.0, 1000.0, 180.0, "SUITE II."),                   # matched work-title
        (580.0, 120.0, 720.0, 175.0, "Prelude"),                      # overlaps work-title rect
        (200.0, 100.0, 420.0, 160.0, "Prelude"),                      # above work-title
        (1150.0, 200.0, 1420.0, 260.0, "J. S. Bach"),                 # right-aligned (cx > sys_cx + 0.18*sys_w)
        (1150.0, 210.0, 1420.0, 270.0, "Prelude"),                    # right-aligned valid heading
        (10.0, 200.0, 180.0, 260.0, "Prelude"),                       # far-left margin (left < left_min_x)
        (180.0, 200.0, 420.0, 230.0, "Prélude."),                     # left-aligned too small (30 < 0.50*80=40)
        (580.0, 200.0, 1020.0, 250.0, "(Christus, der ist mein Leben)"),  # parenthesized German subtitle
        (580.0, 205.0, 1020.0, 255.0, "Christus, der ist mein Leben"),    # unparenthesized German subtitle
        (580.0, 210.0, 960.0, 260.0, "Valse lente"),                  # dance-tempo marking
        (580.0, 215.0, 960.0, 265.0, "B. W. XXVII.(1)"),              # edition plate
        (580.0, 220.0, 960.0, 270.0, "March 1923"),                   # date line
        (580.0, 225.0, 960.0, 275.0, "C. Debussy"),                   # centered single-initial composer
        (580.0, 230.0, 960.0, 280.0, "M. Ravel"),                     # centered single-initial composer
    ]
    res_none = _select_system0_movement_heading(
        mixed_boxes,
        work_title="SUITE II.",
        y1=320,
        x_left_bound=160.0,
        sys_w=1280.0,
        sys_cx=800.0,
        page_left_x=160.0,
        n_systems=2,
        avg_h=80.0,
        part_names_lower=(),
        source_name="neg_matrix.png",
    )
    assert res_none is None

    for expected_reason in (
        "reason=matches-work-title",
        "reason=above-work-title",
        "reason=alignment-right",
        "reason=alignment-margin",
        "reason=height",
        "reason=parenthesized-subtitle",
        "reason=not-movement-heading",
        "reason=tempo-qualifier",
        "reason=edition-plate",
        "reason=date-line",
    ):
        assert expected_reason in caplog.text, f"Missing debug log token: {expected_reason}"


def test_midpage_edition_plate_credit_rejection_and_timing_debug_logs(caplog):
    caplog.set_level(logging.DEBUG, logger="pdf2musescore.sections")
    img = _blank_img(1600, 1200)
    pad_y = 20

    res = extract_section_title_in_band(
        img,
        400,
        620,
        sys_min_x=160.0,
        sys_max_x=1440.0,
        avg_h=60.0,
        ocr_runner=lambda _c: (
            [
                _make_box(550, 40 + pad_y, 1050, 85 + pad_y),
                _make_box(550, 95 + pad_y, 1050, 140 + pad_y),
                _make_box(200, 150 + pad_y, 400, 190 + pad_y),
            ],
            ["B. W. XXVII.(1)", "Arr. by Jay Bocook", "II. Courante"],
        ),
        source_name="midpage_neg.png",
    )
    assert res is None
    assert "ms with 3 raw box(es)" in caplog.text
    assert "reason=edition-plate" in caplog.text
    assert "reason=credit" in caplog.text
    assert "reason=centering" in caplog.text


def test_sections_remaining_branches():
    # is_section_heading_direction with non-matching words attrs
    non_heading = ET.fromstring(
        '<direction placement="above"><direction-type>'
        '<words font-weight="normal" font-size="14">Heading</words>'
        "</direction-type></direction>"
    )
    assert is_section_heading_direction(non_heading) is False

    # _select_centered_section_heading with empty boxes
    assert (
        _select_centered_section_heading(
            [],
            y0=0,
            y1=200,
            sys_w=1000.0,
            sys_cx=500.0,
            avg_h=60.0,
            part_names_lower=(),
            source_name="empty.png",
        )
        is None
    )

    # _match_work_title_boxes edge cases (empty work title, blank box, word-bounded substring match)
    assert _match_work_title_boxes([(0, 0, 10, 10, "SUITE")], "") == []
    assert _match_work_title_boxes([(0, 0, 10, 10, "   "), (0, 0, 10, 10, "SUITE II. (BWV 1008)")], "SUITE II.") == [1]
    assert _match_work_title_boxes([(0, 0, 10, 10, "Fairly"), (0, 0, 10, 10, "Affairs")], "Air") == []
    assert _match_work_title_boxes([(0, 0, 10, 10, "Air in G")], "Air") == [0]

    # _is_structural_system_boundary edge cases
    measures = [
        ET.fromstring('<measure number="1"><barline><bar-style>regular</bar-style></barline></measure>'),
        ET.fromstring('<measure number="2"><note/></measure>'),
        ET.fromstring('<measure number="3"><attributes><time><beats>3</beats><beat-type>4</beat-type></time></attributes></measure>'),
        ET.fromstring('<measure number="4"><barline><repeat direction="backward"/></barline></measure>'),
        ET.fromstring('<measure number="5"><note/></measure>'),
    ]
    assert _is_structural_system_boundary(measures, 0) is False
    assert _is_structural_system_boundary(measures, 99) is False
    assert _is_structural_system_boundary(measures, 1) is False  # regular bar-style only
    assert _is_structural_system_boundary(measures, 2) is True   # time change
    assert _is_structural_system_boundary(measures, 4) is True   # repeat barline
    assert _is_structural_system_boundary(measures, 3) is False

    # Empty <part> with zero measures -> []
    empty_part_root = ET.fromstring('<score-partwise><part id="P1"/></score-partwise>')
    assert (
        detect_and_apply_page_sections(
            _blank_img(), empty_part_root, [(100.0, 1500.0, 200.0, 260.0)]
        )
        == []
    )

    # Garbled movement-title recovery when <work-title> is absent, plus exclude_boxes_by_sys
    mt_garbled_root = ET.fromstring(
        '<score-partwise><movement-title>CHO  LR        )</movement-title>'
        '<part id="P1">'
        '<measure number="1"><note/></measure>'
        '<measure number="2"><print new-system="yes"/>'
        '<attributes><time><beats>3</beats><beat-type>4</beat-type></time></attributes><note/></measure>'
        "</part></score-partwise>"
    )
    pad_y = 20
    calls = 0

    def _recover_ocr(_crop):
        nonlocal calls
        calls += 1
        if calls == 1:
            return (
                [_make_box(550, 60 + pad_y, 1050, 120 + pad_y)],
                ["CHORALE PRELUDE"],
            )
        return ([], [])

    assert (
        detect_and_apply_page_sections(
            _blank_img(1600, 1200),
            mt_garbled_root,
            [
                (160.0, 1440.0, 260.0, 320.0),
                (160.0, 1440.0, 520.0, 580.0),
            ],
            avg_h=60.0,
            exclude_boxes_by_sys=[[(0.0, 0.0, 10.0, 10.0)], [(0.0, 0.0, 10.0, 10.0)]],
            ocr_runner=_recover_ocr,
            source_name="mt_recover.png",
        )
        == []
    )
    assert calls == 2
    assert mt_garbled_root.findtext("movement-title") == "CHORALE PRELUDE"

    # Garbled title when OCR returns None leaves title unchanged; clean work-title with blank band leaves movement-title absent
    blank_wt_root = ET.fromstring(
        '<score-partwise><work><work-title>SUITE II.</work-title></work>'
        '<part id="P1"><measure number="1"><note/></measure></part></score-partwise>'
    )
    detect_and_apply_page_sections(
        _blank_img(1600, 1000),
        blank_wt_root,
        [(160.0, 1440.0, 260.0, 320.0)],
        avg_h=60.0,
        ocr_runner=lambda _c: ([], []),
    )
    assert blank_wt_root.find("movement-title") is None


def test_sections_wide_gap_proportional_clearance_and_tight_line_refinement(
    monkeypatch, caplog
) -> None:
    import pdf2musescore.sections as sections_mod

    caplog.set_level(logging.DEBUG, logger="pdf2musescore.sections")
    img = _blank_img(1600, 1200)
    # Paint dark ink in the title region so ocr_runner=None passes the blank-ink pre-check in both bands.
    img[300:350, 480:1080] = 0
    pad_y = 20

    # 1) Tight-line refinement when ocr_runner is None:
    #    Pass 1 (wide band y=100..600) detects unnumbered "THE NIGHT HAS COME" (h=50);
    #    Pass 2 tight-line re-read detects numbered "6. THE NIGHT HAS COME" and adopts it.
    crop_heights: list[int] = []

    def _fake_rapidocr(crop, **_kwargs):
        crop_heights.append(crop.shape[0])
        if len(crop_heights) == 1:
            return ([_make_box(520, 200 + pad_y, 1080, 250 + pad_y)], ["THE NIGHT HAS COME"])
        return ([_make_box(480, 22 + pad_y, 1080, 72 + pad_y)], ["6. THE NIGHT HAS COME"])

    monkeypatch.setattr(sections_mod, "run_rapidocr_on_crop", _fake_rapidocr)
    refined = extract_section_title_in_band(
        img,
        100,
        600,
        sys_min_x=160.0,
        sys_max_x=1440.0,
        avg_h=60.0,
        source_name="chorales_p2.png",
    )
    assert refined is not None
    assert refined.title == "6. THE NIGHT HAS COME"
    assert len(crop_heights) == 2 and crop_heights[1] < crop_heights[0]
    assert "tight-line refinement" in caplog.text

    # 2) Substring extension refinement and non-matching fallback:
    ext_calls = 0

    def _fake_rapidocr_ext(_crop, **_kwargs):
        nonlocal ext_calls
        ext_calls += 1
        if ext_calls == 1:
            return ([_make_box(600, 200 + pad_y, 1000, 250 + pad_y)], ["FINALE"])
        return ([_make_box(520, 22 + pad_y, 1080, 72 + pad_y)], ["ACT II FINALE"])

    monkeypatch.setattr(sections_mod, "run_rapidocr_on_crop", _fake_rapidocr_ext)
    ext_res = extract_section_title_in_band(
        img, 100, 600, sys_min_x=160.0, sys_max_x=1440.0, avg_h=60.0
    )
    assert ext_res is not None and ext_res.title == "ACT II FINALE"

    monkeypatch.setattr(
        sections_mod,
        "run_rapidocr_on_crop",
        lambda _c, **_kw: ([_make_box(600, 200 + pad_y, 1000, 250 + pad_y)], ["PRELUDE"])
        if _c.shape[0] > 200
        else ([], []),
    )
    fallback_res = extract_section_title_in_band(
        img, 100, 600, sys_min_x=160.0, sys_max_x=1440.0, avg_h=60.0
    )
    assert fallback_res is not None and fallback_res.title == "PRELUDE"

    # 3) detect_and_apply_page_sections proportional clearance for wide gaps (>= 2.2 * avg_h)
    #    vs fallback to 4px padding when remaining band height drops below max(24, 1.35 * avg_h).
    scanned_bands: list[tuple[int, int]] = []

    def _spy_extract(
        _img,
        y_top: int,
        y_bot: int,
        **_kwargs,
    ):
        scanned_bands.append((y_top, y_bot))
        return None

    monkeypatch.setattr(sections_mod, "extract_section_title_in_band", _spy_extract)
    root_wide = ET.fromstring(
        '<score-partwise><part id="P1">'
        '<measure number="1"><note/></measure>'
        '<measure number="2"><print new-system="yes"/>'
        '<attributes><time><beats>3</beats><beat-type>4</beat-type></time></attributes><note/></measure>'
        "</part></score-partwise>"
    )
    # avg_h=100, prev_bot=200, sy0=450 -> gap=250 >= 2.2*100=220;
    # top_pad=8, bot_pad=25 -> (450-25)-(200+8)=217 >= max(24, 135)=135 -> uses (208, 425).
    detect_and_apply_page_sections(
        img,
        root_wide,
        [(160.0, 1440.0, 100.0, 200.0), (160.0, 1440.0, 450.0, 550.0)],
        avg_h=100.0,
        ocr_runner=lambda _c: ([], []),
    )
    assert scanned_bands == [(208, 425)]

    # Tiny avg_h=10, prev_bot=200, sy0=222 -> gap=22 >= 2.2*10=22;
    # top_pad=max(4,1)=4, bot_pad=max(4,2)=4 -> remaining=14 < 24 -> falls back to (204, 218).
    scanned_bands.clear()
    detect_and_apply_page_sections(
        img,
        root_wide,
        [(160.0, 1440.0, 190.0, 200.0), (160.0, 1440.0, 222.0, 232.0)],
        avg_h=10.0,
        ocr_runner=lambda _c: ([], []),
    )
    assert scanned_bands == [(204, 218)]
