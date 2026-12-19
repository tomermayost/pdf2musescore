from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pdf2musescore.fullscore import is_keyless_notation_instrument as exported_is_keyless_notation_instrument
from pdf2musescore.fullscore.instruments import (
    InstrumentLabel,
    InstrumentPlaybackProfile,
    abbreviate_instrument_name,
    clean_instrument_label,
    consolidate_page_labels,
    expand_abbreviated_name,
    extract_header_instrument_label,
    extract_instrument_labels,
    infer_instrument_profile,
    is_keyless_notation_instrument,
    is_percussion_instrument,
    is_recognized_instrument_label,
    looks_abbreviated_label,
    looks_low_quality_label,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Bup t 1", "Bb Trumpet 1"),
        ("E> Alto Clarinet", "Eb Alto Clarinet"),
        ("B. Bass Clarinet", "Bb Bass Clarinet"),
        ("B- Tenor Sax.", "Bb Tenor Sax."),
        ("F Baritone Sax.", "Eb Baritone Sax."),
        ("F Hlorn 2", "F Horn 2"),
        ("F HIorn 2", "F Horn 2"),
        ("FI. 1, 2 / Pice.", "Fl. 1, 2 / Picc."),
        ("B CI. 1", "Bb Cl. 1"),
        ("Pere. 2", "Perc. 2"),
        ("Perc.1", "Perc. 1"),
        ("B Tpt. 1 / B Crnt. 1", "Bb Tpt. 1 / Bb Cnt. 1"),
        ("E A. Sx. 1", "Eb A. Sax. 1"),
    ],
)
def test_clean_instrument_label(raw, expected):
    assert clean_instrument_label(raw) == expected


@pytest.mark.parametrize(
    "full_name,expected_abbr",
    [
        ("Flute 1, 2 / Piccolo", "Fl. 1, 2 / Picc."),
        ("Oboe 1, 2", "Ob. 1, 2"),
        ("Bassoon", "Bsn."),
        ("Eb Alto Clarinet", "Eb A. Cl."),
        ("Bb Bass Clarinet", "Bb B. Cl."),
        ("Eb Baritone Saxophone", "Eb Bar. Sax."),
        ("French Horn 1, 3", "Hn. 1, 3"),
        ("C Bass Trombone", "C B. Tbn."),
        ("String Bass (optional)", "Str. Bass"),
        ("Mallet Percussion", "Mall. Perc."),
        ("Timpani", "Timp."),
        ("Percussion 1", "Perc. 1"),
        ("Snare Drum", "S.D."),
        ("VIOLINE.", "Vln."),
        ("Violoncello.", "Vc."),
        ("VIOLIN.", "Vln."),
        ("Flauto I.", "Fl. I."),
        ("Ob. 1.", "Ob. 1."),
    ],
)
def test_abbreviate_instrument_name(full_name, expected_abbr):
    assert abbreviate_instrument_name(full_name) == expected_abbr


@pytest.mark.parametrize(
    "abbr,expected_full",
    [
        ("Fl. 1, 2 / Picc.", "Flute 1, 2 / Piccolo"),
        ("Ob. 1, 2", "Oboe 1, 2"),
        ("Bsn.", "Bassoon"),
        ("Bb Cl. 1", "Bb Clarinet 1"),
        ("Eb A. Sax. 1", "Eb Alto Sax. 1"),
        ("Bb T. Sax.", "Bb Tenor Sax."),
        ("Eb Bar. Sax.", "Eb Baritone Sax."),
        ("Bb Tpt. 1 / Bb Cnt. 1", "Bb Trumpet 1 / Bb Cornet 1"),
        ("F Hn. 1, 3", "F Horn 1, 3"),
        ("C Tbn. 1", "C Trombone 1"),
        ("C B. Tbn.", "C Bass Trombone"),
        ("C Bar.", "C Baritone"),
        ("Str. Bass (opt.)", "String Bass (optional)"),
        ("Timp.", "Timpani"),
        ("Mall. Perc.", "Mallet Percussion"),
        ("Perc. 1", "Percussion 1"),
    ],
)
def test_expand_abbreviated_name(abbr, expected_full):
    assert expand_abbreviated_name(abbr) == expected_full


def test_percussion_and_quality_helpers():
    assert is_percussion_instrument("Percussion 1") is True
    assert is_percussion_instrument("Snare Drum") is True
    assert is_percussion_instrument("Cymbals") is True
    # Pitched percussion must NOT be assigned MIDI channel 10
    assert is_percussion_instrument("Timpani") is False
    assert is_percussion_instrument("Mallet Percussion") is False
    assert is_percussion_instrument("Glockenspiel") is False
    assert is_percussion_instrument("Marimba") is False
    assert is_percussion_instrument("Flute") is False
    assert is_percussion_instrument("") is False

    assert looks_abbreviated_label("Ob. 1, 2") is True
    assert looks_abbreviated_label("Oboe 1, 2") is False
    assert looks_abbreviated_label("") is False

    assert looks_low_quality_label("DG") is True
    assert looks_low_quality_label("Part 9") is True
    assert looks_low_quality_label("B2") is True
    assert looks_low_quality_label("Fl. 1") is False

    assert is_recognized_instrument_label("Violin I") is True
    assert is_recognized_instrument_label("Bb Clarinet 1") is True
    assert is_recognized_instrument_label("Voice") is True
    assert is_recognized_instrument_label("Recorder") is True
    assert is_recognized_instrument_label("Prélude.") is False
    assert is_recognized_instrument_label("Prélude. / 262") is False
    assert is_recognized_instrument_label("Part 1") is False
    assert is_recognized_instrument_label("DG") is False
    assert is_recognized_instrument_label("Allegro") is False
    assert is_recognized_instrument_label("") is False


@pytest.mark.parametrize(
    "label,clef,expected_keyless,expected_unpitched",
    [
        # Keyless pitched percussion (bass clef + <pitch>, NOT Channel 10)
        ("Timpani", None, True, False),
        ("Timpani", ("F", "4"), True, False),
        ("Timp.", ("F", "4"), True, False),
        ("Pauken", ("F", "4"), True, False),
        ("Pauken in Es, B", ("F", "4"), True, False),
        ("Timbales", ("F", "4"), True, False),
        ("Timbales en Sib, Fa", ("F", "4"), True, False),
        ("Timpani in Bb-F", ("F", "4"), True, False),
        ("Timpani in D, A", None, True, False),
        ("Kettle Drums", None, True, False),
        ("Kettledrums", None, True, False),
        # Unpitched percussion (PERC clef + <unpitched>, Channel 10)
        ("Snare Drum", None, True, True),
        ("S.D.", None, True, True),
        ("Crash Cymbals", None, True, True),
        ("Triangle", None, True, True),
        ("Percussion 1", None, True, True),
        ("Bass Drum", None, True, True),
        ("Drum Set", None, True, True),
        # Explicit percussion clef even with fallback/empty label
        ("Part 5", ("percussion", "2"), True, False),
        ("", ("PERC", "2"), True, False),
        # Key-signature-bearing pitched percussion (mallets/bells) & orchestral instruments
        ("Marimba", ("G", "2"), False, False),
        ("Xylophone", ("G", "2"), False, False),
        ("Glockenspiel", ("G", "2"), False, False),
        ("Vibraphone", ("G", "2"), False, False),
        ("Tubular Bells", ("G", "2"), False, False),
        ("Chimes", ("G", "2"), False, False),
        ("Mallet Percussion", ("G", "2"), False, False),
        ("Celesta", ("G", "2"), False, False),
        ("Harp", ("G", "2"), False, False),
        ("Piano", ("G", "2"), False, False),
        ("Violin I", ("G", "2"), False, False),
        ("Viola", ("C", "3"), False, False),
        ("Violoncello", ("F", "4"), False, False),
        ("Contrabass", ("F", "4"), False, False),
        ("Strings", ("G", "2"), False, False),
        ("Flutes", ("G", "2"), False, False),
        ("Oboe", ("G", "2"), False, False),
        ("Clarinets in B♭", ("G", "2"), False, False),
        ("Horns in F", ("G", "2"), False, False),
        ("Trumpets in B♭", ("G", "2"), False, False),
        ("Part 1", None, False, False),
        ("Part 1", ("F", "4"), False, False),
        ("", None, False, False),
    ],
)
def test_is_keyless_notation_instrument(label, clef, expected_keyless, expected_unpitched):
    assert is_keyless_notation_instrument is exported_is_keyless_notation_instrument
    assert is_keyless_notation_instrument(label, clef=clef) is expected_keyless
    assert is_percussion_instrument(label) is expected_unpitched


def test_extract_instrument_labels_full_and_abbreviated(tmp_path, caplog):
    assert extract_instrument_labels(tmp_path / "missing.png", [], 200, 120.0, 0.0, 500.0) == []

    missing_img = extract_instrument_labels(tmp_path / "missing.png", [100.0, 250.0], 200, 150.0, 0.0, 400.0)
    assert [l.full_name for l in missing_img] == ["Part 1", "Part 2"]
    assert all(l.is_fallback for l in missing_img)

    png = tmp_path / "page_004.png"
    Image.new("RGB", (800, 1200), (255, 255, 255)).save(png)

    def fake_ocr(_margin):
        # y_lo=100.0 -> crop_y0=76, y_hi=700.0 -> crop_y1=724 (height 648)
        assert _margin.shape[0] == 648
        boxes = [
            [[0, 0], [50, 0], [50, 20], [0, 20]],        # out of Y band (full y=76..96, cy=86 < 100)
            [[0, 114], [50, 114], [50, 134], [0, 134]],  # Full score boilerplate (full y=190..210)
            [[0, 10], [20, 10], [20, 20], [0, 20]],      # empty text skipped (single-tile guard)
            [[0, 119], [20, 119], [20, 139], [0, 139]],  # single digit '1' (full y=195..215)
            [[0, 124], [40, 124], [40, 144], [0, 144]],  # multi-digit plate/page number '262' (full y=200..220)
            [[0, 114], [60, 114], [60, 134], [0, 134]],  # Flute 1, 2 (full y=190..210)
            [[0, 144], [60, 144], [60, 164], [0, 164]],  # Piccolo (same staff, full y=220..240)
            [[0, 279], [60, 279], [60, 299], [0, 299]],  # Mallet (full y=355..375)
            [[0, 304], [60, 304], [60, 324], [0, 324]],  # Percussion (full y=380..400)
            [[0, 544], [60, 544], [60, 564], [0, 564]],  # too far from any staff (full y=620..640)
        ]
        txts = ["", "Full score", "", "1", "262", "Flute 1, 2", "Piccolo", "Mallet", "Percussion", "Bassoon"]
        # Need first item non-empty for Y-band test
        txts[0] = "Header"
        return boxes, txts

    caplog.clear()
    with caplog.at_level("WARNING", logger="pdf2musescore.fullscore.instruments"):
        labels = extract_instrument_labels(
            png,
            staff_cys=[210.0, 370.0, 520.0],
            crop_x=250,
            median_gap=150.0,
            y_lo=100.0,
            y_hi=700.0,
            ocr_runner=fake_ocr,
        )
    assert caplog.records == []
    assert len(labels) == 3
    assert labels[0].full_name == "Flute 1, 2 / Piccolo"
    assert labels[0].abbreviation == "Fl. 1, 2 / Picc."
    assert labels[1].full_name == "Mallet Percussion"
    assert labels[1].abbreviation == "Mall. Perc."
    assert labels[2].is_fallback is True

    # Abbreviated source page expands for full_name
    def fake_abbr_ocr(_margin):
        # y_lo=100.0 -> crop_y0=76, y_hi=500.0 -> crop_y1=524 (height 448)
        assert _margin.shape[0] == 448
        return (
            [
                [[0, 124], [60, 124], [60, 144], [0, 144]],  # full y=200..220
                [[0, 284], [60, 284], [60, 304], [0, 304]],  # full y=360..380
            ],
            ["Ob. 1, 2", "Timp."],
        )

    abbr_labels = extract_instrument_labels(
        png,
        staff_cys=[210.0, 370.0],
        crop_x=250,
        median_gap=150.0,
        y_lo=100.0,
        y_hi=500.0,
        ocr_runner=fake_abbr_ocr,
    )
    assert abbr_labels[0].full_name == "Oboe 1, 2"
    assert abbr_labels[0].abbreviation == "Ob. 1, 2"
    assert abbr_labels[0].is_abbreviated_source is True
    assert abbr_labels[1].full_name == "Timpani"
    assert abbr_labels[1].abbreviation == "Timp."


def test_consolidate_page_labels_repairs_gaps_and_prefers_full_names():
    assert consolidate_page_labels([]) == []

    p1_abbr = [
        InstrumentLabel("Oboe 1, 2", "Ob. 1, 2", is_abbreviated_source=True),
        InstrumentLabel("Part 2", "P2", is_fallback=True),
        InstrumentLabel("DG", "DG"),
    ]
    p2_full = [
        InstrumentLabel("Oboe 1, 2", "Ob. 1, 2", is_abbreviated_source=False),
        InstrumentLabel("Bassoon", "Bsn."),
        InstrumentLabel("Eb Clarinet", "Eb Cl."),
    ]
    consolidated = consolidate_page_labels([p1_abbr, p2_full])
    assert [l.full_name for l in consolidated] == ["Oboe 1, 2", "Bassoon", "Eb Clarinet"]

    # Repair slot in richest page using sibling page
    p_a = [
        InstrumentLabel("Flute", "Fl."),
        InstrumentLabel("Part 2", "P2", is_fallback=True),
    ]
    p_b = [
        InstrumentLabel("Part 1", "P1", is_fallback=True),
        InstrumentLabel("Oboe", "Ob."),
    ]
    repaired = consolidate_page_labels([p_a, p_b])
    assert [l.full_name for l in repaired] == ["Flute", "Oboe"]

    # Preserves clean printed continuation abbreviations from pages 2..N while ignoring OCR glitches
    lt_p1 = [
        InstrumentLabel("Flutes", "Fl."),
        InstrumentLabel("Clarinets in B♭", "Cl. in B♭"),
        InstrumentLabel("Horns in F", "Hn. in F"),
        InstrumentLabel("Trumpets in B♭", "Tpt. in B♭"),
        InstrumentLabel("Bb Clarinet 1", "Bb Cl. 1"),
        InstrumentLabel("Flute 1, 2 / Piccolo", "Fl. 1, 2 / Picc."),
        InstrumentLabel("Violin I", "Vln. I"),
    ]
    lt_p2 = [
        InstrumentLabel("Flute", "Fl.", raw_ocr="Fl.", is_abbreviated_source=True),
        InstrumentLabel("Clarinet", "Cl.", raw_ocr="Cl.", is_abbreviated_source=True),
        InstrumentLabel("Horn", "Hn.", raw_ocr="Hn.", is_abbreviated_source=True),
        InstrumentLabel("Trumpet", "Tpt.", raw_ocr="Tpt.", is_abbreviated_source=True),
        InstrumentLabel("B, Clarinet 1", "B, Cl. 1", raw_ocr="B, CL. 1", is_abbreviated_source=True),  # OCR comma glitch
        InstrumentLabel("F1.1,2 / Piccolo", "F1.1,2 / Picc.", raw_ocr="F1.1,2 | Pice.", is_abbreviated_source=True),  # OCR digit glitch
        InstrumentLabel("Violin", "Vln.", raw_ocr="Vln.", is_abbreviated_source=True),  # dropped Roman numeral I
    ]
    lt_consolidated = consolidate_page_labels([lt_p1, lt_p2])
    assert [l.full_name for l in lt_consolidated] == [l.full_name for l in lt_p1]
    assert [l.abbreviation for l in lt_consolidated] == [
        "Fl.",
        "Cl.",
        "Hn.",
        "Tpt.",
        "Bb Cl. 1",
        "Fl. 1, 2 / Picc.",
        "Vln. I",
    ]


def test_section_strings_profile_and_solo_override():
    assert infer_instrument_profile("Violin I", section_strings=True) == InstrumentPlaybackProfile("strings.group", midi_program=49)
    assert infer_instrument_profile("Contrabass", section_strings=True) == InstrumentPlaybackProfile("strings.group", 0, 0, -1, 0, midi_program=49)
    assert infer_instrument_profile("Solo Violin", section_strings=True) == InstrumentPlaybackProfile("strings.violin", midi_program=41)
    assert infer_instrument_profile("Violoncello Solo", section_strings=True) == InstrumentPlaybackProfile("strings.cello", midi_program=43)


@pytest.mark.parametrize(
    "name,clef,expected",
    [
        ("Percussion 1", None, InstrumentPlaybackProfile("drum.group", midi_program=0)),
        ("Snare Drum", None, InstrumentPlaybackProfile("drum.snare-drum", midi_program=0)),
        ("Bass Drum", None, InstrumentPlaybackProfile("drum.bass-drum", midi_program=0)),
        ("Crash Cymbals", None, InstrumentPlaybackProfile("metal.cymbal.crash", midi_program=0)),
        ("Triangle", None, InstrumentPlaybackProfile("metal.triangle", midi_program=0)),
        ("Tambourine", None, InstrumentPlaybackProfile("drum.tambourine", midi_program=0)),
        ("Drum Set", None, InstrumentPlaybackProfile("drum.group.set", midi_program=0)),
        ("Timpani", None, InstrumentPlaybackProfile("drum.timpani", midi_program=48)),
        ("Mallet Percussion", None, InstrumentPlaybackProfile("pitched-percussion.marimba", midi_program=13)),
        ("Glockenspiel", None, InstrumentPlaybackProfile("pitched-percussion.glockenspiel", midi_program=10)),
        ("Xylophone", None, InstrumentPlaybackProfile("pitched-percussion.xylophone", midi_program=14)),
        ("Vibraphone", None, InstrumentPlaybackProfile("pitched-percussion.vibraphone", midi_program=12)),
        ("Celesta", None, InstrumentPlaybackProfile("keyboard.celesta", midi_program=9)),
        ("Tubular Bells", None, InstrumentPlaybackProfile("pitched-percussion.tubular-bells", midi_program=15)),
        ("Flute 1, 2 / Piccolo", None, InstrumentPlaybackProfile("wind.flutes.flute", midi_program=74)),
        ("Piccolo", None, InstrumentPlaybackProfile("wind.flutes.flute.piccolo", 0, 0, 1, 0, midi_program=73)),
        ("Alto Flute", None, InstrumentPlaybackProfile("wind.flutes.flute.alto", -3, -5, 0, -1, midi_program=74)),
        ("Flute", None, InstrumentPlaybackProfile("wind.flutes.flute", midi_program=74)),
        ("English Horn", None, InstrumentPlaybackProfile("wind.reed.english-horn", -4, -7, 0, 1, midi_program=70)),
        ("Oboe 1, 2", None, InstrumentPlaybackProfile("wind.reed.oboe", midi_program=69)),
        ("Contrabassoon", None, InstrumentPlaybackProfile("wind.reed.contrabassoon", 0, 0, -1, 0, midi_program=71)),
        ("Bassoon", None, InstrumentPlaybackProfile("wind.reed.bassoon", midi_program=71)),
        ("Eb Contrabass Clarinet", None, InstrumentPlaybackProfile("wind.reed.clarinet.contrabass", -5, -9, -1, 3, midi_program=72)),
        ("Bb Contrabass Clarinet", None, InstrumentPlaybackProfile("wind.reed.clarinet.contrabass", -1, -2, -2, 2, midi_program=72)),
        ("B♭ Bass Clarinet", ("G", "2"), InstrumentPlaybackProfile("wind.reed.clarinet.bass", -1, -2, -1, 2, midi_program=72)),
        ("Bb Bass Clarinet", ("F", "4"), InstrumentPlaybackProfile("wind.reed.clarinet.bass", -1, -2, 0, 2, midi_program=72)),
        ("Eb Alto Clarinet", None, InstrumentPlaybackProfile("wind.reed.clarinet.alto", -5, -9, 0, 3, midi_program=72)),
        ("Eb Clarinet", None, InstrumentPlaybackProfile("wind.reed.clarinet.eflat", 2, 3, 0, 3, midi_program=72)),
        ("A Clarinet", None, InstrumentPlaybackProfile("wind.reed.clarinet.a", -2, -3, 0, -3, midi_program=72)),
        ("C Clarinet", None, InstrumentPlaybackProfile("wind.reed.clarinet", midi_program=72)),
        ("Bb Clarinet 1", None, InstrumentPlaybackProfile("wind.reed.clarinet.bflat", -1, -2, 0, 2, midi_program=72)),
        ("Bb Soprano Sax.", None, InstrumentPlaybackProfile("wind.reed.saxophone.soprano", -1, -2, 0, 2, midi_program=65)),
        ("Eb Alto Sax. 1", None, InstrumentPlaybackProfile("wind.reed.saxophone.alto", -5, -9, 0, 3, midi_program=66)),
        ("Bb Tenor Sax.", None, InstrumentPlaybackProfile("wind.reed.saxophone.tenor", -1, -2, -1, 2, midi_program=67)),
        ("Eb Baritone Sax.", None, InstrumentPlaybackProfile("wind.reed.saxophone.baritone", -5, -9, -1, 3, midi_program=68)),
        ("Saxophone", None, InstrumentPlaybackProfile("wind.reed.saxophone.alto", -5, -9, 0, 3, midi_program=66)),
        ("String Bass (optional)", None, InstrumentPlaybackProfile("strings.contrabass", 0, 0, -1, 0, midi_program=44)),
        ("Bass", None, InstrumentPlaybackProfile("strings.contrabass", 0, 0, -1, 0, midi_program=44)),
        ("Electric Bass", None, InstrumentPlaybackProfile("pluck.bass.electric", 0, 0, -1, 0, midi_program=34)),
        ("D Trumpet", None, InstrumentPlaybackProfile("brass.trumpet.d", 1, 2, 0, -2, midi_program=57)),
        ("C Trumpet", None, InstrumentPlaybackProfile("brass.trumpet.c", midi_program=57)),
        ("Eb Trumpet", None, InstrumentPlaybackProfile("brass.trumpet", 2, 3, 0, 3, midi_program=57)),
        ("A Trumpet", None, InstrumentPlaybackProfile("brass.trumpet", -2, -3, 0, -3, midi_program=57)),
        ("Flugelhorn", None, InstrumentPlaybackProfile("brass.flugelhorn", -1, -2, 0, 2, midi_program=57)),
        ("Bb Cornet 1", None, InstrumentPlaybackProfile("brass.cornet", -1, -2, 0, 2, midi_program=57)),
        ("Bb Trumpet 1 / Bb Cornet 1", None, InstrumentPlaybackProfile("brass.trumpet.bflat", -1, -2, 0, 2, midi_program=57)),
        ("Eb Alto Horn", None, InstrumentPlaybackProfile("brass.alto-horn", -5, -9, 0, 3, midi_program=61)),
        ("F Horn 1, 3", None, InstrumentPlaybackProfile("brass.french-horn", -4, -7, 0, 1, midi_program=61)),
        ("C Bass Trombone", None, InstrumentPlaybackProfile("brass.trombone.bass", midi_program=58)),
        ("Bb Trombone", ("G", "2"), InstrumentPlaybackProfile("brass.trombone", -1, -2, -1, 2, midi_program=58)),
        ("C Trombone 1", ("F", "4"), InstrumentPlaybackProfile("brass.trombone", midi_program=58)),
        ("Bb Baritone", ("G", "2"), InstrumentPlaybackProfile("brass.euphonium", -1, -2, -1, 2, midi_program=58)),
        ("BARITONE", ("G", "2"), InstrumentPlaybackProfile("brass.euphonium", -1, -2, -1, 2, midi_program=58)),
        ("Euphonium", ("G", "2"), InstrumentPlaybackProfile("brass.euphonium", -1, -2, -1, 2, midi_program=58)),
        ("Baritone", ("F", "4"), InstrumentPlaybackProfile("brass.euphonium", midi_program=58)),
        ("C Baritone", ("G", "2"), InstrumentPlaybackProfile("brass.euphonium", midi_program=58)),
        ("C Baritone Solo", ("F", "4"), InstrumentPlaybackProfile("brass.euphonium", midi_program=58)),
        ("C Basses", ("F", "4"), InstrumentPlaybackProfile("brass.tuba", midi_program=59)),
        ("Horns in F", None, InstrumentPlaybackProfile("brass.french-horn", -4, -7, 0, 1, midi_program=61)),
        ("Horns 1 & 2 in Eb", None, InstrumentPlaybackProfile("brass.french-horn", -5, -9, 0, 3, midi_program=61)),
        ("Trumpets in B♭", None, InstrumentPlaybackProfile("brass.trumpet.bflat", -1, -2, 0, 2, midi_program=57)),
        ("Trumpet I in C", None, InstrumentPlaybackProfile("brass.trumpet.c", midi_program=57)),
        ("Clarinets in B♭", None, InstrumentPlaybackProfile("wind.reed.clarinet.bflat", -1, -2, 0, 2, midi_program=72)),
        ("Clarinets 1, 2 in A", None, InstrumentPlaybackProfile("wind.reed.clarinet.a", -2, -3, 0, -3, midi_program=72)),
        ("Flutes", None, InstrumentPlaybackProfile("wind.flutes.flute", midi_program=74)),
        ("Recorder", None, InstrumentPlaybackProfile("wind.flutes.recorder", midi_program=75)),
        ("Harpsichord", None, InstrumentPlaybackProfile("keyboard.harpsichord", midi_program=7)),
        ("Accordion", None, InstrumentPlaybackProfile("keyboard.accordion", midi_program=22)),
        ("Mandolin", None, InstrumentPlaybackProfile("pluck.mandolin", midi_program=26)),
        ("Ukulele", None, InstrumentPlaybackProfile("pluck.ukulele", midi_program=25)),
        ("Banjo", None, InstrumentPlaybackProfile("pluck.banjo", midi_program=106)),
        ("Fiddle", None, InstrumentPlaybackProfile("strings.fiddle", midi_program=111)),
        ("Keyboard", None, InstrumentPlaybackProfile("keyboard.piano", midi_program=1)),
        ("Synthesizer", None, InstrumentPlaybackProfile("synth.pad", midi_program=89)),
        ("Strings", None, InstrumentPlaybackProfile("strings.group", midi_program=49)),
        ("Violins", None, InstrumentPlaybackProfile("strings.group", midi_program=49)),
        ("Violin I", None, InstrumentPlaybackProfile("strings.violin", midi_program=41)),
        ("Viola", None, InstrumentPlaybackProfile("strings.viola", midi_program=42)),
        ("Violoncello", None, InstrumentPlaybackProfile("strings.cello", midi_program=43)),
        ("Piano", None, InstrumentPlaybackProfile("keyboard.piano", midi_program=1)),
        ("Organ", None, InstrumentPlaybackProfile("keyboard.organ", midi_program=20)),
        ("Harp", None, InstrumentPlaybackProfile("pluck.harp", midi_program=47)),
        ("Guitar", None, InstrumentPlaybackProfile("pluck.guitar", 0, 0, -1, 0, midi_program=25)),
        ("Soprano", None, InstrumentPlaybackProfile("voice.soprano", midi_program=53)),
        ("Alto", None, InstrumentPlaybackProfile("voice.alto", midi_program=53)),
        ("Tenor", None, InstrumentPlaybackProfile("voice.tenor", midi_program=53)),
        ("Bass Voice", None, InstrumentPlaybackProfile("voice.bass", midi_program=53)),
        ("Voice", None, InstrumentPlaybackProfile("voice.vocals", midi_program=53)),
        ("Choir", None, InstrumentPlaybackProfile("voice.vocals", midi_program=53)),
        ("Unknown Mystery Part", None, InstrumentPlaybackProfile("keyboard.piano", midi_program=1)),
        ("", None, InstrumentPlaybackProfile("keyboard.piano", midi_program=1)),
    ],
)
def test_infer_instrument_profile(name, clef, expected):
    assert infer_instrument_profile(name, clef=clef) == expected


def test_extract_header_instrument_label(tmp_path):
    assert extract_header_instrument_label(tmp_path / "missing.png", 10.0) is None
    assert extract_header_instrument_label(tmp_path / "missing.png", 120.0) is None

    png = tmp_path / "page_001.png"
    header_arr = np.full((1400, 1000, 3), 255, dtype=np.uint8)
    # Paint synthetic dark ink (>= 12 pixels) in header region (y < 250) so ocr_reader path runs past blank-crop guard
    header_arr[140:160, 60:120] = 0
    Image.fromarray(header_arr).save(png)

    # Rejects titles, boilerplate, tempo markings, and picks left-aligned instrument label
    def fake_header_ocr(_crop):
        boxes = [
            [[350, 40], [650, 40], [650, 80], [350, 80]],     # SUITE II.
            [[80, 100], [260, 100], [260, 130], [80, 130]],   # Allegro = 120
            [[80, 135], [240, 135], [240, 160], [80, 160]],   # Full score
            [[80, 170], [260, 170], [260, 195], [80, 195]],   # Violoncello
            [[80, 200], [600, 200], [600, 220], [80, 220]],   # Too many words (6)
            [[500, 170], [700, 170], [700, 195], [500, 195]], # Right-side Violin (lower priority than left Violoncello)
            [[80, 225], [140, 225], [140, 240], [80, 240]],   # Empty / noise
            [[80, 20], [180, 20], [180, 40], [80, 40]],       # Non-instrument word ('Allegro')
        ]
        txts = [
            "SUITE II.",
            "Allegro = 120",
            "Full score",
            "Violoncello",
            "Arranged for Piano Violin Viola Cello",
            "Violin",
            "",
            "Allegro",
        ]
        return boxes, txts

    lbl = extract_header_instrument_label(png, 260.0, ocr_runner=fake_header_ocr)
    assert lbl is not None
    assert lbl.full_name == "Violoncello"
    assert lbl.abbreviation == "Vc."

    # Also works via reader object returning numpy-array boxes (must not evaluate truthiness!)
    class _FakeRes:
        boxes = np.array([[[60, 140], [200, 140], [200, 165], [60, 165]]])
        txts = ["Bb Cl. 1"]

    lbl2 = extract_header_instrument_label(png, 250.0, ocr_reader=lambda _crop: _FakeRes())
    assert lbl2 is not None
    assert lbl2.full_name == "Bb Clarinet 1"
    assert lbl2.abbreviation == "Bb Cl. 1"

    # Returns None when only non-instrument header text is present
    assert (
        extract_header_instrument_label(
            png,
            250.0,
            ocr_runner=lambda _crop: ([[[300, 50], [600, 50], [600, 90], [300, 90]]], ["Prélude."]),
        )
        is None
    )


def test_instrument_ocr_blank_crop_precheck_and_empty_y_band(tmp_path):
    from pdf2musescore.instrument_ocr import _has_crop_ink

    assert _has_crop_ink(np.empty((0, 0), dtype=np.uint8)) is False
    assert _has_crop_ink(np.full((40, 40), 255, dtype=np.uint8)) is False
    inked_gray = np.full((40, 40), 255, dtype=np.uint8)
    inked_gray[5:10, 5:10] = 0  # 25 dark pixels
    assert _has_crop_ink(inked_gray) is True

    white_png = tmp_path / "blank.png"
    Image.new("RGB", (800, 1200), (255, 255, 255)).save(white_png)

    reader_calls = 0

    def _spy_reader(_crop):
        nonlocal reader_calls
        reader_calls += 1

        class _Res:
            boxes = np.array([[[10, 10], [80, 10], [80, 30], [10, 30]]])
            txts = ["Violin"]

        return _Res()

    # Pure-white header and pure-white margin skip ocr_reader when ocr_runner is None
    assert extract_header_instrument_label(white_png, 250.0, ocr_reader=_spy_reader) is None
    assert reader_calls == 0

    fb = extract_instrument_labels(
        white_png,
        staff_cys=[200.0, 350.0],
        crop_x=250,
        median_gap=150.0,
        y_lo=100.0,
        y_hi=500.0,
        ocr_reader=_spy_reader,
    )
    assert [lbl.full_name for lbl in fb] == ["Part 1", "Part 2"]
    assert all(lbl.is_fallback for lbl in fb)
    assert reader_calls == 0

    # Empty clamped Y band returns fallbacks without calling ocr_reader
    empty_band_1 = extract_instrument_labels(
        white_png,
        staff_cys=[200.0, 350.0],
        crop_x=250,
        median_gap=150.0,
        y_lo=500.0,
        y_hi=300.0,
        ocr_reader=_spy_reader,
    )
    empty_band_2 = extract_instrument_labels(
        white_png,
        staff_cys=[200.0],
        crop_x=250,
        median_gap=150.0,
        y_lo=2000.0,
        y_hi=2100.0,
        ocr_reader=_spy_reader,
    )
    assert all(lbl.is_fallback for lbl in empty_band_1 + empty_band_2)
    assert reader_calls == 0


def test_instrument_ocr_tall_fullscore_tiling_and_dedup(tmp_path):
    from pdf2musescore.instrument_ocr import (
        _TiledDetection,
        _are_cross_tile_duplicates,
        _build_margin_tiles,
        _deduplicate_tiled_detections,
        _is_clipped_at_interior_seam,
        _normalize_dedup_text,
        _pick_preferred_detection,
    )

    # Tile geometry: 4200px page with y_lo=100, y_hi=4000 -> [76, 4024), median_gap=150
    tiles, overlap = _build_margin_tiles(76, 4024, 150.0)
    assert len(tiles) == 3
    assert overlap >= max(160, round(1.2 * 150.0))
    step = tiles[1][0] - tiles[0][0]
    assert step >= 900
    assert tiles[0][0] == 76 and tiles[-1][1] == 4024
    assert tiles == [(76, 1876), (1696, 3496), (3316, 4024)]

    # Single tile when height <= 1800
    assert _build_margin_tiles(100, 1900, 150.0) == ([(100, 1900)], 0)

    # Unit checks for cross-tile duplicate detection & preference selection
    def _det(tile_idx: int, x0: float, y0: float, x1: float, y1: float, text: str, clearance: float) -> _TiledDetection:
        return _TiledDetection(
            tile_idx=tile_idx,
            box=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            text=text,
            norm_text=_normalize_dedup_text(text),
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            cy=0.5 * (y0 + y1),
            clearance=clearance,
        )

    # Same-tile stacked labels must NEVER be deduplicated
    stacked_a = _det(0, 10, 200, 120, 230, "Flute 1, 2", 120.0)
    stacked_b = _det(0, 10, 215, 120, 245, "Piccolo", 130.0)
    assert _are_cross_tile_duplicates(stacked_a, stacked_b) is False
    kept_stacked, dropped_stacked = _deduplicate_tiled_detections([stacked_a, stacked_b], tiles)
    assert len(kept_stacked) == 2 and dropped_stacked == 0

    # Disjoint cross-tile boxes are not duplicates
    assert _are_cross_tile_duplicates(_det(0, 10, 100, 100, 120, "Flute", 24.0), _det(1, 10, 1900, 100, 1920, "Flute", 24.0)) is False

    # Low IoU (< 0.30) with high axis overlap (>= 0.50) + substring text IS a duplicate; unrelated text is not
    sub_a = _det(0, 10, 1750, 90, 1775, "Fl. 1", 100.0)
    sub_b = _det(1, 10, 1752, 300, 1777, "Fl. 1, 2", 55.0)
    assert _are_cross_tile_duplicates(sub_a, sub_b) is True
    other_b = _det(1, 10, 1752, 300, 1777, "Tuba", 55.0)
    assert _are_cross_tile_duplicates(sub_a, other_b) is False

    # Clipped edge (clearance < 8) loses to unclipped detection (clearance >= 8)
    clipped_0 = _det(0, 10, 1852, 110, 1872, "Viol", 4.0)
    unclipped_1 = _det(1, 10, 1850, 120, 1874, "Violin", 154.0)
    assert _are_cross_tile_duplicates(clipped_0, unclipped_1) is True
    assert _pick_preferred_detection(clipped_0, unclipped_1, tiles) is unclipped_1
    assert _pick_preferred_detection(unclipped_1, clipped_0, tiles) is unclipped_1
    kept_clip, dropped_clip = _deduplicate_tiled_detections([clipped_0, unclipped_1], tiles)
    assert [t for _, t in kept_clip] == ["Violin"] and dropped_clip == 1

    # Both clipped: greater clearance wins
    clipped_low = _det(0, 10, 1854, 110, 1874, "Violin", 2.0)
    clipped_hi = _det(1, 10, 1852, 110, 1872, "Violin", 6.0)
    assert _pick_preferred_detection(clipped_low, clipped_hi, tiles) is clipped_hi

    # Both unclipped: tile owning cy relative to overlap midpoint (0.5*(1876+1696) = 1786.0) wins
    early_owns_a = _det(0, 10, 1740, 100, 1764, "Violin", 112.0)   # cy=1752 <= 1786
    early_owns_b = _det(1, 10, 1742, 100, 1766, "Violin", 46.0)    # cy=1754 <= 1786
    assert _pick_preferred_detection(early_owns_a, early_owns_b, tiles) is early_owns_a

    late_owns_a = _det(0, 10, 1800, 100, 1824, "Viola", 52.0)      # cy=1812 > 1786
    late_owns_b = _det(1, 10, 1802, 100, 1826, "Viola", 106.0)     # cy=1814 > 1786
    assert _pick_preferred_detection(late_owns_a, late_owns_b, tiles) is late_owns_b
    kept_rep, dropped_rep = _deduplicate_tiled_detections([late_owns_a, late_owns_b], tiles)
    assert [t for _, t in kept_rep] == ["Viola"] and dropped_rep == 1

    # Direct checks for _is_clipped_at_interior_seam (single tile, outer edges, Condition (b) tall label)
    assert _is_clipped_at_interior_seam(_det(0, 10, 102, 90, 130, "Flute", 2.0), [(100, 1900)]) is False
    assert _is_clipped_at_interior_seam(_det(0, 10, 78, 90, 130, "Piccolo", 2.0), tiles) is False
    assert _is_clipped_at_interior_seam(_det(2, 10, 3970, 90, 4022, "Tuba", 2.0), tiles) is False
    # Tall label touching interior seam whose y0 < next_ty0 (not wholly in tile 1) MUST NOT be dropped
    assert _is_clipped_at_interior_seam(_det(0, 10, 1650, 90, 1874, "Tall Label", 2.0), tiles) is False
    assert _is_clipped_at_interior_seam(_det(0, 10, 1868, 90, 1874, "\u00b7.,~", 2.0), tiles) is True
    assert _is_clipped_at_interior_seam(_det(1, 10, 1698, 90, 1703, "~.", 2.0), tiles) is True

    # Ambiguous midpoint ownership: longer cleaned label wins; equal length returns earlier tile
    ambig_short = _det(0, 10, 1790, 100, 1810, "Vln", 66.0)        # cy=1800 > 1786
    ambig_long = _det(1, 10, 1770, 120, 1790, "Violin", 74.0)      # cy=1780 <= 1786
    assert _pick_preferred_detection(ambig_short, ambig_long, tiles) is ambig_long
    ambig_eq = _det(1, 10, 1770, 100, 1790, "Vla", 74.0)
    assert _pick_preferred_detection(ambig_short, ambig_eq, tiles) is ambig_short

    # End-to-end 4200px tall score with overlapping tiles, dedup, same-tile stack, unique overlap, and bottom tile
    tall_arr = np.full((4200, 800, 3), 255, dtype=np.uint8)
    for y in (200, 1770, 2400, 3380, 3860):
        tall_arr[y - 5 : y + 5, 20:100] = 0
    tall_png = tmp_path / "tall_score.png"
    Image.fromarray(tall_arr).save(tall_png)

    seen_heights: list[int] = []

    def _tile_ocr(crop):
        seen_heights.append(crop.shape[0])
        call_idx = len(seen_heights) - 1
        if call_idx == 0:
            # ty0 = 76
            return (
                [
                    [[10, 190 - 76], [90, 190 - 76], [90, 210 - 76], [10, 210 - 76]],     # Flute 1, 2 (stacked)
                    [[10, 218 - 76], [90, 218 - 76], [90, 238 - 76], [10, 238 - 76]],     # Piccolo (stacked, same tile!)
                    [[10, 1756 - 76], [90, 1756 - 76], [90, 1778 - 76], [10, 1778 - 76]], # Violin (overlap dup -> kept)
                    [[10, 10], [30, 10], [30, 20], [10, 20]],                             # empty text skipped
                ],
                ["Flute 1, 2", "Piccolo", "Violin", ""],
            )
        if call_idx == 1:
            # ty0 = 1696
            return (
                [
                    [[10, 1758 - 1696], [90, 1758 - 1696], [90, 1780 - 1696], [10, 1780 - 1696]], # Violin (overlap dup -> dropped)
                    [[10, 2390 - 1696], [90, 2390 - 1696], [90, 2410 - 1696], [10, 2410 - 1696]], # Viola
                    [[10, 3370 - 1696], [90, 3370 - 1696], [90, 3390 - 1696], [10, 3390 - 1696]], # Cello (only in tile 1 overlap -> retained!)
                ],
                ["Violin", "Viola", "Cello"],
            )
        # ty0 = 3316
        return (
            [
                [[10, 3850 - 3316], [120, 3850 - 3316], [120, 3870 - 3316], [10, 3870 - 3316]], # Contrabass
            ],
            ["Contrabass"],
        )

    staff_cys = [210.0, 1768.0, 2400.0, 3380.0, 3860.0]
    labels = extract_instrument_labels(
        tall_png,
        staff_cys=staff_cys,
        crop_x=250,
        median_gap=150.0,
        y_lo=100.0,
        y_hi=4000.0,
        ocr_runner=_tile_ocr,
    )
    assert seen_heights == [1800, 1800, 708]
    assert [lbl.full_name for lbl in labels] == [
        "Flute 1, 2 / Piccolo",
        "Violin",
        "Viola",
        "Cello",
        "Contrabass",
    ]

    # Multi-tile blank-tile skipping with ocr_runner=None: tile 1 (y=1696..3496) is pure white!
    sparse_arr = np.full((4200, 800, 3), 255, dtype=np.uint8)
    sparse_arr[195:215, 20:100] = 0    # tile 0 only
    sparse_arr[3850:3870, 20:100] = 0  # tile 2 only
    sparse_png = tmp_path / "sparse_tall.png"
    Image.fromarray(sparse_arr).save(sparse_png)

    sparse_heights: list[int] = []

    def _sparse_reader(crop):
        sparse_heights.append(crop.shape[0])

        class _Res:
            if len(sparse_heights) == 1:
                boxes = np.array([[[10, 195 - 76], [90, 195 - 76], [90, 215 - 76], [10, 215 - 76]]])
                txts = ["Flute"]
            else:
                boxes = np.array([[[10, 3850 - 3316], [110, 3850 - 3316], [110, 3870 - 3316], [10, 3870 - 3316]]])
                txts = ["Tuba"]

        return _Res()

    sparse_labels = extract_instrument_labels(
        sparse_png,
        staff_cys=[205.0, 2400.0, 3860.0],
        crop_x=250,
        median_gap=150.0,
        y_lo=100.0,
        y_hi=4000.0,
        ocr_reader=_sparse_reader,
    )
    assert sparse_heights == [1800, 708]
    assert [lbl.full_name for lbl in sparse_labels] == ["Flute", "Part 2", "Tuba"]
    assert sparse_labels[1].is_fallback is True

    # MAJOR-1 regression test: vertical slivers clipped at interior tile seams (< 8 px clearance,
    # garbled non-substring text, IoU < 0.30) MUST be dropped while intact neighbor labels survive
    # AND labels touching outer edges (crop_y0 of tile 0 / crop_y1 of last tile) are NEVER dropped.
    sliver_arr = np.full((4200, 800, 3), 255, dtype=np.uint8)
    sliver_png = tmp_path / "sliver_tall.png"
    Image.fromarray(sliver_arr).save(sliver_png)

    sliver_calls = 0

    def _sliver_ocr(_crop):
        nonlocal sliver_calls
        idx = sliver_calls
        sliver_calls += 1
        if idx == 0:
            # Tile 0: ty0=76, ty1=1876
            return (
                [
                    # Outer top edge of tile 0 (y=78..130, cy=104 >= y_lo=100, clearance=2 px): MUST be kept!
                    [[10, 78 - 76], [90, 78 - 76], [90, 130 - 76], [10, 130 - 76]],
                    # Intact Oboe near top seam of tile 1 (y=1665..1703, wholly inside tile 0): kept!
                    [[10, 1665 - 76], [90, 1665 - 76], [90, 1703 - 76], [10, 1703 - 76]],
                    # 6 px vertical sliver touching bottom interior seam (y=1868..1874, clearance=2 px,
                    # garbled non-substring text, IoU vs 40 px Violin = 6/40 = 0.15 < 0.30): MUST drop!
                    [[10, 1868 - 76], [90, 1868 - 76], [90, 1874 - 76], [10, 1874 - 76]],
                ],
                ["Piccolo", "Oboe", "\u00b7.,~"],
            )
        if idx == 1:
            # Tile 1: ty0=1696, ty1=3496
            return (
                [
                    # 5 px vertical sliver touching top interior seam (y=1698..1703, clearance=2 px): MUST drop!
                    [[10, 1698 - 1696], [90, 1698 - 1696], [90, 1703 - 1696], [10, 1703 - 1696]],
                    # Intact 40 px Violin inside tile 1 (y=1868..1908): MUST be kept cleanly!
                    [[10, 1868 - 1696], [90, 1868 - 1696], [90, 1908 - 1696], [10, 1908 - 1696]],
                ],
                ["~.", "Violin"],
            )
        # Tile 2: ty0=3316, ty1=4024 -> outer bottom edge (y=3970..4022, cy=3996 <= y_hi=4000, clearance=2 px): MUST be kept!
        return (
            [[[10, 3970 - 3316], [90, 3970 - 3316], [90, 4022 - 3316], [10, 4022 - 3316]]],
            ["Tuba"],
        )

    sliver_labels = extract_instrument_labels(
        sliver_png,
        staff_cys=[100.0, 1684.0, 1888.0, 4000.0],
        crop_x=250,
        median_gap=150.0,
        y_lo=100.0,
        y_hi=4000.0,
        ocr_runner=_sliver_ocr,
    )
    assert [lbl.full_name for lbl in sliver_labels] == ["Piccolo", "Oboe", "Violin", "Tuba"]


def test_run_rapidocr_on_crop_kwargs_and_typeerror_handling():
    from pdf2musescore.ocr import run_rapidocr_on_crop

    crop = np.full((32, 64, 3), 255, dtype=np.uint8)

    class _FakeRes:
        boxes = [[[0, 0], [10, 0], [10, 10], [0, 10]]]
        txts = ["A"]

    calls: list[dict[str, object]] = []

    def _kw_reader(_img, **kwargs):
        calls.append(kwargs)
        return _FakeRes()

    # Default (use_det=True, use_cls=True) calls reader(crop) with no kwargs
    assert run_rapidocr_on_crop(crop, ocr_reader=_kw_reader) == (_FakeRes.boxes, _FakeRes.txts)
    assert calls[-1] == {}

    # Recognition-only forwards (use_det=False, use_cls=False, use_rec=True)
    assert run_rapidocr_on_crop(crop, ocr_reader=_kw_reader, use_det=False, use_cls=False) == (
        _FakeRes.boxes,
        _FakeRes.txts,
    )
    assert calls[-1] == {"use_det": False, "use_cls": False, "use_rec": True}

    # Older reader lacking use_det kwarg falls back cleanly to reader(crop)
    fallback_calls = 0

    def _legacy_reader(_img, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        if "use_det" in kwargs:
            raise TypeError("got an unexpected keyword argument 'use_det'")
        return _FakeRes()

    assert run_rapidocr_on_crop(crop, ocr_reader=_legacy_reader, use_det=False, use_cls=False) == (
        _FakeRes.boxes,
        _FakeRes.txts,
    )
    assert fallback_calls == 2

    # Unrelated TypeError must NOT be swallowed
    def _broken_reader(_img, **_kwargs):
        raise TypeError("unsupported image dtype")

    with pytest.raises(TypeError, match="unsupported image dtype"):
        run_rapidocr_on_crop(crop, ocr_reader=_broken_reader, use_det=False, use_cls=False)

    # Mixed (use_det, use_cls) flags are rejected to avoid mutating shared RapidOCR instances
    with pytest.raises(ValueError, match="only supports"):
        run_rapidocr_on_crop(crop, ocr_reader=_kw_reader, use_det=True, use_cls=False)
    with pytest.raises(ValueError, match="only supports"):
        run_rapidocr_on_crop(crop, ocr_reader=_kw_reader, use_det=False, use_cls=True)

    # Full pipeline path also honors min_rec_score when scores are exposed
    class _ScoredFullRes:
        boxes = [[[0, 0], [10, 0], [10, 10], [0, 10]], [[20, 0], [30, 0], [30, 10], [20, 10]]]
        txts = ["Noise", "Allegro"]
        scores = (0.30, 0.95)

    assert run_rapidocr_on_crop(crop, ocr_reader=lambda _img: _ScoredFullRes(), min_rec_score=0.75) == (
        [_ScoredFullRes.boxes[1]],
        ["Allegro"],
    )

    # Stateless recognize_txt() path (used by RapidOCR 3.10 to avoid mutating shared use_det/use_cls)
    from rapidocr.main import RapidOCRError

    class _StatelessReader:
        def __init__(self, mode: str = "ok", scores: tuple[float, ...] | None = None, with_load_img: bool = False) -> None:
            self.use_det = True
            self.use_cls = True
            self.mode = mode
            self.scores = scores
            self.call_count = 0
            self.load_img_calls = 0
            self.rec_shapes: list[tuple[int, ...]] = []
            if with_load_img:
                self.load_img = self._load_img

        def _load_img(self, img):
            self.load_img_calls += 1
            return np.full((img.shape[0], img.shape[1], 3), 255, dtype=np.uint8)

        def __call__(self, _img, **_kwargs):
            self.call_count += 1
            return _FakeRes()

        def recognize_txt(self, imgs):
            self.rec_shapes.append(tuple(imgs[0].shape))
            if self.mode == "empty":
                raise RapidOCRError("The text recognize result is empty")
            if self.mode == "boom":
                raise RuntimeError("unexpected rec crash")

            scores_val = self.scores

            class _RecOnly:
                txts = ("12",)
                scores = scores_val

            return _RecOnly()

    sr = _StatelessReader()
    assert run_rapidocr_on_crop(np.full((24, 24), 255, dtype=np.uint8), ocr_reader=sr, use_det=False, use_cls=False) == (
        [],
        ["12"],
    )
    assert run_rapidocr_on_crop(
        np.full((24, 24, 4), 255, dtype=np.uint8), ocr_reader=sr, use_det=False, use_cls=False
    ) == ([], ["12"])
    assert sr.call_count == 0
    assert sr.use_det is True and sr.use_cls is True
    assert sr.rec_shapes == [(24, 24, 3), (24, 24, 3)]

    # Uses reader.load_img() when exposed (matches RapidOCR's upstream RGBA compositing/channel normalization)
    sr_load = _StatelessReader(with_load_img=True)
    assert run_rapidocr_on_crop(
        np.full((24, 24, 4), 255, dtype=np.uint8), ocr_reader=sr_load, use_det=False, use_cls=False
    ) == ([], ["12"])
    assert sr_load.load_img_calls == 1
    assert sr_load.rec_shapes == [(24, 24, 3)]

    # Confidence filtering drops low-confidence noise while keeping real glyphs
    assert run_rapidocr_on_crop(
        crop, ocr_reader=_StatelessReader(scores=(0.71,)), use_det=False, use_cls=False, min_rec_score=0.75
    ) == ([], [])
    assert run_rapidocr_on_crop(
        crop, ocr_reader=_StatelessReader(scores=(0.92,)), use_det=False, use_cls=False, min_rec_score=0.75
    ) == ([], ["12"])
    assert run_rapidocr_on_crop(
        crop, ocr_reader=_StatelessReader(scores=(0.30,)), use_det=False, use_cls=False
    ) == ([], [])

    assert run_rapidocr_on_crop(crop, ocr_reader=_StatelessReader("empty"), use_det=False, use_cls=False) == ([], [])
    with pytest.raises(RuntimeError, match="unexpected rec crash"):
        run_rapidocr_on_crop(crop, ocr_reader=_StatelessReader("boom"), use_det=False, use_cls=False)
