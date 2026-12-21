import zipfile
import xml.etree.ElementTree as ET

import pytest

from pdf2musescore.musicxml import (
    MergeError,
    add_courtesy_accidentals,
    apply_clef_override,
    apply_instrument_override,
    apply_score_options,
    collapse_empty_volta_stop_measures,
    ensure_complete_measures,
    is_homr_default_voice,
    merge_files,
    merge_scores,
    normalize_default_instruments,
    read_score,
    reconcile_part_measure_counts,
    reconcile_standard_time_signatures,
    sanitize_dynamics,
    sanitize_orphan_grace_notes,
    sanitize_score,
    sanitize_slurs,
    set_score_part_instrument,
    strip_layout_breaks,
    sync_part_transpose,
    transpose_score,
    write_musicxml,
)
from pdf2musescore.options import ConversionOptions


def score(n_measures=2, parts=1, mtitle=None, wtitle=None):
    root = ET.Element("score-partwise", version="4.0")
    if wtitle:
        ET.SubElement(ET.SubElement(root, "work"), "work-title").text = wtitle
    if mtitle:
        ET.SubElement(root, "movement-title").text = mtitle
    pl = ET.SubElement(root, "part-list")
    for p in range(parts):
        ET.SubElement(pl, "score-part", id=f"P{p+1}")
        part = ET.SubElement(root, "part", id=f"P{p+1}")
        for i in range(n_measures):
            m = ET.SubElement(part, "measure", number=str(i + 1))
            if i == 0:
                ET.SubElement(m, "attributes")
            ET.SubElement(m, "note")
    return root


def write_mxl(root, path):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("META-INF/container.xml",
                   '<container><rootfiles><rootfile full-path="s.xml"/></rootfiles></container>')
        z.writestr("s.xml", ET.tostring(root))
    return path


def test_read_mxl_and_xml(tmp_path):
    assert read_score(write_mxl(score(), tmp_path / "a.mxl")).tag == "score-partwise"
    p = write_musicxml(score(), tmp_path / "a.musicxml")
    assert len(read_score(p).findall(".//measure")) == 2


def test_sanitize_tuplets_and_tremolos():
    xml = """<score-partwise><part id="P1"><measure number="1">
      <note><duration>48</duration><notations><ornaments><tremolo type="start">3</tremolo></ornaments></notations></note>
      <note><duration>8</duration><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start"/></notations></note>
      <note><duration>8</duration><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
      <note><duration>8</duration><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations/></note>
      <note><duration>12</duration></note>
      <note><duration>8</duration><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
      <note><duration>12</duration></note>
      <note><duration>4</duration><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
      <note><duration>12</duration></note>
      <note><duration>2</duration><type>16th</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
    </measure></part></score-partwise>"""
    root = sanitize_score(ET.fromstring(xml))
    assert root.find(".//tremolo") is None
    tuplets = [(t.get("type")) for t in root.findall(".//tuplet")]
    assert tuplets == ["start", "stop"]
    notes = root.findall(".//note")
    orphans = [notes[5], notes[7], notes[9]]
    assert all(n.find("time-modification") is None for n in orphans)
    assert [n.findtext("duration") for n in orphans] == ["12", "6", "3"]


def test_transpose_clef_instrument_and_score_options():
    xml = """<score-partwise>
      <part-list><score-part id="P1"><part-name>Music</part-name></score-part></part-list>
      <part id="P1"><measure number="1">
        <attributes>
          <key><fifths>5</fifths></key>
          <clef number="1"><sign>G</sign><line>2</line></clef>
          <clef number="2"><sign>F</sign><line>4</line></clef>
        </attributes>
        <note><pitch><step>C</step><octave>4</octave></pitch></note>
        <note><pitch><step>C</step><alter>1</alter><octave>4</octave></pitch></note>
        <note><pitch><step>B</step><octave>3</octave></pitch></note>
        <note><pitch><step>X</step><octave>4</octave></pitch></note>
        <note><pitch><step>C</step></pitch></note>
      </measure></part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    assert transpose_score(root, 0) is root

    # Transpose +2 semitones: C4 -> D4, C#4 -> Eb4 (alter -1), B3 -> C#4 (alter 1), fifths 5+2=7 -> -5
    transpose_score(root, 2)
    pitches = root.findall(".//note/pitch")
    assert (pitches[0].find("step").text, pitches[0].find("octave").text, pitches[0].find("alter")) == ("D", "4", None)
    assert (pitches[1].find("step").text, pitches[1].find("alter").text) == ("E", "-1")
    assert (pitches[2].find("step").text, pitches[2].find("alter").text, pitches[2].find("octave").text) == ("C", "1", "4")
    assert root.find(".//attributes/key/fifths").text == "-5"

    # Transpose -4 semitones so fifths wraps around <-6
    root.find(".//attributes/key/fifths").text = "-5"
    transpose_score(root, 3)  # shift_fifths = -3 -> -8 -> +4
    assert root.find(".//attributes/key/fifths").text == "4"

    # Clef override on existing clef + no-op on auto
    assert apply_clef_override(root, "auto") is root
    apply_clef_override(root, "tenor")
    c1 = root.find(".//attributes/clef[@number='1']")
    assert (c1.find("sign").text, c1.find("line").text) == ("C", "4")

    # Clef override when no <clef> exists yet and when <clef> has empty children
    s_no_clef = score(1)
    apply_clef_override(s_no_clef, "bass")
    assert s_no_clef.find(".//attributes/clef/sign").text == "F"

    s_empty_clef = score(1)
    ET.SubElement(s_empty_clef.find(".//attributes"), "clef")
    apply_clef_override(s_empty_clef, "alto")
    assert s_empty_clef.find(".//attributes/clef/sign").text == "C"

    # Instrument override updates part-name, abbreviation, sound, midi-channel, and midi-program
    assert apply_instrument_override(root, "auto") is root
    apply_instrument_override(root, "Trombone")
    assert root.findtext("./part-list/score-part/part-name") == "Trombone"
    assert root.findtext("./part-list/score-part/part-abbreviation") == "Tbn."
    assert root.findtext("./part-list/score-part/score-instrument/instrument-name") == "Trombone"
    assert root.findtext("./part-list/score-part/score-instrument/instrument-sound") == "brass.trombone"
    assert root.findtext("./part-list/score-part/midi-instrument/midi-program") == "58"
    assert root.findtext("./part-list/score-part/midi-instrument/midi-channel") == "1"

    # apply_score_options end-to-end
    s_opts = score(1)
    assert apply_score_options(s_opts, None) is s_opts
    opts = ConversionOptions(
        transpose_semitones=2,
        clef_override="bass",
        instrument_name="Trombone",
    )
    apply_score_options(s_opts, opts)
    assert s_opts.find("./part-list/score-part/part-name").text == "Trombone"
    assert s_opts.find("./part-list/score-part/score-instrument/instrument-sound").text == "brass.trombone"
    assert s_opts.find("./part-list/score-part/midi-instrument/midi-program").text == "58"
    assert s_opts.find(".//attributes/clef/sign").text == "F"


def test_normalize_default_voice_and_percussion_midi():
    homr_xml = """<score-partwise>
      <part-list>
        <score-part id="P1">
          <part-name>Voice</part-name>
          <score-instrument id="P1-I1">
            <instrument-name>Voice</instrument-name>
            <instrument-sound>voice</instrument-sound>
          </score-instrument>
          <midi-instrument id="P1-I1">
            <midi-channel>1</midi-channel>
            <midi-program>54</midi-program>
          </midi-instrument>
        </score-part>
        <score-part id="P2">
          <part-name>Voice</part-name>
          <score-instrument id="P2-I1">
            <instrument-name>Voice</instrument-name>
            <instrument-sound>voice.vocals</instrument-sound>
          </score-instrument>
          <midi-instrument id="P2-I1">
            <midi-channel>2</midi-channel>
            <midi-program>53</midi-program>
          </midi-instrument>
        </score-part>
      </part-list>
      <part id="P1"><measure number="1"><attributes/><note/></measure></part>
      <part id="P2"><measure number="1"><attributes/><note/></measure></part>
    </score-partwise>"""
    root = ET.fromstring(homr_xml)
    sps = root.findall("./part-list/score-part")
    assert is_homr_default_voice(sps[0]) is True
    assert is_homr_default_voice(sps[1]) is False

    # Normalizing replaces dummy Voice (P1) with Piano, while preserving real Voice (P2)
    assert normalize_default_instruments(root) == 1
    assert sps[0].findtext("part-name") == "Piano"
    assert sps[0].findtext("part-abbreviation") == "Pno."
    assert sps[0].findtext("./score-instrument/instrument-sound") == "keyboard.piano"
    assert sps[0].findtext("./midi-instrument/midi-program") == "1"
    assert sps[1].findtext("part-name") == "Voice"
    assert sps[1].findtext("./score-instrument/instrument-sound") == "voice.vocals"
    assert sps[1].findtext("./midi-instrument/midi-program") == "53"

    # Unpitched percussion removes stale midi-program and assigns channel 10
    set_score_part_instrument(sps[1], "Snare Drum")
    assert sps[1].findtext("part-name") == "Snare Drum"
    assert sps[1].findtext("./score-instrument/instrument-sound") == "drum.snare-drum"
    assert sps[1].findtext("./midi-instrument/midi-channel") == "10"
    assert sps[1].find("./midi-instrument/midi-program") is None

    # merge_scores normalizes dummy Voice automatically
    merged = merge_scores([ET.fromstring(homr_xml)])
    assert merged.findtext("./part-list/score-part[@id='P1']/part-name") == "Piano"


def test_read_errors(tmp_path):
    bad = tmp_path / "b.mxl"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("META-INF/container.xml", "<container/>")
    with pytest.raises(MergeError, match="rootfile"):
        read_score(bad)
    tw = tmp_path / "t.xml"
    tw.write_text("<score-timewise/>")
    with pytest.raises(MergeError, match="unsupported"):
        read_score(tw)


def test_sanitize_slurs():
    xml = """<score-partwise><part id="P1">
      <measure number="1">
        <note><staff>1</staff><voice>1</voice><notations><slur type="stop" number="1"/></notations></note>
        <note><staff>1</staff><voice>1</voice><notations><slur type="start" number="2"/></notations></note>
        <note><staff>1</staff><voice>1</voice><notations><slur type="start" number="3"/></notations></note>
        <note><staff>2</staff><voice>5</voice><notations><slur type="start" number="2"/></notations></note>
        <note><staff>1</staff><voice>1</voice><notations><slur type="start" number="1"/><slur type="stop" number="1"/></notations></note>
        <note><staff>2</staff><voice>5</voice><notations><slur type="stop" number="2"/></notations></note>
        <note><staff>1</staff><voice>1</voice><notations><slur type="stop" number="1"/></notations></note>
        <note><staff>1</staff><voice>1</voice><notations><slur type="other" number="1"/></notations></note>
      </measure>
      <measure number="2">
        <note><staff>1</staff><voice>1</voice><notations><slur type="start" number="1"/></notations></note>
      </measure>
    </part></score-partwise>"""
    root = sanitize_slurs(ET.fromstring(xml))
    notes = root.findall(".//note")
    # Note 0: orphan leading stop removed
    assert notes[0].findall("notations/slur") == []
    # Note 1: unclosed start dropped when Note 2 opens another start
    assert notes[1].findall("notations/slur") == []
    # Note 2: paired start kept with number="1"
    assert [(s.get("type"), s.get("number")) for s in notes[2].findall("notations/slur")] == [("start", "1")]
    # Note 3 (staff 2, voice 5): independent start kept
    assert [(s.get("type"), s.get("number")) for s in notes[3].findall("notations/slur")] == [("start", "1")]
    # Note 4: same-note slurStart_slurStop ordered stop then start cleanly
    assert [(s.get("type"), s.get("number")) for s in notes[4].findall("notations/slur")] == [("stop", "1"), ("start", "1")]
    # Note 5 (staff 2, voice 5): matched stop kept
    assert [(s.get("type"), s.get("number")) for s in notes[5].findall("notations/slur")] == [("stop", "1")]
    # Note 6 (staff 1, voice 1): matched stop kept
    assert [(s.get("type"), s.get("number")) for s in notes[6].findall("notations/slur")] == [("stop", "1")]
    # Note 8 (measure 2): trailing unclosed start at end of part removed
    assert notes[8].findall("notations/slur") == []


def test_strip_layout_breaks():
    xml = """<score-partwise><part id="P1">
      <measure number="1"><print new-system="yes"/></measure>
      <measure number="2"><print new-page="yes" page-number="2"/></measure>
      <measure number="3"><print new-system="yes"><page-layout/></print></measure>
    </part></score-partwise>"""
    root = strip_layout_breaks(ET.fromstring(xml))
    measures = root.findall(".//measure")
    assert measures[0].find("print") is None
    assert measures[1].find("print") is not None
    assert measures[1].find("print").attrib == {"page-number": "2"}
    assert measures[2].find("print") is not None
    assert measures[2].find("print").attrib == {}


def test_merge_basic():
    s1 = score(2, mtitle="Prelude")
    ET.SubElement(s1.findall(".//measure")[1], "print", {"new-system": "yes"})
    merged = merge_scores([s1, score(3, wtitle="W"), score(1)])
    measures = merged.findall("part/measure")
    assert [m.get("number") for m in measures] == [str(i) for i in range(1, 7)]
    words = [w.text for w in merged.iter("words")]
    assert words == ["Prelude", "W", "Page 3"]
    assert len(merged.findall(".//print[@new-page='yes']")) == 0
    assert len(merged.findall(".//print[@new-system='yes']")) == 0
    first = measures[0]
    assert [c.tag for c in first][:2] == ["attributes", "direction"]

    kept = merge_scores(
        [s1, score(3, wtitle="W"), score(1)],
        options=ConversionOptions(keep_line_breaks=True),
    )
    assert len(kept.findall(".//print[@new-page='yes']")) == 2
    assert len(kept.findall(".//print[@new-system='yes']")) == 1


def test_merge_title_replaces_movement_title():
    merged = merge_scores([score(mtitle="x"), score()], title="My Title")
    assert merged.find("movement-title") is None
    assert merged.find("work/work-title").text == "My Title"
    merged2 = merge_scores([score(wtitle="old")], title="New")
    assert merged2.find("work/work-title").text == "New"
    w = score()
    ET.SubElement(w, "work")
    assert merge_scores([w], title="T").find("work/work-title").text == "T"


def test_merge_part_mismatch_warns(caplog):
    with caplog.at_level("WARNING"):
        merged = merge_scores([score(parts=2), score(parts=1), score(parts=3)])
    assert "expected 2" in caplog.text
    assert len(merged.findall("part")) == 2


def test_merge_errors():
    with pytest.raises(MergeError):
        merge_scores([])
    with pytest.raises(MergeError):
        merge_scores([ET.Element("score-partwise")])


def test_merge_movement_without_parts():
    merged = merge_scores([score(), ET.Element("score-partwise")])
    assert len(merged.findall("part/measure")) == 2


def test_merge_files_sorted(tmp_path):
    write_mxl(score(1, mtitle="B"), tmp_path / "x.mvt2.mxl")
    write_mxl(score(1, mtitle="A"), tmp_path / "x.mvt1.mxl")
    out = merge_files(list(tmp_path.glob("*.mxl")), tmp_path / "o" / "x.musicxml")
    assert [w.text for w in read_score(out).iter("words")] == ["A", "B"]


def test_single_page_merge_omits_title_words():
    s = score(2, mtitle="WEST SIDE STORY")
    merged = merge_scores([s], title="west side story")
    assert list(merged.iter("words")) == []

    # Multi-page score with tempo on M1 and running instrument headers suppresses overlapping titles
    p1 = score(1, mtitle="WEST SIDE STORY")
    p1.find("./part-list/score-part").append(ET.fromstring("<part-name>BARITONE</part-name>"))
    d = ET.SubElement(p1.find("./part/measure"), "direction")
    ET.SubElement(ET.SubElement(d, "direction-type"), "words").text = "Andante maestoso"
    ET.SubElement(d, "sound", tempo="72")
    p2 = score(1, mtitle="BARITONE")
    merged_multi = merge_scores([p1, p2], title="West Side Story", options=ConversionOptions(keep_line_breaks=True))
    assert [w.text for w in merged_multi.iter("words")] == ["Andante maestoso"]
    assert len(merged_multi.findall(".//print[@new-page='yes']")) == 1


def test_reconcile_standard_time_signatures():
    # Empty / single measure -> no-op
    assert reconcile_standard_time_signatures(score(1)) == 0

    def _m(num: int, q_dur: float, *, ts: tuple[str, str] | None = None, rest_meas: bool = False, key: str | None = None, double_bar: bool = False) -> ET.Element:
        m = ET.Element("measure", number=str(num))
        if ts or key or num == 1:
            a = ET.SubElement(m, "attributes")
            if num == 1:
                ET.SubElement(a, "divisions").text = "4"
            if key is not None:
                ET.SubElement(ET.SubElement(a, "key"), "fifths").text = key
            if ts is not None:
                t = ET.SubElement(a, "time")
                ET.SubElement(t, "beats").text = ts[0]
                ET.SubElement(t, "beat-type").text = ts[1]
        n = ET.SubElement(m, "note")
        if rest_meas:
            ET.SubElement(n, "rest", measure="yes")
            ET.SubElement(n, "duration").text = str(int(round(q_dur * 4)))
            ET.SubElement(n, "type").text = "whole"
        else:
            p = ET.SubElement(n, "pitch")
            ET.SubElement(p, "step").text = "C"
            ET.SubElement(p, "octave").text = "4"
            ET.SubElement(n, "duration").text = str(int(round(q_dur * 4)))
        if double_bar:
            ET.SubElement(ET.SubElement(m, "barline", location="right"), "bar-style").text = "light-light"
        return m

    # West Side Story pattern: M1 wrongly labeled 3/4, M1-5 are 4/4 (double bar at M5),
    # M6 is key-change rest bar (3/4), M7-14 are 3/4 (double bar at M14), M15-18 are 4/4.
    root = ET.Element("score-partwise")
    ET.SubElement(ET.SubElement(root, "part-list"), "score-part", id="P1")
    part = ET.SubElement(root, "part", id="P1")
    for i in range(1, 6):
        part.append(_m(i, 4.0, ts=("3", "4") if i == 1 else None, double_bar=(i == 5)))
    part.append(_m(6, 4.0, rest_meas=True, key="-2"))  # stale duration=16 -> should sync to 12 for 3/4
    for i in range(7, 15):
        part.append(_m(i, 3.0, double_bar=(i == 14)))
    for i in range(15, 19):
        part.append(_m(i, 4.0))

    assert reconcile_standard_time_signatures(root) == 1
    ms = part.findall("measure")
    times = [(i + 1, m.findtext("./attributes/time/beats"), m.findtext("./attributes/time/beat-type")) for i, m in enumerate(ms) if m.find("./attributes/time") is not None]
    assert times == [(1, "4", "4"), (6, "3", "4"), (15, "4", "4")]
    assert ms[5].findtext("./note/duration") == "12"
    assert ms[5].find("./note/type") is None

    # Idempotent when re-run
    assert reconcile_standard_time_signatures(root) == 0

    # Preserves 6/8 compound meter and 1-bar pickup without breaking them
    root_68 = ET.Element("score-partwise")
    ET.SubElement(ET.SubElement(root_68, "part-list"), "score-part", id="P1")
    p68 = ET.SubElement(root_68, "part", id="P1")
    p68.append(_m(1, 0.5, ts=("6", "8")))  # 1-eighth pickup
    for i in range(2, 6):
        p68.append(_m(i, 3.0))  # 6/8 = 3 quarters
    assert reconcile_standard_time_signatures(root_68) == 0
    assert (p68.findtext("./measure[@number='1']/attributes/time/beats"), p68.findtext("./measure[@number='1']/attributes/time/beat-type")) == ("6", "8")

    # Standard mode repairs spurious 3:2 tuplets in underfull compound-meter bars (e.g. 6/8 with 6 triplet eighths -> 6 plain eighths)
    from pdf2musescore.musicxml import repair_spurious_tuplets

    root_tup = ET.Element("score-partwise")
    ET.SubElement(ET.SubElement(root_tup, "part-list"), "score-part", id="P1")
    pt = ET.SubElement(root_tup, "part", id="P1")
    for m_no in (1, 2, 3):
        m = ET.SubElement(pt, "measure", number=str(m_no))
        if m_no == 1:
            a = ET.SubElement(m, "attributes")
            ET.SubElement(a, "divisions").text = "12"
            t = ET.SubElement(a, "time")
            ET.SubElement(t, "beats").text = "6"
            ET.SubElement(t, "beat-type").text = "8"
        if m_no in (1, 2):
            for _ in range(6):
                n = ET.SubElement(m, "note")
                ET.SubElement(ET.SubElement(n, "pitch"), "step").text = "C"
                ET.SubElement(n, "duration").text = "6"
                ET.SubElement(n, "voice").text = "1"
                ET.SubElement(n, "type").text = "eighth"
        else:
            # M3 has 6 spurious triplet eighths (dur=4 each -> 24 < 36)
            for idx in range(6):
                n = ET.SubElement(m, "note")
                ET.SubElement(ET.SubElement(n, "pitch"), "step").text = "C"
                ET.SubElement(n, "duration").text = "4"
                ET.SubElement(n, "voice").text = "1"
                ET.SubElement(n, "type").text = "eighth"
                tm = ET.SubElement(n, "time-modification")
                ET.SubElement(tm, "actual-notes").text = "3"
                ET.SubElement(tm, "normal-notes").text = "2"
                if idx in (0, 2, 3, 5):
                    ET.SubElement(ET.SubElement(n, "notations"), "tuplet", type="start" if idx in (0, 3) else "stop")
    reconcile_standard_time_signatures(root_tup)
    m3_notes = pt.find("./measure[@number='3']").findall("note")
    assert [n.findtext("duration") for n in m3_notes] == ["6"] * 6
    assert all(n.find("time-modification") is None and n.find(".//tuplet") is None for n in m3_notes)
    # Multi-voice <backup> alignment when spurious tuplet is repaired
    mv_m = ET.fromstring(
        "<measure number='1'>"
        "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type>"
        "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>"
        "<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type>"
        "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>"
        "<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type>"
        "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>"
        "<note><pitch><step>F</step><octave>4</octave></pitch><duration>18</duration><voice>1</voice><type>quarter</type><dot/></note>"
        "<backup><duration>30</duration></backup>"
        "<note><pitch><step>C</step><octave>3</octave></pitch><duration>36</duration><voice>2</voice><type>half</type><dot/></note>"
        "</measure>"
    )
    assert repair_spurious_tuplets(mv_m, 36, 12, ("6", "8")) is True
    assert mv_m.findtext("./backup/duration") == "36"


def test_repair_missing_triplets_div6_div4_and_ambiguity_guards():
    # 1) 4/4 with divisions=6: M1 plain 4/4, M2 overfull 9/8 [eighth, eighth, eighth, dotted-half]
    xml_div6 = """<score-partwise><part-list><score-part id="P1"/></part-list><part id="P1">
      <measure number="1">
        <attributes><divisions>6</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
        <note><pitch><step>C</step><octave>4</octave></pitch><duration>24</duration><voice>1</voice><type>whole</type></note>
      </measure>
      <measure number="2">
        <note><pitch><step>G</step><octave>3</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type></note>
        <note><pitch><step>G</step><octave>3</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type></note>
        <note><pitch><step>G</step><octave>3</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type></note>
        <note><pitch><step>B</step><octave>3</octave></pitch><duration>18</duration><voice>1</voice><type>half</type><dot/></note>
      </measure>
    </part></score-partwise>"""
    root6 = ET.fromstring(xml_div6)
    reconcile_standard_time_signatures(root6)
    m2_notes = root6.findall("./part/measure[@number='2']/note")
    assert [n.findtext("duration") for n in m2_notes] == ["2", "2", "2", "18"]
    assert all(n.findtext("./time-modification/actual-notes") == "3" for n in m2_notes[:3])
    assert all(n.findtext("./time-modification/normal-notes") == "2" for n in m2_notes[:3])
    assert m2_notes[3].find("time-modification") is None
    assert m2_notes[0].find("./notations/tuplet").get("type") == "start"
    assert m2_notes[2].find("./notations/tuplet").get("type") == "stop"

    # 2) 4/4 with divisions=4 (not divisible by 3): rescales part divisions x3 -> 12
    xml_div4 = """<score-partwise><part-list><score-part id="P1"/></part-list><part id="P1">
      <measure number="1">
        <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
        <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
      </measure>
      <measure number="2">
        <note><pitch><step>G</step><octave>3</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type></note>
        <note><pitch><step>G</step><octave>3</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type></note>
        <note><pitch><step>G</step><octave>3</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type></note>
        <note><pitch><step>B</step><octave>3</octave></pitch><duration>12</duration><voice>1</voice><type>half</type><dot/></note>
      </measure>
    </part></score-partwise>"""
    root4 = ET.fromstring(xml_div4)
    reconcile_standard_time_signatures(root4)
    assert root4.findtext("./part/measure[@number='1']/attributes/divisions") == "12"
    assert root4.findtext("./part/measure[@number='1']/note/duration") == "48"
    m2_4 = root4.findall("./part/measure[@number='2']/note")
    assert [n.findtext("duration") for n in m2_4] == ["4", "4", "4", "36"]
    assert all(n.findtext("./time-modification/actual-notes") == "3" for n in m2_4[:3])

    # 3) Ambiguous measure (4 consecutive eighths without unique beam group) and rest-only measure stay untouched
    xml_ambig = """<score-partwise><part-list><score-part id="P1"/></part-list><part id="P1">
      <measure number="1">
        <attributes><divisions>6</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
        <note><pitch><step>C</step><octave>4</octave></pitch><duration>24</duration><voice>1</voice><type>whole</type></note>
      </measure>
      <measure number="2">
        <note><pitch><step>G</step><octave>3</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type></note>
        <note><pitch><step>A</step><octave>3</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type></note>
        <note><pitch><step>B</step><octave>3</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type></note>
        <note><pitch><step>C</step><octave>4</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type></note>
        <note><pitch><step>D</step><octave>4</octave></pitch><duration>15</duration><voice>1</voice><type>half</type></note>
      </measure>
      <measure number="3">
        <note><rest measure="yes"/><duration>24</duration><voice>1</voice></note>
      </measure>
    </part></score-partwise>"""
    root_amb = ET.fromstring(xml_ambig)
    reconcile_standard_time_signatures(root_amb)
    assert [n.findtext("duration") for n in root_amb.findall("./part/measure[@number='2']/note")] == ["3", "3", "3", "3", "15"]
    assert root_amb.find("./part/measure[@number='2']//time-modification") is None


def test_add_courtesy_accidentals_and_transposed():
    xml = """<score-partwise><part-list><score-part id="P1"/></part-list><part id="P1">
      <measure number="1">
        <attributes><key><fifths>2</fifths></key></attributes>
        <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><stem>up</stem></note>
        <note><pitch><step>C</step><alter>0</alter><octave>5</octave></pitch><duration>4</duration><stem>down</stem></note>
        <note><rest/><duration>4</duration></note>
      </measure>
      <measure number="2">
        <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>8</duration><stem>up</stem></note>
        <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><stem>up</stem></note>
        <note><pitch><step>C</step><alter>1</alter><octave>5</octave></pitch><duration>4</duration><tie type="stop"/><stem>down</stem></note>
      </measure>
      <measure number="3">
        <attributes><key><fifths>-1</fifths></key></attributes>
        <note><pitch><step>B</step><alter>0</alter><octave>4</octave></pitch><duration>4</duration><stem>down</stem></note>
      </measure>
      <measure number="4">
        <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>4</duration><stem>down</stem></note>
      </measure>
    </part></score-partwise>"""
    root = ET.fromstring(xml)
    # M1 alters F4 (0 vs +1) and C5 (0 vs +1).
    # M2: first F#4 gets cautionary sharp before <stem>; second F#4 does not; tied C#5 stop does not!
    # M3 has key change to -1 (clears prev_altered), alters B4 (natural vs -1).
    # M4: Bb4 gets cautionary flat!
    assert add_courtesy_accidentals(root) == 2

    m2_notes = root.findall("./part/measure[@number='2']/note")
    acc0 = m2_notes[0].find("accidental")
    assert acc0 is not None and acc0.text == "sharp" and acc0.get("cautionary") == "yes"
    assert [c.tag for c in m2_notes[0]].index("accidental") < [c.tag for c in m2_notes[0]].index("stem")
    assert m2_notes[1].find("accidental") is None
    assert m2_notes[2].find("accidental") is None

    m4_note = root.find("./part/measure[@number='4']/note")
    acc_b = m4_note.find("accidental")
    assert acc_b is not None and acc_b.text == "flat" and acc_b.get("cautionary") == "yes"

    # Idempotent
    assert add_courtesy_accidentals(root) == 0


def test_sanitize_dynamics_colliding_and_same_beat_duplicates():
    xml = """<score-partwise><part-list><score-part id="P1"/></part-list><part id="P1">
      <measure number="1">
        <direction placement="below">
          <direction-type><dynamics><mp/><other-dynamics>più</other-dynamics></dynamics></direction-type>
          <staff>1</staff>
        </direction>
        <direction placement="below">
          <direction-type><dynamics><other-dynamics/></dynamics></direction-type>
          <staff>1</staff>
        </direction>
        <direction placement="below">
          <direction-type><dynamics><other-dynamics>molto</other-dynamics><other-dynamics>p</other-dynamics></dynamics></direction-type>
          <staff>2</staff>
        </direction>
        <note><grace/><pitch><step>C</step><octave>4</octave></pitch></note>
        <direction placement="below">
          <direction-type><dynamics><f/></dynamics></direction-type>
          <staff>2</staff>
        </direction>
        <direction placement="above">
          <direction-type><words>Allegro</words></direction-type>
        </direction>
        <direction placement="below">
          <direction-type><dynamics><other-dynamics>dolce</other-dynamics></dynamics></direction-type>
          <staff>1</staff>
        </direction>
        <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration></note>
        <direction placement="below">
          <direction-type><dynamics><ff/></dynamics></direction-type>
          <staff>1</staff>
        </direction>
      </measure>
    </part></score-partwise>"""
    root = sanitize_dynamics(ET.fromstring(xml))
    m1 = root.find("./part/measure[@number='1']")
    dyns = m1.findall(".//dynamics")
    # Remaining: staff 1 beat 1 <mp/>, staff 2 beat 1 <f/> (replaces <other-dynamics>molto</other-dynamics>), staff 1 beat 2 <ff/>
    assert len(dyns) == 3
    assert [ch.tag for ch in dyns[0]] == ["mp"]
    assert [ch.tag for ch in dyns[1]] == ["f"]
    assert [ch.tag for ch in dyns[2]] == ["ff"]
    assert root.find(".//other-dynamics") is None

    # Idempotent
    assert len(sanitize_dynamics(root).findall(".//dynamics")) == 3

    # Preserves single valid <other-dynamics> alone on a beat, and removes empty directions cleanly
    xml2 = """<score-partwise><part id="P1"><measure number="1">
      <direction><direction-type/><direction-type><dynamics><other-dynamics>subito</other-dynamics></dynamics></direction-type></direction>
      <direction><direction-type><dynamics><other-dynamics/></dynamics></direction-type></direction>
      <direction><direction-type/></direction>
    </measure></part></score-partwise>"""
    r2 = sanitize_dynamics(ET.fromstring(xml2))
    assert [el.findtext(".//other-dynamics") for el in r2.findall(".//measure/direction")] == ["subito"]


def test_sync_part_transpose_and_multi_page_merge_dedup():
    from pdf2musescore.fullscore.instruments import InstrumentPlaybackProfile

    assert sync_part_transpose(None, InstrumentPlaybackProfile("brass.euphonium", -1, -2, -1, 2, 58)) is False
    empty_part = ET.Element("part", id="P1")
    assert sync_part_transpose(empty_part, InstrumentPlaybackProfile("brass.euphonium", -1, -2, -1, 2, 58)) is False

    # Creates <attributes> after <print> when missing and inserts <transpose> before <directive>
    xml = """<score-partwise>
      <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><clef><sign>G</sign><line>2</line></clef><directive>Solo</directive></attributes>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration></note>
        </measure>
      </part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    apply_instrument_override(root, "BARITONE")
    m1_attrs = root.find("./part/measure[@number='1']/attributes")
    tags = [ch.tag for ch in m1_attrs]
    assert tags.index("transpose") < tags.index("directive")
    assert (
        m1_attrs.findtext("transpose/diatonic"),
        m1_attrs.findtext("transpose/chromatic"),
        m1_attrs.findtext("transpose/octave-change"),
    ) == ("-1", "-2", "-1")

    # Switching back to concert instrument removes <transpose>
    apply_instrument_override(root, "Piano")
    assert root.find(".//transpose") is None

    # Measure without <attributes> still gets <attributes><transpose> after <print>
    no_attr_part = ET.fromstring("<part id='P1'><measure number='1'><print/><note/></measure></part>")
    assert sync_part_transpose(no_attr_part, InstrumentPlaybackProfile("brass.euphonium", -1, -2, -1, 2, 58)) is True
    assert [c.tag for c in no_attr_part.find("measure")] == ["print", "attributes", "note"]

    # Multi-page merge strips duplicate <transpose> from page 2 measure 1
    p1 = ET.fromstring(xml)
    p2 = ET.fromstring(xml)
    apply_instrument_override(p1, "BARITONE")
    apply_instrument_override(p2, "BARITONE")
    merged = merge_scores([p1, p2], title="Baritone Part")
    assert len(merged.findall(".//transpose")) == 1
    assert merged.find("./part/measure[@number='1']/attributes/transpose") is not None
    assert merged.find("./part/measure[@number='2']/attributes/transpose") is None

    # Percussion normalization cleans multiple <attributes> inside Measure 1 (e.g. homr split attributes/clef)
    perc_multi_attr = ET.fromstring(
        "<score-partwise><part-list><score-part id='P1'><part-name>Percussion 1</part-name></score-part></part-list>"
        "<part id='P1'><measure number='1'>"
        "<attributes><divisions>4</divisions><key><fifths>-2</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        "<attributes><clef number='1'><sign>F</sign><line>4</line></clef></attributes>"
        "<note><pitch><step>E</step><octave>3</octave></pitch><duration>16</duration></note>"
        "</measure></part></score-partwise>"
    )
    apply_instrument_override(perc_multi_attr, "Percussion 1")
    m1_p = perc_multi_attr.find("./part/measure[@number='1']")
    assert [(c.findtext("sign"), c.findtext("line")) for c in m1_p.findall(".//clef")] == [("percussion", "2")]
    assert [k.findtext("fifths") for k in m1_p.findall(".//key")] == ["0"]
    assert m1_p.findtext("./note/unpitched/display-step") == "C"
    assert m1_p.findtext("./note/unpitched/display-octave") == "5"


def test_merge_files_sort_files_false_preserves_explicit_order(tmp_path):
    def pitched_score(step: str) -> ET.Element:
        s = score(1)
        note = s.find(".//note")
        pitch = ET.SubElement(note, "pitch")
        ET.SubElement(pitch, "step").text = step
        ET.SubElement(pitch, "octave").text = "4"
        return s

    z_first = write_mxl(pitched_score("C"), tmp_path / "z_first.mxl")
    a_second = write_mxl(pitched_score("G"), tmp_path / "a_second.mxl")

    sorted_out = merge_files([z_first, a_second], tmp_path / "sorted.musicxml")
    assert [el.text for el in ET.parse(sorted_out).findall(".//note/pitch/step")] == ["G", "C"]

    ordered_out = merge_files([z_first, a_second], tmp_path / "ordered.musicxml", sort_files=False)
    assert [el.text for el in ET.parse(ordered_out).findall(".//note/pitch/step")] == ["C", "G"]


def test_set_score_part_instrument_section_strings_vs_solo():
    sp_sec = ET.fromstring('<score-part id="P1"><part-name>Part 1</part-name></score-part>')
    prof_sec, is_perc_sec = set_score_part_instrument(sp_sec, "Violin I", section_strings=True)
    assert is_perc_sec is False
    assert prof_sec.sound_id == "strings.group"
    assert prof_sec.midi_program == 49
    assert sp_sec.findtext("part-name") == "Violin I"
    assert sp_sec.findtext("part-abbreviation") == "Vln. I"
    si = sp_sec.find("score-instrument")
    assert [c.tag for c in si] == ["instrument-name", "instrument-sound", "ensemble"]
    assert si.findtext("instrument-name") == "Violins"
    assert si.findtext("instrument-sound") == "strings.group"
    assert sp_sec.findtext("./midi-instrument/midi-program") == "49"

    # Solo override stays strings.violin GM 41 without <ensemble/>
    prof_solo, _ = set_score_part_instrument(sp_sec, "Solo Violin", section_strings=True)
    assert prof_solo.sound_id == "strings.violin"
    assert prof_solo.midi_program == 41
    assert si.find("ensemble") is None
    assert sp_sec.findtext("./midi-instrument/midi-program") == "41"

    # Default section_strings=False stays Solo
    sp_def = ET.fromstring('<score-part id="P2"><part-name>Part 2</part-name></score-part>')
    prof_def, _ = set_score_part_instrument(sp_def, "Violin I")
    assert prof_def.sound_id == "strings.violin"
    assert prof_def.midi_program == 41
    assert sp_def.find("./score-instrument/ensemble") is None


def test_strip_layout_breaks_preserves_section_starts():
    xml = """<score-partwise><part id="P1">
      <measure number="1"><print new-system="yes"/></measure>
      <measure number="2"><print new-system="yes"/></measure>
      <measure number="3"><print new-page="yes" page-number="2"/></measure>
      <measure number="4"><note/></measure>
    </part></score-partwise>"""
    root = strip_layout_breaks(ET.fromstring(xml), preserve_measure_indices={2, 3})
    ms = root.findall("./part/measure")
    # Index 0 stripped, index 1 stripped, index 2 converted from new-page to new-system, index 3 gets new-system inserted
    assert ms[0].find("print") is None
    assert ms[1].find("print") is None
    assert ms[2].find("print").attrib == {"page-number": "2", "new-system": "yes"}
    assert ms[3].find("print").attrib == {"new-system": "yes"}


def test_merge_scores_multi_piece_preserves_breaks_and_suppresses_rehearsal_dup():
    from pdf2musescore.sections import apply_section_heading

    p1 = ET.fromstring("""<score-partwise version="4.0">
      <work><work-title>1. PIECE ONE</work-title></work>
      <part-list><score-part id="P1"><part-name>Baritone</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1"><attributes><divisions>4</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
          <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>16</duration></note>
          <barline location="right"><bar-style>light-heavy</bar-style></barline>
        </measure>
        <measure number="2"><print new-system="yes"/>
          <note><pitch><step>F</step><octave>4</octave></pitch><duration>16</duration></note>
          <barline location="right"><bar-style>light-heavy</bar-style></barline>
        </measure>
      </part>
    </score-partwise>""")
    apply_section_heading(p1, "2. PIECE TWO", measure_index=1)

    p2 = ET.fromstring("""<score-partwise version="4.0">
      <work><work-title>40</work-title></work>
      <part-list><score-part id="P1"><part-name>Baritone</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1">
          <direction placement="above"><direction-type><rehearsal enclosure="square">40</rehearsal></direction-type></direction>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration></note>
        </measure>
        <measure number="2"><print new-system="yes"/>
          <note><pitch><step>D</step><octave>4</octave></pitch><duration>16</duration></note>
        </measure>
      </part>
    </score-partwise>""")
    apply_section_heading(p2, "3. PIECE THREE", measure_index=1)

    p3 = ET.fromstring("""<score-partwise version="4.0">
      <work><work-title>4. PIECE FOUR</work-title></work>
      <part-list><score-part id="P1"><part-name>Baritone</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1"><note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration></note></measure>
      </part>
    </score-partwise>""")

    merged = merge_scores([p1, p2, p3], title="Chorales", options=ConversionOptions(keep_line_breaks=False))
    ms = merged.findall("./part/measure")
    assert len(ms) == 5

    words_by_m = [[w.text for w in m.findall("./direction/direction-type/words")] for m in ms]
    assert words_by_m == [
        ["1. PIECE ONE"],
        ["2. PIECE TWO"],
        [],  # "40" suppressed because it matches sys0 <rehearsal>40</rehearsal>
        ["3. PIECE THREE"],
        ["4. PIECE FOUR"],
    ]
    # System breaks preserved ONLY on section starts (M2, M4, M5), NOT on continuation page M3
    breaks = [i + 1 for i, m in enumerate(ms) if m.find("./print[@new-system='yes']") is not None]
    assert breaks == [2, 4, 5]
    # Courtesy accidental reset at section boundary M2: F4 after F#4 in M1 does NOT emit cautionary natural
    assert ms[1].find("./note/accidental[@cautionary='yes']") is None


# --- Tuplet sanitizing (#51) -------------------------------------------------
# divisions=12: plain eighth=6, triplet eighth=4, triplet 16th=2, triplet quarter=8.

_TM = "<time-modification><actual-notes>{a}</actual-notes><normal-notes>{n}</normal-notes>{extra}</time-modification>"


def _tn(dur, *, chord=False, voice=1, staff=1, ratio=(3, 2), typ=None, dots=0, grace=False, tm_extra=""):
    parts = ["<note>"]
    if grace:
        parts.append("<grace/>")
    if chord:
        parts.append("<chord/>")
    parts.append("<pitch><step>C</step><octave>4</octave></pitch>")
    if not grace:
        parts.append(f"<duration>{dur}</duration>")
    parts.append(f"<voice>{voice}</voice>")
    if typ:
        parts.append(f"<type>{typ}</type>")
    parts.append("<dot/>" * dots)
    if ratio:
        parts.append(_TM.format(a=ratio[0], n=ratio[1], extra=tm_extra))
    parts.append(f"<staff>{staff}</staff></note>")
    return "".join(parts)


def _plain(dur, **kw):
    return _tn(dur, ratio=None, **kw)


def _score(*measures, beats=4, beat_type=4, divisions=12):
    body = []
    for i, m in enumerate(measures, start=1):
        attrs = (
            f"<attributes><divisions>{divisions}</divisions><time><beats>{beats}</beats>"
            f"<beat-type>{beat_type}</beat-type></time></attributes>"
            if i == 1
            else ""
        )
        body.append(f'<measure number="{i}">{attrs}{m}</measure>')
    return ET.fromstring(f'<score-partwise><part id="P1">{"".join(body)}</part></score-partwise>')


def _tuplet_marks(root):
    out = []
    for i, n in enumerate(root.iter("note")):
        for t in n.iter("tuplet"):
            out.append((i, t.get("type")))
    return out


def _assert_measures_fill_time(root, beats=4, beat_type=4, divisions=12):
    slot = divisions * beats * 4 // beat_type
    for m in root.iter("measure"):
        sums = {}
        for n in m.findall("note"):
            if n.find("chord") is not None or n.find("grace") is not None:
                continue
            k = (n.findtext("voice"), n.findtext("staff"))
            sums[k] = sums.get(k, 0) + int(n.findtext("duration"))
        for k, total in sums.items():
            assert total == slot, f"measure {m.get('number')} voice/staff {k}: {total} != {slot}"


def test_sanitize_triplet_with_chords_marks_main_notes_only():
    m = (
        _tn(4) + _tn(4, chord=True) + _tn(4) + _tn(4, chord=True, ratio=None) + _tn(4)
        + _tn(4) + _tn(4) + _tn(4)
        + _plain(24)
    )
    root = sanitize_score(_score(m))
    assert _tuplet_marks(root) == [(0, "start"), (4, "stop"), (5, "start"), (7, "stop")]
    notes = list(root.iter("note"))
    assert all(n.find("time-modification") is not None for n in notes[:8])  # chord sibling synced
    assert not any(n.find("chord") is not None and n.find(".//tuplet") is not None for n in notes)
    _assert_measures_fill_time(root)


def test_sanitize_quarter_plus_eighth_and_separate_voice_staff():
    m = _tn(8, typ="quarter") + _tn(4, typ="eighth") + _plain(36)
    m += "<backup><duration>48</duration></backup>"
    m += _tn(8, voice=2, staff=2, typ="quarter") + _tn(4, voice=2, staff=2, typ="eighth") + _plain(36, voice=2, staff=2)
    root = sanitize_score(_score(m))
    assert _tuplet_marks(root) == [(0, "start"), (1, "stop"), (3, "start"), (4, "stop")]
    _assert_measures_fill_time(root)


def test_sanitize_interleaved_voices_with_backup():
    m = _tn(4) + _tn(4) + "<backup><duration>8</duration></backup>" + _tn(4, voice=2) + _tn(4, voice=2) + _tn(4, voice=2)
    m += "<forward><duration>4</duration><voice>2</voice></forward>"
    root = sanitize_score(_score(m))
    # Voice 1 holds only two triplet eighths (orphaned); voice 2 holds a complete triplet.
    assert _tuplet_marks(root) == [(2, "start"), (4, "stop")]
    notes = list(root.iter("note"))
    assert [n.findtext("duration") for n in notes[:2]] == ["6", "6"]


@pytest.mark.parametrize(
    "durs,types,dots",
    [
        ([6, 2, 4], ["eighth", "16th", "eighth"], [1, 0, 0]),
        ([4, 2, 2, 4], ["eighth", "16th", "16th", "eighth"], [0, 0, 0, 0]),
        ([4, 4, 2, 2], ["eighth", "eighth", "16th", "16th"], [0, 0, 0, 0]),
        ([8, 4], ["quarter", "eighth"], [0, 0]),
    ],
)
def test_sanitize_subdivided_triplet_stays_one_group(durs, types, dots):
    m = "".join(_tn(d, typ=t, dots=k) for d, t, k in zip(durs, types, dots)) + _plain(48 - sum(durs))
    root = sanitize_score(_score(m))
    assert _tuplet_marks(root) == [(0, "start"), (len(durs) - 1, "stop")]
    _assert_measures_fill_time(root)


def test_sanitize_other_ratios_and_ratio_change_splits_runs():
    # 5:4 quintuplet sixteenths with divisions=20 (plain 16th=5, quintuplet 16th=4).
    m = "".join(_tn(4, ratio=(5, 4), typ="16th") for _ in range(5)) + _plain(60)
    root = sanitize_score(_score(m, divisions=20))
    assert _tuplet_marks(root) == [(0, "start"), (4, "stop")]
    _assert_measures_fill_time(root, divisions=20)

    # 3:2 triplet immediately followed by a 2:3 duplet in 6/8 (divisions=12: duplet eighth = 9).
    m2 = _tn(4) + _tn(4) + _tn(4) + _tn(9, ratio=(2, 3)) + _tn(9, ratio=(2, 3)) + _plain(6)
    root2 = sanitize_score(_score(m2, beats=6, beat_type=8))
    assert _tuplet_marks(root2) == [(0, "start"), (2, "stop"), (3, "start"), (4, "stop")]
    _assert_measures_fill_time(root2, beats=6, beat_type=8)


def test_sanitize_normal_type_is_honored():
    extra = "<normal-type>eighth</normal-type>"
    m = _tn(8, typ="quarter", tm_extra=extra) + _tn(4, typ="eighth", tm_extra=extra) + _plain(36)
    root = sanitize_score(_score(m))
    assert _tuplet_marks(root) == [(0, "start"), (1, "stop")]


def test_sanitize_grace_inside_tuplet_does_not_split_it():
    m = _tn(4) + _tn(0, grace=True, ratio=None) + _tn(4) + _tn(0, grace=True) + _tn(4) + _plain(36)
    root = sanitize_score(_score(m))
    assert _tuplet_marks(root) == [(0, "start"), (4, "stop")]
    notes = list(root.iter("note"))
    assert notes[3].find("time-modification") is None
    _assert_measures_fill_time(root)


def test_sanitize_forward_ends_run():
    m = _tn(4) + _tn(4) + "<forward><duration>4</duration><voice>1</voice></forward>" + _tn(4) + _plain(36)
    root = sanitize_score(_score(m))
    assert _tuplet_marks(root) == []
    assert [n.findtext("duration") for n in list(root.iter("note"))[:3]] == ["6", "6", "6"]


def test_sanitize_incomplete_chorded_tuplet_restores_chord_durations():
    m = _tn(4) + _tn(4, chord=True) + _plain(42)
    root = sanitize_score(_score(m))
    notes = list(root.iter("note"))
    assert _tuplet_marks(root) == []
    assert [n.findtext("duration") for n in notes[:2]] == ["6", "6"]
    assert all(n.find("time-modification") is None for n in notes)


def test_sanitize_invalid_time_modification_removed():
    m = _tn(6, ratio=(0, 2)) + _tn(6, ratio=(1, 1)) + _plain(36)
    root = sanitize_score(_score(m))
    assert all(n.find("time-modification") is None for n in root.iter("note"))
    assert _tuplet_marks(root) == []
    _assert_measures_fill_time(root)


@pytest.mark.parametrize(
    "spec,groups",
    [
        # adjacent dotted-rhythm triplets stay beat-sized
        ([(6, "eighth", 1), (2, "16th", 0), (4, "eighth", 0)] * 2, [(0, 2), (3, 5)]),
        ([(4, "eighth", 0)] * 3 + [(6, "eighth", 1), (2, "16th", 0), (4, "eighth", 0)], [(0, 2), (3, 5)]),
        # eighth triplet then quarter+eighth triplet; two quarter+eighth triplets
        ([(4, "eighth", 0)] * 3 + [(8, "quarter", 0), (4, "eighth", 0)], [(0, 2), (3, 4)]),
        ([(8, "quarter", 0), (4, "eighth", 0)] * 2, [(0, 1), (2, 3)]),
        # genuine two-beat quarter triplet; two half-beat 16th triplets
        ([(8, "quarter", 0)] * 3, [(0, 2)]),
        ([(2, "16th", 0)] * 6, [(0, 2), (3, 5)]),
    ],
)
def test_sanitize_adjacent_triplets_split_by_beat(spec, groups):
    m = "".join(_tn(d, typ=t, dots=k) for d, t, k in spec) + _plain(48 - sum(d for d, _, _ in spec))
    root = sanitize_score(_score(m))
    expected = [x for a, b in groups for x in ((a, "start"), (b, "stop"))]
    assert _tuplet_marks(root) == expected
    _assert_measures_fill_time(root)


def test_sanitize_partial_dotted_triplet_never_marks_single_note():
    m = _tn(6, typ="eighth", dots=1) + _tn(2, typ="16th") + _plain(36)
    root = sanitize_score(_score(m))
    assert _tuplet_marks(root) == []
    notes = list(root.iter("note"))
    assert all(n.find("time-modification") is None for n in notes)
    assert [n.findtext("duration") for n in notes[:2]] == ["9", "3"]


def test_sanitize_chord_after_backup_is_not_attached_to_previous_voice():
    m = _plain(48) + "<backup><duration>48</duration></backup>"
    m += _tn(4, voice=2, chord=True) + _tn(4, voice=2) + _tn(4, voice=2) + _plain(36, voice=2)
    root = sanitize_score(_score(m))
    # The stray chord note after <backup> starts its own event instead of joining voice 1's note.
    assert _tuplet_marks(root) == [(1, "start"), (3, "stop")]


def test_sanitize_strips_stray_time_mod_on_chord_of_plain_note():
    m = _plain(12) + _tn(12, chord=True) + _plain(36)
    root = sanitize_score(_score(m))
    assert all(n.find("time-modification") is None for n in root.iter("note"))
    assert list(root.iter("note"))[1].findtext("duration") == "12"


# --- Orphan grace-note sanitizing (#59) --------------------------------------


def _grace(step="G", octave=4, *, voice=1, staff=1, slur=None, tie=None):
    parts = [f"<note><grace/><pitch><step>{step}</step><octave>{octave}</octave></pitch>"]
    if tie:
        parts.append(f'<tie type="{tie}"/>')
    parts.append(f"<voice>{voice}</voice><type>eighth</type>")
    notations = []
    if slur:
        notations.append(f'<slur type="{slur}" number="1"/>')
    if tie:
        notations.append(f'<tied type="{tie}"/>')
    if notations:
        parts.append(f"<notations>{''.join(notations)}</notations>")
    parts.append(f"<staff>{staff}</staff></note>")
    return "".join(parts)


def _pitched(step="C", octave=4, dur=24, *, voice=1, staff=1, slur=None, tie=None):
    parts = [f"<note><pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>{dur}</duration>"]
    if tie:
        parts.append(f'<tie type="{tie}"/>')
    parts.append(f"<voice>{voice}</voice><type>half</type>")
    notations = []
    if slur:
        notations.append(f'<slur type="{slur}" number="1"/>')
    if tie:
        notations.append(f'<tied type="{tie}"/>')
    if notations:
        parts.append(f"<notations>{''.join(notations)}</notations>")
    parts.append(f"<staff>{staff}</staff></note>")
    return "".join(parts)


def test_sanitize_orphan_grace_only_measure_inserts_rest_and_preserves_valid_graces():
    # divisions=8, 3/4 time -> whole measure duration = 8 * 3 * 4 / 4 = 24
    m1 = _grace("D", 5, slur="start") + _pitched("C", 5, 24, slur="stop")
    m2 = _grace("E", 5, slur="start") + _grace("F", 5, slur="stop")
    m3 = _pitched("C", 5, 24) + _grace("B", 4, slur="start") + _grace("C", 5, slur="stop")
    root = sanitize_score(_score(m1, m2, m3, beats=3, beat_type=4, divisions=8))
    measures = root.findall("./part/measure")

    # M1 pre-grace + slur preserved untouched
    m1_notes = measures[0].findall("note")
    assert len(m1_notes) == 2
    assert m1_notes[0].find("grace") is not None
    assert m1_notes[0].find("./notations/slur").get("type") == "start"
    assert m1_notes[1].find("./notations/slur").get("type") == "stop"

    # M2 orphan graces removed, dangling slurs gone, whole-measure rest inserted with dur=24
    m2_notes = measures[1].findall("note")
    assert len(m2_notes) == 1
    assert m2_notes[0].find("grace") is None
    assert m2_notes[0].find("rest").get("measure") == "yes"
    assert m2_notes[0].findtext("duration") == "24"
    assert m2_notes[0].findtext("voice") == "1"
    assert m2_notes[0].findtext("staff") == "1"
    assert measures[1].find(".//slur") is None

    # M3 post-grace (Nachschlag) preserved untouched
    m3_notes = measures[2].findall("note")
    assert len(m3_notes) == 3
    assert m3_notes[1].find("grace") is not None
    assert m3_notes[2].find("grace") is not None


def test_sanitize_orphan_grace_before_existing_rest_does_not_duplicate_rest():
    m = _grace("A", 4, slur="start") + "<note><rest/><duration>48</duration><voice>1</voice><staff>1</staff></note>"
    root = sanitize_score(_score(m))
    notes = root.findall("./part/measure/note")
    assert len(notes) == 1
    assert notes[0].find("grace") is None
    rest = notes[0].find("rest")
    assert rest is not None and rest.get("measure") is None
    assert notes[0].findtext("duration") == "48"
    assert root.find(".//slur") is None


def test_sanitize_orphan_grace_strips_partner_ties_and_keeps_valid_ties():
    # Voice 1: M1 pitched C4 ties into M2 orphan grace C4; M3 orphan grace F4 ties into M4 pitched F4.
    # Voice 2: M1 pitched G3 has a valid tie into M2 pitched G3 (must remain untouched).
    m1 = (
        _pitched("C", 4, 48, voice=1, tie="start")
        + "<backup><duration>48</duration></backup>"
        + _pitched("G", 3, 48, voice=2, tie="start")
    )
    m2 = (
        _grace("C", 4, voice=1, tie="stop")
        + "<backup><duration>48</duration></backup>"
        + _pitched("G", 3, 48, voice=2, tie="stop")
    )
    m3 = _grace("F", 4, voice=1, tie="start")
    m4 = _pitched("F", 4, 48, voice=1, tie="stop")

    root = sanitize_score(_score(m1, m2, m3, m4))
    measures = root.findall("./part/measure")

    # M1 voice 1 C4 had its dangling start tie stripped
    m1_v1 = [n for n in measures[0].findall("note") if n.findtext("voice") == "1"][0]
    assert m1_v1.find("tie") is None
    assert m1_v1.find("./notations/tied") is None

    # M4 voice 1 F4 had its dangling stop tie stripped
    m4_v1 = measures[3].findall("note")[0]
    assert m4_v1.find("tie") is None
    assert m4_v1.find("./notations/tied") is None

    # M1->M2 voice 2 valid G3 tie remained completely intact
    m1_v2 = [n for n in measures[0].findall("note") if n.findtext("voice") == "2"][0]
    m2_v2 = [n for n in measures[1].findall("note") if n.findtext("voice") == "2"][0]
    assert m1_v2.find("tie").get("type") == "start"
    assert m1_v2.find("./notations/tied").get("type") == "start"
    assert m2_v2.find("tie").get("type") == "stop"
    assert m2_v2.find("./notations/tied").get("type") == "stop"


def test_sanitize_orphan_grace_grand_staff_inserts_backup_and_rest_before_barline():
    m1 = (
        _pitched("C", 5, 48, voice=1, staff=1)
        + _grace("E", 3, voice=5, staff=2)
        + '<barline location="right"><bar-style>light-heavy</bar-style></barline>'
    )
    root = sanitize_score(_score(m1))
    measure = root.find("./part/measure")
    children = list(measure)

    # Orphan grace on staff 2 is gone; staff 1 pitched note remains
    notes = measure.findall("note")
    assert len(notes) == 2
    assert all(n.find("grace") is None for n in notes)

    # Right barline remains the final element, preceded by <backup> and <rest measure="yes"/> on staff 2
    assert children[-1].tag == "barline"
    assert children[-1].get("location") == "right"
    assert children[-3].tag == "backup"
    assert children[-3].findtext("duration") == "48"
    rest_note = children[-2]
    assert rest_note.tag == "note"
    assert rest_note.find("rest").get("measure") == "yes"
    assert rest_note.findtext("duration") == "48"
    assert rest_note.findtext("voice") == "5"
    assert rest_note.findtext("staff") == "2"


def test_sanitize_empty_measure_without_orphan_grace_is_untouched():
    m1 = _pitched("C", 4, 48)
    m2 = '<barline location="right"><bar-style>light-light</bar-style></barline>'
    root = sanitize_orphan_grace_notes(_score(m1, m2))
    m2_el = root.findall("./part/measure")[1]
    assert [ch.tag for ch in m2_el] == ["barline"]
    assert m2_el.find("note") is None
    assert m2_el.find(".//rest") is None


def test_sanitize_score_fills_non_volta_empty_barline_measure_without_collapsing():
    m1 = _pitched("C", 4, 48)
    m2 = '<barline location="right"><bar-style>light-light</bar-style></barline>'
    root = sanitize_score(_score(m1, m2))
    measures = root.findall("./part/measure")
    assert len(measures) == 2
    m2_el = measures[1]
    assert [ch.tag for ch in m2_el] == ["note", "barline"]
    rest_note = m2_el.find("note")
    assert rest_note is not None
    assert rest_note.find("rest").get("measure") == "yes"
    assert rest_note.findtext("duration") == "48"
    assert rest_note.findtext("voice") == "1"
    assert rest_note.findtext("staff") == "1"
    assert m2_el.findtext("./barline/bar-style") == "light-light"


def test_apply_clef_override_clears_mid_score_cue_clefs_and_preserves_staff2():
    from pdf2musescore.musicxml import apply_clef_override

    xml = """<score-partwise version="4.0">
      <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1">
          <attributes>
            <divisions>4</divisions>
            <staves>2</staves>
            <clef number="1"><sign>G</sign><line>2</line></clef>
            <clef number="2"><sign>F</sign><line>4</line></clef>
          </attributes>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><staff>1</staff></note>
        </measure>
        <measure number="2">
          <attributes><clef><sign>C</sign><line>3</line></clef></attributes>
          <note><pitch><step>D</step><octave>4</octave></pitch><duration>16</duration><staff>1</staff></note>
        </measure>
        <measure number="3">
          <attributes>
            <key><fifths>1</fifths></key>
            <clef number="1"><sign>C</sign><line>4</line></clef>
            <clef number="2"><sign>F</sign><line>4</line></clef>
          </attributes>
          <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><staff>1</staff></note>
        </measure>
        <measure number="4">
          <attributes><clef number="1"><sign>F</sign><line>4</line></clef></attributes>
          <note><pitch><step>F</step><octave>4</octave></pitch><duration>16</duration><staff>1</staff></note>
        </measure>
      </part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    apply_clef_override(root, "alto")

    measures = root.findall("./part/measure")
    # Measure 1 keeps ONE primary clef set to alto (C/3) and preserves staff 2 bass clef (F/4)
    m1_clefs = measures[0].findall("./attributes/clef")
    assert [(c.get("number"), c.findtext("sign"), c.findtext("line")) for c in m1_clefs] == [
        ("1", "C", "3"),
        ("2", "F", "4"),
    ]
    # Measure 2 & Measure 4 mid-score primary cue clefs removed and empty <attributes> pruned
    assert measures[1].findall("attributes") == []
    assert measures[3].findall("attributes") == []
    # Measure 3 primary C4 cue clef removed while <key> and <clef number="2"> remain intact
    m3_attrs = measures[2].findall("attributes")
    assert len(m3_attrs) == 1
    assert m3_attrs[0].findtext("./key/fifths") == "1"
    m3_clefs = m3_attrs[0].findall("clef")
    assert [(c.get("number"), c.findtext("sign"), c.findtext("line")) for c in m3_clefs] == [
        ("2", "F", "4"),
    ]


def test_sanitize_orphan_grace_grand_staff_cursor_cases():
    # (a) Staff 1 has only orphan grace and Staff 2 has pitched notes before any backup:
    # cursor is +48 after Staff 2's pitched note -> <backup>48</backup> inserted before Staff 1 rest.
    m_staff1_orphan = (
        _grace("C", 5, voice=1, staff=1)
        + _pitched("C", 3, 48, voice=5, staff=2)
        + '<barline location="right"><bar-style>light-heavy</bar-style></barline>'
    )
    root_a = sanitize_score(_score(m_staff1_orphan))
    ch_a = list(root_a.find("./part/measure"))
    # children: attributes, staff2 pitched note, backup(48), staff1 whole-measure rest, barline
    assert ch_a[-3].tag == "backup"
    assert ch_a[-3].findtext("duration") == "48"
    assert ch_a[-2].tag == "note"
    assert ch_a[-2].find("rest").get("measure") == "yes"
    assert ch_a[-2].findtext("staff") == "1"
    assert ch_a[-2].findtext("voice") == "1"
    assert ch_a[-1].tag == "barline"

    # (b) Staff 1 has pitched notes + pre-existing <backup>48</backup> + Staff 2 orphan grace only:
    # cursor is 48 - 48 == 0 -> NO duplicate <backup> emitted before Staff 2 rest.
    m_staff2_with_backup = (
        _pitched("C", 5, 48, voice=1, staff=1)
        + "<backup><duration>48</duration></backup>"
        + _grace("E", 3, voice=5, staff=2)
        + '<barline location="right"><bar-style>light-heavy</bar-style></barline>'
    )
    root_b = sanitize_score(_score(m_staff2_with_backup))
    measure_b = root_b.find("./part/measure")
    assert len(measure_b.findall("backup")) == 1
    ch_b = list(measure_b)
    assert ch_b[-3].tag == "backup"
    assert ch_b[-2].tag == "note"
    assert ch_b[-2].find("rest").get("measure") == "yes"
    assert ch_b[-2].findtext("staff") == "2"
    assert ch_b[-2].findtext("voice") == "5"
    assert ch_b[-1].tag == "barline"


def test_apply_clef_override_prunes_emptied_m1_attributes_and_inserts_before_transpose():
    from pdf2musescore.musicxml import apply_clef_override

    # (a) Emptied second <attributes> in Measure 1 is pruned when duplicate primary clef is removed
    xml_dup_m1 = """<score-partwise version="4.0">
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><clef><sign>G</sign><line>2</line></clef></attributes>
          <attributes><clef number="1"><sign>F</sign><line>4</line></clef></attributes>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration></note>
        </measure>
      </part>
    </score-partwise>"""
    r_dup = apply_clef_override(ET.fromstring(xml_dup_m1), "bass")
    m1_attrs = r_dup.findall("./part/measure/attributes")
    assert len(m1_attrs) == 1
    assert m1_attrs[0].findtext("./clef/sign") == "F"
    assert m1_attrs[0].findtext("./clef/line") == "4"

    # (b) Newly created <clef> in Measure 1 is inserted before <transpose>
    xml_no_clef = """<score-partwise version="4.0">
      <part id="P1">
        <measure number="1">
          <attributes>
            <divisions>4</divisions>
            <transpose><chromatic>-2</chromatic></transpose>
          </attributes>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration></note>
        </measure>
      </part>
    </score-partwise>"""
    r_tr = apply_clef_override(ET.fromstring(xml_no_clef), "treble")
    attr_tags = [ch.tag for ch in r_tr.find("./part/measure/attributes")]
    assert attr_tags == ["divisions", "clef", "transpose"]
    assert r_tr.findtext("./part/measure/attributes/clef/sign") == "G"
    assert r_tr.findtext("./part/measure/attributes/clef/line") == "2"


def test_instrument_abbreviation_collapses_double_periods():
    sp_auto = ET.fromstring('<score-part id="P1"><part-name>Part 1</part-name></score-part>')
    set_score_part_instrument(sp_auto, "VIOLINE.")
    assert sp_auto.findtext("part-abbreviation") == "Vln."
    assert ".." not in (sp_auto.findtext("part-abbreviation") or "")

    sp_explicit = ET.fromstring('<score-part id="P1"><part-name>Part 1</part-name></score-part>')
    set_score_part_instrument(sp_explicit, "VIOLINE.", abbreviation="Vln..")
    assert sp_explicit.findtext("part-abbreviation") == "Vln."
    assert ".." not in (sp_explicit.findtext("part-abbreviation") or "")

    root = score(n_measures=1, parts=1)
    apply_instrument_override(root, "VIOLINE.")
    part_abbr = root.findtext("./part-list/score-part/part-abbreviation")
    assert part_abbr == "Vln."
    assert ".." not in (part_abbr or "")


# --- Issue #68: volta collapse, complete measures, multi-part reconciliation & meter consensus ---


def _build_score_from_parts(parts_xml: list[str]) -> ET.Element:
    part_ids = [ET.fromstring(p).get("id", f"P{i + 1}") for i, p in enumerate(parts_xml)]
    pl = "".join(f'<score-part id="{pid}"><part-name>Part {pid}</part-name></score-part>' for pid in part_ids)
    return ET.fromstring(f'<score-partwise version="4.0"><part-list>{pl}</part-list>{"".join(parts_xml)}</score-partwise>')


def _m_with_note(
    num: int,
    dur: int = 16,
    *,
    divisions: int | None = None,
    time: tuple[str, str] | None = None,
    staves: int | None = None,
    part_symbol: str | None = None,
    clefs: list[tuple[str | None, str, str]] | None = None,
    staff: int = 1,
    voice: int = 1,
    step: str = "C",
    barline_xml: str = "",
) -> str:
    attrs_parts: list[str] = []
    if divisions is not None:
        attrs_parts.append(f"<divisions>{divisions}</divisions>")
    if time is not None:
        attrs_parts.append(f"<time><beats>{time[0]}</beats><beat-type>{time[1]}</beat-type></time>")
    if staves is not None:
        attrs_parts.append(f"<staves>{staves}</staves>")
    if part_symbol is not None:
        attrs_parts.append(f"<part-symbol>{part_symbol}</part-symbol>")
    if clefs:
        for c_num, sign, line in clefs:
            num_attr = f' number="{c_num}"' if c_num is not None else ""
            attrs_parts.append(f"<clef{num_attr}><sign>{sign}</sign><line>{line}</line></clef>")
    attrs_xml = f"<attributes>{''.join(attrs_parts)}</attributes>" if attrs_parts else ""
    note_xml = (
        f"<note><pitch><step>{step}</step><octave>4</octave></pitch>"
        f"<duration>{dur}</duration><voice>{voice}</voice><staff>{staff}</staff></note>"
    )
    return f'<measure number="{num}">{attrs_xml}{note_xml}{barline_xml}</measure>'


def test_collapse_empty_volta_stop_page_003_three_part_fixture(caplog):
    import copy

    def _volta_part(pid: str, with_ghost: bool) -> str:
        ms = [
            _m_with_note(
                1,
                divisions=4,
                time=("4", "4"),
                barline_xml='<barline location="right"><repeat direction="backward"/></barline>' if with_ghost else "",
            )
        ]
        if with_ghost:
            ms.append('<measure number="2"><barline location="right"><ending type="stop" number="1"/></barline></measure>')
        start_num = 3 if with_ghost else 2
        for k in range(7):
            ms.append(_m_with_note(start_num + k))
        return f'<part id="{pid}">{"".join(ms)}</part>'

    root = _build_score_from_parts([
        _volta_part("P1", with_ghost=True),
        _volta_part("P2", with_ghost=False),
        _volta_part("P3", with_ghost=True),
    ])
    sanitized_copy = copy.deepcopy(root)

    with caplog.at_level("WARNING"):
        collapse_empty_volta_stop_measures(root)

    for pid in ("P1", "P2", "P3"):
        ms = root.findall(f"./part[@id='{pid}']/measure")
        assert len(ms) == 8
        assert [m.get("number") for m in ms] == [str(i) for i in range(1, 9)]

    for pid in ("P1", "P3"):
        bl = root.find(f"./part[@id='{pid}']/measure[@number='1']/barline[@location='right']")
        assert bl is not None
        assert [ch.tag for ch in bl] == ["ending", "repeat"]
        assert bl.find("ending").attrib == {"type": "stop", "number": "1"}
        assert bl.find("repeat").attrib == {"direction": "backward"}

    assert root.find("./part[@id='P2']/measure[@number='1']/barline") is None
    assert "Collapsed spurious empty volta-stop measure 2 in part P1 into measure 1" in caplog.text
    assert "Collapsed spurious empty volta-stop measure 2 in part P3 into measure 1" in caplog.text

    # Full sanitize_score pipeline also collapses + keeps all parts at 8 complete measures
    sanitize_score(sanitized_copy)
    assert [len(p.findall("measure")) for p in sanitized_copy.findall("part")] == [8, 8, 8]
    p1_bl = sanitized_copy.find("./part[@id='P1']/measure[@number='1']/barline[@location='right']")
    assert [ch.tag for ch in p1_bl] == ["ending", "repeat"]


def test_collapse_empty_volta_stop_barstyle_creation_dedup_and_discontinue():
    # M1: only left barline (no right barline) -> M2 empty with separate bar-style + ending type="discontinue"
    # M3 (becomes M2): already has ending type="stop" -> M4 empty with bar-style + duplicate ending stop
    # M5 (becomes M3): already has bar-style light-light -> M6 empty with bar-style light-heavy + ending stop
    xml = """<score-partwise version="4.0">
      <part-list><score-part id="P1"/></part-list>
      <part id="P1">
        <measure number="1">
          <barline location="left"><bar-style>heavy-light</bar-style></barline>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration></note>
        </measure>
        <measure number="2">
          <barline><bar-style>light-heavy</bar-style></barline>
          <barline><ending type=" discontinue " number="2"/></barline>
        </measure>
        <measure number="3">
          <note><pitch><step>D</step><octave>4</octave></pitch><duration>16</duration></note>
          <barline location="right"><ending type="stop" number="1"/></barline>
        </measure>
        <measure number="4">
          <barline location="right"><bar-style>heavy</bar-style><ending type="stop" number="1"/></barline>
        </measure>
        <measure number="5">
          <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration></note>
          <barline location="right"><bar-style>light-light</bar-style></barline>
        </measure>
        <measure number="6">
          <barline location="right"><bar-style>light-heavy</bar-style><ending type="stop" number="2"/></barline>
        </measure>
      </part>
    </score-partwise>"""
    root = collapse_empty_volta_stop_measures(ET.fromstring(xml))
    ms = root.findall("./part/measure")
    assert [m.get("number") for m in ms] == ["1", "2", "3"]

    m1_right = ms[0].find("./barline[@location='right']")
    assert m1_right is not None
    assert [ch.tag for ch in m1_right] == ["bar-style", "ending"]
    assert m1_right.findtext("bar-style") == "light-heavy"
    assert m1_right.find("ending").get("number") == "2"

    m2_right = ms[1].find("./barline[@location='right']")
    assert [ch.tag for ch in m2_right] == ["bar-style", "ending"]
    assert m2_right.findtext("bar-style") == "heavy"
    assert len(m2_right.findall("ending")) == 1

    m3_right = ms[2].find("./barline[@location='right']")
    assert [ch.tag for ch in m3_right] == ["bar-style", "ending"]
    assert m3_right.findtext("bar-style") == "light-light"
    assert m3_right.find("ending").get("number") == "2"

    # Single-measure part and partless root edge cases
    single_root = ET.fromstring('<score-partwise><part id="P1"><measure number="1"><barline><ending type="stop"/></barline></measure></part></score-partwise>')
    assert len(collapse_empty_volta_stop_measures(single_root).findall("./part/measure")) == 1

    partless = ET.fromstring(
        '<score-partwise><measure number="1"><note/></measure>'
        '<measure number="2"><barline><ending type="stop" number="1"/></barline></measure></score-partwise>'
    )
    assert len(collapse_empty_volta_stop_measures(partless).findall("measure")) == 1
    assert partless.find("./measure/barline/ending").get("type") == "stop"


def test_collapse_empty_volta_stop_negative_guards():
    xml = """<score-partwise version="4.0">
      <part-list><score-part id="P1"/></part-list>
      <part id="P1">
        <measure number="1"><barline location="right"><ending type="stop" number="1"/></barline></measure>
        <measure number="2"/>
        <measure number="3"><barline location="right"><bar-style>light-light</bar-style><ending type="continue" number="1"/></barline></measure>
        <measure number="4"><barline location="right"><ending type="stop" number="1"/></barline><barline location="right"><ending type="start" number="2"/></barline></measure>
        <measure number="5"><barline location="right"><ending type="stop" number="1"/><repeat direction="backward"/></barline></measure>
        <measure number="6"><note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration></note><barline location="right"><ending type="stop" number="1"/></barline></measure>
        <measure number="7"><direction><direction-type><words>Fine</words></direction-type></direction><barline location="right"><ending type="stop" number="1"/></barline></measure>
        <measure number="8"><attributes><divisions>4</divisions></attributes><barline location="right"><ending type="stop" number="1"/></barline></measure>
      </part>
    </score-partwise>"""
    root = collapse_empty_volta_stop_measures(ET.fromstring(xml))
    ms = root.findall("./part/measure")
    assert len(ms) == 8
    assert [m.get("number") for m in ms] == [str(i) for i in range(1, 9)]
    # Measure 3 (only light-light) was NOT collapsed; ensure_complete_measures fills it instead
    ensure_complete_measures(root)
    assert ms[2].find("./note/rest").get("measure") == "yes"


def test_insert_whole_measure_rest_barlines_cursors_and_voice_collisions():
    from pdf2musescore.musicxml import _insert_whole_measure_rest

    # (a) Bare <barline> without location treated as trailing right barline; <barline location="left"> skipped
    m_bare = ET.fromstring(
        '<measure number="1"><barline location="left"><bar-style>heavy-light</bar-style></barline>'
        '<barline><bar-style>light-heavy</bar-style></barline></measure>'
    )
    _insert_whole_measure_rest(m_bare, 16, staff_id="1")
    assert [ch.tag for ch in m_bare] == ["barline", "note", "barline"]
    assert m_bare[0].get("location") == "left"
    assert m_bare[1].find("rest").get("measure") == "yes"

    # (b) Positive cursor involving <forward> emits <backup>; voice collision guard checks both <note> and <forward>
    m_fwd_pos = ET.fromstring(
        '<measure number="2">'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>5</voice><staff>1</staff></note>'
        '<forward><duration>8</duration><voice>6</voice><staff>1</staff></forward>'
        '<forward><duration>4</duration><staff>2</staff></forward>'
        '<barline><bar-style>light-light</bar-style></barline>'
        '</measure>'
    )
    rest_s2 = _insert_whole_measure_rest(m_fwd_pos, 16, staff_id="2")
    assert [ch.tag for ch in m_fwd_pos] == ["note", "forward", "forward", "backup", "note", "barline"]
    assert m_fwd_pos[3].findtext("duration") == "20"
    assert rest_s2.findtext("voice") == "7"
    assert rest_s2.findtext("staff") == "2"

    # (c) Negative cursor inserts <forward> before rest; explicit voice_id respected
    m_neg = ET.fromstring(
        '<measure number="3">'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff></note>'
        '<backup><duration>24</duration></backup>'
        '</measure>'
    )
    rest_explicit = _insert_whole_measure_rest(m_neg, 16, staff_id="2", voice_id="9")
    assert [ch.tag for ch in m_neg] == ["note", "backup", "forward", "note"]
    assert m_neg[2].findtext("duration") == "16"
    assert rest_explicit.findtext("voice") == "9"


def test_make_whole_rest_measure_multi_staff_and_attributes():
    from pdf2musescore.musicxml import _make_whole_rest_measure

    m = _make_whole_rest_measure("3", 12, staves=2, divisions=4, time_sig=("3", "4"))
    assert m.get("number") == "3"
    assert [ch.tag for ch in m] == ["attributes", "note", "backup", "note"]
    assert [ch.tag for ch in m.find("attributes")] == ["divisions", "time"]
    assert m.findtext("./attributes/divisions") == "4"
    assert (m.findtext("./attributes/time/beats"), m.findtext("./attributes/time/beat-type")) == ("3", "4")
    notes = m.findall("note")
    assert [(n.findtext("staff"), n.findtext("voice"), n.findtext("duration")) for n in notes] == [
        ("1", "1", "12"),
        ("2", "5", "12"),
    ]
    assert m.findtext("./backup/duration") == "12"

    m_plain = _make_whole_rest_measure("4", 16)
    assert [ch.tag for ch in m_plain] == ["note"]
    assert m_plain.findtext("./note/duration") == "16"

    m_div_only = _make_whole_rest_measure("1", 16, divisions=4)
    assert [ch.tag for ch in m_div_only.find("attributes")] == ["divisions"]
    assert m_div_only.findtext("./attributes/divisions") == "4"


def test_ensure_complete_measures_partial_staves_and_forward_coverage():
    xml = """<score-partwise version="4.0">
      <part-list><score-part id="P1"/></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><staff>1</staff></note>
        </measure>
        <measure number="2">
          <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><staff>2</staff></note>
        </measure>
        <measure number="3">
          <note><pitch><step>D</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><staff>1</staff></note>
          <forward><duration>16</duration><staff>2</staff></forward>
        </measure>
        <measure number="4"/>
      </part>
    </score-partwise>"""
    root = ensure_complete_measures(ET.fromstring(xml))
    ms = root.findall("./part/measure")

    # M1: staff 2 rest inserted after <backup>16</backup>
    assert [ch.tag for ch in ms[0]] == ["attributes", "note", "backup", "note"]
    assert ms[0].findall("note")[1].find("rest").get("measure") == "yes"
    assert (ms[0].findall("note")[1].findtext("staff"), ms[0].findall("note")[1].findtext("duration")) == ("2", "16")

    # M2: staff 1 rest inserted after <backup>16</backup>
    assert [ch.tag for ch in ms[1]] == ["note", "backup", "note"]
    assert ms[1].findall("note")[1].find("rest").get("measure") == "yes"
    assert (ms[1].findall("note")[1].findtext("staff"), ms[1].findall("note")[1].findtext("voice")) == ("1", "1")

    # M3: <forward> with <staff>2</staff> counts as staff 2 coverage -> no extra rest inserted
    assert len(ms[2].findall("note")) == 1

    # M4: empty measure gets both staff 1 and staff 2 whole-measure rests
    assert [ch.tag for ch in ms[3]] == ["note", "backup", "note"]
    assert [(n.findtext("staff"), n.findtext("duration")) for n in ms[3].findall("note")] == [("1", "16"), ("2", "16")]


def test_ensure_complete_measures_hoists_mid_score_staves_and_clefs():
    # Case 1: M1 starts with <print/> and has NO <attributes>; M2 introduces <staves>2</staves>, <part-symbol>, <clef number="2">
    xml_print_no_attrs = """<score-partwise version="4.0">
      <part-list><score-part id="P1"/></part-list>
      <part id="P1">
        <measure number="1">
          <print new-system="yes"/>
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><staff>1</staff></note>
        </measure>
        <measure number="2">
          <attributes><divisions>4</divisions><staves>2</staves><part-symbol>brace</part-symbol>
            <clef number="2"><sign>F</sign><line>4</line></clef>
          </attributes>
          <note><pitch><step>D</step><octave>5</octave></pitch><duration>16</duration><staff>1</staff></note>
          <backup><duration>16</duration></backup>
          <note><pitch><step>F</step><octave>3</octave></pitch><duration>16</duration><staff>2</staff></note>
        </measure>
        <measure number="3">
          <attributes><staves>2</staves><part-symbol>brace</part-symbol></attributes>
          <note><pitch><step>E</step><octave>5</octave></pitch><duration>16</duration><staff>1</staff></note>
          <backup><duration>16</duration></backup>
          <note><pitch><step>G</step><octave>3</octave></pitch><duration>16</duration><staff>2</staff></note>
        </measure>
      </part>
    </score-partwise>"""
    r1 = ensure_complete_measures(ET.fromstring(xml_print_no_attrs))
    ms1 = r1.findall("./part/measure")
    assert [ch.tag for ch in ms1[0]][:2] == ["print", "attributes"]
    m1_attr = ms1[0].find("attributes")
    assert [ch.tag for ch in m1_attr] == ["staves", "part-symbol", "clef", "clef"]
    assert m1_attr.findtext("staves") == "2"
    assert m1_attr.findtext("part-symbol") == "brace"
    assert [(c.get("number"), c.findtext("sign"), c.findtext("line")) for c in m1_attr.findall("clef")] == [
        ("1", "G", "2"),
        ("2", "F", "4"),
    ]
    assert ms1[0].findall("note")[1].find("rest").get("measure") == "yes"
    assert ms1[0].findall("note")[1].findtext("staff") == "2"
    # M2 stripped <staves> and <part-symbol> while keeping <divisions> and <clef number="2">
    assert [ch.tag for ch in ms1[1].find("attributes")] == ["divisions", "clef"]
    # M3 had only <staves> and <part-symbol>, so emptied <attributes> was pruned completely
    assert ms1[2].find("attributes") is None

    # Case 2: Duplicate <staves> + emptied second <attributes> in M1, unnumbered <clef>, and default F/4 fallback for staff 2
    xml_fallback = """<score-partwise version="4.0">
      <part-list><score-part id="P1"/></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><staves>1</staves><clef><sign>G</sign><line>2</line></clef></attributes>
          <attributes><staves>1</staves></attributes>
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><staff>1</staff></note>
        </measure>
        <measure number="2">
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><staff>1</staff></note>
          <backup><duration>16</duration></backup>
          <note><pitch><step>G</step><octave>3</octave></pitch><duration>16</duration><staff>2</staff></note>
        </measure>
      </part>
    </score-partwise>"""
    r2 = ensure_complete_measures(ET.fromstring(xml_fallback))
    m1_attrs_2 = r2.findall("./part/measure[@number='1']/attributes")
    assert len(m1_attrs_2) == 1
    assert m1_attrs_2[0].findtext("staves") == "2"
    assert [(c.get("number"), c.findtext("sign"), c.findtext("line")) for c in m1_attrs_2[0].findall("clef")] == [
        (None, "G", "2"),
        ("2", "F", "4"),
    ]

    # Case 3: M1 already has part-symbol and both clefs; partless root & empty-measure part & clef number="3"
    xml_existing = """<score-partwise version="4.0">
      <part-list><score-part id="P1"/><score-part id="P2"/></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><staves>2</staves><part-symbol>brace</part-symbol>
            <clef number="1"><sign>G</sign><line>2</line></clef>
            <clef number="2"><sign>F</sign><line>4</line></clef>
          </attributes>
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><staff>1</staff></note>
        </measure>
        <measure number="2">
          <attributes><clef number="3"><sign>F</sign><line>4</line></clef><part-symbol>bracket</part-symbol></attributes>
          <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><staff>1</staff></note>
        </measure>
      </part>
      <part id="P2"/>
    </score-partwise>"""
    r3 = ensure_complete_measures(ET.fromstring(xml_existing))
    assert r3.findtext("./part[@id='P1']/measure[@number='1']/attributes/staves") == "3"
    assert r3.findtext("./part[@id='P1']/measure[@number='1']/attributes/part-symbol") == "brace"
    assert len(r3.findall("./part[@id='P1']/measure[@number='1']/note")) == 3

    partless = ET.fromstring('<score-partwise><measure number="1"/></score-partwise>')
    ensure_complete_measures(partless)
    assert partless.find("./measure/note/rest").get("measure") == "yes"


def test_ensure_complete_measures_non_4_4_and_divisions_changes():
    xml = """<score-partwise version="4.0">
      <part-list><score-part id="P1"/></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
        </measure>
        <measure number="2">
          <attributes><divisions>8</divisions><time><beats>6</beats><beat-type>8</beat-type></time></attributes>
        </measure>
        <measure number="3">
          <attributes><divisions>0</divisions><time><beats>0</beats><beat-type>0</beat-type></time></attributes>
        </measure>
      </part>
    </score-partwise>"""
    root = ensure_complete_measures(ET.fromstring(xml))
    durs = [m.findtext("./note/duration") for m in root.findall("./part/measure")]
    assert durs == ["12", "24", "24"]


def test_reconcile_part_measure_counts_unequal_parts_and_time_transitions(caplog):
    p1 = (
        '<part id="P1">'
        + _m_with_note(1, dur=16, divisions=4, time=("4", "4"))
        + _m_with_note(2, dur=16)
        + _m_with_note(3, dur=12, time=("3", "4"))
        + _m_with_note(4, dur=12)
        + "</part>"
    )
    p2 = (
        '<part id="P2">'
        + _m_with_note(1, dur=8, divisions=2, time=("4", "4"), staves=2)
        + "</part>"
    )
    p3 = (
        '<part id="P3">'
        + _m_with_note(1, dur=12, divisions=3, time=("4", "4"))
        + _m_with_note(2, dur=12)
        + "</part>"
    )
    root = _build_score_from_parts([p1, p2, p3])
    with caplog.at_level("WARNING"):
        reconcile_part_measure_counts(root)

    p2_ms = root.findall("./part[@id='P2']/measure")
    p3_ms = root.findall("./part[@id='P3']/measure")
    assert [m.get("number") for m in p2_ms] == ["1", "2", "3", "4"]
    assert [m.get("number") for m in p3_ms] == ["1", "2", "3", "4"]

    # P2 padded with div=2, 2 staves: M2 (4/4 -> dur=8, no <time>), M3 (3/4 -> dur=6, <time>3/4</time>), M4 (dur=6, no <time>)
    assert p2_ms[1].find("./attributes/time") is None
    assert [(n.findtext("staff"), n.findtext("duration")) for n in p2_ms[1].findall("note")] == [("1", "8"), ("2", "8")]
    assert p2_ms[1].findtext("./backup/duration") == "8"

    assert (p2_ms[2].findtext("./attributes/time/beats"), p2_ms[2].findtext("./attributes/time/beat-type")) == ("3", "4")
    assert [(n.findtext("staff"), n.findtext("duration")) for n in p2_ms[2].findall("note")] == [("1", "6"), ("2", "6")]
    assert p2_ms[2].findtext("./backup/duration") == "6"

    assert p2_ms[3].find("./attributes/time") is None
    assert [(n.findtext("staff"), n.findtext("duration")) for n in p2_ms[3].findall("note")] == [("1", "6"), ("2", "6")]

    # P3 padded with div=3, 1 staff: M3 has <time>3/4</time> and dur=9; M4 has dur=9
    assert (p3_ms[2].findtext("./attributes/time/beats"), p3_ms[2].findtext("./attributes/time/beat-type")) == ("3", "4")
    assert p3_ms[2].findtext("./note/duration") == "9"
    assert p3_ms[3].findtext("./note/duration") == "9"
    assert "Part P2 has 1 measure(s), expected 4" in caplog.text
    assert "Part P3 has 2 measure(s), expected 4" in caplog.text


def test_reconcile_part_measure_counts_zero_measure_part_and_noops(caplog):
    p1 = '<part id="P1">' + _m_with_note(1, dur=12, divisions=4, time=("3", "4")) + _m_with_note(2, dur=12) + "</part>"
    p2 = '<part id="P2"/>'
    root = _build_score_from_parts([p1, p2])
    with caplog.at_level("WARNING"):
        reconcile_part_measure_counts(root)

    p2_ms = root.findall("./part[@id='P2']/measure")
    assert len(p2_ms) == 2
    assert p2_ms[0].findtext("./attributes/divisions") == "1"
    assert (p2_ms[0].findtext("./attributes/time/beats"), p2_ms[0].findtext("./attributes/time/beat-type")) == ("3", "4")
    assert p2_ms[0].findtext("./note/duration") == "3"
    assert p2_ms[1].find("./attributes") is None
    assert p2_ms[1].findtext("./note/duration") == "3"
    assert "Part P2 has 0 measure(s), expected 2" in caplog.text

    # Equal parts and single part are no-ops
    caplog.clear()
    with caplog.at_level("WARNING"):
        reconcile_part_measure_counts(root)
        reconcile_part_measure_counts(score(2, parts=1))
    assert caplog.text == ""


def test_sanitize_score_idempotent_with_volta_padding_and_incomplete_bars():
    import copy

    p1 = (
        '<part id="P1">'
        + _m_with_note(1, dur=16, divisions=4, time=("4", "4"), barline_xml='<barline location="right"><repeat direction="backward"/></barline>')
        + '<measure number="2"><barline location="right"><ending type="stop" number="1"/></barline></measure>'
        + _m_with_note(3, dur=16, staves=2)
        + "</part>"
    )
    p2 = (
        '<part id="P2">'
        + _m_with_note(1, dur=16, divisions=4, time=("4", "4"))
        + "</part>"
    )
    root = _build_score_from_parts([p1, p2])
    first = sanitize_score(root)
    second = sanitize_score(copy.deepcopy(first))
    assert ET.tostring(first) == ET.tostring(second)
    assert [len(p.findall("measure")) for p in first.findall("part")] == [2, 2]
    assert first.findtext("./part[@id='P1']/measure[@number='1']/attributes/staves") == "2"


def test_merge_scores_unequal_parts_in_middle_section_stays_bar_aligned(caplog):
    s1 = _build_score_from_parts([
        '<part id="P1">' + _m_with_note(1, dur=16, divisions=4, time=("4", "4")) + _m_with_note(2, dur=16) + "</part>",
        '<part id="P2">' + _m_with_note(1, dur=16, divisions=4, time=("4", "4")) + _m_with_note(2, dur=16) + "</part>",
    ])
    s2 = _build_score_from_parts([
        '<part id="P1">' + _m_with_note(1, dur=16, divisions=4, time=("4", "4")) + _m_with_note(2, dur=16) + _m_with_note(3, dur=16) + "</part>",
        '<part id="P2">' + _m_with_note(1, dur=16, divisions=4, time=("4", "4")) + "</part>",
    ])
    s3 = _build_score_from_parts([
        '<part id="P1">' + _m_with_note(1, dur=16, divisions=4, time=("4", "4"), step="G") + _m_with_note(2, dur=16) + "</part>",
        '<part id="P2">' + _m_with_note(1, dur=16, divisions=4, time=("4", "4"), step="E") + _m_with_note(2, dur=16) + "</part>",
    ])

    with caplog.at_level("WARNING"):
        merged = merge_scores([s1, s2, s3])

    p1_ms = merged.findall("./part[@id='P1']/measure")
    p2_ms = merged.findall("./part[@id='P2']/measure")
    assert len(p1_ms) == len(p2_ms) == 7
    assert "Section 2" in caplog.text and "padded 2 whole-rest measure(s)" in caplog.text
    # Section 2 M2-M3 on P2 were padded at measures 4 and 5; Section 3 starts at M6 for both parts
    assert p2_ms[3].find("./note/rest").get("measure") == "yes"
    assert p2_ms[4].find("./note/rest").get("measure") == "yes"
    assert p1_ms[5].findtext("./note/pitch/step") == "G"
    assert p2_ms[5].findtext("./note/pitch/step") == "E"


def test_merge_scores_section_with_fewer_parts_pads_missing_part_with_own_div_and_time(caplog):
    s1 = _build_score_from_parts([
        '<part id="P1">' + _m_with_note(1, dur=16, divisions=4, time=("4", "4")) + _m_with_note(2, dur=16) + "</part>",
        (
            '<part id="P2">'
            + _m_with_note(1, dur=8, divisions=2, time=("4", "4"), staves=2, clefs=[("1", "G", "2"), ("2", "F", "4")])
            + _m_with_note(2, dur=8)
            + "</part>"
        ),
    ])
    # Section 2 drops P2 completely and changes meter to 3/4 with P1 div=8
    s2 = _build_score_from_parts([
        '<part id="P1">' + _m_with_note(1, dur=24, divisions=8, time=("3", "4")) + _m_with_note(2, dur=24) + "</part>",
    ])
    s3 = _build_score_from_parts([
        '<part id="P1">' + _m_with_note(1, dur=24, divisions=8, time=("3", "4"), step="A") + "</part>",
        '<part id="P2">' + _m_with_note(1, dur=6, divisions=2, time=("3", "4"), step="B") + "</part>",
    ])

    with caplog.at_level("WARNING"):
        merged = merge_scores([s1, s2, s3])

    p1_ms = merged.findall("./part[@id='P1']/measure")
    p2_ms = merged.findall("./part[@id='P2']/measure")
    assert len(p1_ms) == len(p2_ms) == 5
    assert "has 1 part(s), expected 2" in caplog.text
    assert "part P2 had 0/2 measure(s) — padded 2 whole-rest measure(s)" in caplog.text

    # P2 padded M3 & M4 use P2's own div=2, both staves (dur=6 for 3/4), and inherit 3/4 transition at M3
    assert (p2_ms[2].findtext("./attributes/time/beats"), p2_ms[2].findtext("./attributes/time/beat-type")) == ("3", "4")
    assert [(n.findtext("staff"), n.findtext("duration")) for n in p2_ms[2].findall("note")] == [("1", "6"), ("2", "6")]
    assert p2_ms[2].findtext("./backup/duration") == "6"
    assert p2_ms[3].find("./attributes/time") is None
    assert [(n.findtext("staff"), n.findtext("duration")) for n in p2_ms[3].findall("note")] == [("1", "6"), ("2", "6")]
    # Section 3 lands at M5 aligned
    assert p1_ms[4].findtext("./note/pitch/step") == "A"
    assert p2_ms[4].findtext("./note/pitch/step") == "B"


def test_merge_scores_cross_section_staff_increase_normalized():
    s1 = _build_score_from_parts([
        '<part id="P1">' + _m_with_note(1, dur=16, divisions=4, time=("4", "4"), clefs=[(None, "G", "2")]) + _m_with_note(2, dur=16) + "</part>",
    ])
    s2 = _build_score_from_parts([
        (
            '<part id="P1">'
            + _m_with_note(1, dur=16, divisions=4, time=("4", "4"), staves=2, part_symbol="brace", clefs=[("1", "G", "2"), ("2", "F", "4")])
            + _m_with_note(2, dur=16)
            + "</part>"
        ),
    ])
    merged = merge_scores([s1, s2])
    ms = merged.findall("./part/measure")
    assert len(ms) == 4
    assert ms[0].findtext("./attributes/staves") == "2"
    assert ms[0].findtext("./attributes/part-symbol") == "brace"
    assert [(c.get("number"), c.findtext("sign")) for c in ms[0].findall("./attributes/clef")] == [(None, "G"), ("2", "F")]
    assert ms[2].find("./attributes/staves") is None
    assert ms[2].find("./attributes/part-symbol") is None
    # Section 1 bars now have staff 2 rest-filled
    assert [(n.findtext("staff"), n.findtext("duration")) for n in ms[0].findall("note")] == [("1", "16"), ("2", "16")]
    assert [(n.findtext("staff"), n.findtext("duration")) for n in ms[1].findall("note")] == [("1", "16"), ("2", "16")]


def test_measure_voice1_quarters_and_all_voice_quarters_edge_cases():
    from fractions import Fraction
    from pdf2musescore.musicxml import (
        _measure_all_voice_quarters,
        _measure_voice1_quarters,
        _quarter_duration_to_time_sig,
    )

    # voice 5 appears before voice 1 in XML -> still measures voice 1!
    m_v5_first = ET.fromstring(
        '<measure number="1">'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><staff>2</staff></note>'
        '<backup><duration>16</duration></backup>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice><staff>1</staff></note>'
        '</measure>'
    )
    assert _measure_voice1_quarters(m_v5_first, 4) == (Fraction(3), False)

    # Only grace/chord notes -> (None, False); zero-duration principal note -> (None, False)
    m_grace_only = ET.fromstring('<measure number="1"><note><grace/><pitch><step>C</step><octave>4</octave></pitch></note></measure>')
    assert _measure_voice1_quarters(m_grace_only, 4) == (None, False)
    m_zero_dur = ET.fromstring('<measure number="1"><note><pitch><step>C</step><octave>4</octave></pitch><duration>0</duration><voice>1</voice></note></measure>')
    assert _measure_voice1_quarters(m_zero_dur, 4) == (None, False)

    # _measure_all_voice_quarters skips chord/grace/non-digit duration
    m_multi = ET.fromstring(
        '<measure number="1">'
        '<note><grace/><pitch><step>D</step><octave>5</octave></pitch></note>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>14</duration><voice>1</voice><staff>1</staff></note>'
        '<note><chord/><pitch><step>E</step><octave>5</octave></pitch><duration>14</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>A</step><octave>4</octave></pitch><duration>bad</duration><voice>2</voice><staff>1</staff></note>'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>6</voice><staff>2</staff></note>'
        '</measure>'
    )
    assert _measure_all_voice_quarters(m_multi, 4) == [Fraction(7, 2), Fraction(4)]

    # preferred_beat_type "8" and "2" branches
    assert _quarter_duration_to_time_sig(Fraction(3, 2), preferred_beat_type="8") == ("3", "8")
    assert _quarter_duration_to_time_sig(Fraction(4), preferred_beat_type="2") == ("2", "2")


def test_reconcile_standard_time_signatures_page_001_p2_pickup_and_multi_voice():
    # page_001 P2 pattern: 1-quarter pickup in 4/4 (M1), 1 full 4/4 bar (M2),
    # M3..M5 have RH voice 1 = 7/8 (14 ticks) while LH voice 6 = 4/4 (16 ticks)
    def _grand_bar(num: int, rh_dur: int, lh_dur: int, *, time_sig: tuple[str, str] | None = None, divs: int | None = None) -> str:
        attrs = []
        if divs is not None:
            attrs.append(f"<divisions>{divs}</divisions>")
        if time_sig is not None:
            attrs.append(f"<time><beats>{time_sig[0]}</beats><beat-type>{time_sig[1]}</beat-type></time>")
        a_xml = f"<attributes>{''.join(attrs)}</attributes>" if attrs else ""
        return (
            f'<measure number="{num}">{a_xml}'
            f'<note><pitch><step>E</step><octave>5</octave></pitch><duration>{rh_dur}</duration><voice>1</voice><staff>1</staff></note>'
            f'<backup><duration>{rh_dur}</duration></backup>'
            f'<note><pitch><step>C</step><octave>3</octave></pitch><duration>{lh_dur}</duration><voice>6</voice><staff>2</staff></note>'
            '</measure>'
        )

    p2_xml = (
        '<score-partwise version="4.0"><part-list><score-part id="P2"/></part-list><part id="P2">'
        + _grand_bar(1, 4, 4, divs=4, time_sig=("4", "4"))
        + _grand_bar(2, 16, 16)
        + _grand_bar(3, 14, 16)
        + _grand_bar(4, 14, 16)
        + _grand_bar(5, 14, 16)
        + "</part></score-partwise>"
    )
    root = ET.fromstring(p2_xml)
    assert reconcile_standard_time_signatures(root) == 0
    assert (root.findtext("./part/measure[@number='1']/attributes/time/beats"), root.findtext("./part/measure[@number='1']/attributes/time/beat-type")) == ("4", "4")
    assert all(m.find("./attributes/time") is None for m in root.findall("./part/measure")[1:])

    # 1-bar active_decl confirmation when M2 is followed by rest + 3/4 regime
    xml_1bar_confirm = (
        '<score-partwise version="4.0"><part-list><score-part id="P1"/></part-list><part id="P1">'
        + _m_with_note(1, dur=4, divisions=4, time=("4", "4"))  # 1-quarter pickup
        + _m_with_note(2, dur=16)  # single full 4/4 bar confirmed via active_decl_at
        + '<measure number="3"><note><rest measure="yes"/><duration>16</duration></note></measure>'
        + _m_with_note(4, dur=12)
        + _m_with_note(5, dur=12)
        + "</part></score-partwise>"
    )
    r_conf = ET.fromstring(xml_1bar_confirm)
    assert reconcile_standard_time_signatures(r_conf) == 1
    ms_c = r_conf.findall("./part/measure")
    assert [(i + 1, m.findtext("./attributes/time/beats"), m.findtext("./attributes/time/beat-type")) for i, m in enumerate(ms_c) if m.find("./attributes/time") is not None] == [
        (1, "4", "4"),
        (4, "3", "4"),
    ]


def test_reconcile_standard_time_signatures_multipart_consensus_and_noisy_bars():
    # (a) Synchronized 4/4 -> 2/4 -> 4/4 transition across both parts (initially mislabeled 4/4 throughout)
    def _part_seq(pid: str, durs: list[int], init_ts: tuple[str, str] = ("4", "4")) -> str:
        ms = []
        for idx, d in enumerate(durs, start=1):
            ms.append(_m_with_note(idx, dur=d, divisions=4 if idx == 1 else None, time=init_ts if idx == 1 else None))
        return f'<part id="{pid}">{"".join(ms)}</part>'

    root_sync = _build_score_from_parts([
        _part_seq("P1", [16, 16, 8, 8, 16, 16]),
        _part_seq("P2", [16, 16, 8, 8, 16, 16]),
    ])
    assert reconcile_standard_time_signatures(root_sync) == 2
    for pid in ("P1", "P2"):
        ms = root_sync.findall(f"./part[@id='{pid}']/measure")
        times = [(i + 1, m.findtext("./attributes/time/beats"), m.findtext("./attributes/time/beat-type")) for i, m in enumerate(ms) if m.find("./attributes/time") is not None]
        assert times == [(1, "4", "4"), (3, "2", "4"), (5, "4", "4")]

    # (b) P1 has wrong initial <time>3/4</time> and a noisy bar, while P2 has clean 4/4 -> consensus fixes P1 to 4/4
    root_noisy = _build_score_from_parts([
        _part_seq("P1", [16, 16, 14, 16], init_ts=("3", "4")),
        _part_seq("P2", [16, 16, 16, 16], init_ts=("4", "4")),
    ])
    assert reconcile_standard_time_signatures(root_noisy) == 1
    assert (root_noisy.findtext("./part[@id='P1']/measure[@number='1']/attributes/time/beats"),
            root_noisy.findtext("./part[@id='P1']/measure[@number='1']/attributes/time/beat-type")) == ("4", "4")

    # Noisy M1 (12 ticks) in P1 while declaring 4/4 + P2 clean 4/4 -> stays 4/4 via active_decl consensus
    root_noisy_m1 = _build_score_from_parts([
        _part_seq("P1", [12, 16, 14, 16], init_ts=("4", "4")),
        _part_seq("P2", [16, 16, 16, 16], init_ts=("4", "4")),
    ])
    assert reconcile_standard_time_signatures(root_noisy_m1) == 0

    # (c) All rest-only multi-part -> inferred is None -> returns 0; partless root -> 0; unequal counts -> per-part fallback
    root_rests = _build_score_from_parts([
        '<part id="P1"><measure number="1"><attributes><divisions>4</divisions></attributes><note><rest measure="yes"/><duration>16</duration></note></measure><measure number="2"><note><rest measure="yes"/><duration>16</duration></note></measure></part>',
        '<part id="P2"><measure number="1"><attributes><divisions>4</divisions></attributes><note><rest measure="yes"/><duration>16</duration></note></measure><measure number="2"><note><rest measure="yes"/><duration>16</duration></note></measure></part>',
    ])
    assert reconcile_standard_time_signatures(root_rests) == 0
    assert reconcile_standard_time_signatures(ET.Element("score-partwise")) == 0

    root_unequal = _build_score_from_parts([
        _part_seq("P1", [12, 12, 12], init_ts=("4", "4")),
        _part_seq("P2", [16], init_ts=("4", "4")),
    ])
    assert reconcile_standard_time_signatures(root_unequal) == 1
    assert root_unequal.findtext("./part[@id='P1']/measure[@number='1']/attributes/time/beats") == "3"


def test_reconcile_standard_time_signatures_multistaff_rest_and_backup_update():
    xml = """<score-partwise version="4.0">
      <part-list><score-part id="P1"/></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff></note>
          <backup><duration>8</duration></backup>
          <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff></note>
        </measure>
        <measure number="2">
          <note><pitch><step>D</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff></note>
          <backup><duration>8</duration></backup>
          <note><pitch><step>D</step><octave>3</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff></note>
        </measure>
        <measure number="3">
          <attributes><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
          <note><rest measure="yes"/><duration>16</duration><voice>1</voice><type>whole</type><dot/><staff>1</staff></note>
          <backup><duration>16</duration></backup>
          <note><rest measure="yes"/><voice>5</voice><type>whole</type><staff>2</staff></note>
        </measure>
        <measure number="4">
          <note><rest/><duration>16</duration><voice>1</voice><staff>1</staff></note>
        </measure>
        <measure number="5">
          <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff></note>
          <backup><duration>8</duration></backup>
          <note><pitch><step>E</step><octave>3</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff></note>
        </measure>
      </part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    assert reconcile_standard_time_signatures(root) == 1
    ms = root.findall("./part/measure")
    assert (ms[0].findtext("./attributes/time/beats"), ms[0].findtext("./attributes/time/beat-type")) == ("2", "4")
    # M3 had only redundant <time> inside <attributes>, so emptied <attributes> was pruned
    assert ms[2].find("attributes") is None
    rest_notes = ms[2].findall("note")
    assert [n.findtext("duration") for n in rest_notes] == ["8", "8"]
    # Newly inserted <duration> on staff-2 rest must follow <rest/> immediately (XSD order)
    assert [ch.tag for ch in rest_notes[1]] == ["rest", "duration", "voice", "staff"]
    assert all(n.find("type") is None and n.find("dot") is None for n in rest_notes)
    assert ms[2].findtext("./backup/duration") == "8"
    # M4 plain <rest/> (without measure="yes") is left alone
    assert ms[3].findtext("./note/duration") == "16"


def test_reconcile_standard_time_signatures_run_merging_and_boundary_split():
    # M1-M2=4/4, M3=single unconfirmed 7/8 noise bar, M4-M5=4/4 -> valid_runs merge into continuous 4/4
    # M6=rest bar ending with repeat barline, M7=rest bar, M8-M9=3/4 -> boundary split puts 3/4 starting at M7!
    xml = (
        '<score-partwise version="4.0"><part-list><score-part id="P1"/></part-list><part id="P1">'
        + _m_with_note(1, dur=16, divisions=4, time=("3", "4"))
        + _m_with_note(2, dur=16)
        + _m_with_note(3, dur=14)
        + _m_with_note(4, dur=16)
        + _m_with_note(5, dur=16)
        + '<measure number="6"><note><rest measure="yes"/><duration>16</duration></note><barline location="right"><repeat direction="backward"/></barline></measure>'
        + '<measure number="7"><note><rest measure="yes"/><duration>16</duration></note></measure>'
        + _m_with_note(8, dur=12)
        + _m_with_note(9, dur=12)
        + "</part></score-partwise>"
    )
    root = ET.fromstring(xml)
    assert reconcile_standard_time_signatures(root) == 1
    ms = root.findall("./part/measure")
    times = [(i + 1, m.findtext("./attributes/time/beats"), m.findtext("./attributes/time/beat-type")) for i, m in enumerate(ms) if m.find("./attributes/time") is not None]
    assert times == [(1, "4", "4"), (7, "3", "4")]
    assert ms[5].findtext("./note/duration") == "16"
    assert ms[6].findtext("./note/duration") == "12"


@pytest.mark.parametrize("missing_staff", [1, 2])
def test_filler_measure_rest_does_not_confirm_wrong_declared_meter(missing_staff: int):
    """Regression (M1/M1-R): synthesized staff-1 or staff-2 whole-measure rest must not confirm a wrong declared 4/4 meter."""
    if missing_staff == 2:
        m3_note = '<note><pitch><step>E</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><staff>1</staff></note>'
    else:
        m3_note = '<note><pitch><step>E</step><octave>3</octave></pitch><duration>12</duration><voice>5</voice><staff>2</staff></note>'
    xml = f"""<score-partwise version="4.0">
      <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><staff>1</staff></note>
          <backup><duration>12</duration></backup>
          <note><pitch><step>C</step><octave>3</octave></pitch><duration>12</duration><voice>5</voice><staff>2</staff></note>
        </measure>
        <measure number="2">
          <note><pitch><step>D</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><staff>1</staff></note>
          <backup><duration>12</duration></backup>
          <note><pitch><step>D</step><octave>3</octave></pitch><duration>12</duration><voice>5</voice><staff>2</staff></note>
        </measure>
        <measure number="3">
          {m3_note}
        </measure>
        <measure number="4">
          <note><pitch><step>F</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><staff>1</staff></note>
          <backup><duration>12</duration></backup>
          <note><pitch><step>F</step><octave>3</octave></pitch><duration>12</duration><voice>5</voice><staff>2</staff></note>
        </measure>
      </part>
    </score-partwise>"""
    sanitized = sanitize_score(ET.fromstring(xml))
    merged = merge_scores([sanitized])
    ms = merged.findall("./part/measure")
    times = [
        (i + 1, m.findtext("./attributes/time/beats"), m.findtext("./attributes/time/beat-type"))
        for i, m in enumerate(ms)
        if m.find("./attributes/time") is not None
    ]
    assert times == [(1, "3", "4")]
    # Bar 3's synthesized whole-measure rest on the missing staff must be resized from 16 -> 12 and backup kept at 12
    m3_rests = [n for n in ms[2].findall("note") if n.find("rest") is not None]
    assert len(m3_rests) == 1
    assert m3_rests[0].findtext("staff") == str(missing_staff)
    assert m3_rests[0].findtext("duration") == "12"
    assert ms[2].findtext("./backup/duration") == "12"


def test_reconcile_standard_time_signatures_partial_rests_backup_and_forward_clamping():
    """Rest-only measure mixing partial rests, measure rest, backups, and oversized forward preserves exact cursors."""
    xml = """<score-partwise version="4.0">
      <part-list><score-part id="P1"/></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><staff>1</staff></note>
          <backup><duration>12</duration></backup>
          <note><pitch><step>C</step><octave>3</octave></pitch><duration>12</duration><voice>5</voice><staff>2</staff></note>
        </measure>
        <measure number="2">
          <note><pitch><step>D</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><staff>1</staff></note>
          <backup><duration>12</duration></backup>
          <note><pitch><step>D</step><octave>3</octave></pitch><duration>12</duration><voice>5</voice><staff>2</staff></note>
        </measure>
        <measure number="3">
          <note><rest/><duration>4</duration><voice>1</voice><staff>1</staff></note>
          <note><rest/><duration>4</duration><voice>1</voice><staff>1</staff></note>
          <backup><duration>8</duration></backup>
          <note><rest measure="yes"/><duration>16</duration><voice>5</voice><staff>2</staff></note>
          <backup><duration>16</duration></backup>
          <forward><duration>16</duration><voice>6</voice><staff>2</staff></forward>
          <forward><duration>4</duration><voice>6</voice><staff>2</staff></forward>
        </measure>
      </part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    assert reconcile_standard_time_signatures(root) == 1
    m3 = root.findall("./part/measure")[2]
    backups = [b.findtext("duration") for b in m3.findall("backup")]
    # First backup stays 8 (matches 4+4 partial rests); second backup resizes 16 -> 12 (matches resized measure rest)
    assert backups == ["8", "12"]
    mr = [n for n in m3.findall("note") if n.find("rest") is not None and n.find("rest").get("measure") == "yes"]
    assert [n.findtext("duration") for n in mr] == ["12"]
    # First forward clamped 16 -> 12; second excess forward clamped to 0 and removed
    forwards = [f.findtext("duration") for f in m3.findall("forward")]
    assert forwards == ["12"]


def test_reconcile_standard_time_signatures_two_part_tie_breaking():
    """2-part 1-vs-1 tie prefers previous bar's consensus meter, else deterministic part order (P1)."""
    def _part_seq(pid: str, durs: list[int], init_ts: tuple[str, str] = ("5", "4")) -> str:
        ms = [
            _m_with_note(idx, dur=d, divisions=4 if idx == 1 else None, time=init_ts if idx == 1 else None)
            for idx, d in enumerate(durs, start=1)
        ]
        return f'<part id="{pid}">{"".join(ms)}</part>'

    # (a) M1-M2 agree on 3/4; M3-M4 split P1=4/4 vs P2=3/4 -> previous-bar tie-breaker keeps 3/4!
    root_prev = _build_score_from_parts([
        _part_seq("P1", [12, 12, 16, 16]),
        _part_seq("P2", [12, 12, 12, 12]),
    ])
    assert reconcile_standard_time_signatures(root_prev) == 2
    for pid in ("P1", "P2"):
        ms = root_prev.findall(f"./part[@id='{pid}']/measure")
        times = [(i + 1, m.findtext("./attributes/time/beats"), m.findtext("./attributes/time/beat-type")) for i, m in enumerate(ms) if m.find("./attributes/time") is not None]
        assert times == [(1, "3", "4")]

    # (b) Initial split from bar 1 (no prev bar, no confirming active_decl): deterministic part order -> P1 wins
    root_init = _build_score_from_parts([
        _part_seq("P1", [12, 12, 12]),
        _part_seq("P2", [16, 16, 16]),
    ])
    assert reconcile_standard_time_signatures(root_init) == 2
    for pid in ("P1", "P2"):
        assert root_init.findtext(f"./part[@id='{pid}']/measure[@number='1']/attributes/time/beats") == "3"


def test_collapse_empty_volta_stop_preserves_pickup_number_zero():
    """Renumbering after volta-stop collapse preserves a leading number='0' pickup measure."""
    xml = """<score-partwise version="4.0">
      <part-list><score-part id="P1"/></part-list>
      <part id="P1">
        <measure number="0" implicit="yes">
          <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
          <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
        </measure>
        <measure number="1">
          <barline location="left"><ending type="start" number="1"/></barline>
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice></note>
          <barline location="right"><repeat direction="backward"/></barline>
        </measure>
        <measure number="2">
          <barline location="right"><ending type="stop" number="1"/></barline>
        </measure>
        <measure number="3">
          <note><pitch><step>D</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice></note>
        </measure>
      </part>
    </score-partwise>"""
    root = collapse_empty_volta_stop_measures(ET.fromstring(xml))
    ms = root.findall("./part/measure")
    assert [m.get("number") for m in ms] == ["0", "1", "2"]
    assert ms[0].get("implicit") == "yes"
    assert [ch.tag for ch in ms[1].find("./barline[@location='right']")] == ["ending", "repeat"]


# --- Work-title preservation vs. fallback_title (#44) ------------------------


@pytest.mark.parametrize(
    "bad_title",
    [
        "",
        "   ",
        "a",
        "I",
        "f",
        "40",
        "Allegro",
        "Andante",
        "Solo",
        "Violoncello",
        "Copyright 2020",
        "© 1998",
        "A" * 120,
        "Page 1",
        "PAGE  3 ",
        "BARITONE",
        "Baritone T.C.",
        "CHO  LR        )",
    ],
)
def test_apply_work_title_rejects_ocr_junk_and_uses_fallback(bad_title, caplog):
    from pdf2musescore.musicxml import apply_work_title

    root = score(1, wtitle=bad_title)
    with caplog.at_level("DEBUG", logger="pdf2musescore.musicxml"):
        resolved = apply_work_title(
            root,
            fallback_title="custom_stem",
            part_names_lower=("baritone",),
        )
    assert resolved == "custom_stem"
    assert root.findtext("work/work-title") == "custom_stem"
    assert root.find("movement-title") is None
    assert "Applied fallback <work-title>" in caplog.text


def test_apply_work_title_preserves_valid_promotes_movement_and_schema_order(caplog):
    from pdf2musescore.musicxml import apply_work_title

    # 1) Clean <work-title> preserved (whitespace collapsed); distinct valid <movement-title> kept
    s_both = score(1, wtitle="  SUITE   II. ", mtitle="  Prélude. ")
    with caplog.at_level("DEBUG", logger="pdf2musescore.musicxml"):
        assert apply_work_title(s_both, fallback_title="aligned") == "SUITE II."
    assert s_both.findtext("work/work-title") == "SUITE II."
    assert s_both.findtext("movement-title") == "Prélude."
    assert "Preserved detected <work-title>" in caplog.text

    # 2) Valid <work-title> + duplicate (case/whitespace) OR garbled <movement-title> strips <movement-title>
    s_dup = score(1, wtitle="SUITE II.", mtitle="suite   ii.")
    assert apply_work_title(s_dup, fallback_title="aligned") == "SUITE II."
    assert s_dup.find("movement-title") is None

    s_garbled_sub = score(1, wtitle="SUITE II.", mtitle="CHO  LR        )")
    assert apply_work_title(s_garbled_sub, fallback_title="aligned") == "SUITE II."
    assert s_garbled_sub.findtext("work/work-title") == "SUITE II."
    assert s_garbled_sub.find("movement-title") is None

    # 3) Missing/invalid <work-title> promotes clean <movement-title> in MusicXML 4.0 schema order
    s_order = ET.fromstring(
        "<score-partwise version='4.0'>"
        "<work><work-number>BWV 1008</work-number><opus href='x'/></work>"
        "<movement-title>SUITE II.</movement-title>"
        "<part-list><score-part id='P1'/></part-list>"
        "<part id='P1'><measure number='1'><note/></measure></part>"
        "</score-partwise>"
    )
    caplog.clear()
    with caplog.at_level("INFO", logger="pdf2musescore.musicxml"):
        assert apply_work_title(s_order, fallback_title="aligned") == "SUITE II."
    assert [c.tag for c in s_order.find("work")] == ["work-number", "work-title", "opus"]
    assert s_order.findtext("work/work-title") == "SUITE II."
    assert s_order.find("movement-title") is None
    assert "Promoted detected <movement-title>" in caplog.text

    # 4) Whitespace-only explicit title falls through to fallback/preservation
    s_ws = score(1, wtitle="SUITE II.")
    assert apply_work_title(s_ws, title="   ", fallback_title="aligned") == "SUITE II."
    assert s_ws.findtext("work/work-title") == "SUITE II."

    # 5) Explicit override replaces valid <work-title> and strips <movement-title>
    s_ovr = score(1, wtitle="SUITE II.", mtitle="Prélude.")
    assert apply_work_title(s_ovr, title="Custom Override", fallback_title="ignored") == "Custom Override"
    assert s_ovr.findtext("work/work-title") == "Custom Override"
    assert s_ovr.find("movement-title") is None

    # 6) Neither title nor fallback -> no-op
    s_noop = score(1, mtitle="Prelude")
    assert apply_work_title(s_noop) is None
    assert s_noop.findtext("movement-title") == "Prelude"
    assert s_noop.find("work") is None

    # 7) Accepted residual risk documented: clean composer line passes is_valid_section_title
    s_composer = score(1, wtitle="J. S. Bach")
    assert apply_work_title(s_composer, fallback_title="aligned") == "J. S. Bach"

    # 8) Garbled <movement-title> with no <work-title> falls back and removes <movement-title>
    s_bad_mt = score(1, mtitle="CHO  LR        )")
    assert apply_work_title(s_bad_mt, fallback_title="aligned") == "aligned"
    assert s_bad_mt.findtext("work/work-title") == "aligned"
    assert s_bad_mt.find("movement-title") is None


def test_merge_scores_fallback_title_and_page1_heading_deduplication(tmp_path):
    # Case C1: preserved <work-title> suppresses duplicate Page-1 bold <words> (no tempo)
    # and suppresses Page-2 repeated title + qualified running part header ("Baritone T.C.")
    p1 = score(1, wtitle="SUITE II.")
    p1.find("./part-list/score-part").append(ET.fromstring("<part-name>Baritone</part-name>"))
    p2 = score(1, wtitle="SUITE II.")
    p3 = score(1, wtitle="Baritone T.C.")
    p4 = score(1, wtitle="Allemande")
    merged = merge_scores([p1, p2, p3, p4], fallback_title="custom_stem")
    assert merged.findtext("work/work-title") == "SUITE II."
    words_by_m = [[w.text for w in m.findall("./direction/direction-type/words")] for m in merged.findall("./part/measure")]
    # Page 1 ("SUITE II."), Page 2 repeated ("SUITE II."), Page 3 ("Baritone T.C.") all suppressed; Page 4 kept
    assert words_by_m == [[], [], [], ["Allemande"]]

    # Case C1b: preserved <work-title> + distinct valid <movement-title> -> neither duplicated on M1
    s1 = score(1, wtitle="SUITE II.", mtitle="Prélude.")
    s2 = score(1, wtitle="Allemande")
    merged_sub = merge_scores([s1, s2], fallback_title="custom_stem")
    assert merged_sub.findtext("work/work-title") == "SUITE II."
    assert merged_sub.findtext("movement-title") == "Prélude."
    sub_words = [[w.text for w in m.findall("./direction/direction-type/words")] for m in merged_sub.findall("./part/measure")]
    assert sub_words == [[], ["Allemande"]]

    # Case C3 (M1): garbled <movement-title> + fallback -> fallback stem applied, <movement-title> absent, NO junk on M1
    g1 = score(1, mtitle="CHO  LR        )")
    g2 = score(1, wtitle="Allemande")
    merged_g = merge_scores([g1, g2], fallback_title="custom_stem")
    assert merged_g.findtext("work/work-title") == "custom_stem"
    assert merged_g.find("movement-title") is None
    g_words = [[w.text for w in m.findall("./direction/direction-type/words")] for m in merged_g.findall("./part/measure")]
    assert g_words == [[], ["Allemande"]]

    # Case C3 missing title -> fallback stem, NO synthetic "Page 1" on M1
    merged_empty = merge_scores([score(1), score(1, wtitle="Allemande")], fallback_title="custom_stem")
    assert merged_empty.findtext("work/work-title") == "custom_stem"
    e_words = [[w.text for w in m.findall("./direction/direction-type/words")] for m in merged_empty.findall("./part/measure")]
    assert e_words == [[], ["Allemande"]]

    # Case A (explicit title without tempo): valid Page-1 heading kept; missing/"Page 1"/garbled suppressed
    merged_exp_valid = merge_scores([score(1, wtitle="1. PIECE ONE"), score(1)], title="Chorales")
    assert merged_exp_valid.findtext("work/work-title") == "Chorales"
    assert [w.text for w in merged_exp_valid.findall("./part/measure[@number='1']/direction/direction-type/words")] == ["1. PIECE ONE"]

    merged_exp_missing = merge_scores([score(1), score(1, wtitle="Allemande")], title="My Title")
    assert merged_exp_missing.findtext("work/work-title") == "My Title"
    assert merged_exp_missing.findall("./part/measure[@number='1']/direction/direction-type/words") == []

    merged_exp_garbled = merge_scores([score(1, mtitle="CHO  LR        )"), score(1)], title="My Title")
    assert merged_exp_garbled.findall("./part/measure[@number='1']/direction/direction-type/words") == []

    # merge_files forwards fallback_title
    f1 = write_mxl(score(1, wtitle="SUITE II."), tmp_path / "p1.mxl")
    out = merge_files([f1], tmp_path / "custom_stem.musicxml", fallback_title="custom_stem")
    assert read_score(out).findtext("work/work-title") == "SUITE II."


def test_normalize_title_key_accent_folding_and_trailing_punct():
    from pdf2musescore.musicxml import _normalize_title_key

    assert _normalize_title_key("SUITE II.") == _normalize_title_key("suite  ii")
    assert _normalize_title_key("Prélude.") == _normalize_title_key("prelude")
    assert _normalize_title_key("Allemande:") == _normalize_title_key("allemande")
    assert _normalize_title_key("  Sarabande, ") == "sarabande"


@pytest.mark.parametrize(
    ("candidate", "expected_reason"),
    [
        ("B. W. XXVII.(1)", "edition-plate"),
        ("Arr. by Jay Bocook", "credit"),
        ("Andante", "tempo"),
        ("D.S. al Fine", "cue"),
        ("Violoncello", "instrument"),
        ("", "empty"),
        ("Page 2", "generic"),
        ("Baritone", "running-part"),
        ("CHO  LR        )", "garbled"),
    ],
)
def test_validate_work_title_candidate_exact_reasons(candidate, expected_reason):
    from pdf2musescore.musicxml import _validate_work_title_candidate

    valid, reason = _validate_work_title_candidate(candidate, part_names_lower=("baritone",))
    assert valid is False
    assert reason == expected_reason


def test_apply_work_title_decoupled_layout_and_credit_stripping():
    from pdf2musescore.musicxml import apply_work_title

    def _with_credits(xml_body: str = "") -> ET.Element:
        return ET.fromstring(
            "<score-partwise version='4.0'>"
            f"{xml_body}"
            "<credit page='1'><credit-type>TITLE</credit-type><credit-words>Old Title</credit-words></credit>"
            "<credit page='1'><credit-type>SubTitle</credit-type><credit-words>Old Sub</credit-words></credit>"
            "<credit page='1'><credit-type>composer</credit-type><credit-words>J. S. Bach</credit-words></credit>"
            "<credit page='1'><credit-type>rights</credit-type><credit-words>Public Domain</credit-words></credit>"
            "<credit page='1'><credit-type>lyricist</credit-type><credit-words>Anon.</credit-words></credit>"
            "<part-list><score-part id='P1'/></part-list>"
            "<part id='P1'><measure number='1'><note/></measure></part>"
            "</score-partwise>"
        )

    def _credit_types(root: ET.Element) -> list[str]:
        return [c.findtext("credit-type") or "" for c in root.findall("credit")]

    # 1) fallback_title mode: strips title/subtitle (case-insensitive), keeps non-title credits, adds no <defaults>/<credit>
    s_fb = _with_credits("<work><work-title>SUITE II.</work-title></work><movement-title>Prélude.</movement-title>")
    assert apply_work_title(s_fb, fallback_title="stem") == "SUITE II."
    assert s_fb.find("defaults") is None
    assert _credit_types(s_fb) == ["composer", "rights", "lyricist"]
    assert s_fb.findtext("work/work-title") == "SUITE II."
    assert s_fb.findtext("movement-title") == "Prélude."

    # 2) Explicit title override: drops <movement-title>, strips title/subtitle credits, preserves non-title credits, no <defaults>
    s_exp = _with_credits("<work><work-title>SUITE II.</work-title></work><movement-title>Prélude.</movement-title>")
    assert apply_work_title(s_exp, title="Override Title", fallback_title="ignored") == "Override Title"
    assert s_exp.find("defaults") is None
    assert s_exp.find("movement-title") is None
    assert s_exp.findtext("work/work-title") == "Override Title"
    assert _credit_types(s_exp) == ["composer", "rights", "lyricist"]

    # 3) Both title and fallback_title empty: strict no-op, leaves existing credits & titles untouched
    s_noop = _with_credits("<work><work-title>SUITE II.</work-title></work><movement-title>Prélude.</movement-title>")
    before = ET.tostring(s_noop, encoding="unicode")
    assert apply_work_title(s_noop, title="   ", fallback_title="") is None
    assert ET.tostring(s_noop, encoding="unicode") == before


def test_finalize_header_credits_guards_order_layout_and_idempotency():
    from pdf2musescore.musicxml import (
        _DEFAULTS_CHILD_ORDER_IDX,
        _DEFAULT_PAGE_HEIGHT_TENTHS,
        _DEFAULT_PAGE_MARGIN_TENTHS,
        _DEFAULT_PAGE_WIDTH_TENTHS,
        finalize_header_credits,
    )
    from pdf2musescore.sections import SCORE_HEADER_ORDER_IDX

    # 1) Returns False without mutation when work-title or movement-title is missing, empty, or equivalent
    for wt, mt in (
        (None, "Prélude."),
        ("   ", "Prélude."),
        ("SUITE II.", None),
        ("SUITE II.", "  "),
        ("Prélude.", "prelude"),
    ):
        r = score(1, wtitle=wt, mtitle=mt)
        r.append(ET.fromstring("<credit page='1'><credit-type>title</credit-type><credit-words>Keep</credit-words></credit>"))
        before = ET.tostring(r, encoding="unicode")
        assert finalize_header_credits(r) is False
        assert ET.tostring(r, encoding="unicode") == before

    # 2) Empty <defaults/> (with non-first child <word-font>) inserts <scaling> & <page-layout> in schema order,
    #    and emits title/subtitle <credit page="1"> in SCORE_HEADER_ORDER_IDX order
    r_empty_def = ET.fromstring(
        "<score-partwise version='4.0'>"
        "<work><work-title>SUITE II.</work-title></work>"
        "<movement-title>Prélude.</movement-title>"
        "<identification/>"
        "<defaults><word-font font-family='Edwin'/></defaults>"
        "<credit page='1'><credit-type>composer</credit-type><credit-words>J. S. Bach</credit-words></credit>"
        "<part-list><score-part id='P1'/></part-list>"
        "<part id='P1'><measure number='1'><note/></measure></part>"
        "</score-partwise>"
    )
    assert finalize_header_credits(r_empty_def) is True
    def_tags = [c.tag for c in r_empty_def.find("defaults")]
    assert def_tags == ["scaling", "page-layout", "word-font"]
    assert [_DEFAULTS_CHILD_ORDER_IDX[t] for t in def_tags] == sorted(_DEFAULTS_CHILD_ORDER_IDX[t] for t in def_tags)
    assert r_empty_def.findtext("./defaults/scaling/millimeters") == "7"
    assert r_empty_def.findtext("./defaults/scaling/tenths") == "40"
    pl = r_empty_def.find("./defaults/page-layout")
    assert [c.tag for c in pl] == ["page-height", "page-width", "page-margins"]
    assert pl.findtext("page-height") == f"{_DEFAULT_PAGE_HEIGHT_TENTHS:.2f}"
    assert pl.findtext("page-width") == f"{_DEFAULT_PAGE_WIDTH_TENTHS:.2f}"
    pm = pl.find("page-margins")
    assert pm.get("type") == "both"
    for side in ("left-margin", "right-margin", "top-margin", "bottom-margin"):
        assert pm.findtext(side) == f"{_DEFAULT_PAGE_MARGIN_TENTHS:.4f}"

    top_tags = [c.tag for c in r_empty_def]
    assert [SCORE_HEADER_ORDER_IDX[t] for t in top_tags] == sorted(SCORE_HEADER_ORDER_IDX[t] for t in top_tags)
    credits = {c.findtext("credit-type"): c for c in r_empty_def.findall("credit")}
    assert set(credits) == {"composer", "title", "subtitle"}
    for ctype, expected_text, expected_fs, expected_y in (
        ("title", "SUITE II.", "22", _DEFAULT_PAGE_HEIGHT_TENTHS - _DEFAULT_PAGE_MARGIN_TENTHS),
        ("subtitle", "Prélude.", "14", _DEFAULT_PAGE_HEIGHT_TENTHS - _DEFAULT_PAGE_MARGIN_TENTHS - 57.15),
    ):
        cr = credits[ctype]
        assert cr.get("page") == "1"
        cw = cr.find("credit-words")
        assert cw.text == expected_text
        assert cw.get("justify") == "center"
        assert cw.get("valign") == "top"
        assert cw.get("font-size") == expected_fs
        assert cw.get("default-x") == f"{_DEFAULT_PAGE_WIDTH_TENTHS / 2.0:.2f}"
        assert cw.get("default-y") == f"{expected_y:.2f}"

    # 3) Absent <defaults> creates <defaults> with <scaling> and <page-layout>; idempotent on second call
    r_no_def = score(1, wtitle="SUITE II.", mtitle="Prélude.")
    r_no_def.append(ET.fromstring("<credit page='1'><credit-type>composer</credit-type><credit-words>J. S. Bach</credit-words></credit>"))
    assert finalize_header_credits(r_no_def) is True
    assert finalize_header_credits(r_no_def) is True
    ts_credits = [c.findtext("credit-type") for c in r_no_def.findall("credit")]
    assert sorted(ts_credits) == ["composer", "subtitle", "title"]

    # 4) Reuses custom A4 <page-layout> without overwriting (odd, untyped, and missing <page-margins>)
    for pm_xml, expected_top in (
        ("<page-margins type='odd'><top-margin>100</top-margin></page-margins>", 100.0),
        ("<page-margins><top-margin>90</top-margin></page-margins>", 90.0),
        ("", _DEFAULT_PAGE_MARGIN_TENTHS),
    ):
        r_a4 = ET.fromstring(
            "<score-partwise version='4.0'>"
            "<work><work-title>SUITE II.</work-title></work>"
            "<movement-title>Prélude.</movement-title>"
            "<defaults><scaling><millimeters>6</millimeters><tenths>40</tenths></scaling>"
            f"<page-layout><page-height>1697</page-height><page-width>1200</page-width>{pm_xml}</page-layout></defaults>"
            "<part-list><score-part id='P1'/></part-list>"
            "<part id='P1'><measure number='1'><note/></measure></part>"
            "</score-partwise>"
        )
        assert finalize_header_credits(r_a4) is True
        assert r_a4.findtext("./defaults/scaling/millimeters") == "6"
        assert r_a4.findtext("./defaults/page-layout/page-width") == "1200"
        assert r_a4.findtext("./defaults/page-layout/page-height") == "1697"
        by_type = {c.findtext("credit-type"): c.find("credit-words") for c in r_a4.findall("credit")}
        assert by_type["title"].get("default-x") == "600.00"
        assert by_type["title"].get("default-y") == f"{1697.0 - expected_top:.2f}"
        assert by_type["subtitle"].get("default-y") == f"{max(0.0, 1697.0 - expected_top - 57.15):.2f}"

    # 5) Clamps subtitle default-y to 0.00 on very short page height
    r_short = ET.fromstring(
        "<score-partwise version='4.0'>"
        "<work><work-title>SUITE II.</work-title></work>"
        "<movement-title>Prélude.</movement-title>"
        "<defaults><page-layout><page-height>100</page-height><page-width>800</page-width>"
        "<page-margins type='both'><top-margin>80</top-margin></page-margins></page-layout></defaults>"
        "<part-list><score-part id='P1'/></part-list>"
        "<part id='P1'><measure number='1'><note/></measure></part>"
        "</score-partwise>"
    )
    assert finalize_header_credits(r_short) is True
    sub_cw = [c.find("credit-words") for c in r_short.findall("credit") if c.findtext("credit-type") == "subtitle"][0]
    assert sub_cw.get("default-y") == "0.00"

    # 6) Non-numeric / NaN / inf / non-positive floats fall back to default US Letter dimensions
    for bad_w, bad_h, bad_top in (
        ("abc", "NaN", "inf"),
        ("0", "-10", "-5"),
    ):
        r_bad = ET.fromstring(
            "<score-partwise version='4.0'>"
            "<work><work-title>SUITE II.</work-title></work>"
            "<movement-title>Prélude.</movement-title>"
            f"<defaults><page-layout><page-height>{bad_h}</page-height><page-width>{bad_w}</page-width>"
            f"<page-margins type='both'><top-margin>{bad_top}</top-margin></page-margins></page-layout></defaults>"
            "<part-list><score-part id='P1'/></part-list>"
            "<part id='P1'><measure number='1'><note/></measure></part>"
            "</score-partwise>"
        )
        assert finalize_header_credits(r_bad) is True
        by_type = {c.findtext("credit-type"): c.find("credit-words") for c in r_bad.findall("credit")}
        assert by_type["title"].get("default-x") == f"{_DEFAULT_PAGE_WIDTH_TENTHS / 2.0:.2f}"
        assert by_type["title"].get("default-y") == f"{_DEFAULT_PAGE_HEIGHT_TENTHS - _DEFAULT_PAGE_MARGIN_TENTHS:.2f}"

    # 7) Existing <scaling> preserved (not duplicated) when <page-layout> is absent
    r_has_scaling = ET.fromstring(
        "<score-partwise version='4.0'>"
        "<work><work-title>SUITE II.</work-title></work>"
        "<movement-title>Prélude.</movement-title>"
        "<defaults><scaling><millimeters>6.5</millimeters><tenths>40</tenths></scaling></defaults>"
        "<part-list><score-part id='P1'/></part-list>"
        "<part id='P1'><measure number='1'><note/></measure></part>"
        "</score-partwise>"
    )
    assert finalize_header_credits(r_has_scaling) is True
    assert len(r_has_scaling.findall("./defaults/scaling")) == 1
    assert r_has_scaling.findtext("./defaults/scaling/millimeters") == "6.5"

    # Existing <page-layout> WITHOUT <scaling> -> inserts default <scaling> to prevent MuseScore 1-gigapixel bug
    r_layout_no_scaling = ET.fromstring(
        "<score-partwise version='4.0'>"
        "<work><work-title>SUITE II.</work-title></work>"
        "<movement-title>Prélude.</movement-title>"
        "<defaults><page-layout><page-height>1697.14</page-height><page-width>1200.00</page-width></page-layout></defaults>"
        "<part-list><score-part id='P1'/></part-list>"
        "<part id='P1'><measure number='1'><note/></measure></part>"
        "</score-partwise>"
    )
    assert finalize_header_credits(r_layout_no_scaling) is True
    assert [ch.tag for ch in r_layout_no_scaling.find("defaults")] == ["scaling", "page-layout"]
    assert r_layout_no_scaling.findtext("./defaults/scaling/millimeters") == "7"
    assert r_layout_no_scaling.findtext("./defaults/scaling/tenths") == "40"
    assert r_layout_no_scaling.find("./credit[1]/credit-words").get("default-x") == "600.00"


def test_merge_scores_multipage_heading_matrix():
    def _words(merged: ET.Element) -> list[list[str]]:
        return [[w.text for w in m.findall("./direction/direction-type/words")] for m in merged.findall("./part/measure")]

    # 1) [SUITE II./Prélude.], [65], [SUITE III./Prélude.] -> Page 2 suppressed, Page 3 gets em-dash combo + header credits
    m1 = merge_scores(
        [
            score(1, wtitle="SUITE II.", mtitle="Prélude."),
            score(1, wtitle="65"),
            score(1, wtitle="SUITE III.", mtitle="Prélude."),
        ],
        fallback_title="stem",
    )
    assert m1.findtext("work/work-title") == "SUITE II."
    assert m1.findtext("movement-title") == "Prélude."
    assert sorted(c.findtext("credit-type") for c in m1.findall("credit")) == ["subtitle", "title"]
    assert _words(m1) == [[], [], ["SUITE III. \u2014 Prélude."]]

    # 2) [SUITE II./Prélude.], [SUITE II./Prélude.] -> Page 2 suppressed
    m2 = merge_scores(
        [score(1, wtitle="SUITE II.", mtitle="Prélude."), score(1, wtitle="SUITE II.", mtitle="Prélude.")],
        fallback_title="stem",
    )
    assert _words(m2) == [[], []]

    # 3) [SUITE II./Prélude.], [SUITE II] (punctuation drift) -> Page 2 suppressed
    m3 = merge_scores(
        [score(1, wtitle="SUITE II.", mtitle="Prélude."), score(1, wtitle="SUITE II")],
        fallback_title="stem",
    )
    assert _words(m3) == [[], []]

    # 4) [SUITE II./Prélude.], [SUITE II./Allemande.] -> Page 2 gets "Allemande."
    m4 = merge_scores(
        [score(1, wtitle="SUITE II.", mtitle="Prélude."), score(1, wtitle="SUITE II.", mtitle="Allemande.")],
        fallback_title="stem",
    )
    assert _words(m4) == [[], ["Allemande."]]

    # 5) [SUITE II./Prélude.], [Prélude.] (subtitle only) -> Page 2 suppressed
    m5 = merge_scores(
        [score(1, wtitle="SUITE II.", mtitle="Prélude."), score(1, mtitle="Prélude.")],
        fallback_title="stem",
    )
    assert _words(m5) == [[], []]

    # 6) [SUITE II./Prélude.], [Andante] -> Page 2 suppressed as bold heading in fallback_title mode
    m6 = merge_scores(
        [score(1, wtitle="SUITE II.", mtitle="Prélude."), score(1, wtitle="Andante")],
        fallback_title="stem",
    )
    assert _words(m6) == [[], []]

    # 7) [SUITE II./Prélude.], [B. W. XXVII.(1)], [Arr. by J. Smith] -> Pages 2 & 3 suppressed
    m7 = merge_scores(
        [
            score(1, wtitle="SUITE II.", mtitle="Prélude."),
            score(1, wtitle="B. W. XXVII.(1)"),
            score(1, wtitle="Arr. by J. Smith"),
        ],
        fallback_title="stem",
    )
    assert _words(m7) == [[], [], []]

    # 8) [SUITE II./Prélude.], [SUITE III.], [SUITE III./Prélude.] -> Page 2 gets "SUITE III." and resets active_subtitle_key
    m8 = merge_scores(
        [
            score(1, wtitle="SUITE II.", mtitle="Prélude."),
            score(1, wtitle="SUITE III."),
            score(1, wtitle="SUITE III.", mtitle="Prélude."),
        ],
        fallback_title="stem",
    )
    assert _words(m8) == [[], ["SUITE III."], ["Prélude."]]

    # 9) Single page with fallback_title=None, title=None -> finalize_header_credits NOT called
    m9 = merge_scores([score(1, wtitle="SUITE II.", mtitle="Prélude.")], fallback_title=None, title=None)
    assert m9.findall("credit") == []
    assert m9.find("defaults") is None

    # 10) Continuation page running subtitle in <work-title> must not clobber active_work_title_key (M1)
    m10 = merge_scores(
        [
            score(1, wtitle="SUITE II.", mtitle="Prélude."),
            score(1, wtitle="Prélude."),
            score(1, wtitle="SUITE II."),
        ],
        fallback_title="stem",
    )
    assert _words(m10) == [[], [], []]

    # 11) Alternating running headers (work title / movement title / work title) all suppressed (M1)
    m11 = merge_scores(
        [
            score(1, wtitle="SUITE II.", mtitle="Prélude."),
            score(1, wtitle="SUITE II."),
            score(1, wtitle="Prélude."),
            score(1, wtitle="SUITE II."),
        ],
        fallback_title="stem",
    )
    assert _words(m11) == [[], [], [], []]

    # 12) Fallback-mode continuation page with no title suppresses synthetic "Page 2" heading
    m12 = merge_scores(
        [score(1, wtitle="SUITE II.", mtitle="Prélude."), score(1)],
        fallback_title="stem",
    )
    assert _words(m12) == [[], []]


def _make_full_bar_page(
    *,
    wtitle: str | None = None,
    mtitle: str | None = None,
    clef: tuple[str, str] = ("F", "4"),
    fifths: int = 2,
    time_sig: tuple[str, str] = ("4", "4"),
    final_barline: bool = False,
    last_bar_note_alter: int | None = None,
    first_bar_note_step: str = "C",
    first_bar_note_alter: int | None = None,
    add_section_heading: str | None = None,
) -> ET.Element:
    work_xml = f"<work><work-title>{wtitle}</work-title></work>" if wtitle else ""
    mt_xml = f"<movement-title>{mtitle}</movement-title>" if mtitle else ""
    b, bt = time_sig
    dur = int(12 * int(b) * 4 / int(bt))
    n1_alter = f"<alter>{first_bar_note_alter}</alter>" if first_bar_note_alter is not None else ""
    n2_alter = f"<alter>{last_bar_note_alter}</alter>" if last_bar_note_alter is not None else ""
    sec_xml = (
        f'<direction placement="above"><direction-type>'
        f'<words font-weight="bold" font-size="14">{add_section_heading}</words>'
        f"</direction-type></direction>"
        if add_section_heading
        else ""
    )
    bl_xml = (
        '<barline location="right"><bar-style>light-heavy</bar-style></barline>'
        if final_barline
        else ""
    )
    return ET.fromstring(
        f"""<score-partwise version="4.0">{work_xml}{mt_xml}
        <part-list><score-part id="P1"><part-name>Euphonium</part-name></score-part></part-list>
        <part id="P1">
          <measure number="1">
            <attributes><divisions>12</divisions><time><beats>{b}</beats><beat-type>{bt}</beat-type></time></attributes>
            {sec_xml}
            <attributes><clef number="1"><sign>{clef[0]}</sign><line>{clef[1]}</line></clef><key><fifths>{fifths}</fifths></key></attributes>
            <note><pitch><step>{first_bar_note_step}</step>{n1_alter}<octave>3</octave></pitch><duration>{dur}</duration><type>whole</type></note>
          </measure>
          <measure number="2">
            <note><pitch><step>C</step>{n2_alter}<octave>3</octave></pitch><duration>{dur}</duration><type>whole</type></note>
            {bl_xml}
          </measure>
        </part></score-partwise>"""
    )


@pytest.mark.parametrize("keep_line_breaks", [False, True])
def test_merge_scores_strips_unchanged_continuation_attributes_single_part(keep_line_breaks: bool) -> None:
    """Normal continuation page strips redundant divisions/clef/key/time so MuseScore draws no cautionary clef or 4/4."""
    p1 = _make_full_bar_page(wtitle="cafe-1930", clef=("F", "4"), fifths=2, time_sig=("4", "4"))
    p2 = _make_full_bar_page(wtitle="cafe-1930", clef=("F", "4"), fifths=2, time_sig=("4", "4"))

    merged = merge_scores(
        [p1, p2],
        options=ConversionOptions(keep_line_breaks=keep_line_breaks),
        fallback_title="cafe-1930",
    )
    measures = merged.findall("./part/measure")
    assert len(measures) == 4
    # M1 retains opening attributes; M3 (Page 2 M1) has zero redundant attributes left.
    assert measures[0].find("./attributes/clef") is not None
    assert measures[0].find("./attributes/key") is not None
    assert measures[0].find("./attributes/time") is not None
    assert measures[2].findall("attributes") == []


def test_merge_scores_preserves_time_on_new_movement_but_strips_unchanged_clef_and_key() -> None:
    """Genuine new movements on Page 2 (final barline or real heading) keep <time> while stripping unchanged clef/key."""
    # Case 1: previous page ended in light-heavy final barline
    p1_final = _make_full_bar_page(wtitle="Suite", fifths=-1, final_barline=True)
    p2_next = _make_full_bar_page(wtitle="Suite", fifths=-1)
    m_final = merge_scores([p1_final, p2_next], fallback_title="Suite")
    m3_final = m_final.findall("./part/measure")[2]
    assert m3_final.findtext("./attributes/time/beats") == "4"
    assert m3_final.find("./attributes/clef") is None
    assert m3_final.find("./attributes/key") is None
    assert m3_final.find("./attributes/divisions") is None

    # Case 2: new movement heading stamped on Page 2 (no final barline on Page 1)
    p1_mvt = _make_full_bar_page(wtitle="Suite", mtitle="I. Prelude", fifths=-1)
    p2_mvt = _make_full_bar_page(wtitle="Suite", mtitle="II. Andante", fifths=-1)
    m_mvt = merge_scores([p1_mvt, p2_mvt], fallback_title="Suite")
    m3_mvt = m_mvt.findall("./part/measure")[2]
    assert m3_mvt.findtext("./attributes/time/beats") == "4"
    assert m3_mvt.find("./attributes/clef") is None
    assert m3_mvt.find("./attributes/key") is None

    # Case 3: pre-existing section heading already inside Page 2 M1
    p1_pre = _make_full_bar_page(wtitle="Suite", fifths=-1)
    p2_pre = _make_full_bar_page(wtitle="Suite", fifths=-1, add_section_heading="Finale")
    m_pre = merge_scores([p1_pre, p2_pre], fallback_title="Suite")
    m3_pre = m_pre.findall("./part/measure")[2]
    assert m3_pre.findtext("./attributes/time/beats") == "4"
    assert m3_pre.find("./attributes/clef") is None
    assert m3_pre.find("./attributes/key") is None


def test_merge_scores_explicit_title_synthetic_page_heading_still_strips_time() -> None:
    """Explicit title override with synthetic 'Page 2' fallback must NOT treat Page 2 as a real movement start."""
    p1 = _make_full_bar_page(clef=("F", "4"), fifths=2, time_sig=("4", "4"))
    p2 = _make_full_bar_page(clef=("F", "4"), fifths=2, time_sig=("4", "4"))
    merged = merge_scores([p1, p2], title="Combined Part")
    m3 = merged.findall("./part/measure")[2]
    assert [w.text for w in m3.findall("./direction/direction-type/words")] == ["Page 2"]
    assert m3.findall("attributes") == []


def test_merge_scores_cross_page_courtesy_accidental_carries_after_key_dedup() -> None:
    """Removing redundant Page-2 <key> allows courtesy accidentals to carry cleanly across the page boundary."""
    # Page 1 M2 alters C3 to C#3 (in 1-flat key); Page 2 M1 repeats 1-flat key and returns to C3 natural.
    p1 = _make_full_bar_page(wtitle="Piece", fifths=-1, last_bar_note_alter=1)
    p2 = _make_full_bar_page(wtitle="Piece", fifths=-1, first_bar_note_step="C", first_bar_note_alter=None)
    merged = merge_scores([p1, p2], fallback_title="Piece")
    m3 = merged.findall("./part/measure")[2]
    assert m3.find("./attributes/key") is None
    acc = m3.find("./note/accidental")
    assert acc is not None
    assert acc.get("cautionary") == "yes"
    assert acc.text == "natural"


def test_merge_scores_three_page_meter_revert_keeps_genuine_return() -> None:
    """Page 1 (4/4) -> Page 2 (3/4) -> Page 3 (4/4) preserves Page 3's genuine return to 4/4."""
    p1 = _make_full_bar_page(wtitle="Piece", fifths=0, time_sig=("4", "4"))
    p2 = _make_full_bar_page(wtitle="Piece", fifths=0, time_sig=("3", "4"))
    p3 = _make_full_bar_page(wtitle="Piece", fifths=0, time_sig=("4", "4"))
    merged = merge_scores([p1, p2, p3], fallback_title="Piece")
    measures = merged.findall("./part/measure")
    assert measures[2].findtext("./attributes/time/beats") == "3"
    assert measures[4].findtext("./attributes/time/beats") == "4"
    assert measures[4].find("./attributes/clef") is None
    assert measures[4].find("./attributes/key") is None


def test_merge_scores_suppresses_garbled_page2_title_in_fallback_and_explicit_title_modes() -> None:
    """Garbled Page-2 OCR title like 'cB. ffffe cfcc ffefffeff fffff' is suppressed in both title modes."""
    garbled = "cB. ffffe cfcc ffefffeff fffff"

    # Mode 1: fallback_title (default GUI/CLI single-part PDF path)
    p1 = _make_full_bar_page(wtitle="cafe-1930", clef=("F", "4"), fifths=2, time_sig=("4", "4"))
    p2 = _make_full_bar_page(wtitle=garbled, clef=("F", "4"), fifths=2, time_sig=("4", "4"))
    merged_fb = merge_scores([p1, p2], fallback_title="cafe-1930")
    m3_fb = merged_fb.findall("./part/measure")[2]
    assert [w.text for w in merged_fb.iter("words")] == []
    assert m3_fb.findall("attributes") == []

    # Mode 2: explicit title override (must still suppress garbled Page-2 work-title / movement-title)
    p1_exp = _make_full_bar_page(wtitle="cafe-1930", clef=("F", "4"), fifths=2, time_sig=("4", "4"))
    p2_exp = _make_full_bar_page(wtitle=garbled, mtitle=garbled, clef=("F", "4"), fifths=2, time_sig=("4", "4"))
    merged_exp = merge_scores([p1_exp, p2_exp], title="Cafe 1930")
    m3_exp = merged_exp.findall("./part/measure")[2]
    assert [w.text for w in m3_exp.iter("words")] == []
    assert garbled not in [w.text for w in merged_exp.iter("words")]
    assert m3_exp.findall("attributes") == []


def test_reconcile_part_octave_clefs_and_profile_all_cases_and_mid_measure() -> None:
    from pdf2musescore.instrument_names import InstrumentPlaybackProfile
    from pdf2musescore.musicxml import reconcile_part_octave_clefs_and_profile

    assert reconcile_part_octave_clefs_and_profile(None, InstrumentPlaybackProfile("strings.guitar", octave_change=-1)).octave_change == -1

    def _part_xml(body: str) -> ET.Element:
        return ET.fromstring(f'<part id="P1">{body}</part>')

    # Case 1: Guitar (-1) + G2_8vb (-1) -> eff_oct = 0 (no double-octave!)
    p_gtr_8vb = _part_xml(
        '<measure number="1"><attributes><clef><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef></attributes>'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration></note></measure>'
    )
    assert reconcile_part_octave_clefs_and_profile(p_gtr_8vb, InstrumentPlaybackProfile("strings.guitar", octave_change=-1)).octave_change == 0

    # Case 2: Guitar (-1) + plain G2 (0) -> eff_oct = -1
    p_gtr_plain = _part_xml(
        '<measure number="1"><attributes><clef><sign>G</sign><line>2</line></clef></attributes>'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration></note></measure>'
    )
    assert reconcile_part_octave_clefs_and_profile(p_gtr_plain, InstrumentPlaybackProfile("strings.guitar", octave_change=-1)).octave_change == -1

    # Case 3: Piano (0) + G2_8vb (-1) -> eff_oct = 0 and clef stays -1
    assert reconcile_part_octave_clefs_and_profile(p_gtr_8vb, InstrumentPlaybackProfile("keyboard.piano", octave_change=0)).octave_change == 0
    assert p_gtr_8vb.findtext("./measure/attributes/clef/clef-octave-change") == "-1"

    # Case 4: Piccolo (+1) + G2_8va (+1) -> eff_oct = 0
    p_picc_8va = _part_xml(
        '<measure number="1"><attributes><clef><sign>G</sign><line>2</line><clef-octave-change>1</clef-octave-change></clef></attributes>'
        '<note><pitch><step>C</step><octave>6</octave></pitch><duration>16</duration></note></measure>'
    )
    assert reconcile_part_octave_clefs_and_profile(p_picc_8va, InstrumentPlaybackProfile("wind.flutes.piccolo", octave_change=1)).octave_change == 0

    # Mixed clefs with mid-measure clef change: M1 starts G2_8vb (2 notes), switches mid-measure to plain G2 (1 note),
    # then M2 has G2_8vb (2 notes) -> weighted consensus is -1, so ONLY the mid-measure plain-G2 segment shifts by -1!
    p_mid = _part_xml(
        '<measure number="1">'
        '<attributes><clef><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef></attributes>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>'
        '<attributes><clef><sign>G</sign><line>2</line></clef></attributes>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>8</duration><staff>1</staff></note>'
        '</measure>'
        '<measure number="2">'
        '<attributes><clef><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef></attributes>'
        '<note><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><staff>1</staff></note>'
        '<note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><staff>1</staff></note>'
        '</measure>'
    )
    eff_mid = reconcile_part_octave_clefs_and_profile(p_mid, InstrumentPlaybackProfile("strings.guitar", octave_change=-1))
    assert eff_mid.octave_change == 0
    m1_notes = p_mid.findall("./measure[@number='1']/note")
    assert [n.findtext("./pitch/octave") for n in m1_notes] == ["4", "4", "4"]  # 5 -> 4 only on post-change note!
    assert [c.findtext("clef-octave-change") for c in p_mid.findall(".//clef")] == ["-1", "-1", "-1"]


def test_merge_scores_mixed_octave_clefs_dedup_and_auto_ocr_instrument() -> None:
    def _gtr_page(clef_oct_xml: str, note_oct: int, count: int) -> ET.Element:
        notes_xml = "".join(
            f'<note><pitch><step>E</step><octave>{note_oct}</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>'
            for _ in range(count)
        )
        return ET.fromstring(
            f"""<score-partwise version="4.0">
            <work><work-title>Etude</work-title></work>
            <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
            <part id="P1"><measure number="1">
              <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
              <time><beats>4</beats><beat-type>4</beat-type></time>
              <clef><sign>G</sign><line>2</line>{clef_oct_xml}</clef></attributes>
              {notes_xml}
            </measure></part></score-partwise>"""
        )

    # Page 1 has G2_8vb (4 notes), Page 2 misread as plain G2 (2 notes) -> normalized to G2_8vb BEFORE dedup!
    p1 = _gtr_page("<clef-octave-change>-1</clef-octave-change>", 4, 4)
    p2 = _gtr_page("", 5, 2)
    merged = merge_scores([p1, p2], options=ConversionOptions(instrument_name="auto"), fallback_title="Etude")
    measures = merged.findall("./part/measure")
    assert len(measures) == 2
    assert measures[0].findtext("./attributes/clef/clef-octave-change") == "-1"
    assert measures[0].find("./attributes/transpose/octave-change") is None  # Double-octave suppressed!
    assert measures[1].findall("./attributes/clef") == []  # Redundant Page-2 clef stripped after normalization!
    assert [n.findtext("./pitch/octave") for n in measures[1].findall("note")] == ["4", "4"]


def test_apply_clef_override_option_a_octave_clef_m1_midscore_and_midmeasure() -> None:
    xml = """<score-partwise version="4.0">
      <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><staves>2</staves>
            <clef number="1"><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef>
            <clef number="2"><sign>F</sign><line>4</line></clef>
          </attributes>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><staff>1</staff></note>
          <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><staff>2</staff></note>
        </measure>
        <measure number="2">
          <attributes><clef number="1"><sign>G</sign><line>2</line><clef-octave-change>1</clef-octave-change></clef></attributes>
          <note><pitch><step>D</step><octave>6</octave></pitch><duration>16</duration><staff>1</staff></note>
        </measure>
        <measure number="3">
          <note><pitch><step>E</step><octave>6</octave></pitch><duration>8</duration><staff>1</staff></note>
          <attributes><clef number="1"><sign>F</sign><line>4</line><clef-octave-change>-1</clef-octave-change></clef></attributes>
          <note><pitch><step>G</step><octave>3</octave></pitch><duration>8</duration><staff>1</staff></note>
        </measure>
      </part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    apply_clef_override(root, "treble")
    ms = root.findall("./part/measure")
    # M1: G2_8vb (-1) -> plain G2 (no clef-octave-change), staff 1 C4 shifted +1 -> C5; staff 2 untouched
    assert ms[0].find("./attributes/clef[@number='1']/clef-octave-change") is None
    assert [n.findtext("./pitch/octave") for n in ms[0].findall("note")] == ["5", "3"]
    # M2: G2_8va (+1) stripped, staff 1 D6 shifted -1 -> D5
    assert ms[1].find("attributes") is None
    assert ms[1].findtext("./note/pitch/octave") == "5"
    # M3: first note still under M2 (+1 -> 5), mid-measure F4_8vb (-1) stripped -> G3 shifted +1 -> G4
    assert ms[2].find("attributes") is None
    assert [n.findtext("./pitch/octave") for n in ms[2].findall("note")] == ["5", "4"]


def test_normalize_unpitched_percussion_compensates_octave_clef_and_strips_m1_oct() -> None:
    from pdf2musescore.musicxml.parts import normalize_unpitched_percussion_part

    def _perc_part(clef_sign: str, clef_line: str, oct_ch: int | None, step: str, octave: int) -> ET.Element:
        oct_xml = f"<clef-octave-change>{oct_ch}</clef-octave-change>" if oct_ch is not None else ""
        return ET.fromstring(
            f"""<part id="P1"><measure number="1">
              <attributes><divisions>4</divisions><key><fifths>-2</fifths></key>
              <clef number="1"><sign>{clef_sign}</sign><line>{clef_line}</line>{oct_xml}</clef></attributes>
              <note><pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>16</duration></note>
            </measure></part>"""
        )

    p_g2 = _perc_part("G", "2", None, "C", 5)
    p_g2_8vb = _perc_part("G", "2", -1, "C", 4)  # same visual 3rd space under G2_8vb!
    assert normalize_unpitched_percussion_part(None, p_g2, "Snare Drum") == 1
    assert normalize_unpitched_percussion_part(None, p_g2_8vb, "Snare Drum") == 1
    assert p_g2_8vb.findtext("./measure/note/unpitched/display-step") == p_g2.findtext("./measure/note/unpitched/display-step") == "C"
    assert p_g2_8vb.findtext("./measure/note/unpitched/display-octave") == p_g2.findtext("./measure/note/unpitched/display-octave") == "5"
    assert p_g2_8vb.find("./measure/attributes/clef/clef-octave-change") is None

    p_f4 = _perc_part("F", "4", None, "E", 3)
    p_f4_8vb = _perc_part("F", "4", -1, "E", 2)  # same visual 3rd space under F4_8vb!
    normalize_unpitched_percussion_part(None, p_f4, "Crash Cymbals")
    normalize_unpitched_percussion_part(None, p_f4_8vb, "Crash Cymbals")
    assert p_f4_8vb.findtext("./measure/note/unpitched/display-step") == p_f4.findtext("./measure/note/unpitched/display-step") == "C"
    assert p_f4_8vb.findtext("./measure/note/unpitched/display-octave") == p_f4.findtext("./measure/note/unpitched/display-octave") == "5"


def test_strip_stale_accidentals_on_transpose_with_chords_ties_voices_grace_and_courtesy() -> None:
    xml = """<score-partwise version="4.0">
      <part-list><score-part id="P1"><part-name>Clarinet</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
          <time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
          <note><grace/><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><voice>1</voice><type>eighth</type><accidental>sharp</accidental></note>
          <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>8</duration><tie type="start"/><voice>1</voice><type>half</type><accidental>sharp</accidental><notations><tied type="start"/></notations></note>
          <note><chord/><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type><accidental cautionary="yes">natural</accidental></note>
          <note><pitch><step>F</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type><accidental>natural</accidental></note>
          <backup><duration>16</duration></backup>
          <note><pitch><step>C</step><alter>1</alter><octave>4</octave></pitch><duration>16</duration><voice>2</voice><type>whole</type><accidental>sharp</accidental></note>
        </measure>
        <measure number="2">
          <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>8</duration><tie type="stop"/><voice>1</voice><type>half</type><notations><tied type="stop"/></notations></note>
          <note><pitch><step>F</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
        </measure>
      </part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    transpose_score(root, 2)  # C major (0) -> D major (+2 sharps: F# and C#)
    # Only the explicit cautionary="yes" tag survived strip_stale_accidentals!
    remaining_accs = root.findall(".//note/accidental")
    assert len(remaining_accs) == 1
    assert remaining_accs[0].get("cautionary") == "yes"
    # Running add_courtesy_accidentals adds zero duplicate <accidental> tags on any note
    add_courtesy_accidentals(root)
    assert all(len(n.findall("accidental")) <= 1 for n in root.findall(".//note"))


def test_sanitize_tuplets_and_non_dyadic_forwards_sync_backups_and_meter_spans() -> None:
    from fractions import Fraction

    from pdf2musescore.musicxml.meter import _measure_all_voice_quarters, _measure_voice1_quarters
    from pdf2musescore.musicxml.sanitize import sanitize_non_dyadic_forwards
    from pdf2musescore.musicxml.tuplets import (
        _sanitize_measure_tuplets,
        repair_missing_triplets,
        repair_spurious_tuplets,
    )

    # 1) WSS M111-like overfull measure: Voice 1 has 9 + <forward>19 + orphan half(3:2) 8 = 36,
    #    <backup>36, Voice 2 has whole 24 + orphan quarter rest(3:2) 4 = 28 (div=6, 4/4 -> expected=24).
    #    Before sanitization, meter & repair_spurious_tuplets must include <forward>19 in span!
    xml_wss_m111 = """<score-partwise version="4.0"><part-list><score-part id="P1"/></part-list><part id="P1">
      <measure number="1">
        <attributes><divisions>6</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
        <note><pitch><step>F</step><octave>4</octave></pitch><duration>9</duration><voice>1</voice><type>quarter</type><dot/></note>
        <forward><duration>19</duration></forward>
        <note><pitch><step>F</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type>
          <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
          <notations><tuplet type="start"/><tuplet type="stop"/></notations>
        </note>
        <backup><duration>36</duration></backup>
        <note><rest/><duration>24</duration><voice>2</voice><type>whole</type></note>
        <note><rest/><duration>4</duration><voice>2</voice><type>quarter</type>
          <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
          <notations><tuplet type="start"/><tuplet type="stop"/></notations>
        </note>
      </measure>
      <measure number="2">
        <note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type>
          <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
        <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
          <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
        <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
          <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
        <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
          <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
        <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
          <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
        <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
          <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
        <backup><duration>22</duration></backup>
        <note><rest/><duration>24</duration><voice>2</voice><type>whole</type></note>
      </measure>
    </part></score-partwise>"""
    root = ET.fromstring(xml_wss_m111)
    p1 = root.find("part")
    assert p1 is not None
    m1, m2 = p1.findall("measure")

    # Meter helpers include <forward>19 (9+19+8 = 36/6 = 6 quarters; not 17/6).
    q1, is_rest = _measure_voice1_quarters(m1, 6)
    assert is_rest is False and q1 == Fraction(6, 1)
    assert _measure_all_voice_quarters(m1, 6) == [Fraction(6, 1), Fraction(28, 6)]
    # Overfull voice is NOT misclassified as underfull by repair_spurious_tuplets.
    assert repair_spurious_tuplets(m1, 24, 6, ("4", "4")) is False

    # _sanitize_measure_tuplets expands orphan tuplets (M1: 8->12 & 4->6, M2: 4->6),
    # strips empty <notations/>, and syncs <backup> (M1: 36->40, M2: 22->24).
    assert _sanitize_measure_tuplets(m1, 6) == 6
    assert [n.findtext("duration") for n in m1.findall("note")] == ["9", "12", "24", "6"]
    assert all(n.find("notations") is None for n in m1.findall("note"))
    assert m1.findtext("./backup/duration") == "40"

    assert _sanitize_measure_tuplets(m2, 6) == 6
    assert m2.findtext("./backup/duration") == "24"

    # sanitize_non_dyadic_forwards snaps <forward>19 -> 18 at div=6 (step=3) and syncs <backup> 40 -> 39.
    sanitize_non_dyadic_forwards(root)
    assert m1.findtext("./forward/duration") == "18"
    assert m1.findtext("./backup/duration") == "39"

    # 2) Non-dyadic <forward> snapping to 0 removes <forward> and syncs/removes <backup>;
    #    repair_missing_triplets accounts for <forward> durations in voice span.
    zero_fwd_root = ET.fromstring(
        """<score-partwise version="4.0"><part-list><score-part id="P1"/></part-list><part id="P1">
          <measure number="1">
            <attributes><divisions>6</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
            <forward><duration>1</duration></forward>
            <backup><duration>1</duration></backup>
            <note><pitch><step>C</step><octave>4</octave></pitch><duration>24</duration><voice>1</voice><type>whole</type></note>
          </measure>
          <measure number="2">
            <note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><type>quarter</type></note>
            <forward><duration>6</duration></forward>
            <note><pitch><step>D</step><octave>4</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type></note>
            <note><pitch><step>E</step><octave>4</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type></note>
            <note><pitch><step>F</step><octave>4</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type></note>
            <note><pitch><step>G</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><type>quarter</type></note>
          </measure>
        </part></score-partwise>"""
    )
    sanitize_non_dyadic_forwards(zero_fwd_root)
    zm1, zm2 = zero_fwd_root.findall("./part/measure")
    assert zm1.find("forward") is None
    assert zm1.find("backup") is None
    assert repair_missing_triplets(zero_fwd_root.find("part"), [zm1, zm2], [6, 6], [("4", "4"), ("4", "4")]) == 1
    assert [n.findtext("duration") for n in zm2.findall("note")] == ["6", "2", "2", "2", "6"]


def test_reconcile_part_octave_clefs_preserves_other_clef_types() -> None:
    from pdf2musescore.instrument_names import InstrumentPlaybackProfile
    from pdf2musescore.musicxml import reconcile_part_octave_clefs_and_profile

    part = ET.fromstring(
        """<part id="P1">
          <measure number="1">
            <attributes><clef number="1"><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef></attributes>
            <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>
            <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>
          </measure>
          <measure number="2">
            <attributes><clef number="1"><sign>G</sign><line>2</line></clef></attributes>
            <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><staff>1</staff></note>
          </measure>
          <measure number="3">
            <attributes><clef number="1"><sign>F</sign><line>4</line></clef></attributes>
            <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><staff>1</staff></note>
          </measure>
        </part>"""
    )
    eff = reconcile_part_octave_clefs_and_profile(
        part, InstrumentPlaybackProfile("strings.guitar", octave_change=-1)
    )
    assert eff.octave_change == 0
    m1, m2, m3 = part.findall("measure")
    # M1 stays G2/-1 C4; M2 outlier G2/0 matching consensus_clef normalizes to G2/-1 and shifts C5 -> C4;
    # M3 valid F4/0 (different clef type) is preserved untouched with pitch C3.
    assert m1.findtext("./attributes/clef/clef-octave-change") == "-1"
    assert m1.findtext("./note/pitch/octave") == "4"
    assert m2.findtext("./attributes/clef/clef-octave-change") == "-1"
    assert m2.findtext("./note/pitch/octave") == "4"
    assert m3.findtext("./attributes/clef/sign") == "F"
    assert m3.find("./attributes/clef/clef-octave-change") is None
    assert m3.findtext("./note/pitch/octave") == "3"
