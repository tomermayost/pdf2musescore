---
name: visual-score-qa
description: Render, align, crop, and manually inspect source sheet-music PDFs/images against MuseScore 4 outputs to produce detailed English Before/After visual QA reports in tmp/visual_qa/.
---

# Visual Score QA Runbook (`visual-score-qa`)

This skill defines the standard manual visual inspection workflow for comparing source sheet music (PDF or image) against `pdf2musescore` MuseScore 4 (`.mscz`) output.

---

## 1. Preparing Comparison Artifacts (Windows PowerShell 5.1)

Run the deterministic helper script using the workspace virtual environment (`<workspace>\.venv\Scripts\python.exe`). All outputs MUST reside under `<workspace>\tmp\visual_qa\`.

### Full Conversion + Dual Render (`aligned` + `reflow` + Side-by-Side + Zoom Strips)
```powershell
$pluginScript = '.agents\plugins\pdf2musescore-team\skills\visual-score-qa\scripts\prepare_visual_qa.py'
.\.venv\Scripts\python.exe $pluginScript prepare `
  --source "tests\fixtures\bach_cello_suite_2.pdf" `
  --workspace "." `
  --out-dir "tmp\visual_qa\run_name" `
  --pages "1" `
  --mode single `
  --preview-dpi 200 `
  --strips 3 `
  --log-level INFO
```

### Inspecting an Already-Generated `.mscz` (Skip OMR)
```powershell
.\.venv\Scripts\python.exe $pluginScript prepare `
  --source "path\to\source.pdf" `
  --existing-mscz "tmp\path\to\result.mscz" `
  --workspace "." `
  --out-dir "tmp\visual_qa\existing_run" `
  --pages "1" `
  --log-level INFO
```

### Generating a Zoomed Before/After Discrepancy Crop
Use normalized `0.0..1.0` coordinates (`x0,y0,x1,y1`) or integer pixel coordinates:
```powershell
.\.venv\Scripts\python.exe $pluginScript crop `
  --left "tmp\visual_qa\run_name\source\source_p001.png" `
  --right "tmp\visual_qa\run_name\aligned\aligned_p001.png" `
  --left-box "0.02,0.12,0.98,0.34" `
  --right-box "0.02,0.12,0.98,0.34" `
  --title "Finding #1: Page 1, System 1, Measure 3" `
  --out "tmp\visual_qa\run_name\crops\finding_01.png"
```

---

## 2. Mandatory Multimodal Visual Inspection Protocol

1. Read `<out_dir>\manifest.json` to see all generated artifact paths, page counts, timings, and supporting XML structural summary.
2. Open and visually inspect **every** generated image using `read_file` (or the harness image-read tool, e.g., `Read`):
   - `compare\compare_aligned_pNNN.png` (full-page Before vs. After overview)
   - `strips\compare_pNNN_bandK.png` (overlapping zoomed horizontal bands — essential for reading small accidentals, ledger lines, dots, beams, and ties)
   - `reflow\reflow_pNNN.png` (when distinct from `aligned`: verifies actual end-user MuseScore 4 pagination & engraving)
3. **Never substitute XML text inspection for visual image inspection.** Only report visual findings you actually observed in the rendered PNGs.
4. For every `Critical`, `Major`, or representative `Minor` discrepancy, generate a zoomed Before/After evidence crop (`crops\finding_NN.png`) via `prepare_visual_qa.py crop` and verify the crop with `read_file` (or `Read`).

---

## 3. 10-Category Musical Visual Inspection Checklist

Evaluate every inspected page against all 10 categories:

1. **Structural Layout & Measure Count:** Number of staves/systems, total measure count, extra ghost/blank bars, double/final barlines, repeats & voltas (`1.`, `2.`).
2. **Instrument Labels & Ordering:** Margin full names & abbreviations, instrument order top-to-bottom, grand-staff braces, percussion staves.
3. **Clefs, Key Signatures & Transpositions:** Treble/Bass/Alto/Tenor/Percussion clefs, clef changes mid-piece, written key signatures (including transposing parts & keyless Timpani/percussion).
4. **Time Signatures & Meter Changes:** Opening meter, mid-page meter changes, pickup/anacrusis measures.
5. **Pitches, Octaves & Ledger Lines:** Melodic contour, chord voicings, high/low ledger-line accuracy.
6. **Accidentals:** Sharps, flats, naturals, double accidentals, and in-measure carry-over/courtesy accidentals.
7. **Rhythm, Beaming, Dots, Tuplets & Multi-Voice:** Note/rest durations, beam groupings, augmentation dots, 3:2 tuplets, multi-voice stems, multi-bar rest counts.
8. **Ties vs. Slurs:** Same-pitch ties across beats/barlines/systems vs. expressive slurs (unclosed or misrouted arcs).
9. **Text, Tempo, Rehearsal Marks, Dynamics & Section Titles:** BPM/metronome text, tempo/expression words (`Allegro`, `rit.`), boxed/unboxed `[A]`/`[B]` rehearsal marks, mid-page section titles, dynamics (`p`, `mf`, `f`).
10. **MuseScore 4 Engraving & Readability:** Text overlaps/collisions, cramped measures, erratic percussion noteheads, clean pagination in both `aligned` and `reflow` renders.

---

## 4. Severity & Upstream Limitation Taxonomy (Zero Silent Omissions)

Never ignore any observed discrepancy. Classify EVERY difference into one of four severities:

| Severity | Definition |
|---|---|
| `Critical` | Structural corruption, missing/extra staves or measures, wrong clef/key/meter causing cascading musical breakage, unreadable engraving, or export failure. |
| `Major` | Clearly wrong pitch/octave, missing/wrong rhythm or accidental, missing/misread instrument or tempo/rehearsal mark, broken voice/chord, or wrong repeat/barline that alters playback or notation. |
| `Minor` | Subtle engraving/layout difference, slight dynamic placement offset, minor slur curvature/span difference, or cosmetic formatting difference that does not break musical meaning. |
| `Known Upstream Limitation` | Documented `homr 0.7.1` gap (`ARCHITECTURE.md` §2.1 / `README.md`): crescendo/decrescendo hairpins (`<` `>`), fermatas, `D.C.`/`D.S.`/Segno/Coda jumps, `%` bar-repeat signs, 1-line percussion staves, missed line-start `||:` repeats, `8va`/`8vb` octave lines, unusual meters (`4/2`), or multi-bar rest counts. Record explicitly so nothing is hidden, without flagging as a local regression. |

Attribute every non-upstream finding to its most likely pipeline stage:
`Preprocessing` | `homr OMR` | `RapidOCR` | `MusicXML & Alignment` | `MuseScore Export`

---

## 5. GitHub-Ready English Report Template (`report.md`)

Write `<out_dir>\report.md` in **professional English** with **zero personal usernames or machine-specific home paths** (use workspace-relative `tmp/visual_qa/...` links):

```markdown
# Visual Score QA Report — <Score Title / Filename>

- **Verdict:** `PASS` | `PASS WITH MINOR ISSUES` | `FAIL`
- **Inspector Model:** `<provider/model>`
- **Source:** `<relative source path>` (Pages: `<pages>`)
- **Mode & Options:** `mode=<single|fullscore>`, `dpi=<dpi>`, `preprocess=<mode>`, `deskew=<bool>`
- **Outputs Inspected:** Aligned (`keep_line_breaks=True`) + Reflow (`keep_line_breaks=False`) rendered via MuseScore 4 at `<preview_dpi>` DPI
- **Finding Counts:** Critical: `N` | Major: `N` | Minor: `N` | Known Upstream Limitations: `N`

## 1. Executive Summary
Concise 3–5 sentence synthesis of musical fidelity, structural accuracy, and engraving cleanliness.

## 2. Category Scorecard
| # | Category | Status | Notes |
|---|---|---|---|
| 1 | Structural Layout & Measure Count | Pass / Warn / Fail | ... |
| 2 | Instrument Labels & Ordering | ... | ... |
| 3 | Clefs, Key Signatures & Transpositions | ... | ... |
| 4 | Time Signatures & Meter Changes | ... | ... |
| 5 | Pitches, Octaves & Ledger Lines | ... | ... |
| 6 | Accidentals | ... | ... |
| 7 | Rhythm, Beaming, Dots, Tuplets & Multi-Voice | ... | ... |
| 8 | Ties vs. Slurs | ... | ... |
| 9 | Text, Tempo, Rehearsal Marks, Dynamics & Section Titles | ... | ... |
| 10 | MuseScore 4 Engraving & Readability | ... | ... |

## 3. Detailed Findings
| ID | Severity | Location (Page / System / Measure / Staff) | Pipeline Layer | Source (Expected) | MuseScore Output (Actual) | Evidence |
|---|---|---|---|---|---|---|
| F-01 | Major | P1 / Sys 2 / M7 / Cello | homr OMR | ... | ... | `crops/finding_01.png` |

### Visual Evidence Details
For each finding with a crop, include a short bullet noting the crop path and concrete verification notes.

## 4. Known Upstream Limitations Observed
Explicitly list any observed `homr 0.7.1` documented limitations (or state `None observed on inspected pages.`).

## 5. Recommended Engineering Actions
Grouped by pipeline layer (`Preprocessing`, `homr OMR`, `RapidOCR`, `MusicXML & Alignment`, `MuseScore Export`).
```
