# Rhythm Stress Measure Excerpts

Compact, self-contained 1–2 measure MusicXML 4.0 fixtures used by
`tests/unit/test_rhythm_stress_invariants.py` for fast deterministic CI checks
(no `homr` or `MuseScore4.exe` required).

All files are stored with LF line endings (enforced via `.gitattributes`) and
have `<identification>`, `<encoding>`, `<work-title>`, `<movement-title>`,
`<source>`, `<creator>`, `<credit>`, `<defaults>`, and XML comments stripped
for repository hygiene. Effective `<attributes>` (`divisions`, `key`, `time`,
`staves`, `part-symbol`, and `clef`) are re-inserted at the start of measure 1
of each excerpt.

> **Scope note:** Standalone measure excerpts exercise `inspect_musicxml_rhythm_defects`,
> `merge_files` (`read_score` -> `sanitize_score` -> `merge_scores` -> `write_musicxml`),
> and MusicXML rhythm invariants only. They do **not** cover
> `homr_engine.annotate_standard_page_instruments` or multi-page OCR carry-over;
> those are covered by `tests/integration/test_rhythm_stress_corpus.py`.

## Upstream Sources & Licenses

| Repository | Pinned Commit | License |
| --- | --- | --- |
| `OpenScore/Lieder` | `38c5db510224d9facdc4b08d741fc788cfb58ea8` | `CC0-1.0` |
| `liebharc/sheet-music-photos` | `e03314bddbdb7ce7714ee529b8543e94e9f16b73` | `CC0-1.0 / PDM-1.0` (scans); `MIT` (repo) |

## Fixture Inventory

### Active `homr 1.0.0` Failure Excerpts (Tracked under Issue #110)

| File | Source | Origin | Defect Class(es) |
| --- | --- | --- | --- |
| `gestillte_sehnsucht_m24.musicxml` | `OpenScore/Lieder` (Brahms Op. 91/1 M24) | `local-sanitize` | `intra_tuplet_gaps`, `unpaired_or_nested_tuplets` (cross-staff `v=1` split in `tuplets.py`) |
| `deux_ancolies_m1.musicxml` | `OpenScore/Lieder` (Lili Boulanger M1) | `local-sanitize` | `duration_type_mismatches`, `intra_tuplet_gaps`, `unpaired_or_nested_tuplets` (`div=3` lossy untupling + split) |
| `le_jet_d_eau_m8.musicxml` | `OpenScore/Lieder` (Debussy p.3–5 M8) | `upstream-homr` | `non_dyadic_measure_extents`, `non_dyadic_primary_voice_gaps` (mid-bar `pp` `<backup>`/`<forward>`) |
| `liebesglut_m2.musicxml` | `OpenScore/Lieder` (Brahms Op. 47/2 p.3–5 M2) | `upstream-homr` | `same_voice_overlaps` (mid-bar `<attributes>` `<backup>` in `v=1`) |
| `ia_b10310472_m6.musicxml` | `liebharc/sheet-music-photos` (`ia-b10310472-p3` M6) | `upstream-homr` | `same_voice_overlaps` (cross-staff `_join_voice` after `rebalance_voices` in `v=5`) |
| `harmonie_du_soir_m10.musicxml` | `OpenScore/Lieder` (Debussy M10) | `upstream-homr` | `non_dyadic_primary_voice_gaps` (`1/24` gap in primary voice -> garbage rests) |

### Historical `homr 0.7.1` Regression Pattern Excerpts

| File | Source | Origin | Defect Class(es) |
| --- | --- | --- | --- |
| `liebeszauber_m2_v071.musicxml` | `OpenScore/Lieder` (C. Schumann Op. 13/3 M2) | `local-sanitize` | `intra_tuplet_gaps`, `non_dyadic_measure_extents`, `non_dyadic_primary_voice_gaps` |
| `le_balcon_m22_v071.musicxml` | `OpenScore/Lieder` (Debussy M22) | `upstream-homr` | `same_voice_overlaps`, `unpaired_or_nested_tuplets` |
| `an_die_tauben_m3_v071.musicxml` | `OpenScore/Lieder` (Brahms Op. 63/4 M3) | `local-sanitize` | `intra_tuplet_gaps`, `non_dyadic_measure_extents`, `non_dyadic_primary_voice_gaps` |
| `ungeduld_m26_v071.musicxml` | `OpenScore/Lieder` (Schubert D. 795/7 M26) | `upstream-homr` | `same_voice_overlaps` (overlapping redundant rests) |
| `practische_klavier_m6_v071.musicxml` | `liebharc/sheet-music-photos` (`slub-484487566-p59` M6) | `local-sanitize` | `non_dyadic_measure_extents`, `non_dyadic_primary_voice_gaps` (quintuplets) |
| `homr250_leading_fwd.musicxml` | Synthetic minimal excerpt for `liebharc/homr#250` | `upstream-homr` | `intra_tuplet_gaps` (leading `<forward>` before incomplete tuplet) |

### Clean Negative-Control Excerpts (Must Produce 0 Defects)

| File | Purpose |
| --- | --- |
| `clean_paired_5_4_quintuplet.musicxml` | Valid contiguous paired incomplete `5:4` quintuplets (West Side Story pattern) |
| `clean_homr_measure_rest_breve.musicxml` | `homr` `<rest measure="yes"/><type>breve</type>` and whole-bar rest in `3/4` |
| `clean_cross_staff_triplet.musicxml` | Clean `homr 1.0.0` cross-staff beam triplet in a single XML `<voice>` |
| `clean_pickup_anacrusis_3_4.musicxml` | Legitimate dyadic `1/4` pickup bar in `3/4` |
| `clean_mid_score_time_div_change.musicxml` | Mid-score `<divisions>` and `<time>` change |
| `clean_chord_repeated_tuplet_notations.musicxml` | Repeated `<tuplet>` notations on `<chord/>` notes (must not false-flag nesting) |
| `clean_numbered_nested_tuplet.musicxml` | Legitimately numbered nested tuplets (`number="1"` and `number="2"`) |
