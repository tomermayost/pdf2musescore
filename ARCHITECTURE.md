# Architecture & Developer Guide

This document describes the internal architecture, conversion pipelines, module boundaries, privacy/security model, and build/release automation of **PDF to MuseScore** (`pdf2musescore`).

---

## 1. Design Principles

1. **100% Local AI Inference:** All PDF rendering (`pypdfium2`), image preprocessing (`OpenCV` / `Pillow`), optical music recognition (`homr` ONNX Runtime), text recognition (`RapidOCR`), MusicXML post-processing, and `.mscz` export (`MuseScore 4` CLI) run strictly offline on the user's CPU.
2. **Deterministic Musical Post-Processing:** Raw OMR output is systematically sanitized and reconciled (slurs, chorded 3:2 tuplets, orphan grace notes, dynamics collisions, multi-voice durations, repeat/volta synchronization, key-signature consensus, keyless Timpani/percussion rules, bowed-string `pizz.`/`arco` playback, and tempo state tracking) so MuseScore 4 opens every generated file without corruption warnings.
3. **Zero Silent Telemetry:** Crash/error reports and user feedback are strictly opt-in, locally redacted of user paths and filenames before preview, and routed through a stateless Cloudflare Worker with zero embedded client secrets.
4. **Dual-Channel Windows Distribution:** One codebase produces both a **Microsoft Store MSIX** package (sandbox-aware, Store-updated, Microsoft-signed) and a **Standalone Inno Setup `.exe`** installer (with SHA-256-verified GitHub Release update checks).

---

## 2. Conversion Pipelines

```text
PDF / Image (.pdf, .png, .jpg, .webp, .bmp, .tif)
  │
  ├─► Page Rendering & Preprocessing (pipeline.py, homr_engine.py)
  │     • pypdfium2 @ 400 DPI (Single/Batch) or 500 DPI / 3840px (Full Score)
  │     • EXIF orientation fix, alpha compositing, Deskew, Faded/Binarize cleanup
  │
  ├───► [Mode A: Single Part] & [Mode B: Multiple Parts (Batch)]
  │       1. homr staff detection + repair_systems + TrOMR staff recognition
  │       2. Post-repair margin instrument OCR (instrument_ocr.py), mid-page section title OCR (sections.py),
  │          boxed/unboxed rehearsal marks (rehearsal.py), & TempoTracker (tempo.py)
  │       3. MusicXML 4.0 sanitization, clef/instrument/transpose overrides (musicxml/*)
  │       4. Batch orchestrator (pipeline.py): Separate outputs OR chained multi-section part
  │
  └───► [Mode C: Full Score (Conductor) — Experimental] (fullscore/*)
          1. High-res staff flattening, grand-staff splitting, & skew-aware barline detection
          2. Native-scale barline-chunked OMR with dynamic [Clef + Key] header synthesis
          3. Coordinate-free sequence overlap stitching + cross-chunk tie/accidental carry
          4. Left-margin RapidOCR label consolidation + musicxml-instruments resolution
          5. Ensemble alignment (fullscore/align/*): meter consensus, cutaway rest synthesis,
             structural barline/repeat/volta sync, transposed- vs C-score detection,
             and key-signature outlier repair (preserving keyless Timpani & percussion)
  │
  └─► Export (exporters/musescore.py)
        • Direct .mscz conversion via MuseScore 4 CLI (or standalone .musicxml)
```

### 2.1 Upstream `homr` Engine Status (`1.0.0`)

`pdf2musescore` pins `homr[cpu]==1.0.0` from PyPI (`requires-python = ">=3.11,<3.16"`, `Pillow>=12.1.1,<14`). **Do not introduce temporary local workarounds for bugs already resolved upstream in `liebharc/homr`.**

- **6-Model Cache Layout & Mirror (`models-v2`):** `homr 1.0.0` uses 6 ONNX weights across 4 subdirectories under `<models_dir>/homr/1.0.0/`: `segmentation/` (`segnet_308`), `transformer/` (`encoder_pytorch_model_617`, `decoder_pytorch_model_617`), `staff_relations/` (`staff_relations_pdmx2`, `staff_pieces_h1`), and `number_recognition/` (`numbers_v1`). Archives are mirrored in GitHub Releases (`models-v2`) with `<stem>.zip` filenames and SHA-256 checksums. On `0.7.1 -> 1.0.0` upgrades, `model_store.py` performs SHA-256-verified sibling-version reuse (reusing `segnet_308` locally without re-downloading ~53 MB) before pruning stale version folders.
- **Clean Standalone Upgrades & Duplicate-Safe Version Resolution:** Standalone Inno Setup upgrades close running app processes (`*.exe,*.dll,*.pyd`), disallow mid-install cancellation, and wipe `{app}\_internal` via `[InstallDelete]` before copying new PyInstaller files so stale `.dist-info` metadata cannot shadow newer engines (Store MSIX updates are already atomic). As defense-in-depth, `diagnostics.resolve_package_version()` selects the highest valid PEP 440 version when duplicate `.dist-info` entries coexist in the same parent directory (ignoring empty/corrupt metadata shadowing valid entries), and `model_store.resolve_effective_engine_version()` falls back to the single pinned version in frozen builds when metadata reports an unpinned version.
- **Weight Licensing (`CC BY-SA 4.0`):** Upstream `homr 1.0.0` publishes model weights under CC BY-SA 4.0 (`LICENSE_WEIGHTS.md`, attributed as *"homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0"*) while `homr/` code remains AGPL-3.0 with the `homr app permission` exception (`LICENSE_EXCEPTION.md`). Full notices and training-data disclosures ship in `THIRD_PARTY_NOTICES.txt`.
- **Shipped in `homr 1.0.0`:** Line-start `||:` repeats and 1st/2nd endings (PR #166, model `0d47667`, PR #220), `8va`/`8vb` octave lines and octave clefs, Digit CNN for unusual meters (e.g. `4/2`) and exact multi-measure rest counts (PR #240, #219, #223, #224), courtesy accidentals, full chord ties, whole-measure rests (PR #222, `1b966f6`, `1db4567`), and improved system grouping plus blank/title cover page skipping (PR #234, #243, #248, `684dfba`).
- **Remaining Non-Vocabulary Symbols:** `D.C.`/`D.S.`/`Segno`/`Coda` jumps, `%` measure-repeat signs, `< >` crescendo/decrescendo hairpins, barline fermatas, and 1-line percussion staves remain outside `homr 1.0.0`'s vocabulary. *(Full Score mode still synchronizes detected structural repeat/volta barlines deterministically in `fullscore/chunking.py` and `fullscore/align/`.)*
- **Pending Upstream Fix (`>1.0.0`):** Upstream PR #268 awaits a post-`1.0.0` PyPI release (monitored automatically via `.github/workflows/watch-homr-upstream.yml`).
- **Scoped Local Workaround — `resolve_same_voice_overlaps`:** `src/pdf2musescore/musicxml/sanitize.py` reassigns colliding same-voice events produced by upstream `homr 1.0.0`'s `_join_voice` after `rebalance_voices` (verified still unfixed on `liebharc/homr@main` commit `36cd065`; tracked in `#110` and `#125`). **Removal trigger:** remove once upstream fixes `rebalance_voices` / `_join_voice` overlap handling and `pdf2musescore` upgrades `homr`.

---

## 3. Repository & Module Layout

```text
pdf2musescore/
├── src/pdf2musescore/
│   ├── __init__.py            # Package metadata and single-source __version__
│   ├── __main__.py            # CLI / GUI entrypoint, --version, --self-test, startup hooks
│   ├── config.py              # AppConfig, TOML + PDF2MSCZ_* env loading, MSIX detection
│   ├── options.py             # ConversionOptions, ScanPresets, mode-aware parameter docs
│   ├── preferences.py         # Persistent GUI user settings (prefs.json)
│   ├── logging_setup.py       # Configurable rotating logs, GUI queue handler, RapidOCR bridge
│   ├── diagnostics.py         # RAM checks, ANSI-stripping LoggerWriter, faulthandler crash hooks
│   ├── runtime_perf.py        # CPU topology detection, ORT/OpenCV thread governor, optional priority
│   ├── fs_utils.py            # Windows atomic file writes & temporary workdir cleanup helpers
│   ├── model_store.py         # Version-scoped homr & RapidOCR ONNX weight downloader/verifier
│   ├── net_ssl.py             # Native Windows CryptoAPI truststore + merged OS/certifi TLS helper
│   ├── deps.py                # External tool discovery (MuseScore 4 CLI)
│   ├── install_detect.py      # Store MSIX vs Standalone .exe dual-install detector
│   ├── updater.py             # HTTPS GitHub Release checker + SHA-256 verified downloader
│   ├── release_notes.py       # GitHub Release Markdown formatter for the in-app update hover card
│   ├── bug_report.py          # Local PII sanitizer, crash/error payload builder, Worker client
│   ├── ocr.py                 # Shared RapidOCR protocol, reader factory, & raw span extraction
│   ├── instrument_names.py    # Pure musicxml-instruments resolver, fuzzy matching, & part-name dicts
│   ├── instrument_ocr.py      # Left-margin crop preprocessing & instrument label OCR pipeline
│   ├── xml_common.py          # Pure-stdlib MusicXML constants, key math, ordering, & boundary attribute dedup
│   ├── pipeline.py            # Single-part, multi-page, and Batch (separate/combined) orchestrator
│   ├── tempo.py               # RapidOCR tempo/expression span tokenizer & TempoTracker state machine
│   ├── rehearsal.py           # Boxed & unboxed rehearsal mark detector + OCR disambiguation
│   ├── sections.py            # Mid-page piece/movement title OCR & section line-break preservation
│   ├── gui.py                 # Studio Tkinter/ttk desktop application (Dark/Light, Preview, Batch)
│   ├── ui_theme.py            # Color palettes, high-DPI scaling, 64-bit Win32 DWM dark titlebar
│   ├── ui_widgets.py          # Reusable collapsible sections, tooltips, and custom controls
│   ├── ui_copy.py             # Mode-aware UI help copy, tooltip text, & limitation notices
│   ├── ui_popups.py           # Single-score & batch completion notification popups
│   ├── ui_error_dialog.py     # Privacy-redacted crash, conversion-failure, & feedback dialog
│   ├── ui_guide.py            # In-app 'Best Results & Known Limitations' (F1) dialog
│   ├── ui_download.py         # First-launch AI model download progress dialog
│   ├── win_dnd.py             # Native Win32 WM_DROPFILES drag-and-drop integration
│   ├── musicxml/              # MusicXML 4.0 post-processing package (strictly downward DAG)
│   │   ├── __init__.py        # Public facade re-exporting post-processing & merge entrypoints
│   │   ├── xml_utils.py       # Score XML/MXL reading, atomic writing, & measure element helpers
│   │   ├── tuplets.py         # Chorded 3:2 tuplet duration & time-modification repair
│   │   ├── sanitize.py        # Slur/tie/tremolo/grace/non-dyadic-forward & measure-completeness sanitization
│   │   ├── meter.py           # Time-signature inference, pickup normalization, & meter repair
│   │   ├── pitch_clef.py      # Clef override, octave shift, & written/concert pitch transposition
│   │   ├── parts.py           # Part metadata, instrument/MIDI program assignment, & pizz./arco
│   │   ├── titles.py          # Work/movement title sanitization & header credit cleanup
│   │   └── merge.py           # Multi-page & multi-file MusicXML concatenation and renumbering
│   ├── engines/
│   │   ├── base.py            # Abstract OmrEngine interface, CancelledError, & OmrError
│   │   └── homr_engine.py     # homr + RapidOCR integration, preprocessing, post-repair hooks
│   ├── fullscore/
│   │   ├── runner.py          # Full Score page pipeline & progress orchestration
│   │   ├── staves.py          # Multi-staff flattening, grand-staff splitting, height filtering
│   │   ├── chunking.py        # Skew-aware barline detection & native-scale chunk stitching
│   │   ├── homr_patch.py      # Scoped context patches for high-resolution homr inference
│   │   ├── instruments.py     # Full Score instrument consolidation & compatibility facade
│   │   └── align/             # Multi-staff/multi-page Full Score alignment package
│   │       ├── __init__.py    # Public facade for page alignment & cross-page score merging
│   │       ├── sidecar.py     # Per-page alignment metadata & diagnostic sidecar models
│   │       ├── rhythm_repair.py # Measure duration padding, truncation, & rest synthesis
│   │       ├── page_align.py  # Column barline voting, repeat/volta sync, & page score builder
│   │       ├── staff_reconcile.py # Cutaway staff matching & missing-instrument rest staves
│   │       ├── key_harmony.py # Transposed- vs C-score detection & key-signature consensus
│   │       └── merge.py       # Multi-page Full Score assembly & cross-page tie/key continuity
│   └── exporters/
│       └── musescore.py       # Unicode-safe MuseScore 4 CLI .musicxml -> .mscz exporter
├── workers/
│   ├── bug_report_worker.js   # Cloudflare Worker proxy (GitHub App JWT, dedup, triage vault)
│   ├── bug_report_worker.test.mjs # Node.js E2E/unit test suite for the Worker
│   ├── wrangler.toml          # Cloudflare Worker config & native edge rate-limit binding
│   └── README.md              # Worker deployment, GitHub App, & Triage Vault setup guide
├── packaging/
│   ├── pdf2musescore.spec     # PyInstaller bundle specification (dynamic submodule collection)
│   ├── installer.iss          # Inno Setup Windows installer script
│   ├── version_info.txt       # Win32 PE version resource metadata
│   ├── AppxManifest.xml.template # Microsoft Store MSIX manifest template
│   └── build_msix.ps1         # MSIX staging and makeappx.exe packaging script
├── scripts/
│   ├── extract_release_notes.py # Extracts user-facing CHANGELOG.md section into tmp/release_notes.md for CI
│   ├── stage_bundled_models.py # Stages & SHA-256-verifies RapidOCR 3.10.0 ONNX weights for bundling
│   ├── zero_drift_snapshot.py # Live end-to-end deterministic 0-byte MusicXML drift verifier
│   ├── ocr_text_diff.py       # MusicXML OCR text & structure drift recorder/verifier via Pipeline.convert
│   ├── omr_benchmark/         # Golden Corpus OMR-NED runner, comparator, HTML report, & structure gate
│   ├── generate_icons.py      # App icon (.ico/.png) & MSIX tile generator
│   └── generate_media.py      # Automated UI screenshots, Before/After, & Store slide composer
├── docs/                      # Static GitHub Pages website (index.html, styles.css, app.js)
├── .github/
│   └── workflows/
│       └── watch-homr-upstream.yml # Weekly PyPI homr release check & tracking issue automation
├── THIRD_PARTY_NOTICES.txt    # Bundled AGPL-3.0, CC BY-SA 4.0 weights, & OSS notices
└── tests/
    ├── unit/                  # Fast deterministic unit, DAG layering, & GUI tests (>= 85% branch gate)
    └── integration/           # Real homr, RapidOCR, MuseScore 4, Worker, fresh-import, & PyInstaller tests
```

### 3.1 Module Layering & Dependency DAG
Top-level shared primitives (`xml_common.py`, `instrument_names.py`, `ocr.py`, `instrument_ocr.py`) sit strictly below `musicxml/`, `tempo.py`, `rehearsal.py`, `sections.py`, `engines/`, and `fullscore/`. Neither `musicxml/` nor top-level OCR/annotation modules import from `fullscore.*` (enforced statically via AST tests in `tests/unit/test_layering_and_xml_common.py` and fresh-interpreter import tests in `tests/integration/test_module_imports.py`).

---

## 4. Logging, Diagnostics & Privacy Architecture

- **Configurable Logging (`logging_setup.py`):**
  - Supports `DEBUG`, `INFO`, `WARNING`, `ERROR`, and `CRITICAL` via `%APPDATA%\pdf2musescore\config.toml` (`log_level`, `third_party_log_level`) or `PDF2MSCZ_*` environment variables.
  - Bridges `RapidOCR`'s private `colorlog` logger into `pdf2musescore.rapidocr` via `RapidOCRBridgeHandler`, stripping ANSI escape codes in `LoggerWriter` and downgrading routine empty-crop OCR notices to `DEBUG` so the GUI Activity Log **Warnings** and **Errors** filter pills reflect genuine issues only.
- **CPU Resource Governance (`runtime_perf.py`):**
  - Detects physical, hybrid (P/E), logical, and affinity-accessible CPU cores via Win32 `GetLogicalProcessorInformationEx` and `GetProcessAffinityMask` (with safe stdlib fallback).
  - Applies a bounded ONNX Runtime and OpenCV thread budget (`intra_op_threads`, `inter_op_threads=1`, `allow_spinning="0"`) without overwriting explicit positive caller settings, configurable via `cpu_threads` / `PDF2MSCZ_CPU_THREADS` (`0` = auto, `-1` = disabled kill switch) and optional `background_priority` / `PDF2MSCZ_BACKGROUND_PRIORITY`.
- **AI Model Provisioning & Trust Boundary (`model_store.py` + `scripts/stage_bundled_models.py`):**
  - RapidOCR `3.10.0` ONNX weights (Apache-2.0) are staged at build time and bundled read-only under `_internal/bundled_models/rapidocr/3.10.0/` (Tier 1 offline detection, zero `modelscope.cn` traffic).
  - `homr` ONNX weights (6 files for `1.0.0` across `segmentation/`, `transformer/`, `staff_relations/`, and `number_recognition/`, plus fallback RapidOCR weights in dev/source runs) are downloaded over HTTPS from allowlisted GitHub Releases hosts (`models-v2` mirror for `homr 1.0.0`, `models-v1` for `RapidOCR` and legacy `<= 0.8.0` clients) with per-hop redirect host validation, exact byte-size + SHA-256 verification, and SHA-256-verified sibling-version reuse on upgrades before atomic promotion into `%LOCALAPPDATA%\pdf2musescore\models\`.
- **Privacy-Preserving Crash & Feedback Pipeline (`bug_report.py` + `workers/`):**
  - Unhandled exceptions and native faults (`faulthandler`) are recorded locally in `crash.log`.
  - Reports are **never** sent automatically. When a user opens the **Feedback** / diagnostic dialog, paths (`C:\Users\<name>\...`, UNC/drive score paths), usernames, score filenames, URL credentials/sensitive query parameters, and `Bearer`/`Basic` tokens are scrubbed locally and shown in a full transparent preview before submission. Source-file attachment is automatically disabled for `ModelDownloadError`, `InstallError`, and `ToolNotFoundError` reports.
  - Optional source-file debug attachments require explicit user opt-in and are uploaded via a separate minimal-scope GitHub App to a **private** triage repository (`pdf2musescore-triage`) as daily draft release assets that auto-delete after 14 days.

---

## 5. Testing, Media & Release Workflow

### Running Tests & OMR Benchmarks
```powershell
# Static lint & type checks (mirrors CI)
.\.venv\Scripts\ruff.exe check src scripts tests
.\.venv\Scripts\mypy.exe

# Unit test suite with mandatory >= 85% branch coverage gate (writes to tmp/)
.\.venv\Scripts\pytest.exe tests/unit

# Cloudflare Worker test suite (Node.js 18+, zero npm dependencies)
node --test workers/bug_report_worker.test.mjs

# Integration E2E tests (requires local models / MuseScore 4)
.\.venv\Scripts\pytest.exe tests/integration -o addopts="-ra"

# Live deterministic 0-byte MusicXML drift verification across representative fixtures
.\.venv\Scripts\python.exe scripts/zero_drift_snapshot.py record --output tmp/zero_drift_snapshot/baseline.json
.\.venv\Scripts\python.exe scripts/zero_drift_snapshot.py verify --baseline tmp/zero_drift_snapshot/baseline.json --head-output tmp/zero_drift_snapshot/head.json

# OCR text & structure regression drift verification across representative fixtures
.\.venv\Scripts\python.exe scripts/ocr_text_diff.py record --output tmp/ocr_text_diff/baseline.json
.\.venv\Scripts\python.exe scripts/ocr_text_diff.py verify --baseline tmp/ocr_text_diff/baseline.json --head-output tmp/ocr_text_diff/head.json

# OMR-NED benchmark (Golden Corpus, local fixtures, or public liebharc/sheet-music-photos)
.\.venv\Scripts\python.exe -m scripts.omr_benchmark run --dataset golden --output tmp/benchmarks/head.jsonl --html-report tmp/benchmarks/report.html
.\.venv\Scripts\python.exe -m scripts.omr_benchmark compare tmp/benchmarks/head.jsonl --base tmp/benchmarks/baseline.jsonl --fail-on-regression
.\.venv\Scripts\python.exe -m scripts.omr_benchmark diff tmp/benchmarks/head.jsonl --list
```

- **Pinned Golden OMR Corpus (`tests/fixtures/golden_corpus.json` + `tests/helpers/golden_corpus.py`):** 17 SHA-256-verified public-domain pages (7 human-verified historical scans + 4 real smartphone photos from `liebharc/sheet-music-photos`, plus 4 Treble/Alto/Bass solo parts and 2 4-part string quartets from `OpenScore/StringQuartets`) downloaded on demand into `tmp/datasets/golden_corpus/` with zero binary bloat in Git. `tests/integration/test_golden_corpus.py` tests a representative 8-score subset by default (`PDF2MUSESCORE_FULL_GOLDEN=1` runs all 17).
- **Semantic OMR-NED & Degradations:** `tests/helpers/musicxml_eval.py` provides zero-dependency semantic MusicXML / compressed `.mxl` tokenization and OMR-NED scoring (`rhythm`, `pitch`, `lift`, `articulation`, `slur`), while `tests/helpers/degradations.py` provides 23 deterministic OpenCV/NumPy scan/photo degradations for preprocessing and fast staff-structure regression testing (`scripts/omr_benchmark/staff_structure.py`).
- **PR Benchmark CI (`.github/workflows/omr-benchmark.yml`):** Automatically caches `master`'s baseline JSONL on the pinned Golden Corpus (keyed by manifest hash) via `actions/cache`, compares PRs labeled `benchmark` (or manual `workflow_dispatch`) sample-by-sample in `$GITHUB_STEP_SUMMARY`, and gates labeled PRs on per-sample regressions `> 0.5 pp`. Optional `btrkeks/polish-scores` support is available via `pip install -e ".[benchmark]"`.

Optional local score paths for extended integration tests are resolved via environment variables (`PDF2MUSESCORE_MODELS_DIR`, `PDF2MUSESCORE_TEST_SCORES_DIR`) — never hardcoded paths.

### Release Checklist (`vX.Y.Z`)
1. Bump version across `src/pdf2musescore/__init__.py`, `pyproject.toml`, `packaging/installer.iss`, `packaging/version_info.txt`, `.github/ISSUE_TEMPLATE/bug_report.yml`, `docs/index.html`, `docs/sitemap.xml`, `SECURITY.md`, `CHANGELOG.md`, and `scripts/generate_media.py`. Write the new `CHANGELOG.md` section in clear, user-facing English (any optional `### Internal` subsection is automatically stripped by `scripts/extract_release_notes.py` when publishing the GitHub Release and feeding the in-app Update hover card).
2. Refresh UI screenshots, social preview, and Microsoft Store 1920×1080 slides:
   ```powershell
   .\.venv\Scripts\python.exe scripts/generate_media.py --ui-screenshots --social-preview --store-screenshots
   ```
3. Build and smoke-test packaged artifacts in `tmp/dist/`:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\build.ps1
   powershell -ExecutionPolicy Bypass -File .\packaging\build_msix.ps1
   .\.venv\Scripts\pytest.exe tests/integration/test_packaging.py -o addopts=""
   ```
4. Push `master` and tag `vX.Y.Z` to trigger `.github/workflows/release.yml` (unit + Worker + packaging tests, SignPath signing when configured, `SHA256SUMS.txt`, GitHub Build Provenance attestation, GitHub Release, and Microsoft Store MSIX submission).
