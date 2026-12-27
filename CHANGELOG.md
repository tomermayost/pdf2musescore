# Changelog

All notable changes to **PDF to MuseScore** (`pdf2musescore`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.1] - 2026-12-27

### Fixed
- **Standalone Upgrade Crash (`NO_SUCHFILE` on `staff_relations`) (#138, #139):** Upgrading the standalone `.exe` installer from `v0.8.0` or earlier to `v0.9.0` could leave stale `homr 0.7.1` package metadata inside `_internal/`, causing the app to skip downloading `homr 1.0.0`'s new AI weights and fail on every page. The installer now detects and offers to close running app instances, prevents mid-install cancellation, and clears `_internal/` before copying new files — automatically repairing affected `v0.9.0` installations on upgrade (user data, logs, and downloaded models are preserved).
- **Clearer Missing-Model Detection & Safe Version Recovery (#138, #139):** The app now verifies that all required AI model weights are present and intact before conversion (reporting a clear error immediately if anything is missing instead of failing page by page), while recovering safely from duplicate or empty package metadata and preserving SHA-256-verified weights without redundant downloads.

---

## [0.9.0] - 2026-12-23

### Changed
- **Upgraded AI OMR Engine to `homr 1.0.0` (#111, #112, #120):** Upgraded the bundled optical music recognition engine from `homr 0.7.1` to `1.0.0` with verified `models-v2` mirror downloads, improving multi-voice separation, beaming, printed accidentals, octave clefs, single tremolos, and repeat handling.
- **Human-Readable Release Notes & Refreshed Project Docs (#106, #107, #108, #109):** GitHub Releases and the in-app Update preview now publish curated, musician-friendly changelog notes directly from `CHANGELOG.md`, alongside refreshed README and landing page previews.

### Fixed
- **MuseScore 4 Incomplete-Measure (`[2009]`) Export Failures (#110, #128):** Hardened post-`homr 1.0.0` MusicXML rhythm sanitization with normalized cross-staff tuplet repair, lossless division pre-scaling, anchor-preserving non-dyadic `<forward>` gap repair, same-voice overlap resolution, and empty `<notations>` pruning so complex scores export and reload cleanly in MuseScore 4.

### Internal
- Added a 22-score public-domain rhythm stress-test corpus and MuseScore 4 round-trip invariant suite (#121).
- Removed noisy Dependabot PRs while keeping the `homr`-only PyPI release watcher (#118), and restricted automated bug triage to verified bot crash reports (#133).

---

## [0.8.0] - 2026-12-19

### Added
- **Warm Paper Light Mode (#102):** Softened Light Studio theme from stark white/slate to an eye-friendly Warm Paper palette across all cards, drawers, dialogs, and controls.
- **Interactive Release Notes Hover Card (#97):** Hovering over the **Update Available** badge now previews formatted release notes right inside the app before downloading or opening the Microsoft Store.
- **Redesigned Score Mode Cards & Experimental Full Score Badge (#77, #91):** Rebuilt **Score Mode** as equal-width 2-line cards aligned with **Scan Type**, and added an explicit **Experimental** badge and tooltip for **Full Score (Conductor)** mode aligned across the UI, README, and landing page.
- **Opening System-0 Movement Headings (#45):** Detects and preserves opening movement and section headings positioned above System 0 in Standard mode.
- **Adaptive CPU Thread Governor & Batched GUI Logging (#94):** Added `runtime_perf.py` to detect physical/hybrid/logical CPU topology and bound ONNX Runtime and OpenCV thread budgets (`cpu_threads`, `background_priority`) while batching GUI log updates so the desktop window stays responsive during heavy scans.
- **Golden OMR Corpus & Automated Benchmark Suite (#73, #80):** Added a 17-score pinned Golden OMR Corpus, semantic OMR-NED evaluation, synthetic scan degradations, and a CI PR benchmark workflow keyed by CPU microarchitecture.

### Changed
- **Modular Package Architecture & Static Quality Gates (#27):** Split monolithic `musicxml.py` and `fullscore/align.py` into strictly layered `musicxml/` and `fullscore/align/` packages with AST DAG import gates, extracted UI dialogs/popups/copy modules, enabled CI `ruff` + gradual `mypy` checks, hardened PyInstaller submodule collection, and configured explicit 64-bit Win32 `ctypes` prototypes.
- **RapidOCR Performance & Margin Tiling (#94):** Fixed RapidOCR strip upscaling, made rehearsal mark recognition stateless, and added tall-margin tiling for faster, cleaner text extraction.
- **Landing Page Metadata (#66):** Added bilingual author metadata and portfolio links to the GitHub Pages site.

### Fixed
- **Continuation-Page Attribute Deduplication & Garbled OCR Title Rejection (#100):** Deduplicated redundant clef/key/time attributes on continuation pages, rejected garbled OCR title artifacts, and aligned QA reflow breaks.
- **Bounded PDF Render Scale & Structured OOM Errors (#84):** Capped PDF rendering dimensions to prevent out-of-memory crashes on oversized pages, added structured render/OOM error guidance, and hardened preview cleanup.
- **Work-Title Preservation (#44):** Preserved valid OCR-detected work titles instead of overwriting them with the output filename stem.
- **Multi-Part Measure Completeness & Empty Volta-Stop Collapse (#68):** Ensured complete multi-part measures, collapsed spurious empty volta-stop bars, and unified multi-part time signatures.

---

## [0.7.3] - 2026-12-13

### Added
- **Bowed-String `pizz.` / `arco` Detection & Playback (#59):** Added RapidOCR detection and MusicXML playback switching for `pizzicato` / `pizz.` and `arco` markings on string staves.
- **Expanded Italian Tempo & Part Abbreviation Lexicon (#61):** Normalized double-period part abbreviations (`Viol. I.`) and expanded Italian expression/tempo recognition (including `espr.` / `espressivo`, `tranq.`, and related markings).

### Fixed
- **Chorded 3:2 Triplet Sanitization (#51, #55):** Fixed MuseScore 4 import errors caused by chorded or incomplete 3:2 tuplet groups in generated MusicXML.
- **Orphan Grace Notes, Clef Override Deduplication & Startup Log Filtering (#59):** Sanitized trailing orphan grace notes that broke MuseScore 4 export, deduplicated `clef_override` across mid-part cue clef flips, and filtered noisy startup logs.
- **Microsoft Store Cross-Volume File Replace (`WinError 17`) (#53, #54):** Handled cross-device moves cleanly when replacing files across volumes on Store/MSIX installs.
- **GitHub API Rate-Limit Updater Fallback & Test Isolation (#56):** Added HTTPS `/releases/latest` redirect fallback when the GitHub API returns `403`/`429` rate limits (enforcing allowlisted hosts and `SHA256SUMS.txt` verification) and prevented GUI flashes during unit tests.
- **Silent `winget` Install, Failure Logging & Privacy Minimization (#58):** Hid the `winget` console window during MuseScore 4 installation, improved stdout failure logging, and disabled source-PDF attachment on `InstallError` and `ToolNotFoundError` diagnostic reports.
- **SEO, Documentation & In-App Known Issues Alignment (#57, #64):** Targeted `"PDF to MusicXML"` in `docs/index.html` and `README.md`, clarified bundled offline `RapidOCR` weights and `~150 MB` `homr` downloads (`~97 MB` installer), and aligned `ui_guide.py` / `gui.py` Known Issues with barline fermatas/ornaments and cue-note **Clef** guidance.

---

## [0.7.2] - 2026-12-09

### Fixed
- **Windows SSL Certificate Verification for First-Launch Model Downloads (#52):** Added unified `net_ssl.py` using native Windows CryptoAPI `truststore` (enabling Windows Automatic Root Certificate Update, AIA intermediate fetching, and corporate/antivirus root CAs) with automatic single-retry fallback to a merged Windows OS + `certifi` Mozilla CA bundle across `model_store.py`, `updater.py`, `bug_report.py`, and `scripts/stage_bundled_models.py` — fixing `[SSL: CERTIFICATE_VERIFY_FAILED] unable to get issuer certificate` on fresh Windows 10/11 PCs.
- **Fast-Fail SSL Diagnostics (#52):** Eliminated redundant sleep-retry loops on persistent TLS certificate errors and added actionable user guidance in `pipeline.py` (system clock, antivirus HTTPS scanning, or firewall/proxy).

---

## [0.7.1] - 2026-12-08

### Fixed
- **Offline Bundled `RapidOCR` Weights & Zero `modelscope.cn` Dependency (#41, #50):** Bundled `RapidOCR 3.10.0`'s three Apache-2.0 ONNX weights (~31.75 MB raw) read-only inside packaged builds (`_internal/bundled_models/rapidocr/3.10.0/`) and centralized all OCR initialization behind `create_rapidocr_reader()` with explicit `Det.model_path`, `Cls.model_path` (`OCRVersion.PPOCRV4`), and `Rec.model_path`, completely eliminating first-launch `modelscope.cn` DNS and TLS handshake failures on Microsoft Store and Standalone installations.
- **First-Launch Model Download Progress, Cancellation & Error Classification (#41):** Added live progress broadcasting and `<50ms` cancellable lock-wait for concurrent `ModelManager.ensure()` callers, wired background prefetch cancellation into `Abort` and window close, preserved prefetch status during `load_source()`, eliminated triple-logged tracebacks, and distinguished disk-full (`ENOSPC`) and permission errors from network failures.

### Changed
- **Hardened Native Model Provisioner & `lzma2/fast` Installer Compression (#41):** Replaced third-party HTTP model downloaders with a native `urllib.request` multi-mirror staged downloader (`homr` GitHub Releases + immutable first-party `models-v1` mirror) supporting Windows System Root CAs, 256 KiB chunked streaming with `<100ms` cancellation, exponential backoff failover, and safe SHA-256 adoption of existing `v0.7.0` caches; switched Inno Setup compression to `lzma2/fast` (`~97 MiB` with bundled RapidOCR) and pinned engine version bounds in `pyproject.toml`.

### Security
- **Pinned SHA-256 Model Integrity, Redirect-Hop Allowlisting & Expanded Redaction (#41):** Enforced redirect-hop host/HTTPS allowlist validation and pinned SHA-256 verification prior to atomic `os.replace()` across `model_store.py`, `updater.py` (now failing closed when `SHA256SUMS.txt` is missing), and `scripts/stage_bundled_models.py`; expanded `bug_report.py` redaction to scrub URL credentials, sensitive query parameters (`auth_key`, `token`, `X-Amz-*`), `Bearer`/`Basic` tokens, `Done! Saved` filenames, and UNC/drive score paths while disabling default source-PDF attachments on `ModelDownloadError`.

---

## [0.7.0] - 2026-12-05

### Added
- **Multiple Parts (Batch) Mode (#6, #32):** Queue multiple sheet-music PDFs or photos at once and export them as **Separate Files** (`.mscz` / `.musicxml` per input) by default, or toggle **Combine into One Part** to chain them into a single multi-section score.
- **Mid-Page Section & Multi-Piece Title Detection (#39):** Automatically detects centered mid-page movement, song, and chorale titles via RapidOCR in Standard mode, preserves section line breaks even when auto-flow is enabled, resets `TempoTracker` across separate pieces, and suppresses duplicate rehearsal-like continuation headers.
- **Full Score Repeat, Volta & Structural Barline Synchronization (#35):** Preserves left/right repeat barlines, 1st/2nd ending volta brackets, and double/final barlines across chunk boundaries and synchronizes structural barlines across all ensemble staves and cutaway rest parts.
- **Built-In Diagnostic Crash Capture, Feedback Dialog & Private Triage Vault (#7–#10, #21–#23, #25, #26, #29):** Added opt-in privacy-sanitized crash/error reporting and an in-app **Feedback** dialog backed by a rate-limited Cloudflare Worker + GitHub App bot, an optional 14-day auto-expiring private triage vault for user-attached source files, and a prominent **View Known Issues** shortcut.
- **In-App "Best Results & Known Limitations" Guide (#3):** Accessible anytime via **✦ Tips & Limits** (`F1`) alongside a concise **Full Score** expectation banner, unified with `README.md` and the website.
- **Activity Log Filter Pills (#31):** Added clickable **All**, **Warnings**, and **Errors** filter pills with live counts to the collapsible Activity Log.
- **Expanded Instrument & Section String Resolution (#2):** Extracted and integrated the standalone [`musicxml-instruments`](https://github.com/tomermayost/musicxml-instruments) catalog supporting plural orchestral brass/string headers (`Horns`, `Trumpets`, `Violins`) and mapping orchestral string sections to lush Ensemble/Section sounds instead of solo patches.
- **Architecture & Changelog Documentation (#40):** Added dedicated [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`CHANGELOG.md`](CHANGELOG.md) documentation and refreshed user, security, and website guides for `v0.7.0`.

### Changed
- **Crisper 400 DPI Default for Single & Batch Parts (#34, #28):** Raised default **Scan Quality (DPI)** from `300` to `400` across Clean PDF, Faded Scan, and Phone Photo presets (while keeping `500` DPI in Full Score mode), with mode-aware parameter tooltips and hardened 400-DPI boxed rehearsal filtering.
- **Unified Mid-Piece Tempo State Machine (#4):** Replaced ad-hoc tempo attachment with barline-aware measure mapping and `TempoTracker`, accurately retaining repeated metronome markings (e.g., `♩ = 60` after `rit.`) and relative tempo changes across systems.
- **Tailored Non-Music & Image Error Guidance (#21):** Clearer actionable messages when non-sheet-music documents or unreadable photos are loaded, skipping bug-report prompts on expected user input errors.

### Fixed
- **Full Score Keyless Timpani Preservation (#30):** `detect_score_transposition_mode` and `harmonize_page_key_signatures` now skip instruments with `keyless_notation=True` (such as pitched `Timpani` / `Pauken` / `Timbales`), keeping `fifths = 0` intact without rewriting implied note alterations or skewing concert-pitch consensus.
- **Standard Mode Multi-Staff Instrument Naming & System Bands (#37):** Captured post-`repair_systems` staff geometry so margin instrument labels and system annotation bands align accurately instead of misnaming every part `"Piano"`.
- **Clean ANSI-Free RapidOCR Logging (#33):** Stripped terminal ANSI escape sequences in `LoggerWriter` and bridged `RapidOCR`'s private logger into `pdf2musescore.rapidocr`, downgrading routine empty-crop messages to `DEBUG` while preserving genuine OCR warnings and errors.
- **Missing 3:2 Triplet Repair (#34):** Repaired incomplete 3:2 tuplet groups recognized at 400 DPI so measures import cleanly into MuseScore 4.

### Security
- **Mandatory Auto-Updater SHA-256 Verification & Trusted-Host Allowlist (#38):** Standalone installer updates now verify downloads against `SHA256SUMS.txt` over HTTPS from allowlisted GitHub domains only, paired with `SECURITY.md`, stricter `.gitignore`/`.gitattributes` rules, and Worker log/filename sanitization.

---

## [0.6.0] - 2026-11-27

### Added
- **Next-Generation Full Score (Conductor) Engine:** Native-scale barline-chunked OMR at 500 DPI / 3840 px width with skew-aware measure alignment for dense 20–35+ staff orchestral and concert-band scores.
- **Coordinate-Free Sequence Overlap Stitching:** Prefix-matched measure stitching across overlapping chunk windows with cross-boundary tie and accidental preservation.
- **Cautionary System-End Stub Trimming:** Automatically trims end-of-page cautionary key/time preview stubs while preserving genuine double barlines.

### Fixed
- Hardened compound meter (`12/8`, `6/4`, `3/4`, `2/4`) consensus, repaired false tuplets on dotted figures, normalized unpitched percussion staves (`PERC` clef), and improved boxed/unboxed rehearsal letter (`O`, `P`) and multi-tempo header OCR.

---

## [0.5.0] - 2026-11-26

### Added
- Initial **Full Score (Conductor)** mode, RapidOCR tempo & rehearsal mark extraction, automatic left-margin instrument detection with Piano fallback (replacing `homr`'s `Voice` default), and Microsoft Store MSIX packaging & automated publishing workflow.

---

## [0.4.0 – 0.4.7] - 2026-11-23 to 2026-11-25

### Added
- **Studio UI/UX Redesign (`v0.4.0`–`v0.4.3`):** Dark & Light Studio themes (default Dark), live sheet-music page preview & visual page picker, drag-and-drop PDF & photo input (`.png`, `.jpg`, `.webp`, `.bmp`, `.tif`), one-click scan presets (**Clean PDF**, **Faded Scan**, **Phone Photo**), collapsible **Instrument, Clef & Transpose** drawer with live interval hints, remembered user preferences, and GitHub Pages landing site.
- **Version-Scoped Model Store & Dual-Install Detection (`v0.4.4`–`v0.4.7`):** Automatic first-launch download and caching of `homr` & `RapidOCR` ONNX weights, low-RAM diagnostics, startup update notifications, and SHA-256 + GitHub Build Provenance CI attestations.

---

## [0.3.0] - 2026-11-23

### Added
- Pre-export **Transpose**, **Clef**, and **Instrument** overrides, MuseScore 4 MusicXML sanitization (unclosed slurs, tuplets, tremolos, line breaks, Unicode paths), and Inno Setup Windows installer.

---

## [0.2.0] - 2026-11-15

### Added
- Initial public Windows desktop release converting printed sheet-music PDFs to `.mscz` and `.musicxml` locally on CPU via `homr`.

[0.9.1]: https://github.com/tomermayost/pdf2musescore/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/tomermayost/pdf2musescore/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/tomermayost/pdf2musescore/compare/v0.7.3...v0.8.0
[0.7.3]: https://github.com/tomermayost/pdf2musescore/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/tomermayost/pdf2musescore/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/tomermayost/pdf2musescore/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/tomermayost/pdf2musescore/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/tomermayost/pdf2musescore/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/tomermayost/pdf2musescore/compare/v0.4.7...v0.5.0
[0.4.0 – 0.4.7]: https://github.com/tomermayost/pdf2musescore/compare/v0.3.0...v0.4.7
[0.3.0]: https://github.com/tomermayost/pdf2musescore/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/tomermayost/pdf2musescore/releases/tag/v0.2.0
