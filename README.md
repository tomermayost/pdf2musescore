# PDF to MuseScore

<p>
  <a href="https://apps.microsoft.com/detail/9N6NCBWM3BHT"><img src="https://img.shields.io/badge/Microsoft%20Store-Free%20Download-0078D4?logo=microsoft&logoColor=white" alt="Microsoft Store" height="20"></a>
  <a href="https://github.com/tomermayost/pdf2musescore/releases/latest"><img src="https://img.shields.io/github/v/release/tomermayost/pdf2musescore?label=Download&color=2563EB" alt="Latest Release" height="20"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg" alt="License: AGPL-3.0-or-later" height="20"></a>
  <a href="#download--installation-no-python-or-java-required"><img src="https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-0078D6" alt="Platform: Windows 10/11" height="20"></a>
  <a href="https://github.com/tomermayost/pdf2musescore/actions/workflows/release.yml"><img src="https://github.com/tomermayost/pdf2musescore/actions/workflows/release.yml/badge.svg" alt="CI Build" height="20"></a>
  <a href="https://github.com/liebharc/homr"><img src="https://img.shields.io/badge/OMR%20Engine-homr%200.7%2B-4338CA" alt="OMR Engine: homr 0.7+" height="20"></a>
</p>

**By Tomer Mayost**

Convert sheet music PDFs and photos (`.png`, `.jpg`, `.webp`, `.bmp`, `.tif`) into editable **MuseScore 4 (`.mscz`)** and **MusicXML (`.musicxml`)** files — **100% free, runs locally on your PC, no account, no page limits, and no Python or Java setup**.

> 👉 **[Get it from Microsoft Store (Recommended — Signed, Zero SmartScreen)](https://apps.microsoft.com/detail/9N6NCBWM3BHT)** · **[Standalone `.exe` Installer (Latest Release)](https://github.com/tomermayost/pdf2musescore/releases/latest)** · 🌐 **[Website](https://tomermayost.github.io/pdf2musescore/)** · **[Changelog](CHANGELOG.md)** · **[Architecture](ARCHITECTURE.md)** · **[Discussions](https://github.com/tomermayost/pdf2musescore/discussions)**

**Quick Navigation:** [Examples](#real-conversion-examples-before--after) · [Comparison](#why-pdf-to-musescore) · [Key Features](#key-features) · [Honest Expectations](#what-works-best-honest-expectations) · [Download & Quick Start](#download--installation-no-python-or-java-required) · [Parameters](#engine--score-parameters) · [Configuration](#configuration) · [Development](#development-architecture--testing) · [Trust & Privacy](#code-signing-trust--privacy-policy)

![PDF to MuseScore Dark Studio Interface](docs/assets/ui-dark.png)

<details>
<summary>Preview Light Studio Theme &amp; Optional Instrument / Clef / Transpose Drawer</summary>

![PDF to MuseScore Light Studio Interface with Instrument, Clef and Transpose options](docs/assets/ui-light.png)

</details>

---

## Real Conversion Examples (Before → After)

### Full Score (Conductor) — Beethoven Violin Concerto in D Major, Op. 61 (Opening)

Converted directly on local CPU using **Full Score (Conductor)** mode from the public-domain [Mutopia Project](https://www.mutopiaproject.org/) score into an editable 13-staff `.mscz` conductor score opened in MuseScore 4:

![Before and After: Original Beethoven Violin Concerto Op. 61 Full Score PDF compared with Editable MuseScore 4 output](docs/assets/before-after-fullscore.png)

Notice how `pdf2musescore` aligns all **13 orchestral staves**, distinguishes **keyed Winds/Strings (D major), transposing `Clarinetti in A` (1♭), and keyless `Corni`/`Trombe`/`Timpani`**, and preserves **multi-voice woodwind writing, slurs, ties, `Allegro, ma non troppo` tempo, and dynamics** cleanly on one synchronized system.

### Single Part — Bach Cello Suite No. 2 (Prélude)

Converted directly on local CPU from the public-domain **Bach Cello Suite No. 2 (Prélude)** scan into an editable `.mscz` score opened in MuseScore 4:

![Before and After: Original Bach Cello Suite No. 2 PDF compared with Editable MuseScore 4 output](docs/assets/before-after-bach.png)

Notice how `pdf2musescore` preserves the **bass clef, D minor key signature (B♭), 3/4 time signature, slurs, ties, stems, beams, and flowing measure layout** (stripping forced PDF line breaks while preserving multi-piece section boundaries and sanitizing slurs/tuplets/tremolos so MuseScore 4 imports cleanly).

---

## Why PDF to MuseScore?

| Feature | **PDF to MuseScore** | MuseScore Online Import | Audiveris | Paid Scanners *(PlayScore 2 / ScanScore / PhotoScore)* |
|---|---|---|---|---|
| **Price** | **100% Free & Open Source** | Free tier capped / Pro needed | Free & Open Source | Paid / Subscription |
| **Account Required?** | **No** | Yes (MuseScore.com) | No | Usually / License key |
| **Privacy / Offline** | **100% Local on CPU** | Uploads PDF to cloud | Local | Local or cloud |
| **Page / Score Limits** | **Unlimited** | Limited on free tier | Unlimited | Page limits on trials |
| **Windows Setup** | **Microsoft Store (1-Click) or `.exe` Installer** | Built into MuseScore | Requires Java runtime | Standard installer |
| **Direct `.mscz` Output** | **Yes** *(plus `.musicxml`)* | Yes | Exports MusicXML first | Exports MusicXML first |
| **Batch Queue & Multi-Piece** | **Built-in** *(Separate files or Combined)* | One file at a time | Manual batch CLI | Varies / Pro tier |
| **Transpose & Clef Fix** | **Built-in before export** | Edit after import | Edit after import | Varies |
| **Full Score & Auto Instruments** | **Conductor mode + `musicxml-instruments`** | Basic / `Voice` default | Manual setup | Varies |

---

## Key Features

- **Three Tailored Score Modes:**
  - **Single Part:** Optimized at crisp **400 DPI** for solo, instrumental, vocal, piano, and multi-piece songbooks/etudes — detecting mid-page piece/movement titles, preserving section line breaks, resetting tempo across pieces, and aligning margin instrument names after system repair.
  - **Multiple Parts (Batch):** Queue multiple PDFs or photos at once and export **Separate Files** (`.mscz` / `.musicxml` per file) by default, or select **Combine into One Part** to chain movements/pages into a single score.
  - **Full Score (Conductor):** Renders dense 20–35+ staff orchestral and concert-band scores at **500 DPI / 3840 px** with native-scale barline-chunked OMR, coordinate-free overlap stitching, repeat/volta/structural barline synchronization across all staves and rest parts, `musicxml-instruments` resolution (plural brass/strings, Section Strings, Piano fallback instead of `Voice`), keyless `Timpani` (`fifths=0`) preservation, and normalized unpitched percussion staves.
- **Direct Image Input & Context-Aware Page Picker:** Drag and drop a PDF or sheet-music photo (`.png`, `.jpg`, `.webp`, `.bmp`, `.tif`) onto the window — smartphone EXIF rotation and transparent PNGs are handled automatically, and multi-page PDFs surface live page navigation (`◀` / `▶` or `←` / `→`) plus **Pick / Include page** range controls (`2-3, 5`).
- **One-Click Scan Presets:** Choose **Clean PDF** (`400` DPI; `500` DPI in Full Score), **Faded Scan** (enhances washed-out photocopies + auto-deskew), or **Phone Photo** (adaptive shadow removal + auto-deskew).
- **Clean, Progressive Studio UI:** Optional **Instrument**, **Clef**, and **Transpose** (`−` / `+` half-steps with live musical interval hints like `+2 (Up M2 · B♭)`) live in a collapsible **Instrument, Clef & Transpose** drawer with a live summary badge. **Advanced AI & Layout Settings** and the **Activity Log** (with clickable **All / Warnings / Errors** filter pills) stay neatly tucked away until needed.
- **MuseScore 4 Sanitization & Unicode Safety:** Pairs unclosed slurs, repairs incomplete/spurious tuplets (including 3:2 triplets), resolves colliding dynamics, balances multi-voice measures, trims cautionary system-end key/time stubs, sets the score title from your filename, and handles non-ASCII folders reliably.
- **Local `homr` 0.7+ & RapidOCR Intelligence:** Recognizes notes, slurs, ties, tied accidentals, dynamics, compound meters (`12/8`, `6/4`, `3/4`, `2/4`), mid-piece tempo changes via a barline-aware `TempoTracker` state machine (including repeated `♩ = 60` after `rit.`), boxed/unboxed rehearsal marks, expression text (`rit.`, `tranq.`, `a tempo`), and mid-page section headings — paired with an in-app **✦ Tips & Limits** (`F1`) guide and opt-in privacy-sanitized **Feedback** / crash reporting.

---

## What Works Best (Honest Expectations)

Optical music recognition (OMR) saves hours of manual engraving, and knowing what local AI excels at — and what it safely skips — helps you get clean scores fast:
- **Works best on:** **5-line printed staves** (crisp digital PDFs, solo/piano parts, **Multiple Parts (Batch)** queues, and multi-staff band & orchestral scores using **Full Score (Conductor)** mode), notes, rhythms, beams, ties, slurs, repeats & voltas, dynamics, key/time signatures, transpositions (preserving keyless Timpani), mid-page section titles, OCR tempo markings, and rehearsal marks — plus light photocopies (**Faded Scan**) and clear smartphone shots (**Phone Photo**).
- **Current `homr` AI limitations** *(it's completely fine if your score includes hairpins, fermatas, or single-line percussion — the rest of the score still converts normally; those items are simply skipped during scanning for now and can be added in MuseScore 4 afterward)*:
  - **Single-line percussion staves** — currently skipped by `homr` (e.g., Bass Drum, Cymbals, Tam-tam; 5-line percussion staves still convert)
  - **Hairpins** — crescendo (`<`) and decrescendo (`>`) wedges are safely skipped during scanning
  - **Fermatas / pauses** — skipped during scanning without affecting surrounding notes
  - **Handwritten sheet music** — handwritten manuscripts and blurry, low-contrast photos are not supported
- **Quick expectations:** Dense full scores may still need minor touch-ups in MuseScore 4 after import (such as intricate divisi passages, overlapping vocal lyrics/chords, ornaments, or dense ledger-line chords). Open this guide anytime inside the app via **✦ Tips & Limits** (`F1`).

---

## Download & Installation (No Python or Java Required)

### Option 1 — Microsoft Store *(Recommended)*
- Install **[PDF2MuseScore from the Microsoft Store](https://apps.microsoft.com/detail/9N6NCBWM3BHT)** (supports **Windows 10 Home and upwards & Windows 11**, 64-bit).
- **Microsoft-signed:** Installs with **zero Windows SmartScreen warnings** and updates automatically through the Microsoft Store.
- On first launch, the app downloads the open-source `homr` and `RapidOCR` ONNX AI models once (~180 MB) and caches them locally in `%LOCALAPPDATA%\pdf2musescore\models`.

### Option 2 — Standalone GitHub Installer (`.exe`)
- Download **`pdf2musescore-<version>-setup-x64.exe`** from the **[Latest GitHub Release](https://github.com/tomermayost/pdf2musescore/releases/latest)** (or browse [All Releases](https://github.com/tomermayost/pdf2musescore/releases)).
- During setup, the installer downloads the `homr` and `RapidOCR` ONNX AI models once (~180 MB) into `%LOCALAPPDATA%\pdf2musescore\models` (with automatic startup fallback for offline installs). Built-in update checks verify installer downloads against `SHA256SUMS.txt`.
- **Windows SmartScreen note:** Standalone GitHub `.exe` releases are currently **unsigned** (see [Code Signing, Trust & Privacy Policy](#code-signing-trust--privacy-policy)), so Windows SmartScreen may show *"Windows protected your PC"*. For zero SmartScreen warnings, install via **Option 1 (Microsoft Store)**, or click **More info** → **Run anyway** after verifying the checksum/provenance below.

### Quick Start
1. Launch **PDF to MuseScore** from the Start Menu (or Desktop shortcut).
2. **Load & Preview:** Drag and drop one or more PDFs or photos onto the window, or click **Load File...** (`Ctrl+O`). For multi-page PDFs, flip through pages (`←` / `→`) and optionally click **Pick / Include page** or type a range (`2-3, 5`), then pick **Clean PDF**, **Faded Scan**, or **Phone Photo**.
3. **Score Setup & Convert:** Select **Single Part**, **Multiple Parts (Batch)** (*Separate Files* or *Combine into One Part*), or **Full Score (Conductor)**. Optionally expand **Instrument, Clef & Transpose** or **Advanced AI & Layout Settings**, then click **Convert & Save** (`Ctrl+Enter`). Click **Open in MuseScore** or **Show Folder** when finished, press `F1` for **✦ Tips & Limits**, or toggle **🌙 Dark / ☀ Light** anytime.

### System Requirements

- **OS:** Windows 10 (Home and upwards) or Windows 11 (64-bit)
- **CPU:** x86-64 processor with **SSE4.2 & AVX2** support (Intel 4th-gen Core 2013+ / AMD 2015+)
- **RAM:** **8 GB recommended** (4 GB minimum — on 4 GB machines, close other apps or lower **Scan Quality (DPI)** to `200`)
- **Disk Space:** ~500 MB free (~220 MB app + ~190 MB cached AI models + temporary work files)

### Verifying Your Download (`SHA256SUMS.txt` & Build Provenance)

Every public CI release is built automatically on GitHub-hosted Windows runners and publishes both `SHA256SUMS.txt` and a cryptographic [GitHub Build Provenance Attestation](https://docs.github.com/en/actions/security-for-github-actions/using-artifact-attestations):

```powershell
# Verify SHA-256 hash matches the value in SHA256SUMS.txt from the release page
Get-FileHash .\pdf2musescore-<version>-setup-x64.exe -Algorithm SHA256

# Optional (if GitHub CLI is installed): verify CI provenance against this repository
gh attestation verify .\pdf2musescore-<version>-setup-x64.exe --repo tomermayost/pdf2musescore
```

---

## Engine & Score Parameters

All parameters are accessible in **Score Setup** (hover over any label or control for mode-aware tooltips with defaults and examples, or click **Reset**):

### PDF Rendering, Image Preprocessing & AI Engine
| Parameter | Default | Examples | Description & When to Adjust |
|---|---|---|---|
| **Scan Quality (DPI)** (`render_dpi`) | `400` | `200` (faster / low RAM), `300` (lighter), `400` (recommended default), `500` (Full Score / tiny print) | Controls PDF rendering resolution (`100`–`600`; automatically switches to `500` in **Full Score (Conductor)** mode). Keep at `400` for crisp accuracy on standard and dense parts, lower to `300` or `200` for lower RAM/faster scans, or try `500`–`600` for miniature print. |
| **Page Cleanup** (`preprocess_mode`) | `auto` | `auto`, `faded`, `binarize`, `none` | Prepares challenging scans before OMR:<br>• **`auto`** *(default)*: Best for clean digital PDFs.<br>• **`faded`**: Boosts light or washed-out photocopy ink.<br>• **`binarize`**: Adaptive black & white cleanup for phone camera shadows.<br>• **`none`**: Uses the rendered image unmodified. |
| **Straighten Tilted Page** (`deskew`) | `False` | `Off` (normal), `On` (crooked scans) | Automatically straightens rotated or crooked staff lines before recognition. |
| **Reading Thoroughness (px)** (`segnet_step_size`) | `320` | `320` (normal), `240` (more careful), `160` (most careful, slower) | Controls segmentation tile overlap (`80`–`320`). Lower values overlap tiles more closely on crowded pages. |
| **Smallest Note Size (px)** (`min_notehead_size`) | `4` | `3` (keep tiny grace notes), `4` (normal), `6` (ignore paper dust) | Minimum black blob size (`2`–`12`) treated as a notehead. |
| **Full Score Width (px)** (`full_score_target_width`) | `3840` | `3840` (20–35 staves), `2880` (faster), `4400` (very dense) | Shown in **Full Score (Conductor)** mode (`1920`–`4800` px). Controls horizontal resolution fed into full-score staff detection and chunking. |

### Score Modes & Post-Processing (MusicXML / MuseScore)
| Parameter | Default | Examples | Description & When to Adjust |
|---|---|---|---|
| **Score Mode** | `Single Part` | `Single Part`, `Multiple Parts (Batch)`, `Full Score (Conductor)` | Choose **Single Part** for one score/part, **Multiple Parts (Batch)** to queue multiple files (*Separate Files* or *Combine into One Part*), or **Full Score (Conductor)** for multi-staff band/orchestral conductor scores. |
| **Transpose (Half-Steps)** (`transpose_semitones`) | `0` | `0` (original), `+2` (B♭ Trumpet/Clarinet/Tenor Sax), `-12` / `+12` (±1 octave) | Available in **Single Part** / **Batch** modes inside **Instrument, Clef & Transpose**. Transposes notes and key signatures by `-24` to `+24` semitones. |
| **Clef** (`clef_override`) | `auto` | `auto`, `treble`, `bass`, `alto`, `tenor` | Available in **Single Part** / **Batch** modes inside **Instrument, Clef & Transpose**. Overrides misread clefs when needed. |
| **Instrument** (`instrument_name`) | `auto` | `auto`, `Piano`, `Trombone`, `Violin`, `Flute`, `Trumpet`, `Cello` | Available in **Single Part** / **Batch** modes inside **Instrument, Clef & Transpose**. Sets part name and MIDI playback sound in MuseScore. |
| **Keep Original Line Breaks** (`keep_line_breaks`) | `False` | `Off` (auto-flow), `On` (lock to PDF) | When off *(recommended)*, removes forced PDF line/page breaks so MuseScore flows measures naturally (while still keeping detected multi-piece section breaks). |

---

## Configuration

Optional `%APPDATA%\pdf2musescore\config.toml`, overridable via `PDF2MSCZ_<KEY>` environment variables:

| Key | Default | Description |
|---|---|---|
| `log_level` | `INFO` | Application log verbosity (`DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL`) |
| `third_party_log_level` | `INFO` | Verbosity for third-party libraries (`homr`, `RapidOCR`, Python warnings) |
| `log_dir` | `%LOCALAPPDATA%\pdf2musescore\logs` (or `tmp/logs` in dev) | Rotating diagnostic & crash log directory |
| `work_dir` | `%LOCALAPPDATA%\pdf2musescore\work` (or `tmp/work` in dev) | Temporary conversion working directory |
| `models_dir` | `%LOCALAPPDATA%\pdf2musescore\models` (or `tmp/models` in dev) | Version-scoped cache for `homr` & `RapidOCR` ONNX weights |
| `musescore_path` | auto-detect | Explicit path to `MuseScore4.exe` |
| `render_dpi` | `400` | Default PDF rendering DPI for Single/Batch modes |
| `check_updates` | `true` | Check GitHub Releases on startup (`false` to disable; Store MSIX builds link to Microsoft Store) |
| `bug_report_url` | `https://pdf2musescore-bug-report.tomermayost.workers.dev` | Opt-in privacy-sanitized bug-report & **Feedback** proxy endpoint (`""` opens pre-filled GitHub Issues in browser instead) |

---

## Development, Architecture & Testing

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for full pipeline diagrams, module responsibilities, test environment variables, and release engineering details, and **[workers/README.md](workers/README.md)** for Cloudflare Worker & private triage vault setup.

Requires Python 3.11+ (3.12 recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Run unit tests (enforces >= 85% branch coverage gate; writes to tmp/coverage_html/)
pytest tests/unit

# Run Cloudflare Worker tests
node --test workers/bug_report_worker.test.mjs

# Launch GUI from source
.\.venv\Scripts\python.exe -m pdf2musescore
```

### Building the Windows Installer & Microsoft Store MSIX

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
# Optional (requires Windows 10/11 SDK makeappx.exe; built automatically in GitHub Actions):
powershell -ExecutionPolicy Bypass -File .\packaging\build_msix.ps1
```

Outputs in `tmp/dist/`:
- `tmp/dist/pdf2musescore/pdf2musescore.exe` — standalone portable bundle
- `tmp/dist/pdf2musescore-<version>-setup-x64.exe` — Inno Setup Windows installer
- `tmp/dist/pdf2musescore-<version>-x64.msix` — Microsoft Store MSIX package

---

## Code Signing, Trust & Privacy Policy

- **Signing & Update Integrity:** The official **[Microsoft Store](https://apps.microsoft.com/detail/9N6NCBWM3BHT)** edition is **Microsoft-signed** (zero SmartScreen warnings). Standalone `.exe` GitHub installers are currently **unsigned** while the project builds community traction to qualify for free open-source code signing via [SignPath Foundation](https://signpath.org/) (already wired in `.github/workflows/release.yml`). Every CI release publishes `SHA256SUMS.txt` and GitHub build provenance attestations, and the standalone auto-updater enforces HTTPS allowlisting plus mandatory `SHA256SUMS.txt` hash verification before launching any update.
- **Security Policy:** See **[SECURITY.md](SECURITY.md)** for supported versions and private vulnerability reporting.
- **Committers and Reviewers:** [Tomer Mayost](https://github.com/tomermayost)
- **Privacy Policy:** PDF rendering, `homr` AI recognition, RapidOCR, and MuseScore export run 100% locally on your PC — your sheet music is never uploaded automatically. Network access is strictly limited to:
  1. **Startup Update Check:** A read-only HTTPS check against GitHub Releases to notify if a newer version exists (sends zero user data, fails quietly offline, disableable via `check_updates = false` or `PDF2MSCZ_CHECK_UPDATES=false`).
  2. **Explicit Update Action:** Downloading the SHA-256-verified GitHub installer in standalone builds (or opening the official Microsoft Store page in Store MSIX builds) only when you click **Yes**.
  3. **One-Time AI Model Download:** Downloading open-source `homr` and `RapidOCR` ONNX model weights once into `%LOCALAPPDATA%\pdf2musescore\models`.
  4. **Opt-In Diagnostic Bug Reports & Feedback:** Sent via our Cloudflare Worker proxy (`bug_report_url`) **only** when you review the locally redacted preview (with usernames, folders, and filenames scrubbed) and click **Send Bug Report** / **Send Feedback**. If — and only if — you explicitly tick the optional debug-file attachment box to help reproduce a conversion issue, that file is routed to a private maintainer triage vault and automatically deleted after 14 days. Set `bug_report_url = ""` to disable Worker submissions completely.

---

## License & Credits

- Released under the **[GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)](LICENSE)**. Copyright (c) 2026 Tomer Mayost.
- Powered by **[homr](https://github.com/liebharc/homr)** (`AGPL-3.0`) for deep-learning optical music recognition, **[musicxml-instruments](https://github.com/tomermayost/musicxml-instruments)** (`MIT`) for instrument/transposition resolution, **[RapidOCR](https://github.com/RapidAI/RapidOCR)** (`Apache-2.0`), [pypdfium2](https://github.com/pypdfium2-team/pypdfium2), [OpenCV](https://opencv.org/), [ONNX Runtime](https://onnxruntime.ai/), and [MuseScore](https://musescore.org/) for `.mscz` export.
