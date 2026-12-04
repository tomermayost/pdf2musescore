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

> 👉 **[Get it from Microsoft Store (Recommended — Signed, Zero SmartScreen)](https://apps.microsoft.com/detail/9N6NCBWM3BHT)** · **[Standalone `.exe` Installer (Latest Release)](https://github.com/tomermayost/pdf2musescore/releases/latest)** · 🌐 **[Website](https://tomermayost.github.io/pdf2musescore/)** · **[All Releases & Checksums](https://github.com/tomermayost/pdf2musescore/releases)** · **[Ask Questions in Discussions](https://github.com/tomermayost/pdf2musescore/discussions)**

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

Notice how `pdf2musescore` aligns all **13 orchestral staves**, distinguishes **keyed Winds/Strings (D major), transposing `Clarinetti in A` (1♭), and unkeyed `Corni`/`Trombe`/`Timpani`**, and preserves **multi-voice woodwind writing, slurs, ties, `Allegro, ma non troppo` tempo, and dynamics** cleanly on one synchronized system.

### Single Part — Bach Cello Suite No. 2 (Prélude)

Converted directly on local CPU from the public-domain **Bach Cello Suite No. 2 (Prélude)** scan into an editable `.mscz` score opened in MuseScore 4:

![Before and After: Original Bach Cello Suite No. 2 PDF compared with Editable MuseScore 4 output](docs/assets/before-after-bach.png)

Notice how `pdf2musescore` preserves the **bass clef, D minor key signature (B♭), 3/4 time signature, slurs, ties, stems, beams, and flowing measure layout** (stripping forced PDF line breaks and sanitizing slurs/tuplets/tremolos so MuseScore 4 imports cleanly).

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
| **Transpose & Clef Fix** | **Built-in before export** | Edit after import | Edit after import | Varies |

---

## Key Features

- **Direct Image Input & Drag-and-Drop:** Drop a PDF or sheet-music photo (`.png`, `.jpg`, `.webp`, `.bmp`, `.tif`) straight onto the window — smartphone EXIF rotation and transparent PNGs are handled automatically.
- **Live Sheet-Music Preview & Context-Aware Page Picker:** For multi-page PDFs, page navigation (`◀` / `▶` or `←` / `→`) and **Pick / Include page** controls appear automatically (or type ranges like `2-3, 5`), staying tucked away for single-page photos and scores.
- **One-Click Scan Presets:** Choose **Clean PDF**, **Faded Scan** (enhances light photocopies + auto-deskews), or **Phone Photo** (adaptive shadow removal + auto-deskew) — no guesswork required.
- **Single Part & Full Score (Conductor) Modes:** Switch between solo/individual parts and dense multi-staff conductor scores (20–35+ staves) powered by native-scale barline-chunked OMR, skew-aware measure alignment, coordinate-free overlap stitching, tied accidental preservation, automatic written instrument detection & Piano fallback (replacing `homr`'s default `Voice` instrument), accurate MIDI playback & transpositions, and normalized unpitched percussion staves.
- **Clean, Progressive Score Setup:** Optional **Instrument**, **Clef**, and **Transpose** (`−` / `+` half-steps with live musical hints like `+2 (Up M2 · B♭)`) live in a collapsible **Instrument, Clef & Transpose** drawer with a live summary badge, while **Advanced AI & Layout Settings** and **Activity Log** stay collapsed until needed.
- **MuseScore 4 Sanitization & Unicode Path Safety:** Cleans unclosed slurs, malformed/spurious tuplets, colliding dynamics, overfull/multi-voice measures, cautionary system-end key/time stubs, and problematic tremolos from raw OMR output, sets the score title from your saved filename, and handles non-ASCII folders reliably.
- **Powered by `homr` 0.7+ & RapidOCR:** Runs ONNX Runtime locally on CPU — recognizing notes, slurs, ties, dynamics, compound meters (`12/8`, `6/4`, `3/4`, `2/4`), OCR tempo markings (including mid-piece changes), boxed/unboxed rehearsal marks, expression text (`rit.`, `tranq.`, `a tempo`), beams, and multi-page scores, with built-in privacy-sanitized **Feedback** / crash reporting.

---

## What Works Best (Honest Expectations)

Optical music recognition (OMR) has come a long way, and setting clear expectations saves frustration:
- **Works best on:** **5-line printed staves** (crisp digital PDFs, solo/chamber/piano parts, and multi-staff band & orchestral scores using **Full Score (Conductor)** mode), notes, rhythms, dynamics, key/time signatures, transpositions, OCR tempo markings, and rehearsal marks — plus slightly faded photocopies (**Faded Scan**) and clear smartphone shots (**Phone Photo**).
- **Current `homr` AI limitations** *(it's completely fine if your score includes hairpins, fermatas, or single-line percussion — the rest of the score still converts normally; those items are simply skipped during scanning for now and can be added in MuseScore 4 afterward)*:
  - **Single-line percussion staves** — currently skipped by `homr` (e.g., Bass Drum, Cymbals, Tam-tam; 5-line percussion staves still convert)
  - **Hairpins** — crescendo (`<`) and decrescendo (`>`) wedges are safely skipped during scanning
  - **Fermatas / pauses** — skipped during scanning without affecting surrounding notes
  - **Handwritten sheet music** — handwritten manuscripts and blurry, low-contrast photos are not supported
- **Quick expectations:** Dense full scores may still need minor touch-ups in MuseScore 4 after import (such as intricate divisi passages, overlapping vocal lyrics/chords, ornaments, or dense ledger-line chords). You can open this guide anytime inside the app via **✦ Tips & Limits** (`F1`).

---

## Download & Installation (No Python or Java Required)

### Option 1 — Microsoft Store *(Recommended)*
- Install **[PDF2MuseScore from the Microsoft Store](https://apps.microsoft.com/detail/9N6NCBWM3BHT)** (supports **Windows 10 Home and upwards & Windows 11**, 64-bit).
- **Microsoft-signed:** Installs directly with **zero Windows SmartScreen warnings** and stays up to date automatically through the Microsoft Store.
- On first launch, the app automatically downloads the open-source `homr` and `RapidOCR` ONNX AI models once (~180 MB) and caches them locally in `%LOCALAPPDATA%\pdf2musescore\models`.

### Option 2 — Standalone GitHub Installer (`.exe`)
- Download **`pdf2musescore-<version>-setup-x64.exe`** from the **[Latest GitHub Release](https://github.com/tomermayost/pdf2musescore/releases/latest)** (or browse [All Releases](https://github.com/tomermayost/pdf2musescore/releases)).
- During installation, the Setup Wizard downloads the open-source `homr` and `RapidOCR` ONNX AI models once (~180 MB) into `%LOCALAPPDATA%\pdf2musescore\models` (with automatic startup download fallback for offline installs).
- **Windows SmartScreen note:** Standalone GitHub `.exe` releases are currently **unsigned** (see [Code Signing & Trust](#code-signing-trust--privacy-policy)), so Windows SmartScreen may show *"Windows protected your PC"*. For zero SmartScreen warnings, install via **Option 1 (Microsoft Store)** above, or click **More info** → **Run anyway** after verifying the checksum/provenance below.

### Quick Start
1. Launch **PDF to MuseScore** from the Start Menu (or Desktop shortcut).
2. **Load & Preview:** Drag and drop a sheet music PDF or photo directly onto the window, or click the preview pane / **Load File...** (`Ctrl+O`, becomes **Change File...** once loaded). For multi-page PDFs, flip through pages (`←` / `→`) and optionally click **Pick / Include page** or type a range (e.g. `2-3`), then select **Clean PDF**, **Faded Scan**, or **Phone Photo**.
3. **Score Setup & Convert:** Choose **Single Part** or **Full Score (Conductor)**, optionally expand **Instrument, Clef & Transpose** or **Advanced AI & Layout Settings** (both show live summary badges when customized), then click **Convert & Save** (`Ctrl+Enter`). When finished, click **Open in MuseScore** or **Show Folder** in the completion popup or inline banner. Toggle **🌙 Dark / ☀ Light** anytime in the top right.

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

All parameters are available directly in **Score Setup** (choosing **Score Mode**, expanding **Instrument, Clef & Transpose**, or expanding **Advanced AI & Layout Settings** — hover over any label or input box for tooltips with defaults and examples, or click **Reset**):

### PDF Rendering, Image Preprocessing & AI Engine
| Parameter | Default | Examples | Description & When to Adjust |
|---|---|---|---|
| **Scan Quality (DPI)** (`render_dpi`) | `400` | `200` (faster / low RAM), `300` (lighter), `400` (recommended default), `500` (Full Score / tiny print) | Controls how closely the app zooms in on each PDF page (`100`–`600`; automatically bumped to `500` in **Full Score (Conductor)** mode). Keep at `400` for crisp accuracy on standard and dense sheet music, lower to `300` or `200` for faster conversion/low RAM, or try `500` for very tiny print. |
| **Page Cleanup** (`preprocess_mode`) | `auto` | `auto`, `faded`, `binarize`, `none` | Helps the app read difficult scans:<br>• **`auto`** *(default)*: Best for normal, clean PDFs.<br>• **`faded`**: Darkens light or washed-out ink (great for old photocopies or faded scans).<br>• **`binarize`**: Turns the page pure black & white (great for phone camera photos with shadows).<br>• **`none`**: Uses the page picture as-is without any cleanup. |
| **Straighten Tilted Page** (`deskew`) | `False` | `Off` (normal), `On` (straighten crooked scans) | Check this box if the sheet music was scanned or photographed slightly crooked. The app will automatically straighten the staff lines before reading the notes. |
| **Reading Thoroughness (px)** (`segnet_step_size`) | `320` | `320` (normal speed), `240` (more careful), `160` (most careful, slower) | The app reads the page in overlapping squares (`80`–`320`). Lower numbers (`240` or `160`) make the squares overlap more so notes near the edges aren't missed — helpful on crowded pages, though it takes a little longer. |
| **Smallest Note Size (px)** (`min_notehead_size`) | `4` | `3` (keep tiny grace notes), `4` (normal), `6` (ignore paper dust/specks) | Controls the smallest black dot (`2`–`12`) the app treats as a musical note. Lower to `3` if small grace notes are being missed; raise to `6` if dusty spots on the paper are turning into extra fake notes. |
| **Full Score Width (px)** (`full_score_target_width`) | `3840` | `3840` (4K wide), `2560`–`4800` | Shown when **Full Score (Conductor)** mode is selected. Controls the horizontal target resolution used when rendering dense multi-staff conductor pages. |

### Score Post-Processing (MusicXML / MuseScore)
| Parameter | Default | Examples | Description & When to Adjust |
|---|---|---|---|
| **Score Mode** (`full_score`) | `Single Part` | `Single Part`, `Full Score (Conductor)` | Keep **Single Part** for solo/monophonic/piano parts. Switch to **Full Score (Conductor)** for multi-staff ensemble or orchestral scores to align staves and auto-detect instruments & playback transpositions. |
| **Transpose (Half-Steps)** (`transpose_semitones`) | `0` | `0` (keep original), `+2` (for B♭ Trumpet/Clarinet/Tenor Sax), `-12` (down 1 octave), `+12` (up 1 octave) | Available in **Single Part** mode inside **Instrument, Clef & Transpose**. Moves every note and the key signature up or down by the number of half-steps (`-24` to `+24`) you enter. |
| **Clef** (`clef_override`) | `auto` | `auto`, `treble`, `bass`, `alto`, `tenor` | Available in **Single Part** mode inside **Instrument, Clef & Transpose**. Keep at `auto` to use whatever clef is printed on the page, or pick a clef if the scan misread the clef sign. |
| **Instrument** (`instrument_name`) | `auto` | `auto`, `Piano`, `Trombone`, `Violin`, `Flute`, `Trumpet`, `Cello` | Available in **Single Part** mode inside **Instrument, Clef & Transpose**. Sets the instrument name and playback sound in MuseScore. *(Note: the score title is set automatically from the filename you choose when saving.)* |
| **Keep Original Line Breaks** (`keep_line_breaks`) | `False` | `Off` (auto-flow), `On` (lock breaks to PDF) | When turned off *(recommended)*, removes forced system and page breaks so MuseScore flows measures neatly across lines and pages. Turn on only if you want every line and page to break in the exact same places as the original PDF. |

---

## Development & Testing

Requires Python 3.11+ (3.12 recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

Run from source:
```powershell
.\.venv\Scripts\python -m pdf2musescore
```

Coverage report: `tmp/coverage_html/index.html` (minimum coverage gate: 85%).

## Building the Windows Installer & Microsoft Store MSIX

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
# Optional (requires Windows 10/11 SDK makeappx.exe; built automatically in GitHub Actions):
powershell -ExecutionPolicy Bypass -File .\packaging\build_msix.ps1
```

Outputs in `tmp/dist/`:
- `tmp/dist/pdf2musescore/pdf2musescore.exe` — standalone portable folder
- `tmp/dist/pdf2musescore-<version>-setup-x64.exe` — Windows Setup Wizard installer
- `tmp/dist/pdf2musescore-<version>-x64.msix` — Microsoft Store MSIX package (when `packaging/build_msix.ps1` is run)

## Configuration

Optional `%APPDATA%\pdf2musescore\config.toml`, overridable by environment variables `PDF2MSCZ_<KEY>`:

| Key | Default | Description |
|---|---|---|
| `log_level` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL` |
| `third_party_log_level` | `INFO` | Verbosity for third-party libraries (`homr`, `RapidOCR`, warnings) |
| `log_dir` | `%LOCALAPPDATA%\pdf2musescore\logs` (or `tmp/logs` in dev) | Rotating log files |
| `work_dir` | `%LOCALAPPDATA%\pdf2musescore\work` (or `tmp/work` in dev) | Temporary working directory |
| `models_dir` | `%LOCALAPPDATA%\pdf2musescore\models` (or `tmp/models` in dev) | Version-scoped local cache for `homr` & `RapidOCR` ONNX weights (auto-updates when engines upgrade) |
| `musescore_path` | auto-detect | Path to `MuseScore4.exe` |
| `render_dpi` | `400` | PDF page rendering DPI for OMR |
| `check_updates` | `true` | Silently check GitHub Releases on startup (`false` to disable; Store MSIX builds link to Microsoft Store instead of `.exe`) |
| `bug_report_url` | `https://pdf2musescore-bug-report.tomermayost.workers.dev` | Opt-in privacy-sanitized bug-report & **Feedback** proxy endpoint (set to `""` to open pre-filled GitHub Issues in your browser instead) |

---

## Code Signing, Trust & Privacy Policy

- **Signing Status:** The official **[Microsoft Store](https://apps.microsoft.com/detail/9N6NCBWM3BHT)** edition is **Microsoft-signed** and installs with zero SmartScreen warnings. Standalone `.exe` GitHub installers are currently **unsigned** while the project builds community traction to qualify for free open-source code signing via [SignPath Foundation](https://signpath.org/) (our CI pipeline already supports SignPath integration once approved). Every release publishes `SHA256SUMS.txt` and GitHub build provenance attestations from public GitHub Actions workflows.
- **Committers and Reviewers:** [Tomer Mayost](https://github.com/tomermayost)
- **Privacy Policy:** This program will not transfer personal information or your sheet music PDFs to external servers. Network access is strictly limited to: (1) a read-only check on startup against GitHub Releases to notify the user if a newer version exists (which sends no user data, fails quietly offline, and can be disabled via `check_updates = false` or `PDF2MSCZ_CHECK_UPDATES=false`), (2) optional update action only when the user explicitly clicks **Yes** (downloading the GitHub installer in standalone builds, or opening the official Microsoft Store page in Store MSIX builds — external installers are always disabled in Store builds), (3) downloading the open-source `homr` and `RapidOCR` ONNX AI model weights once during installation (or automatically on startup if missing) into `%LOCALAPPDATA%\pdf2musescore\models`, and (4) optional privacy-sanitized diagnostic bug reports or **Feedback** via our Cloudflare Worker proxy (`bug_report_url`) only when you explicitly review the sanitized preview and click **Send Bug Report** / **Send Feedback** (after a failure, prior crash notice, or clicking **Feedback** — never containing sheet music or personal paths, never sent automatically, and configurable/disableable by setting `bug_report_url = ""`).

---

## License & Credits

- Released under the **[GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)](LICENSE)**. Copyright (c) 2026 Tomer Mayost.
- Powered by **[homr](https://github.com/liebharc/homr)** (`AGPL-3.0`) for deep-learning optical music recognition, plus [pypdfium2](https://github.com/pypdfium2-team/pypdfium2), [OpenCV](https://opencv.org/), [ONNX Runtime](https://onnxruntime.ai/), and [MuseScore](https://musescore.org/) for `.mscz` export.
