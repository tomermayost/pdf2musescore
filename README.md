# PDF to MuseScore — Free AI PDF to MusicXML & MuseScore 4 Converter

<p>
  <a href="https://apps.microsoft.com/detail/9N6NCBWM3BHT"><img src="https://img.shields.io/badge/Microsoft%20Store-Free%20Signed%20Install-0078D4?logo=microsoft&logoColor=white" alt="Get PDF to MuseScore from Microsoft Store" height="22"></a>
  <a href="https://github.com/tomermayost/pdf2musescore/releases/latest"><img src="https://img.shields.io/github/v/release/tomermayost/pdf2musescore?label=Standalone%20.exe&color=2563EB" alt="Download Latest Standalone Windows Installer" height="22"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg" alt="License: AGPL-3.0-or-later" height="22"></a>
  <a href="https://github.com/tomermayost/pdf2musescore/actions/workflows/release.yml"><img src="https://github.com/tomermayost/pdf2musescore/actions/workflows/release.yml/badge.svg" alt="CI Build" height="22"></a>
</p>

Turn printed sheet music PDFs and phone photos (`.png`, `.jpg`, `.webp`, `.bmp`, `.tif`) into editable **MuseScore 4 (`.mscz`)** and **MusicXML (`.musicxml`)** scores on **Windows 10/11** — **100% free, open source (`AGPL-3.0-or-later`), powered locally on CPU by [`homr`](https://github.com/liebharc/homr) AI & bundled [`RapidOCR`](https://github.com/RapidAI/RapidOCR)** *(runs offline after a one-time ~150 MB `homr` model download; no account, no cloud uploads, no page limits, and no Python or Java setup)*.

> 👉 **[Install from Microsoft Store (Recommended — Microsoft-Signed, Zero SmartScreen)](https://apps.microsoft.com/detail/9N6NCBWM3BHT)** · **[Standalone `.exe` Installer (Unsigned, SHA-256 Attested)](https://github.com/tomermayost/pdf2musescore/releases/latest)**
> 🌐 [Website](https://tomermayost.github.io/pdf2musescore/) · [Changelog](CHANGELOG.md) · [Architecture](ARCHITECTURE.md) · [Discussions](https://github.com/tomermayost/pdf2musescore/discussions) · [Linux Help Wanted (#5)](https://github.com/tomermayost/pdf2musescore/issues/5)

### Real Local AI Conversion — Single Part (Digitally Engraved PDF, Default `400 DPI`, Zero Overrides)

Converted out of the box on local CPU from the public-domain (CC0-1.0) [OpenScore String Quartets](https://github.com/OpenScore/StringQuartets) digitally engraved PDF of **Elfrida Andrée — String Quartet in A major (Violin 1, Page 1)** directly into an editable `.mscz` opened in MuseScore 4:

![Before and After: Elfrida Andrée String Quartet in A major Violin 1 PDF converted to editable MuseScore 4 score](docs/assets/before-after-singlepart.png)

Preserves the **title (`String Quartet in A major`), `Violin 1` part & playback sound, treble clef, A major key signature (`3♯`), `Allegro` tempo, `dolce` expression, slurs, ties, staccatos, accent, `3`-measure rest, 17 of 18 printed dynamics (`f`/`sf`/`pp`/`p`/`ff`/`mf`), and all 59 measures (211 notes)** cleanly *(right-hand preview shows Page 1 of 2 auto-flowed output, M1–M57; one `f` is missed at M29 and one extra `f` is added at M37, composer/`I.` header, `<`/`>` hairpins, and `cresc.` text are omitted as documented under [Honest Expectations](#what-works-best-honest-expectations), and `C` normalizes to `4/4`)*.

### Clean Windows Studio Interface (Dark & Warm Paper Light Themes)

![PDF to MuseScore Dark Studio Interface](docs/assets/ui-dark.png)

<details>
<summary>Preview Warm Paper Light Studio Theme &amp; Optional Instrument / Clef / Transpose Drawer</summary>

![PDF to MuseScore Light Studio Interface with Instrument, Clef and Transpose options](docs/assets/ui-light.png)

</details>

---

## Why PDF to MuseScore?

| Feature | **PDF to MuseScore** | MuseScore Online Import | Audiveris | Paid Scanners *(PlayScore 2 / ScanScore / PhotoScore)* |
|---|---|---|---|---|
| **Price** | **100% Free & Open Source (`AGPL-3.0`)** | Free tier capped / Pro for heavy use | Free & Open Source | Paid / Subscription |
| **Account Required?** | **No** | Yes (MuseScore.com) | No | Usually / License key |
| **Privacy / Offline** | **100% Local on CPU** *(one-time ~150 MB model download)* | Uploads PDF to cloud | Local | Local or cloud |
| **Page / Score Limits** | **Unlimited** | Free-tier & ~30 MB file caps | Unlimited | Free/trial tiers capped or export-locked |
| **Windows Setup** | **Microsoft Store (Signed, 1-Click) or `.exe` (unsigned)** | Built into MuseScore | GitHub `.msi` installer *(bundled JRE, unsigned)* | Standard installer |
| **Direct `.mscz` Output** | **Yes** *(plus `.musicxml`)* | Yes | Exports MusicXML first | Exports MusicXML first |
| **Batch Queue & Multi-Piece** | **Built-in** *(Separate files or Combined)* | One file at a time | Manual CLI batch | Varies / Pro tier |
| **Transpose & Clef Fix** | **Built-in before export** | Edit after import | Edit after import | Varies |
| **Full Score & Auto Instruments** | **Conductor mode *(Experimental)* + `musicxml-instruments`** | Cloud OMR *(manual cleanup typical)* | Manual setup | Varies |

---

## Real Conversion Examples (Before → After)

### Full Score (Conductor) *(Experimental)* — Beethoven Violin Concerto in D Major, Op. 61 (Opening)

Converted directly on local CPU using **Full Score (Conductor)** mode *(Experimental — still in active development and may be unstable on dense or complex scores)* from the public-domain [Mutopia Project](https://www.mutopiaproject.org/) score into an editable 13-staff `.mscz` conductor score opened in MuseScore 4:

![Before and After: Original Beethoven Violin Concerto Op. 61 Full Score PDF compared with Editable MuseScore 4 output](docs/assets/before-after-fullscore.png)

Aligns all **13 orchestral staves**, distinguishes **keyed Winds/Strings (D major), transposing `Clarinetti in A` (1♭), and keyless `Corni`/`Trombe`/`Timpani`**, and preserves **multi-voice woodwind writing, slurs, ties, `Allegro, ma non troppo` tempo, and `p` dynamics** on one synchronized system *(source `dolce` text is omitted and `C` normalizes to `4/4`)*.

<details>
<summary>More Example — Historical Print Scan: Bach Cello Suite No. 2 (Courante, Page 3)</summary>

Converted directly on local CPU from the public-domain **Bach Cello Suite No. 2 (Page 3, *Courante*)** historical print scan at `400 DPI` with **Instrument** set to `Cello` *(showing Page 1 of 2 auto-flowed output in MuseScore 4)*:

![Before and After: Original Bach Cello Suite No. 2 PDF compared with Editable MuseScore 4 output](docs/assets/before-after-bach.png)

Preserves the **`Courante.` title, `Cello` (`Vc.`) part, bass clef, D minor key signature (B♭), 3/4 time signature, repeat barlines, slurs, ties, stems, and beams** cleanly *(note: on this dense historical scan, the mid-page `Sarabande.` heading and section break after the final Courante repeat on the bottom staff were missed and can be split quickly in MuseScore 4)*.

</details>

---

## Key Features

- **Three Score Modes:**
  - **Single Part:** Scans solo parts, piano pieces, and multi-song books at crisp **400 DPI** — automatically picking up opening movement headings and mid-page song titles, keeping separate pieces on fresh lines, and resetting tempo between songs.
  - **Multiple Parts (Batch):** Drop a folder of part PDFs or photos at once and save them as **Separate Files** (one `.mscz` per instrument) or click **Combine into One Part** to join pages/movements together.
  - **Full Score (Conductor) — `Experimental`:** *(Still in active development and may be unstable.)* Built for multi-staff band and orchestra conductor scores at **500 DPI**, working to align detected repeat bars, 1st/2nd endings, and double barlines across staves, assign real MuseScore playback sounds (Strings, Brass, Woodwinds, Timpani, and Drums — never defaulting to a vocal *"Voice"* sound), and respect keyless Timpani parts. Complex conductor scores may still show alignment or recognition glitches and need manual cleanup in MuseScore 4.
- **Drop PDFs or Phone Photos & Pick Pages Visually:** Drag and drop PDFs or photos (`.png`, `.jpg`, `.webp`, `.bmp`, `.tif`). Multi-page PDFs show a live page preview (`◀` / `▶` or `←` / `→`) to click **Pick / Include page** or type ranges like `2-3, 5`.
- **One-Click Scan Presets:** **Clean PDF** (`400` DPI; `500` DPI in Full Score), **Faded Scan** (darkens light photocopies + deskews), and **Phone Photo** (removes camera shadows + deskews).
- **Pre-Export Transpose, Clef & Instrument Fixes:** Expand **Instrument, Clef & Transpose** to step notes and key signatures up or down (`−` / `+` half-steps with hints like `+2 (Up M2 · B♭)`), while **Advanced AI & Layout Settings** and the **Activity Log** (**All / Warnings / Errors** filters) stay tucked away.
- **Clean MuseScore 4 Import:** Automatically fixes unclosed slurs, chorded/incomplete triplets, orphan grace notes, overlapping dynamics, multi-voice timing, and extra PDF line breaks — even in folders with Hebrew or accented names.
- **Thoughtful Desktop Polish:** Switch between **🌙 Dark** and eye-friendly **☀ Light** (Warm Paper palette) themes, hover the update badge to preview release notes right in the app, press `F1` for **✦ Tips & Limits**, or click **Feedback** to report a tricky page with no GitHub account required. *(Powered locally by `homr` 0.7+, `RapidOCR`, and `musicxml-instruments` with adaptive CPU thread management and bounded memory protection.)*

---

## What Works Best (Honest Expectations)

Music-reading AI saves hours of typing notes by hand. Here is a plain-English look at what works great right now, what is skipped, and what is already solved for an upcoming update:

- **Works best on:** **5-line printed staves** (clean PDFs, solo & piano parts, songbooks, and **Multiple Parts (Batch)** folders — our most reliable workflows today), notes, rhythms, beams, ties, slurs, dynamics (`p`, `mf`, `f`), clefs, key/time signatures, automatic instrument sounds & transpositions, song/section titles, printed tempo markings, expressions (`rit.`, `espr.`), string `pizz.`/`arco`, and rehearsal letters (`[A]`, `[B]`) — plus light photocopies (**Faded Scan**) and clear camera shots (**Phone Photo**).
- **Experimental & skipped for now (easy to add or clean up in MuseScore afterward)** — *if your sheet music has any of the markings below, don't worry: the rest of your score still converts normally, and only those specific symbols are left out for now:*
  - **Full Score (Conductor) — Experimental** — still in active development and may be unstable on dense band or orchestra scores; alignment or recognition glitches can occur and may require manual cleanup in MuseScore 4
  - **Single-line percussion staves** — 1-line drum parts (like Bass Drum, Cymbals, or Tam-tam) are skipped; standard 5-line drum & mallet staves still convert
  - **`D.C.` / `Coda` jumps & `%` bar-repeat signs** — road-map jump markings (`D.C.`, `D.S.`, Segno `𝄋`, Coda `𝄌`) and `%` *"repeat previous bar"* signs are skipped during scanning
  - **Hairpins** — crescendo (`<`) and decrescendo (`>`) wedges are safely ignored during scanning and take seconds to add in MuseScore
  - **Barline fermatas & ornaments** — fermatas/pauses over barlines and ornaments (trills, turns) are skipped without changing your notes or rhythm
  - **Handwritten sheet music** — handwritten manuscripts and blurry, dark photos cannot be read reliably yet
- **✨ Coming soon (already fixed for an upcoming update)** — *good news: these known quirks are already solved in the next version of our music-reading engine and will arrive automatically in a future update (no need to report them):*
  - **Missed repeat signs (`||:` / `:||`) & extra blank bar at endings** — repeat bars (especially opening `||:` repeats at the start of a line) are often ignored today, or occasionally add an extra blank bar at repeats / 1st & 2nd endings; both are already retrained and fixed for the next update
  - **`8va` / `8vb` octave lines** — dashed *"play an octave higher or lower"* lines and octave clefs
  - **Unusual meters & multi-bar rest counts** — time signatures like `4/2` (currently sometimes read as `4/4`) and exact bar numbers on long multi-measure rests
  - **Courtesy accidentals, full chord ties & cover pages** — reminder accidentals, ties across all notes of a chord, and automatic skipping of title/text pages in songbooks
- **Quick expectations:** **Full Score (Conductor)** mode is **experimental** (still in active development and may be unstable): dense full scores may still need minor touch-ups in MuseScore 4 after import (such as two instruments sharing one staff, trills/ornaments, or very high ledger-line chords). Small-print cue notes in solo parts are read as normal notes — pick your part's main **Clef** under **Instrument, Clef & Transpose** to clear mid-part cue clef changes! Open this guide anytime inside the app via **✦ Tips & Limits** (`F1`).

---

## Download & Installation (No Python or Java Required)

### Option 1 — Microsoft Store *(Recommended)*
- Install **[PDF2MuseScore from the Microsoft Store](https://apps.microsoft.com/detail/9N6NCBWM3BHT)** (**Windows 10 Home+ & Windows 11**, 64-bit).
- **Microsoft-signed:** Zero Windows SmartScreen warnings and automatic Store updates.
- `RapidOCR` weights are **bundled offline** inside the app; on first launch, **only** the open-source `homr` ONNX weights (`~150 MB`) download once from SHA-256-verified GitHub Releases into `%LOCALAPPDATA%\pdf2musescore\models`.

### Option 2 — Standalone GitHub Installer (`.exe`)
- Download **`pdf2musescore-<version>-setup-x64.exe`** (`~97 MB` with bundled `RapidOCR`) from **[Latest GitHub Release](https://github.com/tomermayost/pdf2musescore/releases/latest)** ([All Releases](https://github.com/tomermayost/pdf2musescore/releases)).
- **Windows SmartScreen note:** Standalone GitHub `.exe` releases are currently **unsigned** (see [Code Signing, Trust & Privacy Policy](#code-signing-trust--privacy-policy)), so SmartScreen may show *"Windows protected your PC"*. For zero SmartScreen warnings, install via **Option 1 (Microsoft Store)**, or click **More info** → **Run anyway** after verifying `SHA256SUMS.txt` / GitHub Build Provenance below.

### Quick Start
1. Launch **PDF to MuseScore** from Start Menu (or Desktop shortcut).
2. **Drop & Preview:** Drag and drop PDFs or photos (`Ctrl+O`), optionally pick pages (`2-3, 5`), and pick **Clean PDF**, **Faded Scan**, or **Phone Photo**.
3. **Convert:** Choose **Single Part**, **Multiple Parts (Batch)**, or **Full Score (Conductor)** *(Experimental)*, optionally adjust **Instrument, Clef & Transpose**, and click **Convert & Save** (`Ctrl+Enter`). Click **Open in MuseScore** when done.

### System Requirements
- **OS:** Windows 10 (Home and upwards) or Windows 11 (64-bit) *(Linux source support tracked in [#5](https://github.com/tomermayost/pdf2musescore/issues/5))*
- **CPU:** x86-64 processor with **SSE4.2 & AVX2** support (Intel 4th-gen Core 2013+ / AMD 2015+)
- **RAM:** **8 GB recommended** (4 GB minimum — on 4 GB machines, close other apps or lower **Scan Quality (DPI)** to `200`)
- **Disk Space:** ~500 MB free (~220 MB app + ~150 MB cached AI models + temporary work files)

Every public CI release publishes `SHA256SUMS.txt` and a cryptographic [GitHub Build Provenance Attestation](https://docs.github.com/en/actions/security-for-github-actions/using-artifact-attestations).

<details>
<summary>Verifying Your Download (PowerShell SHA-256 &amp; GitHub Attestation Commands)</summary>

```powershell
# Verify SHA-256 hash matches the value in SHA256SUMS.txt from the release page
Get-FileHash .\pdf2musescore-<version>-setup-x64.exe -Algorithm SHA256

# Optional (if GitHub CLI is installed): verify CI provenance against this repository
gh attestation verify .\pdf2musescore-<version>-setup-x64.exe --repo tomermayost/pdf2musescore
```

</details>

---

## Engine & Score Parameters

All parameters are accessible in **Score Setup** with hover tooltips and a **Reset** button.

<details>
<summary>View all PDF rendering, image preprocessing, AI engine &amp; MusicXML score parameters</summary>

### PDF Rendering, Image Preprocessing & AI Engine
| Parameter | Default | Examples | Description & When to Adjust |
|---|---|---|---|
| **Scan Quality (DPI)** (`render_dpi`) | `400` | `200` (faster / low RAM), `300` (lighter), `400` (recommended default), `500` (Full Score / tiny print) | Controls PDF rendering resolution (`100`–`600`; automatically switches to `500` in **Full Score (Conductor)** mode). Keep at `400` for crisp accuracy on standard and dense parts, lower to `300` or `200` for lower RAM/faster scans, or try `500`–`600` for miniature print. |
| **Page Cleanup** (`preprocess_mode`) | `auto` | `auto`, `faded`, `binarize`, `none` | Prepares challenging scans before OMR:<br>• **`auto`** *(default)*: Best for clean digital PDFs.<br>• **`faded`**: Boosts light or washed-out photocopy ink.<br>• **`binarize`**: Adaptive black & white cleanup for phone camera shadows.<br>• **`none`**: Uses the rendered image unmodified. |
| **Straighten Tilted Page** (`deskew`) | `False` | `Off` (normal), `On` (crooked scans) | Automatically straightens rotated or crooked staff lines before recognition. |
| **Reading Thoroughness (px)** (`segnet_step_size`) | `320` | `320` (normal), `240` (more careful), `160` (most careful, slower) | Controls segmentation tile overlap (`80`–`320`). Lower values overlap tiles more closely on crowded pages. |
| **Smallest Note Size (px)** (`min_notehead_size`) | `4` | `3` (keep tiny grace notes), `4` (normal), `6` (ignore paper dust) | Minimum black blob size (`2`–`12`) treated as a notehead. |
| **Full Score Width (px)** (`full_score_target_width`) | `3840` | `3840` (20–35 staves), `2880` (faster), `4400` (very dense) | Shown in **Full Score (Conductor)** *(Experimental)* mode (`1920`–`4800` px). Controls horizontal resolution fed into full-score staff detection and chunking. |

### Score Modes & Post-Processing (MusicXML / MuseScore)
| Parameter | Default | Examples | Description & When to Adjust |
|---|---|---|---|
| **Score Mode** | `Single Part` | `Single Part`, `Multiple Parts (Batch)`, `Full Score (Conductor) — Experimental` | Choose **Single Part** for one score/part, **Multiple Parts (Batch)** to queue multiple files (*Separate Files* or *Combine into One Part*), or **Full Score (Conductor)** *(Experimental — still in development and may be unstable)* for multi-staff band/orchestral conductor scores. |
| **Transpose (Half-Steps)** (`transpose_semitones`) | `0` | `0` (original), `+2` (B♭ Trumpet/Clarinet/Tenor Sax), `-12` / `+12` (±1 octave) | Available in **Single Part** / **Batch** modes inside **Instrument, Clef & Transpose**. Transposes notes and key signatures by `-24` to `+24` semitones. |
| **Clef** (`clef_override`) | `auto` | `auto`, `treble`, `bass`, `alto`, `tenor` | Available in **Single Part** / **Batch** modes inside **Instrument, Clef & Transpose**. Overrides misread clefs and clears mid-part cue clef flips across the score. |
| **Instrument** (`instrument_name`) | `auto` | `auto`, `Piano`, `Trombone`, `Violin`, `Flute`, `Trumpet`, `Cello` | Available in **Single Part** / **Batch** modes inside **Instrument, Clef & Transpose**. Sets part name and MIDI playback sound in MuseScore. |
| **Keep Original Line Breaks** (`keep_line_breaks`) | `False` | `Off` (auto-flow), `On` (lock to PDF) | When off *(recommended)*, removes forced PDF line/page breaks so MuseScore flows measures naturally (while still keeping detected multi-piece section breaks). |

</details>

---

## Configuration

Optional `%APPDATA%\pdf2musescore\config.toml`, overridable via `PDF2MSCZ_<KEY>` environment variables.

<details>
<summary>View all config.toml keys &amp; defaults (logging, paths, models_dir, cpu_threads, updates)</summary>

| Key | Default | Description |
|---|---|---|
| `log_level` | `INFO` | Application log verbosity (`DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL`) |
| `third_party_log_level` | `INFO` | Verbosity for third-party libraries (`homr`, `RapidOCR`, Python warnings) |
| `log_dir` | `%LOCALAPPDATA%\pdf2musescore\logs` (or `tmp/logs` in dev) | Rotating diagnostic & crash log directory |
| `work_dir` | `%LOCALAPPDATA%\pdf2musescore\work` (or `tmp/work` in dev) | Temporary conversion working directory |
| `models_dir` | `%LOCALAPPDATA%\pdf2musescore\models` (or `tmp/models` in dev) | Version-scoped cache for `homr` & `RapidOCR` ONNX weights |
| `musescore_path` | auto-detect | Explicit path to `MuseScore4.exe` |
| `render_dpi` | `400` | Default PDF rendering DPI for Single/Batch modes |
| `cpu_threads` | `0` | ONNX Runtime / OpenCV thread cap (`0` = auto-tuned to CPU topology, `-1` = disabled) |
| `background_priority` | `false` | Run OMR worker at below-normal OS CPU priority so other desktop apps stay snappy |
| `check_updates` | `true` | Check GitHub Releases on startup (`false` to disable; Store MSIX builds link to Microsoft Store) |
| `bug_report_url` | `https://pdf2musescore-bug-report.tomermayost.workers.dev` | Opt-in privacy-sanitized bug-report & **Feedback** proxy endpoint (`""` opens pre-filled GitHub Issues in browser instead) |

</details>

---

## Development, Architecture & Testing

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for full pipeline diagrams, module responsibilities, and release engineering details, and **[workers/README.md](workers/README.md)** for Cloudflare Worker & private triage vault setup.

<details>
<summary>Local Python 3.11+ setup, test suite (&gt;= 85% coverage), and Windows Installer / MSIX build commands</summary>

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

</details>

---

## Code Signing, Trust & Privacy Policy

- **Signing & Update Integrity:** The official **[Microsoft Store](https://apps.microsoft.com/detail/9N6NCBWM3BHT)** edition is **Microsoft-signed** (zero SmartScreen warnings). Standalone `.exe` GitHub installers are currently **unsigned** while the project builds community traction to qualify for free open-source code signing via [SignPath Foundation](https://signpath.org/) (already wired in `.github/workflows/release.yml`). Every CI release publishes `SHA256SUMS.txt` and GitHub build provenance attestations, and the standalone auto-updater enforces HTTPS allowlisting plus mandatory `SHA256SUMS.txt` hash verification before launching any update.
- **Security Policy:** See **[SECURITY.md](SECURITY.md)** for supported versions and private vulnerability reporting.
- **Committers and Reviewers:** [Tomer Mayost](https://github.com/tomermayost)
- **Privacy Policy:** PDF rendering, `homr` AI recognition, RapidOCR, and MuseScore export run 100% locally on your PC — your sheet music is never uploaded automatically. Network access is strictly limited to:
  1. **Startup Update Check:** A read-only HTTPS check against GitHub Releases to notify if a newer version exists (sends zero user data, fails quietly offline, disableable via `check_updates = false` or `PDF2MSCZ_CHECK_UPDATES=false`).
  2. **Explicit Update Action:** Downloading the SHA-256-verified GitHub installer in standalone builds (or opening the official Microsoft Store page in Store MSIX builds) only when you click **Yes**.
  3. **One-Time AI Model Download:** `RapidOCR` weights are **bundled offline** inside the app (`~97 MB` standalone installer, zero external `RapidOCR`/`modelscope.cn` downloads); **only** the open-source `homr` ONNX weights (`~150 MB`) are downloaded once on first launch from SHA-256-verified GitHub Releases into `%LOCALAPPDATA%\pdf2musescore\models`.
  4. **Opt-In Diagnostic Bug Reports & Feedback:** Sent via our Cloudflare Worker proxy (`bug_report_url`) **only** when you review the locally redacted preview (with usernames, folders, and filenames scrubbed) and click **Send Bug Report** / **Send Feedback**. Source-file attachment is never offered on model-download or tool-installation errors; if — and only if — you explicitly tick the optional debug-file attachment box to help reproduce a conversion issue, that file is routed to a private maintainer triage vault and automatically deleted after 14 days. Set `bug_report_url = ""` to disable Worker submissions completely.

---

## License & Credits

- Released under the **[GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)](LICENSE)**. Copyright (c) 2026 Tomer Mayost.
- Powered by **[homr](https://github.com/liebharc/homr)** (`AGPL-3.0`) for deep-learning optical music recognition, **[musicxml-instruments](https://github.com/tomermayost/musicxml-instruments)** (`MIT`) for instrument/transposition resolution, **[RapidOCR](https://github.com/RapidAI/RapidOCR)** (`Apache-2.0`), [pypdfium2](https://github.com/pypdfium2-team/pypdfium2), [OpenCV](https://opencv.org/), [ONNX Runtime](https://onnxruntime.ai/), and [MuseScore](https://musescore.org/) for `.mscz` export.
