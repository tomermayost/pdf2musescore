"""Single-source tooltip and user-facing copy constants for the desktop window."""

from __future__ import annotations

from .options import FULL_SCORE_DEFAULT_DPI, get_scan_preset

PAGES_TOOLTIP = (
    "Which Pages to Convert  (Default: all pages)\n"
    "Examples: 2-3 (pages 2 to 3), 1, 4 (only pages 1 and 4)\n\n"
    "Leave empty to convert the entire PDF, type a range, or click "
    "'Pick page' under the preview on the left."
)

SCORE_MODE_TOOLTIP = (
    "Score Mode\n"
    "• Single Part: Convert one individual instrument part or solo score (most reliable).\n"
    "• Multiple Parts (Batch): Convert several parts as separate files or combined into one part.\n"
    "• Full Score (Conductor · Experimental): Multi-staff conductor scores — still in development and may be unstable."
)

FULL_SCORE_EXPERIMENTAL_TOOLTIP = (
    "Experimental Feature (In Development)\n"
    "Full Score (Conductor) mode is still in active development and may be unstable. "
    "Dense or complex band and orchestra scores can produce alignment or recognition glitches "
    "and may need manual cleanup in MuseScore 4. For the most reliable results, use Single Part "
    "or Multiple Parts (Batch)."
)

BATCH_TOOLTIPS: dict[str, str] = {
    "single_mode": (
        "Single Part\n"
        "Convert one individual instrument part or solo score (1 file becomes 1 score)."
    ),
    "batch_mode": (
        "Multiple Parts (Batch)\n"
        "Convert several single-part files in one go — either saving each part to its own file, "
        "or joining separate page photos or movements into one continuous part."
    ),
    "load_files": (
        "Load Sheet Music\n"
        "Pick one file, or select several PDFs or photos at once "
        "(you can also drag and drop files onto the window)."
    ),
    "add_more": (
        "Add More Parts or Pages\n"
        "Pick additional sheet music files to convert together and switch into Multiple Parts (Batch) mode."
    ),
    "batch_add_files": (
        "Add Files to List\n"
        "Pick one or more sheet music PDFs or photos to add to your conversion list "
        "(you can also drag and drop files or folders onto the window)."
    ),
    "batch_add_folder": (
        "Add Entire Folder\n"
        "Load all supported sheet music PDFs and photos from a folder at once — "
        "great for a folder of band or ensemble parts."
    ),
    "batch_move_up": (
        "Move File Up\n"
        "Moves the selected file higher in the list. When 'Combine all files into one part' is selected, "
        "this controls the exact page or section order in the final score."
    ),
    "batch_move_down": (
        "Move File Down\n"
        "Moves the selected file lower in the list. When 'Combine all files into one part' is selected, "
        "this controls the exact page or section order in the final score."
    ),
    "batch_remove": (
        "Remove Selected File\n"
        "Removes only the highlighted file from the list. Your original file on disk is never modified or deleted."
    ),
    "batch_clear": (
        "Clear List\n"
        "Empties the conversion list in the app. Your original files on disk are never modified or deleted."
    ),
    "batch_separate": (
        "Separate File for Each Part (Default)\n"
        "Saves each file in your list as its own separate score in a folder you choose. "
        "Best when converting different instrument parts or separate pieces."
    ),
    "batch_combine": (
        "Combine All Files Into One Part\n"
        "Joins all files in your list — from top to bottom — into one continuous part. "
        "Best when each file is a separate page photo or movement of the same piece."
    ),
    "batch_format": (
        "Output File Format\n"
        "MuseScore file (.mscz) opens directly in MuseScore 4; "
        "MusicXML (.musicxml) works in MuseScore, Finale, Sibelius, and Dorico."
    ),
}

PRESET_TOOLTIPS: dict[str, str] = {
    "clean": (
        "Clean PDF  (Recommended for digital & dense sheet music)\n"
        "Settings: 400 DPI · Auto cleanup · No deskew · Normal reading\n\n"
        "Best for digital PDFs and printed editions with crisp, sharp noteheads."
    ),
    "faded": (
        "Faded Scan  (Recommended for old or light photocopies)\n"
        "Settings: 400 DPI · Faded ink contrast boost · Auto straighten · Careful reading\n\n"
        "Sharpens light staff lines and straightens slightly crooked flatbed scans."
    ),
    "photo": (
        "Phone Photo  (Recommended for camera pictures of sheet music)\n"
        "Settings: 400 DPI · Shadow-removing B&W · Auto straighten · Careful reading\n\n"
        "Removes uneven lighting/shadows from smartphone photos and ignores paper grain."
    ),
}


def get_preset_tooltip(preset_key: str, *, full_score: bool = False) -> str:
    """Return hover tooltip copy for ``preset_key``, adjusted for Full Score DPI floor when active."""
    base = PRESET_TOOLTIPS[preset_key]
    if not full_score:
        return base
    preset = get_scan_preset(preset_key)
    fs_dpi = max(preset.render_dpi, FULL_SCORE_DEFAULT_DPI)
    return base.replace(f"Settings: {preset.render_dpi} DPI", f"Settings: {fs_dpi} DPI (Full Score)", 1)
