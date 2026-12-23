"""Read MusicXML (.mxl / .musicxml), sanitize tuplets/tremolos, merge pages, and apply score post-processing."""

from __future__ import annotations

from .merge import merge_files, merge_scores
from .meter import _has_section_boundary_before as _has_section_boundary_before
from .meter import _measure_all_voice_quarters as _measure_all_voice_quarters
from .meter import _measure_voice1_quarters as _measure_voice1_quarters
from .meter import _quarter_duration_to_time_sig as _quarter_duration_to_time_sig
from .meter import reconcile_standard_time_signatures
from .parts import (
    apply_instrument_override,
    apply_score_options,
    is_homr_default_voice,
    normalize_default_instruments,
    normalize_unpitched_percussion_part,
    set_score_part_instrument,
    sync_part_transpose,
)
from .pitch_clef import (
    add_courtesy_accidentals,
    apply_clef_override,
    extract_part_initial_clef,
    reconcile_part_octave_clefs_and_profile,
    strip_stale_accidentals,
    transpose_score,
)
from .sanitize import _insert_whole_measure_rest as _insert_whole_measure_rest
from .sanitize import _make_whole_rest_measure as _make_whole_rest_measure
from .sanitize import (
    ensure_complete_measures,
    reconcile_part_measure_counts,
    sanitize_dynamics,
    sanitize_orphan_grace_notes,
    sanitize_score,
    sanitize_slurs,
    sanitize_tremolos,
)
from .titles import _normalize_title_key as _normalize_title_key
from .titles import _validate_work_title_candidate as _validate_work_title_candidate
from .titles import (
    apply_work_title,
    ends_with_final_barline,
    finalize_header_credits,
)
from .tuplets import repair_missing_triplets, repair_spurious_tuplets
from .xml_utils import _DEFAULT_PAGE_HEIGHT_TENTHS as _DEFAULT_PAGE_HEIGHT_TENTHS
from .xml_utils import _DEFAULT_PAGE_MARGIN_TENTHS as _DEFAULT_PAGE_MARGIN_TENTHS
from .xml_utils import _DEFAULT_PAGE_WIDTH_TENTHS as _DEFAULT_PAGE_WIDTH_TENTHS
from .xml_utils import _DEFAULTS_CHILD_ORDER_IDX as _DEFAULTS_CHILD_ORDER_IDX
from .xml_utils import (
    TYPE_TO_QUARTERS,
    MergeError,
    duration_to_type_and_dots,
    read_score,
    strip_layout_breaks,
    write_musicxml,
)

__all__ = [
    "TYPE_TO_QUARTERS",
    "MergeError",
    "add_courtesy_accidentals",
    "apply_clef_override",
    "apply_instrument_override",
    "apply_score_options",
    "apply_work_title",
    "duration_to_type_and_dots",
    "ends_with_final_barline",
    "ensure_complete_measures",
    "extract_part_initial_clef",
    "finalize_header_credits",
    "is_homr_default_voice",
    "merge_files",
    "merge_scores",
    "normalize_default_instruments",
    "normalize_unpitched_percussion_part",
    "read_score",
    "reconcile_part_measure_counts",
    "reconcile_part_octave_clefs_and_profile",
    "reconcile_standard_time_signatures",
    "repair_missing_triplets",
    "repair_spurious_tuplets",
    "sanitize_dynamics",
    "sanitize_orphan_grace_notes",
    "sanitize_score",
    "sanitize_slurs",
    "sanitize_tremolos",
    "set_score_part_instrument",
    "strip_layout_breaks",
    "strip_stale_accidentals",
    "sync_part_transpose",
    "transpose_score",
    "write_musicxml",
]
