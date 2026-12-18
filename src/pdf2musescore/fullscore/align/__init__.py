"""Full Score alignment, variable-staff DP reconciliation, merging, metadata, and invariant verification."""

from __future__ import annotations

from .key_harmony import detect_score_transposition_mode, harmonize_page_key_signatures
from .merge import (
    apply_conductor_metadata,
    merge_fullscore_files,
    merge_fullscore_pages,
    verify_fullscore_invariants,
)
from .page_align import _STRUCTURAL_BAR_STYLES as _STRUCTURAL_BAR_STYLES
from .page_align import align_page_score
from .rhythm_repair import _rebuild_measure_canonical_voices as _rebuild_measure_canonical_voices
from .rhythm_repair import _replace_measure_notes_with_rest as _replace_measure_notes_with_rest
from .sidecar import PageSidecar, read_page_sidecar, sidecar_path_for, write_page_sidecar
from .staff_reconcile import (
    StaffMatchSpec,
    compute_conductor_scaling,
    dedup_boundary_attributes,
    match_staves_monotonic_dp,
    reconcile_pages_to_master,
)
from .staff_reconcile import _build_rest_part_for_page as _build_rest_part_for_page

__all__ = [
    "PageSidecar",
    "StaffMatchSpec",
    "align_page_score",
    "apply_conductor_metadata",
    "compute_conductor_scaling",
    "dedup_boundary_attributes",
    "detect_score_transposition_mode",
    "harmonize_page_key_signatures",
    "match_staves_monotonic_dp",
    "merge_fullscore_files",
    "merge_fullscore_pages",
    "read_page_sidecar",
    "reconcile_pages_to_master",
    "sidecar_path_for",
    "verify_fullscore_invariants",
    "write_page_sidecar",
]
