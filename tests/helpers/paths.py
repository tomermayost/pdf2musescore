"""Environment-driven path helpers for local integration tests (no hardcoded user paths)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]


def resolve_local_models_dir() -> Path:
    """Return the local AI models directory from env vars, user LocalAppData, or repo tmp fallback."""
    explicit = os.environ.get("PDF2MUSESCORE_MODELS_DIR", "").strip()
    if explicit:
        return Path(explicit)

    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        candidate = Path(local_app_data) / "pdf2musescore" / "models"
        if candidate.is_dir():
            return candidate

    return ROOT / "tmp" / "models"


def resolve_test_pdf(env_var: str, *relative_parts: str) -> Optional[Path]:
    """Resolve an external score PDF from ``env_var`` or ``PDF2MUSESCORE_TEST_SCORES_DIR``."""
    explicit = os.environ.get(env_var, "").strip()
    if explicit:
        return Path(explicit)

    scores_dir = os.environ.get("PDF2MUSESCORE_TEST_SCORES_DIR", "").strip()
    if scores_dir and relative_parts:
        return Path(scores_dir).joinpath(*relative_parts)

    return None
