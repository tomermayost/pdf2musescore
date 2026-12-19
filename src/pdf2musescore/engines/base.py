"""OMR engine interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class OmrError(RuntimeError):
    """Raised when optical music recognition fails."""


class OmrRenderError(OmrError):
    """Raised when PDF or image rendering fails before OMR inference."""

    def __init__(
        self,
        message: str,
        *,
        is_user_error: bool = False,
        user_message: str = "",
    ) -> None:
        super().__init__(message)
        self.is_user_error: bool = bool(is_user_error)
        self.user_message: str = str(user_message)


class OmrMemoryError(OmrRenderError):
    """Raised when rendering or OMR runs out of available memory."""

    def __init__(
        self,
        message: str,
        *,
        is_user_error: bool = True,
        user_message: str = "",
    ) -> None:
        super().__init__(message, is_user_error=is_user_error, user_message=user_message)


class CancelledError(RuntimeError):
    """Raised when the user aborts an in-progress conversion."""


class OmrEngine(ABC):
    name: str = "base"

    @abstractmethod
    def recognize(self, pdf: Path, out_dir: Path) -> list[Path]:
        """Run OMR on ``pdf``; return produced MusicXML files (``.mxl``/``.musicxml``)."""
