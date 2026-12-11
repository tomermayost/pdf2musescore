"""Low-level filesystem helpers."""

from __future__ import annotations

import errno
import logging
import os
from pathlib import Path
from typing import Union

log = logging.getLogger(__name__)

PathLike = Union[str, "os.PathLike[str]"]


def _is_cross_device(exc: OSError) -> bool:
    return getattr(exc, "winerror", None) == 17 or exc.errno == errno.EXDEV


def safe_replace(src: PathLike, dst: PathLike) -> None:
    """``os.replace`` that survives Windows WinError 17 / EXDEV (e.g. Store/MSIX virtualized paths).

    On a cross-device failure: retry ``os.replace`` with real (symlink/virtualization
    resolved) paths, then fall back to copy + unlink, removing a partial ``dst`` on error.
    """
    try:
        os.replace(src, dst)
        return
    except OSError as exc:
        if not _is_cross_device(exc):
            raise
        log.warning("os.replace failed across devices (%s); retrying with real paths", exc)

    src_p, dst_p = Path(src), Path(dst)
    real_src = Path(os.path.realpath(src_p))
    real_dst = Path(os.path.realpath(dst_p.parent)) / dst_p.name
    try:
        os.replace(real_src, real_dst)
        return
    except OSError as exc:
        if not _is_cross_device(exc):
            raise
        log.warning("Retry with real paths failed (%s); falling back to copy + unlink", exc)

    import shutil

    try:
        shutil.copy2(src_p, dst_p)
    except BaseException:
        try:
            dst_p.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    src_p.unlink(missing_ok=True)
