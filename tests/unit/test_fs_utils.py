from __future__ import annotations

import os

import pytest

from pdf2musescore import fs_utils
from pdf2musescore.fs_utils import safe_replace


def _xdev(*_a, **_k):
    err = OSError(18, "cross-device")
    err.winerror = 17
    raise err


def test_normal_and_overwrite(tmp_path):
    src, dst = tmp_path / "a.part", tmp_path / "a"
    dst.write_bytes(b"old")
    src.write_bytes(b"new")
    safe_replace(src, dst)
    assert dst.read_bytes() == b"new" and not src.exists()


def test_cross_device_copy_fallback_overwrites_existing(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.part", tmp_path / "a"
    dst.write_bytes(b"old")
    src.write_bytes(b"new")
    monkeypatch.setattr(fs_utils.os, "replace", _xdev)
    safe_replace(src, dst)
    assert dst.read_bytes() == b"new" and not src.exists()


def test_errno_exdev_without_winerror(tmp_path, monkeypatch):
    import errno

    src, dst = tmp_path / "a.part", tmp_path / "a"
    src.write_bytes(b"x")

    def boom(*_a, **_k):
        raise OSError(errno.EXDEV, "xdev")

    monkeypatch.setattr(fs_utils.os, "replace", boom)
    safe_replace(src, dst)
    assert dst.read_bytes() == b"x"


def test_real_path_retry_succeeds(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.part", tmp_path / "a"
    src.write_bytes(b"x")
    real = os.replace
    calls = []

    def flaky(a, b):
        calls.append(1)
        if len(calls) == 1:
            _xdev()
        real(a, b)

    monkeypatch.setattr(fs_utils.os, "replace", flaky)
    safe_replace(src, dst)
    assert len(calls) == 2 and dst.read_bytes() == b"x"


def test_partial_dst_removed_on_copy_failure(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.part", tmp_path / "a"
    src.write_bytes(b"x")
    monkeypatch.setattr(fs_utils.os, "replace", _xdev)

    def bad_copy(s, d):
        d.write_bytes(b"trunc")
        raise OSError("disk full")

    monkeypatch.setattr("shutil.copy2", bad_copy)
    with pytest.raises(OSError):
        safe_replace(src, dst)
    assert not dst.exists() and src.exists()


def test_other_errors_reraised(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(fs_utils.os, "replace", boom)
    with pytest.raises(PermissionError):
        safe_replace(tmp_path / "a", tmp_path / "b")


def test_real_path_retry_non_cross_device_error_reraised(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.part", tmp_path / "a"
    src.write_bytes(b"x")
    calls = []

    def flaky(a, b):
        calls.append(1)
        if len(calls) == 1:
            _xdev()
        raise PermissionError(13, "denied")

    monkeypatch.setattr(fs_utils.os, "replace", flaky)
    with pytest.raises(PermissionError):
        safe_replace(src, dst)
    assert src.exists() and not dst.exists()
