from __future__ import annotations

import os

import pytest

from pdf2musescore import model_store
from pdf2musescore.model_store import safe_replace


def test_safe_replace_normal(tmp_path):
    src = tmp_path / "a.part"
    dst = tmp_path / "a"
    src.write_bytes(b"x")
    safe_replace(src, dst)
    assert dst.read_bytes() == b"x" and not src.exists()


def test_safe_replace_falls_back_on_winerror_17(tmp_path, monkeypatch):
    src = tmp_path / "a.part"
    dst = tmp_path / "a"
    src.write_bytes(b"x")

    def boom(*_a, **_k):
        err = OSError(18, "cross-device")
        err.winerror = 17
        raise err

    monkeypatch.setattr(model_store.os, "replace", boom)
    safe_replace(src, dst)
    assert dst.read_bytes() == b"x" and not src.exists()


def test_safe_replace_reraises_other_errors(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(model_store.os, "replace", boom)
    with pytest.raises(PermissionError):
        safe_replace(tmp_path / "a", tmp_path / "b")


def test_default_data_dir_is_absolute_when_frozen(monkeypatch, tmp_path):
    from pdf2musescore import config

    monkeypatch.setattr(config, "is_frozen", lambda: True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert config.default_data_dir().is_absolute()
