"""Unit tests for Win32 ctypes argtypes/restype wiring and 64-bit HWND handling in ui_theme."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from types import SimpleNamespace
from typing import Any

from pdf2musescore import ui_theme

HWND_64BIT = 0x00000001_80001234
E_INVALIDARG_SIGNED = -2147024809


class _FakeWin32Callable:
    """Stub mimicking a ctypes Win32 function that records argtypes, restype, and calls."""

    def __init__(self, impl) -> None:
        self._impl = impl
        self.argtypes: Any = None
        self.restype: Any = None
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, *args: Any) -> Any:
        self.calls.append(args)
        return self._impl(*args)


def test_apply_windows_titlebar_theme_ctypes_contract_and_64bit_hwnd(monkeypatch) -> None:
    monkeypatch.setattr(ui_theme.sys, "platform", "win32")

    get_parent = _FakeWin32Callable(lambda _hwnd: HWND_64BIT)
    dwm_calls: list[tuple[int, int, int, int]] = []

    def _dwm_impl(hwnd: int, attr: int, val_ptr: Any, size: int) -> int:
        val_int = ctypes.cast(val_ptr, ctypes.POINTER(ctypes.c_int)).contents.value
        dwm_calls.append((hwnd, attr, val_int, size))
        return E_INVALIDARG_SIGNED if attr == 20 else 0

    dwm_set = _FakeWin32Callable(_dwm_impl)

    monkeypatch.setattr(
        ui_theme.ctypes,
        "windll",
        SimpleNamespace(
            user32=SimpleNamespace(GetParent=get_parent),
            dwmapi=SimpleNamespace(DwmSetWindowAttribute=dwm_set),
        ),
        raising=False,
    )

    fake_win = SimpleNamespace(update_idletasks=lambda: None, winfo_id=lambda: 0x1000)
    assert ui_theme.apply_windows_titlebar_theme(fake_win, True) is True

    assert get_parent.argtypes == [wintypes.HWND]
    assert get_parent.restype == wintypes.HWND
    assert dwm_set.argtypes == [wintypes.HWND, wintypes.DWORD, wintypes.LPCVOID, wintypes.DWORD]
    assert dwm_set.restype is ctypes.c_long
    assert dwm_set.restype is not ctypes.HRESULT

    assert dwm_calls == [
        (HWND_64BIT, 20, 1, ctypes.sizeof(ctypes.c_int)),
        (HWND_64BIT, 19, 1, ctypes.sizeof(ctypes.c_int)),
    ]


def test_apply_windows_titlebar_theme_fallback_to_winfo_id_and_failure(monkeypatch) -> None:
    monkeypatch.setattr(ui_theme.sys, "platform", "win32")

    for parent_return in (None, 0):
        get_parent = _FakeWin32Callable(lambda _hwnd, ret=parent_return: ret)
        seen_hwnds: list[int] = []

        def _dwm_ok(hwnd: int, attr: int, _val_ptr: Any, _size: int, out=seen_hwnds) -> int:
            out.append(hwnd)
            return 0 if attr == 20 else 1

        dwm_set = _FakeWin32Callable(_dwm_ok)
        monkeypatch.setattr(
            ui_theme.ctypes,
            "windll",
            SimpleNamespace(
                user32=SimpleNamespace(GetParent=get_parent),
                dwmapi=SimpleNamespace(DwmSetWindowAttribute=dwm_set),
            ),
            raising=False,
        )

        fake_win = SimpleNamespace(update_idletasks=lambda: None, winfo_id=lambda: HWND_64BIT)
        assert ui_theme.apply_windows_titlebar_theme(fake_win, False) is True
        assert seen_hwnds == [HWND_64BIT]

    # When both attr 20 and attr 19 fail with negative HRESULT, return False without raising.
    get_parent = _FakeWin32Callable(lambda hwnd: hwnd)
    dwm_fail = _FakeWin32Callable(lambda _hwnd, _attr, _val_ptr, _size: E_INVALIDARG_SIGNED)
    monkeypatch.setattr(
        ui_theme.ctypes,
        "windll",
        SimpleNamespace(
            user32=SimpleNamespace(GetParent=get_parent),
            dwmapi=SimpleNamespace(DwmSetWindowAttribute=dwm_fail),
        ),
        raising=False,
    )
    fake_win = SimpleNamespace(update_idletasks=lambda: None, winfo_id=lambda: HWND_64BIT)
    assert ui_theme.apply_windows_titlebar_theme(fake_win, True) is False


def test_flash_windows_taskbar_ctypes_contract_and_64bit_hwnd(monkeypatch) -> None:
    monkeypatch.setattr(ui_theme.sys, "platform", "win32")

    for parent_return, expected_hwnd in ((HWND_64BIT, HWND_64BIT), (None, HWND_64BIT), (0, HWND_64BIT)):
        get_parent = _FakeWin32Callable(lambda _hwnd, ret=parent_return: ret)
        captured_structs: list[tuple[int, int, int]] = []

        def _flash_impl(info_ptr: Any, out=captured_structs) -> int:
            info = ctypes.cast(info_ptr, ctypes.POINTER(ui_theme._FLASHWINFO)).contents
            out.append((info.cbSize, int(info.hwnd), info.dwFlags))
            return 1

        flash_ex = _FakeWin32Callable(_flash_impl)
        monkeypatch.setattr(
            ui_theme.ctypes,
            "windll",
            SimpleNamespace(
                user32=SimpleNamespace(GetParent=get_parent, FlashWindowEx=flash_ex),
            ),
            raising=False,
        )

        fake_win = SimpleNamespace(update_idletasks=lambda: None, winfo_id=lambda: HWND_64BIT)
        assert ui_theme.flash_windows_taskbar(fake_win, play_sound=False) is True

        assert get_parent.argtypes == [wintypes.HWND]
        assert get_parent.restype == wintypes.HWND
        assert flash_ex.argtypes == [ctypes.POINTER(ui_theme._FLASHWINFO)]
        assert flash_ex.restype == wintypes.BOOL
        assert captured_structs == [(ctypes.sizeof(ui_theme._FLASHWINFO), expected_hwnd, 0x0000000F)]
