"""Unit tests for CPU topology detection and ONNX Runtime / OpenCV thread governance."""

from __future__ import annotations

import ctypes
import logging
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from pdf2musescore import runtime_perf as rp


class _FakeSessionOptions:
    """Minimal stand-in for onnxruntime.SessionOptions."""

    def __init__(self, *, get_raises: bool = False, add_raises: bool = False) -> None:
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0
        self._entries: dict[str, str] = {}
        self._get_raises = get_raises
        self._add_raises = add_raises

    def get_session_config_entry(self, key: str) -> str:
        if self._get_raises:
            raise RuntimeError("get failed")
        return self._entries[key]

    def add_session_config_entry(self, key: str, value: str) -> None:
        if self._add_raises:
            raise RuntimeError("add failed")
        self._entries[key] = value


class _FakeOrtModule(types.SimpleNamespace):
    """Minimal stand-in for the onnxruntime module."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any, Any, Any]] = []
        outer = self

        class FakeInferenceSession:
            def __init__(
                self,
                path_or_bytes: Any,
                sess_options: Any = None,
                providers: Any = None,
                provider_options: Any = None,
                **_kwargs: Any,
            ) -> None:
                outer.calls.append((path_or_bytes, sess_options, providers, provider_options))

        super().__init__(
            InferenceSession=FakeInferenceSession,
            SessionOptions=_FakeSessionOptions,
        )


class _FakeCv2Module:
    def __init__(self, initial_threads: int = 8) -> None:
        self.threads = initial_threads
        self.history: list[int] = []
        self.fail_get = False
        self.fail_set = False

    def getNumThreads(self) -> int:
        if self.fail_get:
            raise RuntimeError("cv2 get failed")
        return self.threads

    def setNumThreads(self, n: int) -> None:
        if self.fail_set:
            raise RuntimeError("cv2 set failed")
        self.threads = n
        self.history.append(n)


def _pack_lpi_buffer(entries: list[tuple[int, int, list[tuple[int, int]]]]) -> bytes:
    """Pack synthetic SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX records into bytes.

    Each entry is ``(relationship, efficiency_class, [(group, mask), ...])``.
    """
    chunks: list[bytes] = []
    header_size = ctypes.sizeof(rp._SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX_HEADER)
    proc_size = ctypes.sizeof(rp._PROCESSOR_RELATIONSHIP)
    ga_size = ctypes.sizeof(rp._GROUP_AFFINITY)
    for rel, eff, gms in entries:
        total_size = header_size + proc_size + len(gms) * ga_size
        hdr = rp._SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX_HEADER(Relationship=rel, Size=total_size)
        proc = rp._PROCESSOR_RELATIONSHIP(EfficiencyClass=eff, GroupCount=len(gms))
        ga_bytes = b"".join(bytes(rp._GROUP_AFFINITY(Mask=mask, Group=grp)) for grp, mask in gms)
        chunks.append(bytes(hdr) + bytes(proc) + ga_bytes)
    return b"".join(chunks)


class _FakeKernel32:
    def __init__(
        self,
        raw_lpi: bytes = b"",
        *,
        proc_mask: int = 0,
        sys_mask: int = 0,
        affinity_ok: bool = True,
        size_probe_rc: int = 0,
        size_probe_err: int = rp._ERROR_INSUFFICIENT_BUFFER,
        size_probe_len: int | None = None,
        retry_once_insufficient: bool = False,
        always_insufficient: bool = False,
        query_fail_err: int | None = None,
        priority_ok: bool = True,
        priority_err: int = 5,
        priority_raises: bool = False,
    ) -> None:
        self.raw_lpi = raw_lpi
        self.proc_mask = proc_mask
        self.sys_mask = sys_mask
        self.affinity_ok = affinity_ok
        self.size_probe_rc = size_probe_rc
        self.size_probe_err = size_probe_err
        self.size_probe_len = size_probe_len
        self.retry_once_insufficient = retry_once_insufficient
        self.always_insufficient = always_insufficient
        self.query_fail_err = query_fail_err
        self.priority_ok = priority_ok
        self.priority_err = priority_err
        self.priority_raises = priority_raises
        self.last_error = 0
        self.priority_calls: list[int] = []
        self._lpi_calls = 0

    def GetCurrentProcess(self) -> int:
        return 42

    def GetProcessAffinityMask(self, _handle: int, proc_ptr: Any, sys_ptr: Any) -> int:
        if not self.affinity_ok:
            return 0
        proc_ptr._obj.value = self.proc_mask
        sys_ptr._obj.value = self.sys_mask
        return 1

    def GetLogicalProcessorInformationEx(self, _rel: int, buf: Any, len_ptr: Any) -> int:
        self._lpi_calls += 1
        if buf is None:
            if self.size_probe_len is not None:
                len_ptr._obj.value = self.size_probe_len
            elif self.retry_once_insufficient:
                len_ptr._obj.value = max(1, len(self.raw_lpi) // 2)
            else:
                len_ptr._obj.value = len(self.raw_lpi)
            self.last_error = self.size_probe_err
            return self.size_probe_rc

        if self.always_insufficient:
            len_ptr._obj.value = len(buf) + 64
            self.last_error = rp._ERROR_INSUFFICIENT_BUFFER
            return 0
        if self.query_fail_err is not None:
            self.last_error = self.query_fail_err
            return 0
        if self.retry_once_insufficient and self._lpi_calls == 2:
            len_ptr._obj.value = len(self.raw_lpi)
            self.last_error = rp._ERROR_INSUFFICIENT_BUFFER
            return 0
        if len(buf) < len(self.raw_lpi):
            len_ptr._obj.value = len(self.raw_lpi)
            self.last_error = rp._ERROR_INSUFFICIENT_BUFFER
            return 0

        ctypes.memmove(buf, self.raw_lpi, len(self.raw_lpi))
        len_ptr._obj.value = len(self.raw_lpi)
        self.last_error = 0
        return 1

    def SetPriorityClass(self, _handle: int, priority_class: int) -> int:
        self.priority_calls.append(priority_class)
        if self.priority_raises:
            raise OSError("access denied")
        if not self.priority_ok:
            self.last_error = self.priority_err
            return 0
        return 1


def _install_fake_kernel32(monkeypatch: pytest.MonkeyPatch, k32: _FakeKernel32) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(rp, "_load_win32_kernel32", lambda: k32)
    monkeypatch.setattr(rp.ctypes, "get_last_error", lambda: k32.last_error)


def test_lazy_import_does_not_load_ort_or_cv2() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, pdf2musescore.runtime_perf; "
                "assert 'onnxruntime' not in sys.modules, 'onnxruntime imported eagerly'; "
                "assert 'cv2' not in sys.modules, 'cv2 imported eagerly'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"


def test_detect_cpu_topology_non_windows_and_real_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform == "win32":
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            assert ctypes.sizeof(rp._GROUP_AFFINITY) == 16
            assert ctypes.sizeof(rp._PROCESSOR_RELATIONSHIP) == 24
            assert rp._PROCESSOR_RELATIONSHIP.GroupCount.offset == 22
        real = rp.detect_cpu_topology()
        assert real.logical_cores >= 1
        assert real.physical_cores >= 1
        assert real.effective_cores >= 1
        assert real.affinity_logical_cores >= 1
        assert real.detection_method == "win32_lpi_ex"
        cpu_cnt = rp.os.cpu_count() or 0
        if 1 <= cpu_cnt <= 64:
            assert real.logical_cores == cpu_cnt

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(rp.os, "cpu_count", lambda: 6)
    fb = rp.detect_cpu_topology()
    assert fb == rp.CpuTopology(
        logical_cores=6,
        physical_cores=6,
        p_cores=6,
        e_cores=0,
        affinity_logical_cores=6,
        effective_cores=6,
        hybrid=False,
        detection_method="fallback",
    )

    monkeypatch.setattr(rp.os, "cpu_count", lambda: None)
    assert rp.detect_cpu_topology().logical_cores == 1


def test_detect_cpu_topology_synthetic_hybrid_nonhybrid_and_affinity(monkeypatch: pytest.MonkeyPatch) -> None:
    # Hybrid 2P (2T each, eff=1) + 8E (1T each, eff=0) = 10 physical, 12 logical, effective = 2 + 8//2 = 6.
    hybrid_entries: list[tuple[int, int, list[tuple[int, int]]]] = [
        (0, 1, [(0, 0b11)]),
        (0, 1, [(0, 0b1100)]),
    ] + [(0, 0, [(0, 1 << (4 + i))]) for i in range(8)]
    raw_hybrid = _pack_lpi_buffer(hybrid_entries)
    k32_hybrid = _FakeKernel32(raw_hybrid, proc_mask=(1 << 12) - 1, sys_mask=(1 << 12) - 1)
    _install_fake_kernel32(monkeypatch, k32_hybrid)
    topo_h = rp.detect_cpu_topology()
    assert topo_h == rp.CpuTopology(
        logical_cores=12,
        physical_cores=10,
        p_cores=2,
        e_cores=8,
        affinity_logical_cores=12,
        effective_cores=6,
        hybrid=True,
        detection_method="win32_lpi_ex",
    )

    # Non-hybrid 4 cores (all eff=0, 2T each) -> hybrid=False, e_cores=0, effective == physical.
    non_hybrid_entries = [(0, 0, [(0, 0b11 << (2 * i))]) for i in range(4)]
    raw_nh = _pack_lpi_buffer(non_hybrid_entries)
    k32_nh = _FakeKernel32(raw_nh, proc_mask=0xFF, sys_mask=0xFF)
    _install_fake_kernel32(monkeypatch, k32_nh)
    topo_nh = rp.detect_cpu_topology()
    assert topo_nh == rp.CpuTopology(
        logical_cores=8,
        physical_cores=4,
        p_cores=4,
        e_cores=0,
        affinity_logical_cores=8,
        effective_cores=4,
        hybrid=False,
        detection_method="win32_lpi_ex",
    )

    # Restricted affinity mask (2 cores / 2 logical bits out of 4 cores / 8 logical).
    k32_aff = _FakeKernel32(raw_nh, proc_mask=0b0101, sys_mask=0xFF)
    _install_fake_kernel32(monkeypatch, k32_aff)
    topo_aff = rp.detect_cpu_topology()
    assert topo_aff.logical_cores == 8
    assert topo_aff.physical_cores == 2
    assert topo_aff.affinity_logical_cores == 2
    assert topo_aff.effective_cores == 2

    # Affinity mask failure keeps all cores and logical count.
    k32_no_aff = _FakeKernel32(raw_nh, affinity_ok=False)
    _install_fake_kernel32(monkeypatch, k32_no_aff)
    assert rp.detect_cpu_topology().affinity_logical_cores == 8

    # Non-intersecting group-0 mask keeps all cores and logical count.
    group1_entries = [(0, 0, [(1, 0b11)])]
    k32_grp1 = _FakeKernel32(_pack_lpi_buffer(group1_entries), proc_mask=0b11, sys_mask=0b11)
    _install_fake_kernel32(monkeypatch, k32_grp1)
    topo_grp1 = rp.detect_cpu_topology()
    assert topo_grp1.physical_cores == 1
    assert topo_grp1.affinity_logical_cores == 2


def test_detect_cpu_topology_retry_and_corrupted_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [(0, 0, [(0, 0b11)])]
    raw = _pack_lpi_buffer(entries)

    # Two-call retry succeeds after ERROR_INSUFFICIENT_BUFFER on the second call.
    k32_retry = _FakeKernel32(raw, proc_mask=0b11, sys_mask=0b11, retry_once_insufficient=True)
    _install_fake_kernel32(monkeypatch, k32_retry)
    topo = rp.detect_cpu_topology()
    assert topo.detection_method == "win32_lpi_ex"
    assert topo.physical_cores == 1
    assert k32_retry._lpi_calls == 3

    # Retry loop exhausted -> fallback.
    k32_exhaust = _FakeKernel32(raw, always_insufficient=True)
    _install_fake_kernel32(monkeypatch, k32_exhaust)
    assert rp.detect_cpu_topology().detection_method == "fallback"

    # Non-122 query error -> fallback.
    k32_qerr = _FakeKernel32(raw, query_fail_err=5)
    _install_fake_kernel32(monkeypatch, k32_qerr)
    assert rp.detect_cpu_topology().detection_method == "fallback"

    # Size-probe failures -> fallback.
    for kwargs in (
        {"size_probe_rc": 1, "size_probe_len": 32},
        {"size_probe_err": 5, "size_probe_len": 32},
        {"size_probe_len": 0},
    ):
        _install_fake_kernel32(monkeypatch, _FakeKernel32(raw, **kwargs))
        assert rp.detect_cpu_topology().detection_method == "fallback"

    # entry.Size == 0 -> stops cleanly without infinite loop and falls back.
    zero_hdr = bytes(rp._SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX_HEADER(Relationship=0, Size=0))
    _install_fake_kernel32(monkeypatch, _FakeKernel32(zero_hdr))
    assert rp.detect_cpu_topology().detection_method == "fallback"

    # Truncated entry (offset + entry_size > actual_len) -> stops cleanly and falls back.
    trunc_hdr = bytes(rp._SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX_HEADER(Relationship=0, Size=256))
    _install_fake_kernel32(monkeypatch, _FakeKernel32(trunc_hdr))
    assert rp.detect_cpu_topology().detection_method == "fallback"

    # Non-core relationship entry only -> empty cores list -> fallback.
    non_core = _pack_lpi_buffer([(1, 0, [(0, 0b1)])])
    _install_fake_kernel32(monkeypatch, _FakeKernel32(non_core))
    assert rp.detect_cpu_topology().detection_method == "fallback"

    # GroupCount claims more group masks than fit inside entry_size -> breaks safely.
    header_size = ctypes.sizeof(rp._SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX_HEADER)
    proc_size = ctypes.sizeof(rp._PROCESSOR_RELATIONSHIP)
    bad_gc_hdr = rp._SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX_HEADER(Relationship=0, Size=header_size + proc_size)
    bad_gc_proc = rp._PROCESSOR_RELATIONSHIP(EfficiencyClass=0, GroupCount=5)
    _install_fake_kernel32(monkeypatch, _FakeKernel32(bytes(bad_gc_hdr) + bytes(bad_gc_proc)))
    assert rp.detect_cpu_topology().detection_method == "fallback"

    # Exception from _load_win32_kernel32 -> graceful fallback.
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(rp, "_load_win32_kernel32", lambda: (_ for _ in ()).throw(OSError("no dll")))
    assert rp.detect_cpu_topology().detection_method == "fallback"


@pytest.mark.parametrize(
    "topo,expected",
    [
        (rp.CpuTopology(4, 2, 2, 0, 4, 2, False, "win32_lpi_ex"), 2),
        (rp.CpuTopology(8, 4, 4, 0, 8, 4, False, "win32_lpi_ex"), 4),
        (rp.CpuTopology(12, 10, 2, 8, 12, 6, True, "win32_lpi_ex"), 4),
        (rp.CpuTopology(28, 20, 8, 12, 28, 14, True, "win32_lpi_ex"), 4),
        (rp.CpuTopology(1, 1, 1, 0, 1, 1, False, "win32_lpi_ex"), 1),
        (rp.CpuTopology(16, 8, 8, 0, 2, 8, False, "win32_lpi_ex"), 2),
    ],
)
def test_compute_thread_budget_auto_profiles(topo: rp.CpuTopology, expected: int) -> None:
    budget = rp.compute_thread_budget(topo, cpu_threads=0)
    assert budget == rp.ThreadBudget(
        enabled=True,
        intra_op_threads=expected,
        inter_op_threads=1,
        allow_spinning="0",
        cv2_threads=expected,
        background_priority=False,
        source="auto",
    )


def test_compute_thread_budget_disabled_override_and_invalid() -> None:
    topo = rp.CpuTopology(8, 4, 4, 0, 8, 4, False, "win32_lpi_ex")

    disabled = rp.compute_thread_budget(topo, cpu_threads=-1, background_priority=True)
    assert disabled == rp.ThreadBudget(
        enabled=False,
        intra_op_threads=0,
        inter_op_threads=0,
        allow_spinning=None,
        cv2_threads=None,
        background_priority=True,
        source="disabled",
    )

    assert rp.compute_thread_budget(topo, cpu_threads=2).intra_op_threads == 2
    assert rp.compute_thread_budget(topo, cpu_threads=2).source == "override"
    assert rp.compute_thread_budget(topo, cpu_threads=32).intra_op_threads == 8

    for bad in (True, False, 2.5, -2, "4"):
        with pytest.raises(ValueError):
            rp.compute_thread_budget(topo, cpu_threads=bad)  # type: ignore[arg-type]


def test_configure_ort_wrapper_precedence_idempotency_and_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ort = _FakeOrtModule()
    fake_cv2 = _FakeCv2Module(initial_threads=12)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(rp, "detect_cpu_topology", lambda: rp.CpuTopology(8, 4, 4, 0, 8, 4, False, "win32_lpi_ex"))

    orig_init = fake_ort.InferenceSession.__init__
    budget = rp.configure_inference_runtime(cpu_threads=3, background_priority=False)
    assert budget.intra_op_threads == 3
    assert fake_cv2.threads == 3
    wrapped_init = fake_ort.InferenceSession.__init__
    assert wrapped_init is not orig_init
    assert getattr(wrapped_init, "_p2m_governor", False) is True

    # 1. sess_options=None gets filled with budget defaults + allow_spinning="0".
    fake_ort.InferenceSession("a.onnx")
    # 2. Explicit positive options and pre-set allow_spinning are NEVER overwritten.
    explicit = _FakeSessionOptions()
    explicit.intra_op_num_threads = 5
    explicit.inter_op_num_threads = 2
    explicit.add_session_config_entry("session.intra_op.allow_spinning", "1")
    explicit.add_session_config_entry("session.inter_op.allow_spinning", "1")
    fake_ort.InferenceSession("b.onnx", sess_options=explicit)
    # 3. Failing get/add session config entry does not crash.
    faulty = _FakeSessionOptions(get_raises=True, add_raises=True)
    fake_ort.InferenceSession("c.onnx", sess_options=faulty)

    assert fake_ort.calls[0][1].intra_op_num_threads == 3
    assert fake_ort.calls[0][1].inter_op_num_threads == 1
    assert fake_ort.calls[0][1].get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert fake_ort.calls[0][1].get_session_config_entry("session.inter_op.allow_spinning") == "0"
    assert fake_ort.calls[1][1].intra_op_num_threads == 5
    assert fake_ort.calls[1][1].inter_op_num_threads == 2
    assert fake_ort.calls[1][1].get_session_config_entry("session.intra_op.allow_spinning") == "1"
    assert fake_ort.calls[1][1].get_session_config_entry("session.inter_op.allow_spinning") == "1"
    assert fake_ort.calls[2][1].intra_op_num_threads == 3

    # Idempotency: repeated configure does not double-wrap.
    rp.configure_inference_runtime(cpu_threads=2)
    assert fake_ort.InferenceSession.__init__ is wrapped_init
    assert fake_cv2.threads == 2

    # Chain detection: outer wrapper without _p2m_governor whose __wrapped__ points to governor
    # prevents double-wrap (without copying _p2m_governor / _p2m_wrapped as functools.wraps would).
    def outer_wrapper(*args: Any, **kwargs: Any) -> Any:
        return wrapped_init(*args, **kwargs)

    outer_wrapper.__wrapped__ = wrapped_init  # type: ignore[attr-defined]
    fake_ort.InferenceSession.__init__ = outer_wrapper
    rp.configure_inference_runtime(cpu_threads=2)
    assert fake_ort.InferenceSession.__init__ is outer_wrapper

    # Cycle in __wrapped__ does not hang _has_governor_in_chain.
    def cyc() -> None:
        pass

    cyc.__wrapped__ = cyc  # type: ignore[attr-defined]
    assert rp._has_governor_in_chain(cyc) is False

    # Unwrap when outer is not governor returns False cleanly.
    assert rp._unwrap_ort_wrapper() is False

    # Restore direct governor wrapper, then disable via cpu_threads=-1 -> unwraps & restores cv2.
    fake_ort.InferenceSession.__init__ = wrapped_init
    disabled = rp.configure_inference_runtime(cpu_threads=-1)
    assert disabled.enabled is False
    assert fake_ort.InferenceSession.__init__ is orig_init
    assert fake_cv2.threads == 12

    # Disabled budget leaves sess_options=None untouched if wrapper were invoked directly.
    manual_wrap = rp._make_ort_init_wrapper(orig_init, fake_ort)
    manual_wrap(object(), "d.onnx")
    assert fake_ort.calls[3][1] is None

    # Active budget with allow_spinning=None sets thread counts without adding spinning config keys.
    with monkeypatch.context() as mp:
        mp.setattr(
            rp,
            "get_active_budget",
            lambda: rp.ThreadBudget(
                enabled=True,
                intra_op_threads=2,
                inter_op_threads=1,
                allow_spinning=None,
                cv2_threads=None,
                background_priority=False,
                source="override",
            ),
        )
        manual_wrap(object(), "e.onnx")
    assert fake_ort.calls[4][1].intra_op_num_threads == 2
    assert fake_ort.calls[4][1]._entries == {}


def test_background_priority_and_uninstall(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    fake_ort = _FakeOrtModule()
    fake_cv2 = _FakeCv2Module(initial_threads=6)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    k32 = _FakeKernel32(raw_lpi=b"", priority_ok=True)
    _install_fake_kernel32(monkeypatch, k32)
    monkeypatch.setattr(rp, "detect_cpu_topology", lambda: rp.CpuTopology(8, 4, 4, 0, 8, 4, False, "win32_lpi_ex"))

    rp.configure_inference_runtime(cpu_threads=2, background_priority=True)
    assert k32.priority_calls == [rp._BELOW_NORMAL_PRIORITY_CLASS]

    rp.configure_inference_runtime(cpu_threads=2, background_priority=False)
    assert k32.priority_calls == [rp._BELOW_NORMAL_PRIORITY_CLASS, rp._NORMAL_PRIORITY_CLASS]

    # Uninstall restores priority if still applied.
    k32.priority_calls.clear()
    rp.configure_inference_runtime(cpu_threads=2, background_priority=True)
    rp.uninstall_inference_runtime()
    assert k32.priority_calls == [rp._BELOW_NORMAL_PRIORITY_CLASS, rp._NORMAL_PRIORITY_CLASS]
    assert fake_cv2.threads == 6

    # SetPriorityClass returning 0 logs warning and does not raise.
    k32_fail = _FakeKernel32(priority_ok=False, priority_err=5)
    _install_fake_kernel32(monkeypatch, k32_fail)
    with caplog.at_level(logging.WARNING, logger="pdf2musescore.runtime_perf"):
        rp.configure_inference_runtime(cpu_threads=2, background_priority=True)
    assert "Failed to set process priority class" in caplog.text

    # SetPriorityClass raising exception logs warning and does not raise.
    caplog.clear()
    k32_exc = _FakeKernel32(priority_raises=True)
    _install_fake_kernel32(monkeypatch, k32_exc)
    with caplog.at_level(logging.WARNING, logger="pdf2musescore.runtime_perf"):
        rp.configure_inference_runtime(cpu_threads=2, background_priority=True)
    assert "access denied" in caplog.text


def test_ensure_inference_runtime_configured_and_import_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ort = _FakeOrtModule()
    fake_cv2 = _FakeCv2Module(initial_threads=8)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(rp, "detect_cpu_topology", lambda: rp.CpuTopology(8, 4, 4, 0, 8, 4, False, "win32_lpi_ex"))

    # Unconfigured -> initializes defaults.
    b0 = rp.ensure_inference_runtime_configured()
    assert b0.enabled is True
    assert b0.source == "auto"
    assert b0.intra_op_threads == 4

    # Explicit config is preserved and wrapper is re-installed if removed externally.
    orig_init = fake_ort.InferenceSession.__init__._p2m_wrapped
    rp.configure_inference_runtime(cpu_threads=2)
    fake_ort.InferenceSession.__init__ = orig_init
    b1 = rp.ensure_inference_runtime_configured()
    assert b1.intra_op_threads == 2
    assert getattr(fake_ort.InferenceSession.__init__, "_p2m_governor", False) is True

    # Prior disable (-1) is respected without clobbering or re-wrapping.
    rp.configure_inference_runtime(cpu_threads=-1)
    b2 = rp.ensure_inference_runtime_configured()
    assert b2.enabled is False
    assert fake_ort.InferenceSession.__init__ is orig_init

    # Missing onnxruntime & failing cv2 helpers degrade gracefully.
    rp.uninstall_inference_runtime()
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # type: ignore[arg-type]
    fake_cv2.fail_get = True
    fake_cv2.fail_set = True
    assert rp._install_ort_wrapper() is False
    assert rp._get_cv2_threads() is None
    assert rp._set_cv2_threads(2) is False
    rp.uninstall_inference_runtime()
    assert rp._unwrap_ort_wrapper() is False


def test_budget_override_cross_thread_nested_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ort = _FakeOrtModule()
    fake_cv2 = _FakeCv2Module(initial_threads=10)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(rp, "detect_cpu_topology", lambda: rp.CpuTopology(8, 4, 4, 0, 8, 4, False, "win32_lpi_ex"))

    # Override when unconfigured works and restores prior cv2 threads on exit/exception.
    with pytest.raises(ValueError):
        with rp.budget_override(intra_op_threads=0):
            pass
    with pytest.raises(ValueError):
        with rp.budget_override(inter_op_threads=0):
            pass

    rp.configure_inference_runtime(cpu_threads=4)
    assert fake_cv2.threads == 4

    # Cross-thread visibility inside ThreadPoolExecutor.
    with rp.budget_override(intra_op_threads=1, inter_op_threads=1, allow_spinning="0", cv2_threads=1):
        assert fake_cv2.threads == 1
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(fake_ort.InferenceSession, "worker.onnx").result()
        # Outer override with cv2_threads=None nested inside cv2_threads=1 preserves cv2=1.
        with rp.budget_override(intra_op_threads=2, cv2_threads=None):
            assert rp.ensure_inference_runtime_configured().intra_op_threads == 2
            assert fake_cv2.threads == 1
            # Re-configuring while override is active keeps override effective.
            eff = rp.configure_inference_runtime(cpu_threads=3)
            assert eff.source == "context_override"
            assert eff.intra_op_threads == 2
        # Inner override with cv2_threads=2 restores outer cv2_threads=1 on exception.
        with pytest.raises(RuntimeError, match="inner boom"):
            with rp.budget_override(intra_op_threads=1, cv2_threads=2):
                assert fake_cv2.threads == 2
                raise RuntimeError("inner boom")
        assert fake_cv2.threads == 1

    # Exiting outer override restores base budget cv2_threads (now 3 from configure above).
    assert fake_cv2.threads == 3
    assert fake_ort.calls[0][1].intra_op_num_threads == 1
    assert fake_ort.calls[0][1].inter_op_num_threads == 1
    assert fake_ort.calls[0][1].get_session_config_entry("session.intra_op.allow_spinning") == "0"

    # When disabled/unconfigured, budget_override still governs ORT sessions and restores on exit.
    rp.configure_inference_runtime(cpu_threads=-1)
    assert fake_cv2.threads == 10
    orig_ort_init = fake_ort.InferenceSession.__init__
    with rp.budget_override(intra_op_threads=1, cv2_threads=1):
        assert fake_cv2.threads == 1
        fake_ort.InferenceSession("override_while_disabled.onnx")
        assert fake_ort.calls[-1][1].intra_op_num_threads == 1
    assert fake_cv2.threads == 10
    assert fake_ort.InferenceSession.__init__ is orig_ort_init

    # Configuring while inside an override with disabled base leaves override & cv2 active.
    with rp.budget_override(intra_op_threads=1, cv2_threads=None):
        eff_dis = rp.configure_inference_runtime(cpu_threads=-1)
        assert eff_dis.source == "context_override"
        assert eff_dis.cv2_threads is None
        assert fake_cv2.threads == 10
        fake_ort.InferenceSession("override_during_disable.onnx")
        assert fake_ort.calls[-1][1].intra_op_num_threads == 1
    assert fake_ort.InferenceSession.__init__ is orig_ort_init


def test_configure_idempotent_short_circuit_and_lazy_ort_and_multigroup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake_cv2 = _FakeCv2Module(initial_threads=8)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    detect_calls = 0

    def _fake_detect() -> rp.CpuTopology:
        nonlocal detect_calls
        detect_calls += 1
        return rp.CpuTopology(8, 4, 4, 0, 8, 4, False, "win32_lpi_ex")

    monkeypatch.setattr(rp, "detect_cpu_topology", _fake_detect)

    # eager_ort=False skips importing onnxruntime while still storing budget and setting cv2 threads.
    with caplog.at_level(logging.INFO, logger="pdf2musescore.runtime_perf"):
        b1 = rp.configure_inference_runtime(cpu_threads=0, background_priority=False, eager_ort=False)
        b2 = rp.configure_inference_runtime(cpu_threads=0, background_priority=False, eager_ort=False)
    assert b1 == b2
    assert b1.intra_op_threads == 4
    assert "onnxruntime" not in sys.modules
    assert detect_calls == 1
    assert caplog.text.count("Runtime CPU governor configured:") == 1

    # Invalid cpu_threads still rejected before short-circuit.
    with pytest.raises(ValueError):
        rp.configure_inference_runtime(cpu_threads=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rp.configure_inference_runtime(cpu_threads=-2)

    # Multi-group Win32 (>1 active processor group) skips group-0-only affinity intersection.
    rp.uninstall_inference_runtime()
    monkeypatch.undo()
    entries = [(0, 0, [(0, 0b11)]), (0, 0, [(1, 0b11)])]
    k32 = _FakeKernel32(raw_lpi=_pack_lpi_buffer(entries), proc_mask=0b1)
    k32.GetActiveProcessorGroupCount = lambda: 2  # type: ignore[attr-defined]
    _install_fake_kernel32(monkeypatch, k32)
    topo_mg = rp.detect_cpu_topology()
    assert topo_mg.physical_cores == 2
    assert topo_mg.logical_cores == 4
    assert topo_mg.affinity_logical_cores == 4


def test_summary_formatting_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert rp.get_runtime_perf_summary() == "governor=not-configured"

    fb_topo = rp.CpuTopology(8, 8, 8, 0, 8, 8, False, "fallback")
    monkeypatch.setattr(rp, "detect_cpu_topology", lambda: fb_topo)
    assert rp.get_cpu_topology_summary() == "8 logical (fallback)"

    nh_topo = rp.CpuTopology(8, 4, 4, 0, 6, 4, False, "win32_lpi_ex")
    monkeypatch.setattr(rp, "detect_cpu_topology", lambda: nh_topo)
    rp.configure_inference_runtime(cpu_threads=2)
    assert rp.get_cpu_topology_summary() == "4 physical, 8 logical (affinity=6, effective=4)"
    assert (
        rp.get_runtime_perf_summary()
        == "governor=active (override), intra=2, inter=1, spin=0, cv2=2, bg_prio=False"
    )

    hybrid_topo = rp.CpuTopology(16, 12, 4, 8, 16, 8, True, "win32_lpi_ex")
    monkeypatch.setattr(rp, "detect_cpu_topology", lambda: hybrid_topo)
    rp.configure_inference_runtime(cpu_threads=-1, background_priority=False)
    assert rp.get_cpu_topology_summary() == "4P+8E (12 physical, 16 logical, affinity=16, effective=8)"
    assert rp.get_runtime_perf_summary() == "governor=disabled"

    rp.configure_inference_runtime(cpu_threads=-1, background_priority=True)
    assert rp.get_runtime_perf_summary() == "governor=disabled, bg_prio=True"
