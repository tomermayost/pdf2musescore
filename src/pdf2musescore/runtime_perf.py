"""CPU topology detection and ONNX Runtime / OpenCV thread governance.

This module keeps top-level imports strictly standard-library only. ``onnxruntime``
and ``cv2`` are imported lazily inside runtime configuration helpers so startup
and lightweight CLI commands avoid importing native inference libraries upfront.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

_RELATION_PROCESSOR_CORE = 0
_ERROR_INSUFFICIENT_BUFFER = 122
_NORMAL_PRIORITY_CLASS = 0x00000020
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
_AUTO_MAX_THREADS = 4
_ALLOW_SPINNING_KEYS: tuple[str, ...] = (
    "session.intra_op.allow_spinning",
    "session.inter_op.allow_spinning",
)


@dataclass(frozen=True)
class CpuTopology:
    """Snapshot of logical, physical, hybrid (P/E), and affinity-accessible CPU cores."""

    logical_cores: int
    physical_cores: int
    p_cores: int
    e_cores: int
    affinity_logical_cores: int
    effective_cores: int
    hybrid: bool
    detection_method: str


@dataclass(frozen=True)
class ThreadBudget:
    """Resolved CPU threading and priority policy for inference runtimes."""

    enabled: bool
    intra_op_threads: int
    inter_op_threads: int
    allow_spinning: str | None
    cv2_threads: int | None
    background_priority: bool
    source: str


class _GROUP_AFFINITY(ctypes.Structure):
    _fields_ = [
        ("Mask", ctypes.c_size_t),
        ("Group", ctypes.c_uint16),
        ("Reserved", ctypes.c_uint16 * 3),
    ]


class _PROCESSOR_RELATIONSHIP(ctypes.Structure):
    _fields_ = [
        ("Flags", ctypes.c_uint8),
        ("EfficiencyClass", ctypes.c_uint8),
        ("Reserved", ctypes.c_uint8 * 20),
        ("GroupCount", ctypes.c_uint16),
    ]


class _SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX_HEADER(ctypes.Structure):
    _fields_ = [
        ("Relationship", ctypes.c_int32),
        ("Size", ctypes.c_uint32),
    ]


_STATE_LOCK = threading.Lock()
_override_stack: list[ThreadBudget] = []
_base_budget: ThreadBudget | None = None
_configured: bool = False
_configured_key: tuple[int, bool] | None = None
_configured_topology: CpuTopology | None = None
_orig_cv2_threads: int | None = None
_priority_applied: bool = False


def _fallback_topology() -> CpuTopology:
    logical = max(1, os.cpu_count() or 1)
    return CpuTopology(
        logical_cores=logical,
        physical_cores=logical,
        p_cores=logical,
        e_cores=0,
        affinity_logical_cores=logical,
        effective_cores=logical,
        hybrid=False,
        detection_method="fallback",
    )


def _load_win32_kernel32() -> Any:
    """Return a local WinDLL handle for ``kernel32`` with explicit 64-bit-safe signatures."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.GetProcessAffinityMask.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel32.GetProcessAffinityMask.restype = ctypes.c_int
    kernel32.GetLogicalProcessorInformationEx.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    kernel32.GetLogicalProcessorInformationEx.restype = ctypes.c_int
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.SetPriorityClass.restype = ctypes.c_int
    if hasattr(kernel32, "GetActiveProcessorGroupCount"):
        kernel32.GetActiveProcessorGroupCount.argtypes = []
        kernel32.GetActiveProcessorGroupCount.restype = ctypes.c_uint16
    return kernel32


def detect_cpu_topology() -> CpuTopology:
    """Detect physical, hybrid (P/E), logical, and affinity-accessible CPU cores."""
    if sys.platform != "win32":
        return _fallback_topology()

    try:
        kernel32 = _load_win32_kernel32()
        buf_len = ctypes.c_uint32(0)
        rc = kernel32.GetLogicalProcessorInformationEx(_RELATION_PROCESSOR_CORE, None, ctypes.byref(buf_len))
        if rc != 0 or ctypes.get_last_error() != _ERROR_INSUFFICIENT_BUFFER or buf_len.value == 0:
            log.debug(
                "GetLogicalProcessorInformationEx size probe failed (rc=%s, err=%s, size=%s); using fallback",
                rc,
                ctypes.get_last_error(),
                buf_len.value,
            )
            return _fallback_topology()

        buf = ctypes.create_string_buffer(int(buf_len.value))
        for _ in range(2):
            rc = kernel32.GetLogicalProcessorInformationEx(_RELATION_PROCESSOR_CORE, buf, ctypes.byref(buf_len))
            if rc != 0:
                break
            err = ctypes.get_last_error()
            if err == _ERROR_INSUFFICIENT_BUFFER and buf_len.value > len(buf):
                buf = ctypes.create_string_buffer(int(buf_len.value))
                continue
            log.debug("GetLogicalProcessorInformationEx query failed (err=%s); using fallback", err)
            return _fallback_topology()
        else:
            return _fallback_topology()

        actual_len = min(int(buf_len.value), len(buf))
        header_size = ctypes.sizeof(_SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX_HEADER)
        proc_size = ctypes.sizeof(_PROCESSOR_RELATIONSHIP)
        ga_size = ctypes.sizeof(_GROUP_AFFINITY)
        min_entry_size = header_size + proc_size

        all_cores: list[tuple[int, list[tuple[int, int]]]] = []
        offset = 0
        while offset + header_size <= actual_len:
            header = _SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX_HEADER.from_buffer(buf, offset)
            entry_size = int(header.Size)
            if entry_size == 0 or offset + entry_size > actual_len:
                break
            if header.Relationship == _RELATION_PROCESSOR_CORE and entry_size >= min_entry_size:
                proc = _PROCESSOR_RELATIONSHIP.from_buffer(buf, offset + header_size)
                entry_end = offset + entry_size
                group_masks: list[tuple[int, int]] = []
                for idx in range(int(proc.GroupCount)):
                    gm_offset = offset + min_entry_size + (idx * ga_size)
                    if gm_offset + ga_size > entry_end:
                        break
                    gm = _GROUP_AFFINITY.from_buffer(buf, gm_offset)
                    group_masks.append((int(gm.Group), int(gm.Mask)))
                if group_masks:
                    all_cores.append((int(proc.EfficiencyClass), group_masks))
            offset += entry_size

        if not all_cores:
            log.debug("No processor cores parsed from GetLogicalProcessorInformationEx; using fallback")
            return _fallback_topology()

        all_logical = sum(mask.bit_count() for _, gms in all_cores for _, mask in gms)
        logical_cores = max(1, all_logical or (os.cpu_count() or 1))

        proc_mask = ctypes.c_size_t(0)
        sys_mask = ctypes.c_size_t(0)
        handle = kernel32.GetCurrentProcess()
        group_count = 1
        get_group_count = getattr(kernel32, "GetActiveProcessorGroupCount", None)
        if callable(get_group_count):
            try:
                gc = int(get_group_count())
                if gc >= 1:
                    group_count = gc
            except Exception:
                group_count = 1
        has_affinity = (
            group_count == 1
            and bool(kernel32.GetProcessAffinityMask(handle, ctypes.byref(proc_mask), ctypes.byref(sys_mask)))
            and int(proc_mask.value) > 0
        )

        active_cores = all_cores
        affinity_logical = logical_cores
        if has_affinity:
            p_mask = int(proc_mask.value)
            intersected = [
                (eff, gms)
                for eff, gms in all_cores
                if any(group == 0 and (mask & p_mask) != 0 for group, mask in gms)
            ]
            if intersected:
                active_cores = intersected
                affinity_logical = max(1, p_mask.bit_count())

        eff_values = {eff for eff, _ in active_cores}
        if len(eff_values) > 1:
            max_eff = max(eff_values)
            p_cores = sum(1 for eff, _ in active_cores if eff == max_eff)
            e_cores = len(active_cores) - p_cores
            hybrid = True
        else:
            p_cores = len(active_cores)
            e_cores = 0
            hybrid = False

        physical_cores = max(1, len(active_cores))
        effective_cores = max(1, p_cores + (e_cores // 2))
        return CpuTopology(
            logical_cores=logical_cores,
            physical_cores=physical_cores,
            p_cores=p_cores,
            e_cores=e_cores,
            affinity_logical_cores=affinity_logical,
            effective_cores=effective_cores,
            hybrid=hybrid,
            detection_method="win32_lpi_ex",
        )
    except Exception as exc:
        log.debug("CPU topology detection failed (%s: %s); using fallback", type(exc).__name__, exc)
        return _fallback_topology()


def compute_thread_budget(
    topology: CpuTopology,
    *,
    cpu_threads: int = 0,
    background_priority: bool = False,
) -> ThreadBudget:
    """Compute the :class:`ThreadBudget` for ``topology`` and user configuration."""
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int):
        raise ValueError(f"cpu_threads must be an integer, got {cpu_threads!r}")
    if cpu_threads < -1:
        raise ValueError(f"cpu_threads must be >= -1, got {cpu_threads!r}")

    avail_logical = max(1, topology.affinity_logical_cores)
    bg = bool(background_priority)
    if cpu_threads == -1:
        return ThreadBudget(
            enabled=False,
            intra_op_threads=0,
            inter_op_threads=0,
            allow_spinning=None,
            cv2_threads=None,
            background_priority=bg,
            source="disabled",
        )
    if cpu_threads > 0:
        threads = max(1, min(cpu_threads, avail_logical))
        source = "override"
    else:
        threads = max(1, min(_AUTO_MAX_THREADS, topology.effective_cores, avail_logical))
        source = "auto"
    return ThreadBudget(
        enabled=True,
        intra_op_threads=threads,
        inter_op_threads=1,
        allow_spinning="0",
        cv2_threads=threads,
        background_priority=bg,
        source=source,
    )


def _has_governor_in_chain(func: Any) -> bool:
    seen: set[int] = set()
    current = func
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "_p2m_governor", False):
            return True
        nxt = getattr(current, "_p2m_wrapped", None)
        if nxt is None:
            nxt = getattr(current, "__wrapped__", None)
        current = nxt
    return False


def _apply_session_config_default(sess_options: Any, key: str, value: str) -> None:
    try:
        existing = sess_options.get_session_config_entry(key)
    except Exception:
        existing = None
    if existing is not None and str(existing).strip() != "":
        return
    try:
        sess_options.add_session_config_entry(key, value)
    except Exception as exc:
        log.debug("Could not set ONNX Runtime session option %s=%r: %s", key, value, exc)


def _make_ort_init_wrapper(orig_init: Any, ort_mod: Any) -> Any:
    def _p2m_ort_init(
        self: Any,
        path_or_bytes: Any,
        sess_options: Any = None,
        providers: Any = None,
        provider_options: Any = None,
        **kwargs: Any,
    ) -> Any:
        budget = get_active_budget()
        if budget is not None and budget.enabled:
            if sess_options is None:
                sess_options = ort_mod.SessionOptions()
            if getattr(sess_options, "intra_op_num_threads", 0) <= 0:
                sess_options.intra_op_num_threads = budget.intra_op_threads
            if getattr(sess_options, "inter_op_num_threads", 0) <= 0:
                sess_options.inter_op_num_threads = budget.inter_op_threads
            if budget.allow_spinning is not None:
                for key in _ALLOW_SPINNING_KEYS:
                    _apply_session_config_default(sess_options, key, budget.allow_spinning)
        return orig_init(
            self,
            path_or_bytes,
            sess_options=sess_options,
            providers=providers,
            provider_options=provider_options,
            **kwargs,
        )

    _p2m_ort_init._p2m_governor = True  # type: ignore[attr-defined]
    _p2m_ort_init._p2m_governor_fn = _p2m_ort_init  # type: ignore[attr-defined]
    _p2m_ort_init._p2m_wrapped = orig_init  # type: ignore[attr-defined]
    _p2m_ort_init.__wrapped__ = orig_init  # type: ignore[attr-defined]
    return _p2m_ort_init


def _install_ort_wrapper() -> bool:
    try:
        import onnxruntime as ort
    except Exception as exc:
        log.debug("onnxruntime not available (%s: %s); skipping ORT thread governor wrapper", type(exc).__name__, exc)
        return False
    sess_cls = getattr(ort, "InferenceSession", None)
    if sess_cls is None:
        log.debug("onnxruntime.InferenceSession not available; skipping ORT thread governor wrapper")
        return False
    current_init = sess_cls.__init__
    if _has_governor_in_chain(current_init):
        return True
    sess_cls.__init__ = _make_ort_init_wrapper(current_init, ort)  # type: ignore[method-assign]
    log.debug("Installed ONNX Runtime InferenceSession thread governor wrapper")
    return True


def _is_ort_wrapper_installed() -> bool:
    ort = sys.modules.get("onnxruntime")
    if ort is None:
        return False
    sess_cls = getattr(ort, "InferenceSession", None)
    if sess_cls is None:
        return False
    return _has_governor_in_chain(sess_cls.__init__)


def _unwrap_ort_wrapper() -> bool:
    ort = sys.modules.get("onnxruntime")
    if ort is None:
        return False
    sess_cls = getattr(ort, "InferenceSession", None)
    if sess_cls is None:
        return False
    current_init = sess_cls.__init__
    if getattr(current_init, "_p2m_governor_fn", None) is current_init:
        sess_cls.__init__ = current_init._p2m_wrapped  # type: ignore[method-assign]
        log.debug("Removed ONNX Runtime InferenceSession thread governor wrapper")
        return True
    return False


def _get_cv2_threads() -> int | None:
    try:
        import cv2

        return int(cv2.getNumThreads())
    except Exception as exc:
        log.debug("Could not read OpenCV thread count (%s: %s)", type(exc).__name__, exc)
        return None


def _set_cv2_threads(threads: int) -> bool:
    try:
        import cv2

        cv2.setNumThreads(int(threads))
        return True
    except Exception as exc:
        log.debug("Could not set OpenCV thread count to %s (%s: %s)", threads, type(exc).__name__, exc)
        return False


def _apply_process_priority(background_priority: bool, *, currently_applied: bool) -> bool:
    if sys.platform != "win32":
        return False
    if background_priority:
        target_class = _BELOW_NORMAL_PRIORITY_CLASS
        label = "BELOW_NORMAL_PRIORITY_CLASS"
    elif currently_applied:
        target_class = _NORMAL_PRIORITY_CLASS
        label = "NORMAL_PRIORITY_CLASS"
    else:
        return False
    try:
        kernel32 = _load_win32_kernel32()
        handle = kernel32.GetCurrentProcess()
        if kernel32.SetPriorityClass(handle, target_class):
            log.info("Set process priority class to %s", label)
            return background_priority
        log.warning("Failed to set process priority class to %s (err=%s)", label, ctypes.get_last_error())
        return currently_applied
    except Exception as exc:
        log.warning("Failed to set process priority class to %s (%s: %s)", label, type(exc).__name__, exc)
        return currently_applied


def get_active_budget() -> ThreadBudget | None:
    """Return the currently active :class:`ThreadBudget` (override takes precedence)."""
    with _STATE_LOCK:
        if _override_stack:
            return _override_stack[-1]
        return _base_budget


def configure_inference_runtime(
    *,
    cpu_threads: int = 0,
    background_priority: bool = False,
    eager_ort: bool = True,
) -> ThreadBudget:
    """Configure process-wide ONNX Runtime, OpenCV, and optional priority governance."""
    global _base_budget, _configured, _configured_key, _configured_topology, _orig_cv2_threads, _priority_applied

    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int):
        raise ValueError(f"cpu_threads must be an integer, got {cpu_threads!r}")
    if cpu_threads < -1:
        raise ValueError(f"cpu_threads must be >= -1, got {cpu_threads!r}")

    req_key = (cpu_threads, bool(background_priority))
    with _STATE_LOCK:
        if (
            _configured
            and _configured_key == req_key
            and _base_budget is not None
            and (not req_key[1] or _priority_applied or sys.platform != "win32")
        ):
            if eager_ort and _base_budget.enabled:
                _install_ort_wrapper()
            return _override_stack[-1] if _override_stack else _base_budget

    topology = detect_cpu_topology()
    budget = compute_thread_budget(
        topology,
        cpu_threads=cpu_threads,
        background_priority=background_priority,
    )
    log.debug("Detected CPU topology (%s): %s", topology.detection_method, _format_topology(topology))

    with _STATE_LOCK:
        _configured = True
        _configured_key = req_key
        _configured_topology = topology
        _base_budget = budget
        has_override = bool(_override_stack)
        effective = _override_stack[-1] if has_override else budget
        if budget.enabled:
            if eager_ort or "onnxruntime" in sys.modules:
                _install_ort_wrapper()
            if _orig_cv2_threads is None and not has_override:
                _orig_cv2_threads = _get_cv2_threads()
            if effective.cv2_threads is not None:
                _set_cv2_threads(effective.cv2_threads)
        else:
            if not has_override:
                _unwrap_ort_wrapper()
                if _orig_cv2_threads is not None:
                    _set_cv2_threads(_orig_cv2_threads)
        _priority_applied = _apply_process_priority(
            budget.background_priority,
            currently_applied=_priority_applied,
        )

    log.info(
        "Runtime CPU governor configured: %s | topology: %s",
        _format_budget(effective),
        _format_topology(topology),
    )
    return effective


def ensure_inference_runtime_configured() -> ThreadBudget:
    """Ensure the CPU governor has been configured at least once using defaults."""
    with _STATE_LOCK:
        if _configured and _base_budget is not None:
            if _base_budget.enabled or _override_stack:
                _install_ort_wrapper()
            return _override_stack[-1] if _override_stack else _base_budget
    return configure_inference_runtime(cpu_threads=0, background_priority=False)


@contextlib.contextmanager
def budget_override(
    *,
    intra_op_threads: int | None = None,
    inter_op_threads: int | None = None,
    allow_spinning: str | None = None,
    cv2_threads: int | None = None,
) -> Iterator[ThreadBudget]:
    """Temporarily push a process-wide :class:`ThreadBudget` override across all threads."""
    prior_cv2: int | None = _get_cv2_threads() if cv2_threads is not None else None
    installed_ort_here = False
    with _STATE_LOCK:
        base = _override_stack[-1] if _override_stack else _base_budget
        if base is not None and base.enabled:
            eff_intra = base.intra_op_threads if intra_op_threads is None else int(intra_op_threads)
            eff_inter = base.inter_op_threads if inter_op_threads is None else int(inter_op_threads)
            eff_spin = base.allow_spinning if allow_spinning is None else allow_spinning
            eff_cv2 = base.cv2_threads if cv2_threads is None else int(cv2_threads)
            eff_bg = base.background_priority
        else:
            eff_intra = 1 if intra_op_threads is None else int(intra_op_threads)
            eff_inter = 1 if inter_op_threads is None else int(inter_op_threads)
            eff_spin = "0" if allow_spinning is None else allow_spinning
            eff_cv2 = None if cv2_threads is None else int(cv2_threads)
            eff_bg = base.background_priority if base is not None else False
        if eff_intra < 1:
            raise ValueError(f"intra_op_threads must be >= 1, got {eff_intra}")
        if eff_inter < 1:
            raise ValueError(f"inter_op_threads must be >= 1, got {eff_inter}")
        override = ThreadBudget(
            enabled=True,
            intra_op_threads=eff_intra,
            inter_op_threads=eff_inter,
            allow_spinning=eff_spin,
            cv2_threads=eff_cv2,
            background_priority=eff_bg,
            source="context_override",
        )
        _override_stack.append(override)
        if not _is_ort_wrapper_installed():
            installed_ort_here = _install_ort_wrapper()
    if cv2_threads is not None:
        _set_cv2_threads(int(cv2_threads))
    log.debug("Entered runtime_perf budget override: %s", _format_budget(override))
    try:
        yield override
    finally:
        restore_cv2: int | None = None
        with _STATE_LOCK:
            for idx in range(len(_override_stack) - 1, -1, -1):
                if _override_stack[idx] is override:
                    del _override_stack[idx]
                    break
            if installed_ort_here and not _override_stack and (_base_budget is None or not _base_budget.enabled):
                _unwrap_ort_wrapper()
            if cv2_threads is not None:
                if _override_stack and _override_stack[-1].cv2_threads is not None:
                    restore_cv2 = _override_stack[-1].cv2_threads
                elif _base_budget is not None and _base_budget.enabled and _base_budget.cv2_threads is not None:
                    restore_cv2 = _base_budget.cv2_threads
                else:
                    restore_cv2 = prior_cv2
        if cv2_threads is not None and restore_cv2 is not None:
            _set_cv2_threads(restore_cv2)
        log.debug("Exited runtime_perf budget override: %s", _format_budget(override))


def uninstall_inference_runtime() -> None:
    """Restore patched constructors, OpenCV threads, and process priority state."""
    global _base_budget, _configured, _configured_key, _configured_topology, _orig_cv2_threads, _priority_applied

    with _STATE_LOCK:
        _unwrap_ort_wrapper()
        if _orig_cv2_threads is not None and "cv2" in sys.modules:
            _set_cv2_threads(_orig_cv2_threads)
        if _priority_applied:
            _apply_process_priority(False, currently_applied=True)
        _override_stack.clear()
        _base_budget = None
        _configured = False
        _configured_key = None
        _configured_topology = None
        _orig_cv2_threads = None
        _priority_applied = False
    log.debug("Uninstalled runtime CPU governor state")


def _format_topology(topology: CpuTopology) -> str:
    if topology.detection_method == "fallback":
        return f"{topology.logical_cores} logical (fallback)"
    if topology.hybrid:
        return (
            f"{topology.p_cores}P+{topology.e_cores}E "
            f"({topology.physical_cores} physical, {topology.logical_cores} logical, "
            f"affinity={topology.affinity_logical_cores}, effective={topology.effective_cores})"
        )
    return (
        f"{topology.physical_cores} physical, {topology.logical_cores} logical "
        f"(affinity={topology.affinity_logical_cores}, effective={topology.effective_cores})"
    )


def _format_budget(budget: ThreadBudget | None) -> str:
    if budget is None:
        return "governor=not-configured"
    if not budget.enabled:
        if budget.background_priority:
            return "governor=disabled, bg_prio=True"
        return "governor=disabled"
    return (
        f"governor=active ({budget.source}), "
        f"intra={budget.intra_op_threads}, "
        f"inter={budget.inter_op_threads}, "
        f"spin={budget.allow_spinning}, "
        f"cv2={budget.cv2_threads}, "
        f"bg_prio={budget.background_priority}"
    )


def get_cpu_topology_summary() -> str:
    """Return a concise, non-PII summary of the detected CPU topology."""
    with _STATE_LOCK:
        topology = _configured_topology
    if topology is None:
        topology = detect_cpu_topology()
    return _format_topology(topology)


def get_runtime_perf_summary() -> str:
    """Return a concise, non-PII summary of active CPU governor settings."""
    return _format_budget(get_active_budget())
