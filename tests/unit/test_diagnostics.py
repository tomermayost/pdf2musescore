"""Unit tests for verbose diagnostics, stdio capture, memory snapshot, and crash hooks."""

from __future__ import annotations

import io
import logging
import sys
import threading
from types import SimpleNamespace

import pytest

from pdf2musescore import diagnostics


def test_memory_status_and_snapshot(monkeypatch) -> None:
    snap = diagnostics.memory_snapshot()
    if sys.platform == "win32":
        status = diagnostics.get_memory_status()
        assert status is not None
        total_b, avail_b, load_pct = status
        assert total_b > 0 and avail_b >= 0 and 0 <= load_pct <= 100
        assert "RAM available" in snap and "GB" in snap

    monkeypatch.setattr(sys, "platform", "linux")
    assert diagnostics.get_memory_status() is None
    assert diagnostics.memory_snapshot() == "RAM status unavailable"

    # Simulate ctypes failure on Windows
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        diagnostics.ctypes,
        "windll",
        SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=lambda _ptr: 0)),
        raising=False,
    )
    assert diagnostics.get_memory_status() is None


def test_collect_and_log_environment_info(monkeypatch, caplog) -> None:
    info = diagnostics.collect_environment_info()
    for key in (
        "app",
        "homr",
        "rapidocr",
        "onnxruntime",
        "onnxruntime_providers",
        "numpy",
        "opencv",
        "pypdfium2",
        "pillow",
        "python",
        "os",
        "machine",
        "cpu_count",
        "cpu_topology",
        "runtime_perf",
        "frozen",
        "msix",
        "edition",
        "other_install",
        "memory",
    ):
        assert key in info and info[key]

    from pdf2musescore.install_detect import InstalledEdition

    monkeypatch.setattr(diagnostics, "is_msix_package", lambda: True)
    monkeypatch.setattr(
        diagnostics,
        "detect_other_edition",
        lambda store_mode: InstalledEdition(kind="standalone", version="0.4.5"),
    )
    info_store = diagnostics.collect_environment_info()
    assert info_store["edition"] == "store"
    assert info_store["other_install"] == "standalone v0.4.5"

    monkeypatch.setattr(
        diagnostics,
        "detect_other_edition",
        lambda store_mode: (_ for _ in ()).throw(RuntimeError("probe fail")),
    )
    info_err = diagnostics.collect_environment_info()
    assert info_err["other_install"] == "unknown"

    with caplog.at_level("INFO", logger="pdf2musescore.diagtest"):
        logger = logging.getLogger("pdf2musescore.diagtest")
        logged = diagnostics.log_environment(logger)
    assert logged["app"] == info["app"]
    assert "Environment diagnostic info:" in caplog.text
    assert "env[homr] =" in caplog.text

    # Metadata/providers failure fallbacks return 'unknown'/'unavailable'
    import importlib.metadata

    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError(name)),
    )
    monkeypatch.setattr(diagnostics, "_ort_providers", lambda: (_ for _ in ()).throw(RuntimeError("no ort")))
    monkeypatch.setattr(diagnostics, "_cv2_version", lambda: (_ for _ in ()).throw(ImportError("no cv2")))
    fallback_info = diagnostics.collect_environment_info()
    assert fallback_info["homr"] == "unknown"
    assert fallback_info["opencv"] == "unknown"
    assert "unavailable" in fallback_info["onnxruntime_providers"]

    # Non-PII check and runtime_perf error fallback paths
    assert "C:\\Users\\" not in info["cpu_topology"]
    assert "C:\\Users\\" not in info["runtime_perf"]
    import pdf2musescore.runtime_perf as runtime_perf_mod

    monkeypatch.setattr(
        runtime_perf_mod,
        "get_cpu_topology_summary",
        lambda: (_ for _ in ()).throw(RuntimeError("topo boom")),
    )
    monkeypatch.setattr(
        runtime_perf_mod,
        "get_runtime_perf_summary",
        lambda: (_ for _ in ()).throw(RuntimeError("perf boom")),
    )
    rp_err_info = diagnostics.collect_environment_info()
    assert "unavailable" in rp_err_info["cpu_topology"] and "topo boom" in rp_err_info["cpu_topology"]
    assert "unavailable" in rp_err_info["runtime_perf"] and "perf boom" in rp_err_info["runtime_perf"]


def test_logger_writer_buffering_passthrough_and_reentrancy(caplog) -> None:
    buf_stream = io.StringIO()
    logger = logging.getLogger("pdf2musescore.writer_test")
    writer = diagnostics.LoggerWriter(logger, logging.INFO, passthrough=buf_stream)

    assert writer.writable() is True
    assert writer.isatty() is False
    assert writer.encoding == "utf-8"
    with pytest.raises(io.UnsupportedOperation):
        writer.fileno()

    with caplog.at_level("INFO", logger="pdf2musescore.writer_test"):
        assert writer.write("") == 0
        writer.write("hello ")
        writer.write("world\r\nstep 1\rstep 2\ntrailing")
        assert [r.message for r in caplog.records] == ["hello world", "step 1", "step 2"]
        writer.flush()
        assert [r.message for r in caplog.records] == ["hello world", "step 1", "step 2", "trailing"]

    assert "trailing" in buf_stream.getvalue()

    # Reentrancy guard prevents infinite recursion if a log handler writes back to writer
    class ReentrantHandler(logging.Handler):
        def emit(self, record):
            writer.write("reentrant line\n")

    h = ReentrantHandler()
    logger.addHandler(h)
    try:
        before = len(caplog.records)
        with caplog.at_level("INFO", logger="pdf2musescore.writer_test"):
            writer.write("outer line\n")
        assert len(caplog.records) == before + 1
        assert caplog.records[-1].message == "outer line"
    finally:
        logger.removeHandler(h)


def test_logger_writer_strips_ansi_single_chunked_and_flush(caplog) -> None:
    buf_stream = io.StringIO()
    logger = logging.getLogger("pdf2musescore.ansi_writer_test")
    writer = diagnostics.LoggerWriter(logger, logging.INFO, passthrough=buf_stream)

    assert diagnostics.strip_ansi("plain message") == "plain message"
    assert (
        diagnostics.strip_ansi("\x1b]8;;https://example.com\x1b\\Click here\x1b]8;;\x1b\\")
        == "Click here"
    )
    assert diagnostics.strip_ansi("\x1b]0;Window Title\x07Body\x1bM") == "Body"

    colored_rapidocr = (
        "\x1b[33m[WARNING] 2026-12-05 18:00:00,000 [RapidOCR] main.py:164: "
        "The text detection result is empty\x1b[0m\n"
    )
    with caplog.at_level("INFO", logger="pdf2musescore.ansi_writer_test"):
        writer.write(colored_rapidocr)
        # Split an escape sequence across multiple chunked write() calls
        writer.write("\x1b[")
        writer.write("38;2;255;128;0m[WARNING] ")
        writer.write("chunked color text\x1b[0")
        writer.write("m\n")
        # Pure ANSI + whitespace line produces no empty log record
        writer.write("\x1b[33m   \x1b[0m\n")
        # Plain text remains untouched
        writer.write("plain stdout line\n")
        # Flush strips ANSI on trailing partial line
        writer.write("\x1b[31mtrailing error text\x1b[0m")
        writer.flush()
        # Flush on pure ANSI reset produces no empty log record
        writer.write("\x1b[0m   ")
        writer.flush()

    messages = [r.message for r in caplog.records]
    assert messages == [
        "[WARNING] 2026-12-05 18:00:00,000 [RapidOCR] main.py:164: The text detection result is empty",
        "[WARNING] chunked color text",
        "plain stdout line",
        "trailing error text",
    ]
    assert all("\x1b" not in msg for msg in messages)
    # Underlying passthrough stream still receives original raw ANSI sequences
    assert "\x1b[33m" in buf_stream.getvalue()


def test_install_stdio_capture_and_restore(caplog) -> None:
    orig_out, orig_err = sys.stdout, sys.stderr
    restore = diagnostics.install_stdio_capture()
    try:
        with caplog.at_level("INFO", logger="pdf2musescore.thirdparty"):
            print("homr stdout detail")
            print("No staffs found", file=sys.stderr)
            # Second install unwraps passthrough cleanly without double-wrapping
            restore2 = diagnostics.install_stdio_capture()
            try:
                assert isinstance(sys.stderr, diagnostics.LoggerWriter)
                assert sys.stderr.passthrough is getattr(orig_err, "passthrough", orig_err)
            finally:
                restore2()
        assert "homr stdout detail" in caplog.text
        assert "No staffs found" in caplog.text
    finally:
        restore()
        # Ensure original pytest capture streams are fully restored even if double-wrapped
        sys.stdout = orig_out
        sys.stderr = orig_err


def test_install_crash_handlers_writes_crash_log_and_hooks(monkeypatch, tmp_path, caplog) -> None:
    orig_calls: list[str] = []

    def fake_sys_hook(*_a):
        orig_calls.append("sys")

    def fake_thr_hook(*_a):
        orig_calls.append("thr")

    def fake_unr_hook(*_a):
        orig_calls.append("unr")

    monkeypatch.setattr(sys, "excepthook", fake_sys_hook)
    monkeypatch.setattr(threading, "excepthook", fake_thr_hook)
    monkeypatch.setattr(sys, "unraisablehook", fake_unr_hook)

    handlers = diagnostics.install_crash_handlers(tmp_path / "logs")
    try:
        assert handlers.log_path == tmp_path / "logs" / "crash.log"
        crash_text = handlers.log_path.read_text(encoding="utf-8")
        assert "pdf2musescore" in crash_text and "pid=" in crash_text

        with caplog.at_level("ERROR", logger="pdf2musescore.crash"):
            try:
                raise ValueError("top-level crash")
            except ValueError:
                sys.excepthook(*sys.exc_info())

            try:
                raise RuntimeError("worker crash")
            except RuntimeError as exc:
                args = SimpleNamespace(
                    exc_type=RuntimeError,
                    exc_value=exc,
                    exc_traceback=exc.__traceback__,
                    thread=SimpleNamespace(name="worker-1"),
                )
                threading.excepthook(args)

            try:
                raise OSError("gc finalize fail")
            except OSError as exc:
                unr = SimpleNamespace(
                    exc_type=OSError,
                    exc_value=exc,
                    exc_traceback=exc.__traceback__,
                    err_msg="Exception ignored in",
                    object=object(),
                )
                sys.unraisablehook(unr)

        assert orig_calls == ["sys", "thr", "unr"]
        assert "Unhandled exception" in caplog.text
        assert "top-level crash" in caplog.text
        assert "worker-1" in caplog.text and "worker crash" in caplog.text
        assert "gc finalize fail" in caplog.text

        # sys.excepthook and threading.excepthook append tracebacks to crash.log; unraisable does not
        written_crash = handlers.log_path.read_text(encoding="utf-8")
        assert "ValueError: top-level crash" in written_crash
        assert "RuntimeError: worker crash" in written_crash
        assert "gc finalize fail" not in written_crash

        from pdf2musescore.bug_report import detect_previous_crash

        detected = detect_previous_crash(tmp_path / "logs", current_pid=999999)
        assert detected is not None
        assert "RuntimeError: worker crash" in detected.excerpt
    finally:
        handlers.uninstall()
        handlers.uninstall()  # idempotent
        assert sys.excepthook is fake_sys_hook
        assert threading.excepthook is fake_thr_hook
        assert sys.unraisablehook is fake_unr_hook


def test_check_low_memory_warning(monkeypatch, caplog) -> None:
    gib = 1024**3
    logger = logging.getLogger("pdf2musescore.lowram_test")

    # Below 2.5 GB at 300 DPI -> warns with 200 DPI suggestion
    monkeypatch.setattr(diagnostics, "get_memory_status", lambda: (4 * gib, int(1.4 * gib), 65))
    with caplog.at_level("WARNING", logger="pdf2musescore.lowram_test"):
        assert diagnostics.check_low_memory_warning(logger, render_dpi=300) is True
    assert "Low available memory: 1.4 GB free" in caplog.text
    assert "lower Scan Quality (DPI) to 200" in caplog.text

    # Below 2.5 GB already at 200 DPI -> warns without repeating the 200 DPI suggestion
    caplog.clear()
    with caplog.at_level("WARNING", logger="pdf2musescore.lowram_test"):
        assert diagnostics.check_low_memory_warning(logger, render_dpi=200) is True
    assert "Low available memory" in caplog.text
    assert "lower Scan Quality (DPI) to 200" not in caplog.text

    # Above threshold -> False, no warning
    caplog.clear()
    monkeypatch.setattr(diagnostics, "get_memory_status", lambda: (8 * gib, 4 * gib, 50))
    with caplog.at_level("WARNING", logger="pdf2musescore.lowram_test"):
        assert diagnostics.check_low_memory_warning(logger, render_dpi=300) is False
    assert caplog.text == ""

    # Unavailable RAM info -> False, no warning
    monkeypatch.setattr(diagnostics, "get_memory_status", lambda: None)
    assert diagnostics.check_low_memory_warning(logger, render_dpi=300) is False

    # Full Score Mode uses ~3.5 GB threshold
    caplog.clear()
    monkeypatch.setattr(diagnostics, "get_memory_status", lambda: (8 * gib, 3 * gib, 62))
    with caplog.at_level("WARNING", logger="pdf2musescore.lowram_test"):
        assert diagnostics.check_low_memory_warning(logger, render_dpi=500, full_score=False) is False
        assert diagnostics.check_low_memory_warning(logger, render_dpi=500, full_score=True) is True
    assert "Full Score Mode" in caplog.text


def test_resolve_package_version_duplicates_corrupt_ordering_and_dedup(
    tmp_path, monkeypatch, caplog
) -> None:
    import importlib.metadata
    from types import SimpleNamespace

    diagnostics.clear_package_version_warning_cache()

    # 1. PEP 440 ordering including unparseable fallback (never raises, sorts lowest)
    ordered = [
        "invalid-ver",
        "0.7.1",
        "0.10.0",
        "1.0.0.dev1",
        "1.0.0a1",
        "1.0.0b1",
        "1.0.0rc1.dev1",
        "1.0.0rc1",
        "1.0.0rc1.post1.dev1",
        "1.0.0rc1.post1",
        "1.0.0",
        "1.0.0.post1",
        "1.0.0.post2.dev1",
        "1!0.1.0",
    ]
    assert sorted(reversed(ordered), key=diagnostics._version_sort_key) == ordered
    # Verify post-dev sorts before its post release and trailing zeros compare equal
    assert diagnostics._version_sort_key("1.0.0.post2.dev1") < diagnostics._version_sort_key("1.0.0.post2")
    assert diagnostics._version_sort_key("1.0.0") == diagnostics._version_sort_key("1.0")

    # Deterministic tie-breaking when two distinct version strings share an equal PEP 440 sort key
    tie_site = tmp_path / "tie_site"
    (tie_site / "tiepkg-1.0.0.dist-info").mkdir(parents=True)
    (tie_site / "tiepkg-1.0.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: tiepkg\nVersion: 1.0.0\n", encoding="utf-8"
    )
    (tie_site / "tiepkg-1.0.0+cpu.dist-info").mkdir(parents=True)
    (tie_site / "tiepkg-1.0.0+cpu.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: tiepkg\nVersion: 1.0.0+cpu\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tie_site))
    assert diagnostics.resolve_package_version("tiepkg") == "1.0.0+cpu"
    caplog.clear()
    diagnostics.clear_package_version_warning_cache()

    # 2. Duplicate dist-info in same parent directory (homr and rapidocr) + thread-safe deduped warning
    site_a = tmp_path / "app" / "_internal"
    for folder, meta_text in (
        ("homr-0.7.1.dist-info", "Metadata-Version: 2.1\nName: homr\nVersion: 0.7.1\n"),
        ("homr-1.0.0.dist-info", "Metadata-Version: 2.1\nName: homr\nVersion: 1.0.0\n"),
        ("rapidocr-3.0.0.dist-info", "Metadata-Version: 2.1\nName: rapidocr\nVersion: 3.0.0\n"),
        ("rapidocr-3.10.0.dist-info", "Metadata-Version: 2.1\nName: rapidocr\nVersion: 3.10.0\n"),
    ):
        d = site_a / folder
        d.mkdir(parents=True)
        (d / "METADATA").write_text(meta_text, encoding="utf-8")

    monkeypatch.syspath_prepend(str(site_a))
    with caplog.at_level("WARNING", logger="pdf2musescore.diagnostics"):
        assert diagnostics.resolve_package_version("homr") == "1.0.0"
        assert diagnostics.resolve_package_version("homr") == "1.0.0"
        assert diagnostics.resolve_package_version("rapidocr") == "3.10.0"
    dup_warnings = [r.message for r in caplog.records if "Multiple distributions found" in r.message]
    assert len(dup_warnings) == 2
    assert "homr-0.7.1.dist-info" in dup_warnings[0] and "homr-1.0.0.dist-info" in dup_warnings[0]
    assert str(tmp_path) not in dup_warnings[0]  # basename only, zero full user path leaks
    diagnostics.clear_package_version_warning_cache()

    # 3. Duplicate in a DIFFERENT sys.path directory does NOT override primary dir
    site_b = tmp_path / "other_site"
    (site_b / "fakedup-9.9.9.dist-info").mkdir(parents=True)
    (site_b / "fakedup-9.9.9.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: fakedup\nVersion: 9.9.9\n", encoding="utf-8"
    )
    site_c = tmp_path / "primary_site"
    (site_c / "fakedup-1.0.0.dist-info").mkdir(parents=True)
    (site_c / "fakedup-1.0.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: fakedup\nVersion: 1.0.0\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(site_b))
    monkeypatch.syspath_prepend(str(site_c))
    assert diagnostics.resolve_package_version("fakedup") == "1.0.0"

    # 4. Empty stale dist-info directory shadowing valid metadata (primary returns None)
    empty_site = tmp_path / "empty_shadow"
    (empty_site / "shadowpkg-0.7.1.dist-info").mkdir(parents=True)
    (empty_site / "shadowpkg-1.0.0.dist-info").mkdir(parents=True)
    (empty_site / "shadowpkg-1.0.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: shadowpkg\nVersion: 1.0.0\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(empty_site))
    caplog.clear()
    with caplog.at_level("WARNING", logger="pdf2musescore.diagnostics"):
        assert diagnostics.resolve_package_version("shadowpkg") == "1.0.0"
    assert "Empty or unreadable metadata shadowed" in caplog.text

    # 5. Missing Version field in stale METADATA shadowing valid metadata
    nover_site = tmp_path / "nover_shadow"
    (nover_site / "noverpkg-0.7.1.dist-info").mkdir(parents=True)
    (nover_site / "noverpkg-0.7.1.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: noverpkg\n", encoding="utf-8"
    )
    (nover_site / "noverpkg-1.0.0.dist-info").mkdir(parents=True)
    (nover_site / "noverpkg-1.0.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: noverpkg\nVersion: 1.0.0\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(nover_site))
    assert diagnostics.resolve_package_version("noverpkg") == "1.0.0"

    # 6. Non-UTF-8 METADATA raising UnicodeDecodeError shadowing valid metadata
    badutf_site = tmp_path / "badutf_shadow"
    (badutf_site / "badutfpkg-0.7.1.dist-info").mkdir(parents=True)
    (badutf_site / "badutfpkg-0.7.1.dist-info" / "METADATA").write_bytes(b"\xff\xfe\x00\x80")
    (badutf_site / "badutfpkg-1.0.0.dist-info").mkdir(parents=True)
    (badutf_site / "badutfpkg-1.0.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: badutfpkg\nVersion: 1.0.0\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(badutf_site))
    assert diagnostics.resolve_package_version("badutfpkg") == "1.0.0"

    # 7. Corrupt metadata with no valid fallback returns None
    only_bad = tmp_path / "only_bad"
    (only_bad / "emptyonly-0.1.0.dist-info").mkdir(parents=True)
    monkeypatch.syspath_prepend(str(only_bad))
    assert diagnostics.resolve_package_version("emptyonly") is None

    # 8. Monkeypatched importlib.metadata.version + distributions errors remain compatible
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "9.9.9")
    monkeypatch.setattr(importlib.metadata, "distributions", lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    assert diagnostics.resolve_package_version("homr") == "9.9.9"

    # 9. Unreadable dist.version entry is skipped cleanly while valid synthetic dist wins
    class _BrokenDist:
        _path = site_a / "broken.dist-info"

        @property
        def version(self):
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")

    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "")
    monkeypatch.setattr(importlib.metadata, "distribution", lambda _name: (_ for _ in ()).throw(RuntimeError("no dist")))
    monkeypatch.setattr(
        importlib.metadata,
        "distributions",
        lambda **_kw: [_BrokenDist(), SimpleNamespace(_path=None, version="2.3.4")],
    )
    assert diagnostics.resolve_package_version("synthpkg") == "2.3.4"
