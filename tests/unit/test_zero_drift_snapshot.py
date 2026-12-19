"""Unit tests for scripts/zero_drift_snapshot.py normalization, ORT determinism, and record/verify CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import zero_drift_snapshot as zds  # noqa: E402

from pdf2musescore.model_store import ModelStatus  # noqa: E402


def test_normalize_musicxml_bytes_preserves_music_and_strips_volatile_metadata() -> None:
    raw_xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>\r\n'
        b'<score-partwise version="4.0">\r\n'
        b"  <identification>\r\n"
        b"    <encoding>\r\n"
        b"      <software>pdf2musescore 0.7.3</software>\r\n"
        b"      <software>homr</software>\r\n"
        b"      <encoding-date>2026-12-18</encoding-date>\r\n"
        b"    </encoding>\r\n"
        b"  </identification>\r\n"
        b'  <part id="P1">\r\n'
        b'    <measure number="1">\r\n'
        b'      <direction placement="above"><direction-type><words>Allegro</words></direction-type></direction>\r\n'
        b"      <note>\r\n"
        b"        <pitch><step>C</step><octave>4</octave></pitch>\r\n"
        b"        <duration>4</duration>\r\n"
        b'        <notations><slur type="start" number="1"/></notations>\r\n'
        b"      </note>\r\n"
        b"    </measure>\r\n"
        b"  </part>\r\n"
        b"</score-partwise>\r\n"
    )

    normalized = zds.normalize_musicxml_bytes(raw_xml)
    text = normalized.decode("utf-8")

    assert "\r\n" not in text
    assert "<encoding-date></encoding-date>" in text
    assert "<software>pdf2musescore</software>" in text
    assert "<software>homr</software>" in text

    raw_lf = raw_xml.decode("utf-8").replace("\r\n", "\n")
    expected_lf = (
        raw_lf.replace("<software>pdf2musescore 0.7.3</software>", "<software>pdf2musescore</software>").replace(
            "<encoding-date>2026-12-18</encoding-date>",
            "<encoding-date></encoding-date>",
        )
    )
    assert text == expected_lf


def test_deterministic_ort_threading_injects_and_restores_on_normal_and_error_exit(monkeypatch) -> None:
    import onnxruntime as ort
    from rapidocr import RapidOCR

    ort_calls: list[tuple[Any, Any, Any, Any]] = []
    rapid_calls: list[tuple[Any, dict[str, Any] | None]] = []

    def spy_ort_init(
        self: Any,
        path_or_bytes: Any,
        sess_options: Any = None,
        providers: Any = None,
        provider_options: Any = None,
        **_kwargs: Any,
    ) -> None:
        ort_calls.append((path_or_bytes, sess_options, providers, provider_options))

    def spy_rapid_init(
        self: Any,
        config_path: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        rapid_calls.append((config_path, params))

    monkeypatch.setattr(ort.InferenceSession, "__init__", spy_ort_init)
    monkeypatch.setattr(RapidOCR, "__init__", spy_rapid_init)

    with zds.deterministic_ort_threading():
        assert ort.InferenceSession.__init__ is not spy_ort_init
        assert RapidOCR.__init__ is not spy_rapid_init

        ort.InferenceSession("model_default.onnx")
        explicit_opts = ort.SessionOptions()
        explicit_opts.intra_op_num_threads = 3
        explicit_opts.inter_op_num_threads = 2
        ort.InferenceSession("model_explicit.onnx", sess_options=explicit_opts)

        RapidOCR(
            config_path="cfg.yaml",
            params={
                "Det.model_path": "det.onnx",
                "Cls.model_path": "cls.onnx",
                "Rec.model_path": "rec.onnx",
            },
        )

    assert ort.InferenceSession.__init__ is spy_ort_init
    assert RapidOCR.__init__ is spy_rapid_init

    assert len(ort_calls) == 2
    assert ort_calls[0][1].intra_op_num_threads == 1
    assert ort_calls[0][1].inter_op_num_threads == 1
    assert ort_calls[1][1].intra_op_num_threads == 3
    assert ort_calls[1][1].inter_op_num_threads == 2

    assert len(rapid_calls) == 1
    cfg_path, merged_params = rapid_calls[0]
    assert cfg_path == "cfg.yaml"
    assert merged_params is not None
    assert merged_params["Det.model_path"] == "det.onnx"
    assert merged_params["Cls.model_path"] == "cls.onnx"
    assert merged_params["Rec.model_path"] == "rec.onnx"
    assert merged_params["EngineConfig.onnxruntime.intra_op_num_threads"] == 1
    assert merged_params["EngineConfig.onnxruntime.inter_op_num_threads"] == 1

    # Exception inside the context manager must still restore both __init__ methods.
    with pytest.raises(RuntimeError, match="boom"), zds.deterministic_ort_threading():
        raise RuntimeError("boom")

    assert ort.InferenceSession.__init__ is spy_ort_init
    assert RapidOCR.__init__ is spy_rapid_init


def test_deterministic_ort_threading_interacts_cleanly_with_runtime_perf(monkeypatch) -> None:
    import onnxruntime as ort
    from rapidocr import RapidOCR

    from pdf2musescore import runtime_perf as rp

    ort_calls: list[tuple[Any, Any]] = []

    def spy_ort_init(
        self: Any,
        path_or_bytes: Any,
        sess_options: Any = None,
        providers: Any = None,
        provider_options: Any = None,
        **_kwargs: Any,
    ) -> None:
        ort_calls.append((path_or_bytes, sess_options))

    def spy_rapid_init(
        self: Any,
        config_path: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        pass

    monkeypatch.setattr(ort.InferenceSession, "__init__", spy_ort_init)
    monkeypatch.setattr(RapidOCR, "__init__", spy_rapid_init)
    monkeypatch.setattr(rp, "detect_cpu_topology", lambda: rp.CpuTopology(8, 4, 4, 0, 8, 4, False, "win32_lpi_ex"))

    import cv2

    orig_cv2_threads = cv2.getNumThreads()
    try:
        # Case A: Governor installed BEFORE deterministic_ort_threading().
        rp.configure_inference_runtime(cpu_threads=4)
        gov_init = ort.InferenceSession.__init__
        assert getattr(gov_init, "_p2m_governor", False) is True
        assert cv2.getNumThreads() == 4

        with zds.deterministic_ort_threading():
            assert ort.InferenceSession.__init__.__wrapped__ is gov_init
            assert not getattr(gov_init._p2m_wrapped, "_p2m_governor", False)
            assert cv2.getNumThreads() == 1
            active = rp.get_active_budget()
            assert active is not None and active.source == "context_override"
            assert active.intra_op_threads == 1 and active.inter_op_threads == 1
            ort.InferenceSession("before_case.onnx")

        assert ort.InferenceSession.__init__ is gov_init
        assert cv2.getNumThreads() == 4
        restored = rp.get_active_budget()
        assert restored is not None and restored.intra_op_threads == 4
        assert ort_calls[0][1].intra_op_num_threads == 1
        assert ort_calls[0][1].inter_op_num_threads == 1

        # Case B: configure_inference_runtime() called INSIDE deterministic_ort_threading().
        rp.uninstall_inference_runtime()
        monkeypatch.setattr(ort.InferenceSession, "__init__", spy_ort_init)
        with zds.deterministic_ort_threading():
            eff = rp.configure_inference_runtime(cpu_threads=3)
            assert eff.source == "context_override"
            assert eff.intra_op_threads == 1
            ort.InferenceSession("inside_case.onnx")

        assert ort.InferenceSession.__init__ is spy_ort_init
        assert ort_calls[1][1].intra_op_num_threads == 1
        assert ort_calls[1][1].inter_op_num_threads == 1
    finally:
        rp.uninstall_inference_runtime()
        cv2.setNumThreads(orig_cv2_threads)


def test_record_and_verify_end_to_end_and_missing_inputs(tmp_path: Path, monkeypatch, capsys) -> None:
    import logging

    root_logger = logging.getLogger()
    app_logger = logging.getLogger("pdf2musescore")
    saved_root_handlers = root_logger.handlers[:]
    saved_root_level = root_logger.level
    saved_app_level = app_logger.level
    try:
        _run_record_and_verify_cases(tmp_path, monkeypatch, capsys)
    finally:
        root_logger.handlers[:] = saved_root_handlers
        root_logger.setLevel(saved_root_level)
        app_logger.setLevel(saved_app_level)


def _run_record_and_verify_cases(tmp_path: Path, monkeypatch, capsys) -> None:
    import pdf2musescore.model_store as model_store_mod
    import pdf2musescore.pipeline as pipeline_mod
    import tests.helpers.paths as paths_mod

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr(paths_mod, "resolve_local_models_dir", lambda: models_dir)

    class _ReadyManager:
        def __init__(self, d: Path) -> None:
            self._d = d

        def status(self) -> ModelStatus:
            return ModelStatus(
                ready=True,
                missing=(),
                homr_dir=self._d / "homr",
                ocr_dir=self._d / "rapidocr",
            )

    monkeypatch.setattr(model_store_mod, "ModelManager", _ReadyManager)

    current_payload = {
        "xml": (
            '<?xml version="1.0" encoding="UTF-8"?>\r\n'
            "<score-partwise>\r\n"
            "  <identification><encoding>"
            "<software>pdf2musescore 0.7.3</software>"
            "<encoding-date>2026-12-18</encoding-date>"
            "</encoding></identification>\r\n"
            '  <part id="P1"><measure number="1"><note><pitch><step>C</step><octave>4</octave></pitch>'
            "<duration>4</duration></note></measure></part>\r\n"
            "</score-partwise>\r\n"
        )
    }

    class _FakePipeline:
        def __init__(self, _cfg: Any) -> None:
            pass

        def convert(self, _pdf: Path, out_xml: Path, _pages: str | None, _opts: Any) -> None:
            out_xml.parent.mkdir(parents=True, exist_ok=True)
            out_xml.write_bytes(current_payload["xml"].encode("utf-8"))

    monkeypatch.setattr(pipeline_mod, "Pipeline", _FakePipeline)

    baseline_json = tmp_path / "snap" / "baseline.json"
    head_json = tmp_path / "snap" / "head.json"
    rc_rec = zds.main(
        [
            "record",
            "--only",
            "bach_bwv1008_p1",
            "--output",
            str(baseline_json),
            "--work-dir",
            str(tmp_path / "work_rec"),
        ]
    )
    assert rc_rec == 0
    assert baseline_json.is_file()

    # Volatile metadata changes must still produce a 0-byte match on verify.
    current_payload["xml"] = (
        current_payload["xml"]
        .replace("\r\n", "\n")
        .replace("2026-12-18", "2099-01-01")
        .replace("pdf2musescore 0.7.3", "pdf2musescore 0.8.0-dev")
    )
    rc_ver_ok = zds.main(
        [
            "verify",
            "--only",
            "bach_bwv1008_p1",
            "--baseline",
            str(baseline_json),
            "--head-output",
            str(head_json),
            "--work-dir",
            str(tmp_path / "work_ver"),
        ]
    )
    assert rc_ver_ok == 0
    assert head_json.is_file()

    # Any 1-byte musical drift must fail verify with diff output.
    current_payload["xml"] = current_payload["xml"].replace("<step>C</step>", "<step>D</step>")
    capsys.readouterr()
    rc_ver_drift = zds.main(
        [
            "verify",
            "--only",
            "bach_bwv1008_p1",
            "--baseline",
            str(baseline_json),
            "--work-dir",
            str(tmp_path / "work_ver2"),
        ]
    )
    assert rc_ver_drift == 1
    err_output = capsys.readouterr().err
    assert "FAIL bach_bwv1008_p1" in err_output
    assert "<step>C</step>" in err_output
    assert "<step>D</step>" in err_output
    assert "--- baseline/bach_bwv1008_p1.musicxml" in err_output
    assert "+++ head/bach_bwv1008_p1.musicxml" in err_output

    # Missing baseline XML referenced in manifest must fail hard.
    manifest = json.loads(baseline_json.read_text(encoding="utf-8"))
    baseline_xml = baseline_json.parent / manifest["samples"]["bach_bwv1008_p1"]["xml_path"]
    baseline_xml.unlink()
    assert (
        zds.main(
            [
                "verify",
                "--only",
                "bach_bwv1008_p1",
                "--baseline",
                str(baseline_json),
                "--work-dir",
                str(tmp_path / "work_ver3"),
            ]
        )
        == 1
    )

    # Missing baseline manifest file must fail hard.
    assert zds.main(["verify", "--baseline", str(tmp_path / "does_not_exist.json")]) == 1

    # Missing local AI models must fail hard (both helper and CLI).
    class _MissingManager:
        def __init__(self, d: Path) -> None:
            self._d = d

        def status(self) -> ModelStatus:
            return ModelStatus(
                ready=False,
                missing=("homr",),
                homr_dir=self._d / "homr",
                ocr_dir=self._d / "rapidocr",
            )

    monkeypatch.setattr(model_store_mod, "ModelManager", _MissingManager)
    with pytest.raises(RuntimeError, match="Required local AI models are missing"):
        zds._ensure_models_ready(models_dir)
    assert zds.main(["record", "--only", "bach_bwv1008_p1", "--output", str(tmp_path / "out.json")]) == 1

    # Missing required input fixture must fail hard (never silently skip).
    monkeypatch.setattr(model_store_mod, "ModelManager", _ReadyManager)
    monkeypatch.setattr(zds, "ROOT", tmp_path / "empty_repo")
    with pytest.raises(FileNotFoundError, match="Required fixture missing"):
        zds._resolve_samples(include_optional_local=False, only=("bach_bwv1008_p1",))
    assert zds.main(["record", "--only", "bach_bwv1008_p1", "--output", str(tmp_path / "out2.json")]) == 1
