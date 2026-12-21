"""Unit tests for ``tests.helpers.rhythm_stress_corpus`` and manifest schema integrity."""

from __future__ import annotations

import copy
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.golden_corpus import CorpusAsset, CorpusUnavailableError, RepoPin, parse_asset
from tests.helpers.rhythm_stress_corpus import (
    MANIFEST_PATH,
    StressEntry,
    _detect_version_from_windows_registry,
    detect_musescore_version,
    env_flag_enabled,
    evaluate_stage_contract,
    load_stress_entries,
    load_stress_manifest,
    prepare_stress_input_pdf,
    validate_manifest_data,
    validate_manifest_schema,
)


def _sample_manifest() -> dict:
    return {
        "schema_version": 1,
        "baseline_env": {"homr": "1.0.0", "musescore": "4.7.6"},
        "repositories": {
            "r": {"repo": "org/repo", "commit": "a" * 40, "license": "CC0-1.0"},
        },
        "entries": [
            {
                "id": "E1",
                "category": "openscore_lieder",
                "origin_hint": "upstream-homr",
                "description": "sample",
                "input": {"source": "r", "path": "a/b.mscx", "sha256": "0" * 64, "bytes": 100},
                "pages_spec": "1-2",
                "dpi": 400,
                "expected_rendered_pages": 4,
                "min_notes": 10,
                "known_issue": 110,
                "xfail_stages": ["xml_defects", "export_mscz"],
            }
        ],
    }


def _sample_entry(xfail_stages: tuple[str, ...] = ()) -> StressEntry:
    asset = CorpusAsset("r", "org/repo", "a" * 40, "a.mscx", "0" * 64, 10)
    return StressEntry(
        entry_id="E1",
        category="openscore_lieder",
        origin_hint="upstream-homr",
        description="desc",
        input_asset=asset,
        pages_spec="1-2",
        dpi=400,
        expected_rendered_pages=2,
        min_notes=10,
        prev_071_failure="",
        known_issue=110 if xfail_stages else None,
        xfail_stages=xfail_stages,
    )


def test_real_manifest_schema_and_counts() -> None:
    validate_manifest_schema(MANIFEST_PATH)
    baseline_env, repos, entries = load_stress_manifest(MANIFEST_PATH)
    assert baseline_env.homr == "1.0.0"
    assert baseline_env.musescore == "4.7.6"
    assert set(repos.keys()) == {"sheet-music-photos", "openscore-lieder"}
    assert len(entries) == 22

    _, subset = load_stress_entries(ids=("H01_ia-b10310472-p3", "L08_31_1_Gestillte_Sehnsucht"))
    assert [e.entry_id for e in subset] == ["H01_ia-b10310472-p3", "L08_31_1_Gestillte_Sehnsucht"]


def test_parse_asset_reuses_repo_pin() -> None:
    repos = {"r": RepoPin("r", "org/repo", "b" * 40, "MIT")}
    asset = parse_asset({"source": "r", "path": "x/y.pdf", "sha256": "ABCDEF" + "0" * 58, "bytes": 42}, repos)
    assert asset.repo == "org/repo"
    assert asset.expected_bytes == 42
    assert asset.sha256 == "abcdef" + "0" * 58


@pytest.mark.parametrize(
    ("mutator", "err_match"),
    [
        (lambda d: d.__setitem__("schema_version", 9), "schema_version"),
        (lambda d: d.__setitem__("baseline_env", {}), "baseline_env"),
        (lambda d: d.__setitem__("repositories", {}), "repository"),
        (lambda d: d.__setitem__("entries", []), "at least one entry"),
        (lambda d: d["entries"][0].__setitem__("id", ""), "missing 'id'"),
        (lambda d: d["entries"][0].__setitem__("id", "../escape"), "unsafe characters"),
        (lambda d: d["entries"][0].__setitem__("id", "bad/id"), "unsafe characters"),
        (lambda d: d["entries"][0].__setitem__("id", "has space"), "unsafe characters"),
        (lambda d: d["entries"].append(copy.deepcopy(d["entries"][0])), "Duplicate"),
        (lambda d: d["entries"][0].__setitem__("input", None), "input"),
        (lambda d: d["entries"][0]["input"].__setitem__("source", "missing"), "unknown repository"),
        (lambda d: d["entries"][0]["input"].__setitem__("sha256", "XYZ"), "sha256"),
        (lambda d: d["entries"][0]["input"].__setitem__("bytes", 0), "bytes"),
        (lambda d: d["entries"][0].__setitem__("pages_spec", ""), "pages_spec"),
        (lambda d: d["entries"][0].__setitem__("pages_spec", "9-10"), "pages_spec"),
        (lambda d: d["entries"][0].__setitem__("min_notes", 0), "min_notes"),
        (lambda d: d["entries"][0].__setitem__("xfail_stages", "bad"), "must be a list"),
        (lambda d: d["entries"][0].__setitem__("xfail_stages", ["nope"]), "unknown xfail stage"),
        (lambda d: d["entries"][0].__setitem__("xfail_stages", ["xml_defects", "xml_defects"]), "duplicate"),
        (lambda d: d["entries"][0].__setitem__("xfail_stages", ["export_mscz", "xml_defects"]), "canonical order"),
        (lambda d: d["entries"][0].__setitem__("known_issue", None), "known_issue"),
        (lambda d: d["entries"][0].__setitem__("xfail_stages", ["export_mscz", "reload_mscz"]), "export_mscz"),
        (lambda d: d["entries"][0].__setitem__("xfail_stages", ["reload_mscz", "garbage_rests"]), "reload_mscz"),
    ],
)
def test_validate_manifest_data_rejects_invalid_schemas(mutator, err_match: str) -> None:
    data = _sample_manifest()
    mutator(data)
    with pytest.raises(ValueError, match=err_match):
        validate_manifest_data(data)


def test_detect_musescore_version_fallbacks(monkeypatch, tmp_path: Path) -> None:
    exe = tmp_path / "MuseScore 4" / "bin" / "MuseScore4.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")

    monkeypatch.setattr("tests.helpers.rhythm_stress_corpus._detect_version_from_windows_registry", lambda _e: "4.7.6")
    assert detect_musescore_version(exe) == "4.7.6"

    monkeypatch.setattr("tests.helpers.rhythm_stress_corpus._detect_version_from_windows_registry", lambda _e: None)
    monkeypatch.setattr(
        "tests.helpers.rhythm_stress_corpus.subprocess.run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="MuseScore4 4.8.1\n", stderr=""),
    )
    assert detect_musescore_version(exe) == "4.8.1"

    def _raise_oserror(*_a, **_kw):
        raise OSError("no exe")

    monkeypatch.setattr("tests.helpers.rhythm_stress_corpus.subprocess.run", _raise_oserror)
    assert detect_musescore_version(exe) is None

    # Probe fallback via 1-note .mscx
    def _probe_run(cmd, **_kw):
        if "--version" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_text("<museScore><programVersion>4.9.0</programVersion></museScore>", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("tests.helpers.rhythm_stress_corpus.subprocess.run", _probe_run)
    assert detect_musescore_version(exe, probe_dir=tmp_path / "probe") == "4.9.0"

    monkeypatch.setattr(
        "tests.helpers.rhythm_stress_corpus.subprocess.run",
        lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(["ms"], 60)),
    )
    assert detect_musescore_version(exe, probe_dir=tmp_path / "probe2") is None


def test_prepare_stress_input_pdf_direct_and_mscx_atomic_render(monkeypatch, tmp_path: Path) -> None:
    pdf_src = tmp_path / "scan.pdf"
    pdf_src.write_bytes(b"%PDF")
    monkeypatch.setattr("tests.helpers.rhythm_stress_corpus.ensure_asset", lambda *_a, **_kw: pdf_src)
    monkeypatch.setattr("tests.helpers.rhythm_stress_corpus._count_pdf_pages", lambda _p: 3)

    entry_pdf = _sample_entry()
    assert prepare_stress_input_pdf(entry_pdf, musescore_exe=None, cache_dir=tmp_path) == pdf_src

    mscx_src = tmp_path / "score.mscx"
    mscx_src.write_text("<museScore/>", encoding="utf-8")
    monkeypatch.setattr("tests.helpers.rhythm_stress_corpus.ensure_asset", lambda *_a, **_kw: mscx_src)

    with pytest.raises(CorpusUnavailableError, match="MuseScore 4 is required"):
        prepare_stress_input_pdf(entry_pdf, musescore_exe=None, cache_dir=tmp_path)

    seen_cmds: list[list[str]] = []

    def _fake_render(cmd, **_kw):
        seen_cmds.append(cmd)
        out_p = Path(cmd[cmd.index("-o") + 1])
        assert out_p.name.endswith(".tmp.pdf")
        out_p.write_bytes(b"%PDF-rendered")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("tests.helpers.rhythm_stress_corpus.subprocess.run", _fake_render)
    out = prepare_stress_input_pdf(
        entry_pdf, musescore_exe=Path("MuseScore4.exe"), musescore_version="4.7.6", cache_dir=tmp_path
    )
    assert out.is_file()
    assert len(seen_cmds) == 1

    # Second call hits cached rendered PDF without re-running MuseScore
    out2 = prepare_stress_input_pdf(
        entry_pdf, musescore_exe=Path("MuseScore4.exe"), musescore_version="4.7.6", cache_dir=tmp_path
    )
    assert out2 == out
    assert len(seen_cmds) == 1

    # Rendered PDF too short for pages_spec -> RuntimeError
    monkeypatch.setattr("tests.helpers.rhythm_stress_corpus._count_pdf_pages", lambda _p: 0)
    with pytest.raises(RuntimeError, match="exceeds rendered"):
        prepare_stress_input_pdf(
            entry_pdf, musescore_exe=Path("MuseScore4.exe"), musescore_version="4.7.6", cache_dir=tmp_path
        )

    # Render failure raises RuntimeError
    monkeypatch.setattr(
        "tests.helpers.rhythm_stress_corpus.subprocess.run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="boom"),
    )
    with pytest.raises(RuntimeError, match="MuseScore failed rendering"):
        prepare_stress_input_pdf(
            entry_pdf, musescore_exe=Path("MuseScore4.exe"), musescore_version="4.8.0", cache_dir=tmp_path
        )


def test_evaluate_stage_contract_all_branches(monkeypatch) -> None:
    clean = _sample_entry(())
    xfail_entry = _sample_entry(("xml_defects", "export_mscz"))

    assert evaluate_stage_contract(
        clean, evaluated=("xml_defects",), failed={}, blocked=(), strict_stress=False, env_matches=True
    ).action == "pass"
    assert evaluate_stage_contract(
        clean,
        evaluated=("xml_defects",),
        failed={"xml_defects": "bad"},
        blocked=(),
        strict_stress=False,
        env_matches=False,
    ).action == "fail"
    assert evaluate_stage_contract(
        xfail_entry,
        evaluated=("xml_defects", "export_mscz"),
        failed={"xml_defects": "a", "export_mscz": "b"},
        blocked=("reload_mscz", "garbage_rests"),
        strict_stress=False,
        env_matches=False,
        env_detail="musescore 4.8.0 != 4.7.6",
    ).action == "skip"
    assert evaluate_stage_contract(
        xfail_entry,
        evaluated=("xml_defects", "export_mscz"),
        failed={"xml_defects": "a", "export_mscz": "b"},
        blocked=("reload_mscz", "garbage_rests"),
        strict_stress=False,
        env_matches=True,
    ).action == "xfail"
    assert evaluate_stage_contract(
        xfail_entry,
        evaluated=("xml_defects", "export_mscz"),
        failed={},
        blocked=(),
        strict_stress=False,
        env_matches=True,
    ).action == "fail"
    assert evaluate_stage_contract(
        xfail_entry,
        evaluated=("xml_defects", "export_mscz"),
        failed={"xml_defects": "only one"},
        blocked=(),
        strict_stress=False,
        env_matches=True,
    ).action == "fail"
    assert evaluate_stage_contract(
        xfail_entry,
        evaluated=("xml_defects", "export_mscz"),
        failed={"xml_defects": "a"},
        blocked=(),
        strict_stress=True,
        env_matches=True,
    ).action == "fail"

    monkeypatch.setenv("PDF2MUSESCORE_TEST_FLAG", "yes")
    assert env_flag_enabled("PDF2MUSESCORE_TEST_FLAG") is True
    monkeypatch.delenv("PDF2MUSESCORE_TEST_FLAG", raising=False)
    assert env_flag_enabled("PDF2MUSESCORE_TEST_FLAG") is False


def test_detect_version_from_windows_registry(monkeypatch, tmp_path: Path) -> None:
    exe = tmp_path / "MuseScore 4" / "bin" / "MuseScore4.exe"
    install_dir = str(exe.parent.parent)

    monkeypatch.setattr(sys, "platform", "linux")
    assert _detect_version_from_windows_registry(exe) is None

    monkeypatch.setattr(sys, "platform", "win32")

    class _FakeKey:
        def __init__(self, path: str) -> None:
            self.path = path

        def __enter__(self) -> _FakeKey:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    entries = [
        ("other_app", {"DisplayName": "Other App", "InstallLocation": install_dir, "DisplayVersion": "1.0.0"}),
        ("broken_app", OSError("unreadable")),
        ("ms_wrong_dir", {"DisplayName": "MuseScore 3", "InstallLocation": r"C:\Other", "DisplayVersion": "3.6.2"}),
        ("ms_match", {"DisplayName": "MuseScore Studio 4", "InstallLocation": install_dir, "DisplayVersion": "4.7.6.123"}),
    ]

    fake_winreg = types.SimpleNamespace(
        HKEY_LOCAL_MACHINE="HKLM",
        HKEY_CURRENT_USER="HKCU",
        OpenKey=lambda hive, key: (
            _FakeKey(key)
            if hive == "HKLM" or isinstance(hive, _FakeKey)
            else (_ for _ in ()).throw(OSError("missing"))
        ),
        QueryInfoKey=lambda _k: (len(entries), 0, 0),
        EnumKey=lambda _k, i: entries[i][0],
        QueryValueEx=lambda k, name: (
            (_ for _ in ()).throw(next(v for ek, v in entries if k.path.endswith(ek)))
            if isinstance(next(v for ek, v in entries if k.path.endswith(ek)), OSError)
            else (next(v for ek, v in entries if k.path.endswith(ek))[name], 1)
        ),
    )
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)
    assert _detect_version_from_windows_registry(exe) == "4.7.6"

    # No matching install location returns None cleanly
    other_exe = tmp_path / "Missing" / "bin" / "MuseScore4.exe"
    assert _detect_version_from_windows_registry(other_exe) is None
