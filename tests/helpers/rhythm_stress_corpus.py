"""Pinned 22-score real-world rhythm stress corpus loader, renderer, and stage ratchet.

Reuses SHA-256-verified download primitives from ``tests.helpers.golden_corpus``,
renders OpenScore ``.mscx`` scores to cached PDFs via MuseScore 4 (atomic ``.tmp.pdf``),
and enforces exact-set ``xfail_stages`` ratcheting plus ``baseline_env`` guards.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium

from pdf2musescore.engines.base import OmrError
from pdf2musescore.engines.homr_engine import parse_page_spec
from tests.helpers.golden_corpus import (
    CorpusAsset,
    CorpusUnavailableError,
    RepoPin,
    ensure_asset,
    parse_asset,
)
from tests.helpers.paths import ROOT

log = logging.getLogger(__name__)

MANIFEST_PATH = ROOT / "tests" / "fixtures" / "rhythm_stress_corpus.json"
DEFAULT_CACHE_DIR = ROOT / "tmp" / "datasets" / "rhythm_stress_corpus"
CANONICAL_STAGE_ORDER: tuple[str, ...] = (
    "xml_defects",
    "idempotency",
    "export_mscz",
    "reload_mscz",
    "garbage_rests",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ENTRY_ID_RE = re.compile(r"^[\w.-]+$")
_SEMVER_RE = re.compile(r"(\d+\.\d+\.\d+)")


@dataclass(frozen=True)
class BaselineEnv:
    homr: str
    musescore: str


@dataclass(frozen=True)
class StressEntry:
    entry_id: str
    category: str
    origin_hint: str
    description: str
    input_asset: CorpusAsset
    pages_spec: str
    dpi: int
    expected_rendered_pages: int | None
    min_notes: int
    prev_071_failure: str
    known_issue: int | None
    xfail_stages: tuple[str, ...]


@dataclass(frozen=True)
class StageContractOutcome:
    """Outcome of comparing evaluated/failed/blocked stages against ``entry.xfail_stages``."""

    action: str  # "pass" | "xfail" | "fail" | "skip"
    message: str


def _parse_repos(raw: dict[str, Any]) -> dict[str, RepoPin]:
    repos: dict[str, RepoPin] = {}
    for name, info in raw.get("repositories", {}).items():
        repos[name] = RepoPin(
            name=name,
            repo=str(info["repo"]),
            commit=str(info["commit"]),
            license=str(info.get("license", "")),
        )
    return repos


def validate_manifest_data(raw: dict[str, Any]) -> None:
    """Validate structural and stage-consistency invariants of a stress manifest dict."""
    if raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported schema_version: {raw.get('schema_version')!r}")

    env = raw.get("baseline_env")
    if not isinstance(env, dict) or not env.get("homr") or not env.get("musescore"):
        raise ValueError("baseline_env must define non-empty 'homr' and 'musescore' versions")

    repos = raw.get("repositories")
    if not isinstance(repos, dict) or not repos:
        raise ValueError("Manifest must declare at least one pinned repository")

    entries = raw.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest must contain at least one entry")

    seen_ids: set[str] = set()
    stage_rank = {name: i for i, name in enumerate(CANONICAL_STAGE_ORDER)}

    for item in entries:
        eid = str(item.get("id") or "")
        if not eid:
            raise ValueError("Manifest entry is missing 'id'")
        if not _ENTRY_ID_RE.match(eid) or ".." in eid:
            raise ValueError(f"Invalid manifest entry id (unsafe characters): {eid!r}")
        if eid in seen_ids:
            raise ValueError(f"Duplicate manifest entry id: {eid}")
        seen_ids.add(eid)

        asset = item.get("input")
        if not isinstance(asset, dict):
            raise ValueError(f"{eid}: missing 'input' asset dict")
        if asset.get("source") not in repos:
            raise ValueError(f"{eid}: unknown repository source {asset.get('source')!r}")
        sha = str(asset.get("sha256") or "")
        if not _SHA256_RE.match(sha):
            raise ValueError(f"{eid}: sha256 must be 64 lowercase hex chars, got {sha!r}")
        if int(asset.get("bytes", 0)) <= 0:
            raise ValueError(f"{eid}: bytes must be positive")

        pages_spec = str(item.get("pages_spec") or "")
        if not pages_spec:
            raise ValueError(f"{eid}: missing pages_spec")
        expected_pages = item.get("expected_rendered_pages")
        max_page = int(expected_pages) if expected_pages is not None else 999
        try:
            parsed = parse_page_spec(pages_spec, max_page)
        except OmrError as exc:
            raise ValueError(f"{eid}: invalid pages_spec {pages_spec!r}: {exc}") from exc
        if not parsed:
            raise ValueError(f"{eid}: invalid pages_spec {pages_spec!r}")

        if int(item.get("min_notes", 0)) <= 0:
            raise ValueError(f"{eid}: min_notes must be positive")

        xfail_stages = item.get("xfail_stages")
        if not isinstance(xfail_stages, list):
            raise ValueError(f"{eid}: xfail_stages must be a list")
        for st in xfail_stages:
            if st not in stage_rank:
                raise ValueError(f"{eid}: unknown xfail stage {st!r}")
        if len(xfail_stages) != len(set(xfail_stages)):
            raise ValueError(f"{eid}: duplicate entries in xfail_stages: {xfail_stages}")
        if [stage_rank[s] for s in xfail_stages] != sorted(stage_rank[s] for s in xfail_stages):
            raise ValueError(f"{eid}: xfail_stages not in canonical order: {xfail_stages}")

        known_issue = item.get("known_issue")
        if bool(xfail_stages) != (known_issue is not None):
            raise ValueError(
                f"{eid}: known_issue ({known_issue!r}) must be set iff xfail_stages ({xfail_stages}) is non-empty"
            )

        # Blocked-stage mutual exclusion: downstream stages never run when upstream fails.
        st_set = set(xfail_stages)
        if "export_mscz" in st_set and ("reload_mscz" in st_set or "garbage_rests" in st_set):
            raise ValueError(f"{eid}: xfail_stages cannot combine export_mscz with reload_mscz/garbage_rests")
        if "reload_mscz" in st_set and "garbage_rests" in st_set:
            raise ValueError(f"{eid}: xfail_stages cannot combine reload_mscz with garbage_rests")


def validate_manifest_schema(manifest_path: Path = MANIFEST_PATH) -> None:
    """Load and validate ``rhythm_stress_corpus.json``."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest_data(raw)


def load_stress_manifest(
    manifest_path: Path = MANIFEST_PATH,
) -> tuple[BaselineEnv, dict[str, RepoPin], list[StressEntry]]:
    """Parse and validate ``rhythm_stress_corpus.json``."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest_data(raw)
    env_raw = raw["baseline_env"]
    baseline_env = BaselineEnv(homr=str(env_raw["homr"]), musescore=str(env_raw["musescore"]))
    repos = _parse_repos(raw)
    entries: list[StressEntry] = []
    for item in raw["entries"]:
        exp_pg = item.get("expected_rendered_pages")
        entries.append(
            StressEntry(
                entry_id=str(item["id"]),
                category=str(item["category"]),
                origin_hint=str(item.get("origin_hint", "")),
                description=str(item.get("description", "")),
                input_asset=parse_asset(item["input"], repos),
                pages_spec=str(item["pages_spec"]),
                dpi=int(item.get("dpi", 400)),
                expected_rendered_pages=int(exp_pg) if exp_pg is not None else None,
                min_notes=int(item["min_notes"]),
                prev_071_failure=str(item.get("prev_071_failure", "")),
                known_issue=int(item["known_issue"]) if item.get("known_issue") is not None else None,
                xfail_stages=tuple(str(s) for s in item["xfail_stages"]),
            )
        )
    return baseline_env, repos, entries


def load_stress_entries(
    *,
    ids: Sequence[str] | None = None,
    manifest_path: Path = MANIFEST_PATH,
) -> tuple[BaselineEnv, list[StressEntry]]:
    """Load stress entries, optionally filtered by entry IDs."""
    baseline_env, _repos, entries = load_stress_manifest(manifest_path)
    if ids is not None:
        wanted = set(ids)
        entries = [e for e in entries if e.entry_id in wanted]
    return baseline_env, entries


def _extract_semver(text: str) -> str | None:
    m = _SEMVER_RE.search(text or "")
    return m.group(1) if m else None


def _detect_version_from_windows_registry(exe: Path) -> str | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except ImportError:  # pragma: no cover
        return None

    install_root = str(exe.parent.parent).rstrip("\\/").lower()
    subkey_path = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(hive, subkey_path) as root_key:
                count = winreg.QueryInfoKey(root_key)[0]
                for i in range(count):
                    try:
                        name = winreg.EnumKey(root_key, i)
                        with winreg.OpenKey(root_key, name) as app_key:
                            disp = str(winreg.QueryValueEx(app_key, "DisplayName")[0])
                            if "musescore" not in disp.lower():
                                continue
                            loc = str(winreg.QueryValueEx(app_key, "InstallLocation")[0]).rstrip("\\/").lower()
                            if loc and loc == install_root:
                                ver = str(winreg.QueryValueEx(app_key, "DisplayVersion")[0])
                                sem = _extract_semver(ver)
                                if sem:
                                    return sem
                    except OSError:
                        continue
        except OSError:
            continue
    return None


def _subprocess_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            kwargs["creationflags"] = flags
    return kwargs


def detect_musescore_version(exe: Path, *, probe_dir: Path | None = None) -> str | None:
    """Detect MuseScore ``major.minor.patch`` without blocking on GUI dialogs."""
    ver = _detect_version_from_windows_registry(exe)
    if ver:
        return ver
    try:
        res = subprocess.run(
            [str(exe), "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            **_subprocess_kwargs(),
        )
        ver = _extract_semver((res.stdout or "") + "\n" + (res.stderr or ""))
        if ver:
            return ver
    except (OSError, subprocess.TimeoutExpired):
        pass

    if probe_dir is None:
        return None
    try:
        probe_dir.mkdir(parents=True, exist_ok=True)
        src = probe_dir / "_ver_probe.musicxml"
        out = probe_dir / "_ver_probe.mscx"
        src.write_text(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'
            '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
            "</measure></part></score-partwise>",
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(exe), "-o", str(out), str(src)],
            capture_output=True,
            text=True,
            timeout=60,
            **_subprocess_kwargs(),
        )
        if res.returncode == 0 and out.is_file():
            root = ET.parse(out).getroot()
            return _extract_semver(root.findtext("programVersion") or "")
    except (OSError, subprocess.TimeoutExpired, ET.ParseError):
        return None
    return None


def _count_pdf_pages(pdf_path: Path) -> int:
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()


def prepare_stress_input_pdf(
    entry: StressEntry,
    *,
    musescore_exe: Path | None,
    musescore_version: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    allow_download: bool = True,
    timeout_sec: int = 300,
) -> Path:
    """Download/verify the stress asset and render ``.mscx`` inputs to cached PDFs atomically."""
    raw_path = ensure_asset(entry.input_asset, cache_dir=cache_dir, allow_download=allow_download)
    if raw_path.suffix.lower() == ".pdf":
        page_count = _count_pdf_pages(raw_path)
        parse_page_spec(entry.pages_spec, page_count)
        return raw_path

    if musescore_exe is None:
        raise CorpusUnavailableError(f"MuseScore 4 is required to render {entry.entry_id} (.mscx -> .pdf)")

    ver_slug = re.sub(r"[^0-9A-Za-z._-]+", "_", musescore_version or "unknown")
    pdf_dst = cache_dir / "rendered_pdfs" / f"{entry.input_asset.sha256[:16]}__ms_{ver_slug}.pdf"
    if not pdf_dst.is_file():
        pdf_dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_pdf = pdf_dst.with_name(f"{pdf_dst.stem}.{os.getpid()}.tmp.pdf")
        log.info("Rendering %s (.mscx -> .pdf) via MuseScore %s", entry.entry_id, ver_slug)
        try:
            res = subprocess.run(
                [str(musescore_exe), "-o", str(tmp_pdf), str(raw_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                **_subprocess_kwargs(),
            )
            if res.returncode != 0 or not tmp_pdf.is_file():
                raise RuntimeError(
                    f"MuseScore failed rendering {entry.entry_id} (rc={res.returncode}): "
                    f"{(res.stderr or res.stdout or '').strip()[:300]}"
                )
            tmp_pdf.replace(pdf_dst)
        finally:
            tmp_pdf.unlink(missing_ok=True)

    page_count = _count_pdf_pages(pdf_dst)
    try:
        parsed_pages = parse_page_spec(entry.pages_spec, page_count)
    except OmrError as exc:
        raise RuntimeError(
            f"{entry.entry_id}: pages_spec {entry.pages_spec!r} exceeds rendered {page_count} page(s): {exc}"
        ) from exc
    if not parsed_pages:
        raise RuntimeError(
            f"{entry.entry_id}: pages_spec {entry.pages_spec!r} exceeds rendered {page_count} page(s)"
        )
    if entry.expected_rendered_pages is not None and page_count != entry.expected_rendered_pages:
        log.warning(
            "%s: rendered %d pages (baseline expected %d)",
            entry.entry_id,
            page_count,
            entry.expected_rendered_pages,
        )
    return pdf_dst


def env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def evaluate_stage_contract(
    entry: StressEntry,
    *,
    evaluated: Sequence[str],
    failed: dict[str, str],
    blocked: Sequence[str],
    strict_stress: bool,
    env_matches: bool,
    env_detail: str = "",
) -> StageContractOutcome:
    """Apply exact-set ``xfail_stages`` ratcheting and ``baseline_env`` mismatch handling."""
    failed_set = set(failed.keys())
    expected_set = set(entry.xfail_stages)
    diag = (
        f"expected={list(entry.xfail_stages)}, failed={sorted(failed_set)}, "
        f"evaluated={list(evaluated)}, blocked={list(blocked)}"
    )
    if failed:
        details = "; ".join(f"{k}: {v}" for k, v in sorted(failed.items()))
        diag = f"{diag} | {details}"

    if strict_stress or not expected_set:
        if not failed_set:
            return StageContractOutcome("pass", f"{entry.entry_id}: all evaluated stages passed ({list(evaluated)})")
        return StageContractOutcome("fail", f"{entry.entry_id}: unexpected stage failure(s): {diag}")

    if not env_matches:
        return StageContractOutcome(
            "skip",
            f"{entry.entry_id}: skipping xfail_stages contract due to baseline_env mismatch ({env_detail}); {diag}",
        )

    if failed_set == expected_set:
        return StageContractOutcome(
            "xfail",
            f"Issue #{entry.known_issue} ({entry.origin_hint}): exact expected stage failure(s) {diag}",
        )

    if not failed_set:
        return StageContractOutcome(
            "fail",
            f"{entry.entry_id}: unexpected pass (Issue #{entry.known_issue} fixed?) — update manifest! {diag}",
        )

    return StageContractOutcome(
        "fail",
        f"{entry.entry_id}: stage failure set drifted from manifest — update manifest! {diag}",
    )
