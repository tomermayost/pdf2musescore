"""Pinned, SHA-256-verified Golden OMR Corpus loader and downloader.

Reads ``tests/fixtures/golden_corpus.json``, downloads public-domain score assets
from pinned GitHub commits into ``tmp/datasets/golden_corpus/`` with strict host
allowlisting, retry/backoff, atomic promotion, and exact SHA-256 verification.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tests.helpers.musicxml_eval import slice_musicxml_score
from tests.helpers.paths import ROOT

log = logging.getLogger(__name__)

MANIFEST_PATH = ROOT / "tests" / "fixtures" / "golden_corpus.json"
DEFAULT_CACHE_DIR = ROOT / "tmp" / "datasets" / "golden_corpus"
_ALLOWED_RAW_HOST = "raw.githubusercontent.com"


class CorpusUnavailableError(RuntimeError):
    """Raised when a Golden Corpus asset is not cached locally and cannot be downloaded."""


@dataclass(frozen=True)
class RepoPin:
    name: str
    repo: str
    commit: str
    license: str


@dataclass(frozen=True)
class CorpusAsset:
    source: str
    repo: str
    commit: str
    rel_path: str
    sha256: str
    expected_bytes: int

    def raw_url(self) -> str:
        quoted = "/".join(urllib.parse.quote(seg, safe="") for seg in self.rel_path.split("/"))
        return f"https://{_ALLOWED_RAW_HOST}/{self.repo}/{self.commit}/{quoted}"

    def cache_path(self, cache_dir: Path) -> Path:
        repo_slug = self.repo.replace("/", "__")
        parts = [seg for seg in self.rel_path.split("/") if seg and seg not in (".", "..")]
        return cache_dir / f"{repo_slug}@{self.commit[:8]}" / Path(*parts)


@dataclass(frozen=True)
class CorpusEntry:
    entry_id: str
    category: str
    description: str
    input_asset: CorpusAsset
    ground_truth_asset: CorpusAsset
    pages_spec: str | None = None
    part_indices: tuple[int, ...] | None = None
    measure_range: tuple[int, int] | None = None
    expected_parts: int | None = None
    expected_clefs: tuple[str, ...] | None = None
    expected_fifths: int | None = None
    dpi: int = 200
    deskew: bool = False
    max_ned: float = 0.35


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_asset(obj: dict[str, Any], repos: dict[str, RepoPin]) -> CorpusAsset:
    """Build a :class:`CorpusAsset` from a manifest asset dict and pinned repos map."""
    src = str(obj["source"])
    pin = repos[src]
    return CorpusAsset(
        source=src,
        repo=pin.repo,
        commit=pin.commit,
        rel_path=str(obj["path"]),
        sha256=str(obj["sha256"]).lower(),
        expected_bytes=int(obj["bytes"]),
    )


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> tuple[dict[str, RepoPin], list[CorpusEntry]]:
    """Parse ``golden_corpus.json`` into pinned repositories and corpus entries."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    repos: dict[str, RepoPin] = {}
    for name, info in raw["repositories"].items():
        repos[name] = RepoPin(
            name=name,
            repo=str(info["repo"]),
            commit=str(info["commit"]),
            license=str(info.get("license", "")),
        )

    entries: list[CorpusEntry] = []
    for item in raw["entries"]:
        p_idx = item.get("part_indices")
        m_rng = item.get("measure_range")
        e_clefs = item.get("expected_clefs")
        entries.append(
            CorpusEntry(
                entry_id=str(item["id"]),
                category=str(item["category"]),
                description=str(item.get("description", "")),
                input_asset=parse_asset(item["input"], repos),
                ground_truth_asset=parse_asset(item["ground_truth"], repos),
                pages_spec=item.get("pages_spec"),
                part_indices=tuple(int(i) for i in p_idx) if p_idx is not None else None,
                measure_range=(int(m_rng[0]), int(m_rng[1])) if m_rng is not None else None,
                expected_parts=int(item["expected_parts"]) if item.get("expected_parts") is not None else None,
                expected_clefs=tuple(str(c) for c in e_clefs) if e_clefs is not None else None,
                expected_fifths=int(item["expected_fifths"]) if item.get("expected_fifths") is not None else None,
                dpi=int(item.get("dpi", 200)),
                deskew=bool(item.get("deskew", False)),
                max_ned=float(item.get("max_ned", 0.35)),
            )
        )
    return repos, entries


def load_golden_corpus_entries(
    *,
    categories: Sequence[str] | None = None,
    ids: Sequence[str] | None = None,
    manifest_path: Path = MANIFEST_PATH,
) -> list[CorpusEntry]:
    """Return filtered Golden Corpus entries."""
    _, entries = load_manifest(manifest_path)
    if categories:
        allowed = set(categories)
        entries = [e for e in entries if e.category in allowed]
    if ids:
        wanted = set(ids)
        entries = [e for e in entries if e.entry_id in wanted]
    return entries


def ensure_asset(
    asset: CorpusAsset,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    *,
    allow_download: bool = True,
    retries: int = 3,
    timeout_s: float = 30.0,
) -> Path:
    """Return local cached path for ``asset``, downloading and SHA-256-verifying if needed."""
    dst = asset.cache_path(cache_dir)
    if dst.is_file():
        if dst.stat().st_size == asset.expected_bytes and _sha256_file(dst) == asset.sha256:
            return dst
        log.warning("Cached Golden Corpus asset %s failed verification; re-downloading", dst.name)
        dst.unlink(missing_ok=True)

    if not allow_download or os.environ.get("PDF2MUSESCORE_OFFLINE_CORPUS", "").strip() == "1":
        raise CorpusUnavailableError(f"Asset {asset.rel_path} not cached and downloads are disabled")

    url = asset.raw_url()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != _ALLOWED_RAW_HOST:
        raise ValueError(f"Refusing download from non-allowlisted URL: {url}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    part_path = dst.with_suffix(dst.suffix + ".part")
    max_attempts = max(1, retries)
    last_err: Exception | None = None

    try:
        for attempt in range(1, max_attempts + 1):
            try:
                log.info(
                    "Downloading Golden Corpus asset %s (attempt %d/%d)",
                    asset.rel_path,
                    attempt,
                    max_attempts,
                )
                req = urllib.request.Request(
                    url, headers={"User-Agent": "pdf2musescore-test-corpus/1.0"}
                )
                with urllib.request.urlopen(req, timeout=timeout_s) as resp, part_path.open("wb") as out:
                    while True:
                        buf = resp.read(1 << 16)
                        if not buf:
                            break
                        out.write(buf)
                actual_size = part_path.stat().st_size
                actual_hash = _sha256_file(part_path)
                if actual_size != asset.expected_bytes or actual_hash != asset.sha256:
                    part_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"Integrity check failed for {asset.rel_path}: "
                        f"expected {asset.expected_bytes}B/{asset.sha256[:12]}, "
                        f"got {actual_size}B/{actual_hash[:12]}"
                    )
                part_path.replace(dst)
                return dst
            except urllib.error.HTTPError as exc:
                part_path.unlink(missing_ok=True)
                # 4xx indicates a broken/removed manifest path — fail hard rather than skipping.
                if 400 <= exc.code < 500:
                    raise
                last_err = exc
                if attempt < max_attempts:
                    time.sleep(min(4.0, 1.5 * attempt))
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                part_path.unlink(missing_ok=True)
                last_err = exc
                if attempt < max_attempts:
                    time.sleep(min(4.0, 1.5 * attempt))
    finally:
        part_path.unlink(missing_ok=True)

    raise CorpusUnavailableError(f"Failed to download {asset.rel_path}: {last_err}") from last_err


def prepare_ground_truth_xml(
    entry: CorpusEntry,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    work_dir: Path,
    allow_download: bool = True,
) -> Path:
    """Return a ready-to-score ``.musicxml`` file (slicing ``.mxl`` part/measures when configured)."""
    gt_raw = ensure_asset(entry.ground_truth_asset, cache_dir=cache_dir, allow_download=allow_download)
    if entry.part_indices is None and entry.measure_range is None and gt_raw.suffix.lower() != ".mxl":
        return gt_raw

    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", entry.entry_id).strip("_")
    out_xml = work_dir / "golden_gt" / f"{safe_id}.musicxml"
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    sliced = slice_musicxml_score(
        gt_raw,
        part_indices=entry.part_indices,
        measure_range=entry.measure_range,
    )
    tmp_xml = out_xml.with_suffix(".musicxml.tmp")
    try:
        ET.ElementTree(sliced).write(tmp_xml, encoding="UTF-8", xml_declaration=True)
        tmp_xml.replace(out_xml)
    finally:
        tmp_xml.unlink(missing_ok=True)
    return out_xml
