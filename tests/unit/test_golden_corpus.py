"""Unit tests for tests.helpers.golden_corpus and golden_corpus.json manifest integrity."""

from __future__ import annotations

import hashlib
import http.client
import io
import re
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

from scripts.omr_benchmark.runner import load_golden_samples, make_pipeline_converter
from tests.helpers.golden_corpus import (
    CorpusAsset,
    CorpusEntry,
    CorpusUnavailableError,
    ensure_asset,
    load_golden_corpus_entries,
    load_manifest,
    prepare_ground_truth_xml,
)


def test_manifest_schema_pins_hashes_and_categories() -> None:
    repos, entries = load_manifest()
    assert "sheet-music-photos" in repos
    assert "openscore-string-quartets" in repos
    for pin in repos.values():
        assert re.fullmatch(r"[0-9a-f]{40}", pin.commit), f"Unpinned commit for {pin.name}"

    assert len(entries) == 17
    ids = [e.entry_id for e in entries]
    assert len(ids) == len(set(ids)), "Duplicate entry IDs in golden_corpus.json"

    cats = {e.category for e in entries}
    assert cats == {"verified_scan", "phone_photo", "openscore_part", "openscore_quartet"}
    assert len(load_golden_corpus_entries(categories=["verified_scan"])) == 7
    assert len(load_golden_corpus_entries(categories=["phone_photo"])) == 4
    assert len(load_golden_corpus_entries(categories=["openscore_part"])) == 4
    assert len(load_golden_corpus_entries(categories=["openscore_quartet"])) == 2
    assert len(load_golden_corpus_entries(ids=["verified/gallagher_p1"])) == 1

    for entry in entries:
        for asset in (entry.input_asset, entry.ground_truth_asset):
            assert re.fullmatch(r"[0-9a-f]{64}", asset.sha256)
            assert asset.expected_bytes > 0
            assert asset.raw_url().startswith("https://raw.githubusercontent.com/")


def test_ensure_asset_cache_hit_retry_integrity_and_offline(monkeypatch, tmp_path: Path) -> None:
    payload = b"verified-score-bytes"
    sha = hashlib.sha256(payload).hexdigest()
    asset = CorpusAsset(
        source="demo",
        repo="org/repo",
        commit="a" * 40,
        rel_path="dir/score.pdf",
        sha256=sha,
        expected_bytes=len(payload),
    )

    # 1. Offline raises CorpusUnavailableError
    with pytest.raises(CorpusUnavailableError):
        ensure_asset(asset, cache_dir=tmp_path, allow_download=False)

    # 2. Retry on transient error then succeed and verify SHA-256
    attempts = {"n": 0}

    def _fake_urlopen(req, timeout=30.0):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, None)
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr("tests.helpers.golden_corpus.time.sleep", lambda _s: None)
    cached = ensure_asset(asset, cache_dir=tmp_path, retries=2)
    assert cached.is_file()
    assert cached.read_bytes() == payload
    assert attempts["n"] == 2

    # 3. Cache hit does NOT hit network again
    assert ensure_asset(asset, cache_dir=tmp_path, allow_download=False) == cached

    # 4. Corrupted cached file triggers re-download; bad server bytes raise ValueError
    cached.write_bytes(b"corrupted")
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30.0: io.BytesIO(b"wrong"))
    with pytest.raises(ValueError, match="Integrity check failed"):
        ensure_asset(asset, cache_dir=tmp_path, retries=1)

    # 5. Persistent network / IncompleteRead error raises CorpusUnavailableError and cleans .part
    def _incomplete(req, timeout=30.0):
        raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(urllib.request, "urlopen", _incomplete)
    with pytest.raises(CorpusUnavailableError, match="Failed to download"):
        ensure_asset(asset, cache_dir=tmp_path, retries=2)
    assert not cached.with_suffix(".pdf.part").exists()

    # 6. HTTP 404 fails hard immediately (does NOT retry or convert to CorpusUnavailableError)
    four04_calls = {"n": 0}

    def _not_found(req, timeout=30.0):
        four04_calls["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 404, "not found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", _not_found)
    with pytest.raises(urllib.error.HTTPError):
        ensure_asset(asset, cache_dir=tmp_path, retries=3)
    assert four04_calls["n"] == 1


def test_prepare_ground_truth_xml_and_runner_load_golden_samples(monkeypatch, tmp_path: Path) -> None:
    xml_body = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="4.0">'
        "<part-list>"
        '<score-part id="P1"><part-name>Violin 1</part-name></score-part>'
        '<score-part id="P2"><part-name>Viola</part-name></score-part>'
        "</part-list>"
        '<part id="P1"><measure number="1"><note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note></measure></part>'
        '<part id="P2"><measure number="1"><note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><type>quarter</type></note></measure>'
        '<measure number="2"><note><pitch><step>A</step><octave>3</octave></pitch><duration>4</duration><type>quarter</type></note></measure></part>'
        "</score-partwise>"
    )
    mxl_path = tmp_path / "quartet.mxl"
    with zipfile.ZipFile(mxl_path, "w") as zf:
        zf.writestr("score.musicxml", xml_body)
    mxl_bytes = mxl_path.read_bytes()

    pdf_bytes = b"%PDF-1.4"
    in_asset = CorpusAsset("s", "org/repo", "b" * 40, "a.pdf", hashlib.sha256(pdf_bytes).hexdigest(), len(pdf_bytes))
    gt_asset = CorpusAsset("s", "org/repo", "b" * 40, "a.mxl", hashlib.sha256(mxl_bytes).hexdigest(), len(mxl_bytes))

    # Pre-populate cache cleanly
    cache_dir = tmp_path / "cache"
    in_dst = in_asset.cache_path(cache_dir)
    gt_dst = gt_asset.cache_path(cache_dir)
    in_dst.parent.mkdir(parents=True, exist_ok=True)
    in_dst.write_bytes(pdf_bytes)
    gt_dst.write_bytes(mxl_bytes)

    entry = CorpusEntry(
        entry_id="openscore/demo_viola",
        category="openscore_part",
        description="demo",
        input_asset=in_asset,
        ground_truth_asset=gt_asset,
        pages_spec="1",
        part_indices=(1,),
        measure_range=(1, 1),
        dpi=300,
    )
    sliced_xml = prepare_ground_truth_xml(entry, cache_dir=cache_dir, work_dir=tmp_path / "work", allow_download=False)
    assert sliced_xml.is_file()
    txt = sliced_xml.read_text(encoding="utf-8")
    assert "Viola" in txt and "Violin 1" not in txt
    assert "<step>G</step>" in txt and "<step>A</step>" not in txt

    monkeypatch.setattr("tests.helpers.golden_corpus.load_golden_corpus_entries", lambda categories=None: [entry])
    samples = load_golden_samples(tmp_path / "work2", cache_dir=cache_dir, limit=1)
    assert len(samples) == 1
    assert samples[0].sample_id == "openscore/demo_viola"
    assert samples[0].dpi == 300

    # Verify CLI --dpi / --deskew overrides win over manifest when explicitly provided, else manifest wins.
    seen_opts = []

    class _FakePipeline:
        def __init__(self, cfg):
            self.cfg = cfg

        def convert(self, src, dst, *, pages_spec=None, options=None):
            seen_opts.append((self.cfg.render_dpi, options.render_dpi, options.deskew))
            dst.write_text("<score-partwise/>", encoding="utf-8")
            return dst

    monkeypatch.setattr("pdf2musescore.pipeline.Pipeline", _FakePipeline)
    conv_default = make_pipeline_converter(work_dir=tmp_path / "w1", dpi=None, deskew=None)
    conv_default(samples[0], tmp_path / "o1.musicxml")
    conv_override = make_pipeline_converter(work_dir=tmp_path / "w2", dpi=400, deskew=True)
    conv_override(samples[0], tmp_path / "o2.musicxml")
    assert seen_opts == [(300, 300, False), (400, 400, True)]
