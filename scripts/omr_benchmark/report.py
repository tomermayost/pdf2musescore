"""Generate a self-contained HTML OMR-NED report from a JSONL benchmark run.

Includes aggregate KPI cards, NED distribution histogram, per-component breakdown
(rhythm, pitch, lift, articulation, slur), top missed/hallucinated tokens, top
confusion pairs (e.g. pitch or accidental substitutions), highest error-rate
symbols, and a per-sample detail table. Zero external CDN/network dependencies.
"""

from __future__ import annotations

import argparse
import html
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.omr_benchmark.store import BenchmarkRecord, JsonlBenchmarkStore

_COMPONENT_FIELDS = ("rhythm", "pitch", "lift", "articulation", "slur")


def compute_report_data(
    records: dict[str, BenchmarkRecord],
    *,
    min_error_rate_count: int = 5,
    top_n: int = 15,
) -> dict[str, Any]:
    """Aggregate summary stats, histogram buckets, confusion pairs, and error rates."""
    all_recs = list(records.values())
    succeeded = [r for r in all_recs if r.error is None and r.ned is not None]
    failed = [r for r in all_recs if r.error is not None]

    comp_stats: dict[str, dict[str, float]] = {}
    if succeeded:
        for name, attr in (
            ("ned", "ned"),
            ("rhythm_ned", "rhythm_ned"),
            ("pitch_ned", "pitch_ned"),
            ("lift_ned", "lift_ned"),
            ("articulation_ned", "articulation_ned"),
            ("slur_ned", "slur_ned"),
        ):
            vals = sorted(float(getattr(r, attr) or 0.0) for r in succeeded)
            comp_stats[name] = {
                "mean": statistics.mean(vals),
                "median": statistics.median(vals),
                "min": vals[0],
                "max": vals[-1],
            }

    buckets = [0] * 11
    for r in succeeded:
        idx = min(int((r.ned or 0.0) * 10), 10)
        buckets[idx] += 1
    bucket_labels = [f"{i * 10}–{i * 10 + 10}%" for i in range(10)] + [">100%"]
    histogram = [{"label": lb, "count": cnt} for lb, cnt in zip(bucket_labels, buckets, strict=True)]

    event_counts: Counter[str] = Counter()
    deletes: dict[str, Counter[str]] = {f: Counter() for f in _COMPONENT_FIELDS}
    inserts: dict[str, Counter[str]] = {f: Counter() for f in _COMPONENT_FIELDS}
    substitutions: dict[str, Counter[tuple[str, str]]] = {f: Counter() for f in _COMPONENT_FIELDS}
    expected_totals: dict[str, Counter[str]] = {f: Counter() for f in _COMPONENT_FIELDS}
    expected_errors: dict[str, Counter[str]] = {f: Counter() for f in _COMPONENT_FIELDS}

    for r in succeeded:
        event_counts["match"] += r.match_count
        for f in _COMPONENT_FIELDS:
            for tok, cnt in r.expected_counts.get(f, {}).items():
                expected_totals[f][tok] += int(cnt)
        for ev in r.diff_events:
            etype = ev["event_type"]
            event_counts[etype] += 1
            for f in _COMPONENT_FIELDS:
                exp_v = ev.get(f"exp_{f}")
                act_v = ev.get(f"act_{f}")
                if etype == "delete" and exp_v and exp_v != "_":
                    deletes[f][str(exp_v)] += 1
                    expected_errors[f][str(exp_v)] += 1
                elif etype == "insert" and act_v and act_v != "_":
                    inserts[f][str(act_v)] += 1
                elif etype == "substitute" and exp_v != act_v:
                    if exp_v and exp_v != "_":
                        expected_errors[f][str(exp_v)] += 1
                    if exp_v and act_v and exp_v != "_" and act_v != "_":
                        substitutions[f][(str(exp_v), str(act_v))] += 1

    error_rates: dict[str, list[dict[str, Any]]] = {}
    for f in _COMPONENT_FIELDS:
        rows: list[dict[str, Any]] = []
        for tok, tot in expected_totals[f].items():
            if tot < min_error_rate_count:
                continue
            errs = expected_errors[f].get(tok, 0)
            rows.append({"token": tok, "total": tot, "errors": errs, "rate": errs / tot})
        rows.sort(key=lambda x: (-x["rate"], -x["errors"], x["token"]))
        error_rates[f] = rows[:top_n]

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "total": len(all_recs),
        "succeeded": len(succeeded),
        "failed": len(failed),
        "component_stats": comp_stats,
        "histogram": histogram,
        "event_counts": dict(event_counts),
        "top_deletes": {
            f: [{"token": k, "count": v} for k, v in deletes[f].most_common(top_n)]
            for f in _COMPONENT_FIELDS
        },
        "top_inserts": {
            f: [{"token": k, "count": v} for k, v in inserts[f].most_common(top_n)]
            for f in _COMPONENT_FIELDS
        },
        "top_substitutions": {
            f: [{"expected": k[0], "actual": k[1], "count": v} for k, v in substitutions[f].most_common(top_n)]
            for f in _COMPONENT_FIELDS
        },
        "error_rates": error_rates,
        "samples": sorted(
            all_recs,
            key=lambda r: (0 if r.error else 1, -(r.ned or 0.0), r.sample_id),
        ),
    }


def _pct(val: float | None) -> str:
    return "FAILED" if val is None else f"{val * 100:.2f}%"


def render_html_report(data: dict[str, Any], title: str = "pdf2musescore OMR-NED Benchmark") -> str:
    """Render a self-contained HTML report string from ``compute_report_data``."""
    stats = data["component_stats"]
    overall_mean = _pct(stats["ned"]["mean"]) if "ned" in stats else "n/a"
    overall_med = _pct(stats["ned"]["median"]) if "ned" in stats else "n/a"

    comp_rows = []
    for label, key in (
        ("Overall OMR-NED", "ned"),
        ("Rhythm", "rhythm_ned"),
        ("Pitch", "pitch_ned"),
        ("Accidentals (Lift)", "lift_ned"),
        ("Articulation", "articulation_ned"),
        ("Slur / Tie", "slur_ned"),
    ):
        if key not in stats:
            continue
        s = stats[key]
        comp_rows.append(
            f"<tr><td>{html.escape(label)}</td>"
            f"<td>{_pct(s['mean'])}</td><td>{_pct(s['median'])}</td>"
            f"<td>{_pct(s['min'])}</td><td>{_pct(s['max'])}</td></tr>"
        )

    max_bucket = max((b["count"] for b in data["histogram"]), default=1) or 1
    hist_bars = []
    for b in data["histogram"]:
        w = int(round(100.0 * b["count"] / max_bucket))
        hist_bars.append(
            f"<div class='bar-row'><span class='bar-lbl'>{html.escape(b['label'])}</span>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{w}%'></div></div>"
            f"<span class='bar-val'>{b['count']}</span></div>"
        )

    confusion_sections = []
    for field_name, heading in (
        ("pitch", "Pitch"),
        ("rhythm", "Rhythm"),
        ("lift", "Accidentals (Lift)"),
    ):
        subs = data["top_substitutions"][field_name]
        dels = data["top_deletes"][field_name]
        ins = data["top_inserts"][field_name]
        sub_rows = "".join(
            f"<tr><td><code>{html.escape(r['expected'])}</code></td>"
            f"<td><code>{html.escape(r['actual'])}</code></td><td>{r['count']}</td></tr>"
            for r in subs
        ) or "<tr><td colspan='3' class='muted'>None</td></tr>"
        del_rows = "".join(
            f"<tr><td><code>{html.escape(r['token'])}</code></td><td>{r['count']}</td></tr>"
            for r in dels
        ) or "<tr><td colspan='2' class='muted'>None</td></tr>"
        ins_rows = "".join(
            f"<tr><td><code>{html.escape(r['token'])}</code></td><td>{r['count']}</td></tr>"
            for r in ins
        ) or "<tr><td colspan='2' class='muted'>None</td></tr>"
        confusion_sections.append(
            f"<div class='grid-3'>"
            f"<div class='card'><h3>Top {heading} Confusions</h3><table><thead><tr><th>Expected</th><th>Actual</th><th>Count</th></tr></thead><tbody>{sub_rows}</tbody></table></div>"
            f"<div class='card'><h3>Top Missed {heading}</h3><table><thead><tr><th>Expected</th><th>Count</th></tr></thead><tbody>{del_rows}</tbody></table></div>"
            f"<div class='card'><h3>Top Hallucinated {heading}</h3><table><thead><tr><th>Actual</th><th>Count</th></tr></thead><tbody>{ins_rows}</tbody></table></div>"
            f"</div>"
        )

    sample_rows = []
    for r in data["samples"]:
        err_cell = html.escape(r.error) if r.error else "OK"
        row_cls = " class='err-row'" if r.error else ""
        sample_rows.append(
            f"<tr{row_cls}><td><code>{html.escape(r.sample_id)}</code></td>"
            f"<td>{html.escape(r.dataset)}</td>"
            f"<td>{_pct(r.ned)}</td><td>{_pct(r.rhythm_ned)}</td>"
            f"<td>{_pct(r.pitch_ned)}</td><td>{_pct(r.lift_ned)}</td>"
            f"<td>{r.expected_len or 0} / {r.actual_len or 0}</td>"
            f"<td>{r.elapsed_s:.2f}s</td><td>{err_cell}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --fg:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --err:#ef4444; --border:#334155; }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 24px; }}
  h1, h2, h3 {{ margin-top: 0; }}
  .meta {{ color: var(--muted); font-size: 0.9rem; margin-bottom: 20px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi, .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .val {{ font-size: 1.6rem; font-weight: 700; color: var(--accent); }}
  .kpi .lbl {{ color: var(--muted); font-size: 0.85rem; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 16px; }}
  @media (max-width: 960px) {{ .grid-2, .grid-3 {{ grid-template-columns: 1fr; }} }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; }}
  .muted {{ color: var(--muted); }}
  .err-row td {{ color: #fca5a5; }}
  .bar-row {{ display: flex; align-items: center; gap: 8px; margin: 4px 0; font-size: 0.85rem; }}
  .bar-lbl {{ width: 68px; color: var(--muted); }}
  .bar-track {{ flex: 1; background: #0b1220; border-radius: 4px; height: 14px; overflow: hidden; }}
  .bar-fill {{ background: var(--accent); height: 100%; }}
  .bar-val {{ width: 32px; text-align: right; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<div class="meta">Generated {html.escape(data['generated_utc'])}</div>
<div class="kpis">
  <div class="kpi"><div class="val">{overall_mean}</div><div class="lbl">Mean OMR-NED</div></div>
  <div class="kpi"><div class="val">{overall_med}</div><div class="lbl">Median OMR-NED</div></div>
  <div class="kpi"><div class="val">{data['succeeded']} / {data['total']}</div><div class="lbl">Succeeded</div></div>
  <div class="kpi"><div class="val">{data['failed']}</div><div class="lbl">Failures</div></div>
</div>
<div class="grid-2">
  <div class="card">
    <h2>Component OMR-NED</h2>
    <table><thead><tr><th>Component</th><th>Mean</th><th>Median</th><th>Min</th><th>Max</th></tr></thead>
    <tbody>{"".join(comp_rows)}</tbody></table>
  </div>
  <div class="card">
    <h2>NED Distribution</h2>
    {"".join(hist_bars)}
  </div>
</div>
{"".join(confusion_sections)}
<div class="card">
  <h2>Per-Sample Results</h2>
  <table><thead><tr><th>Sample</th><th>Dataset</th><th>NED</th><th>Rhythm</th><th>Pitch</th><th>Lift</th><th>Ref / Pred</th><th>Time</th><th>Status</th></tr></thead>
  <tbody>{"".join(sample_rows)}</tbody></table>
</div>
</body>
</html>
"""


def generate_html_report(jsonl_path: Path, output_path: Path | None = None) -> Path:
    records = JsonlBenchmarkStore(jsonl_path).load_records()
    data = compute_report_data(records)
    html_text = render_html_report(data, title=f"OMR-NED Benchmark — {jsonl_path.stem}")
    out = output_path or jsonl_path.with_suffix(".html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_text, encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a self-contained HTML OMR benchmark report.")
    parser.add_argument("jsonl", type=Path, help="Input JSONL benchmark file.")
    parser.add_argument("--output", type=Path, default=None, help="Output HTML path.")
    args = parser.parse_args(argv)
    out = generate_html_report(args.jsonl, args.output)
    sys.stdout.write(f"Wrote HTML report: {out}\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
