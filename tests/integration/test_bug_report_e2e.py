"""End-to-end integration tests: Python BugReport client -> real Cloudflare Worker JS -> mock GitHub API."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from pdf2musescore.bug_report import BugReportError, collect_bug_report, submit_bug_report

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER_JS = REPO_ROOT / "workers" / "bug_report_worker.js"

_BRIDGE_JS = r"""
import http from "node:http";
import { pathToFileURL } from "node:url";

const workerUrl = process.env.WORKER_URI;
const mod = await import(workerUrl);
const worker = mod.default;

const state = {
  issues: [],
  comments: [],
  searchCalls: 0,
};

globalThis.fetch = async (url, init = {}) => {
  const u = String(url);
  if (u.startsWith("https://api.github.com/search/issues")) {
    state.searchCalls += 1;
    const q = new URL(u).searchParams.get("q") || "";
    const fpMatch = q.match(/"fp:([a-f0-9]+)"/i);
    const fp = fpMatch ? fpMatch[1] : "";
    const items = fp
      ? state.issues.filter((iss) => iss.body.includes(`fp:${fp}`))
      : [];
    return new Response(JSON.stringify({ items }), { status: 200 });
  }
  if (u.startsWith(`https://api.github.com/repos/`) && u.includes("/issues?") && (init.method || "GET") === "GET") {
    const list = state.issues.filter((iss) => iss.labels.includes("auto-report"));
    return new Response(JSON.stringify(list), { status: 200 });
  }
  const commentMatch = u.match(/^https:\/\/api\.github\.com\/repos\/[^/]+\/[^/]+\/issues\/(\d+)\/comments$/);
  if (commentMatch && init.method === "POST") {
    const issueNumber = Number(commentMatch[1]);
    const bodyObj = JSON.parse(init.body || "{}");
    const comment = { issue_number: issueNumber, body: bodyObj.body || "" };
    state.comments.push(comment);
    return new Response(JSON.stringify({ id: state.comments.length }), { status: 201 });
  }
  if (/^https:\/\/api\.github\.com\/repos\/[^/]+\/[^/]+\/issues$/.test(u) && init.method === "POST") {
    const bodyObj = JSON.parse(init.body || "{}");
    const number = state.issues.length + 1;
    const issue = {
      number,
      html_url: `https://github.com/tomermayost/pdf2musescore/issues/${number}`,
      title: bodyObj.title || "",
      body: bodyObj.body || "",
      labels: bodyObj.labels || [],
    };
    state.issues.push(issue);
    return new Response(JSON.stringify(issue), { status: 201 });
  }
  return new Response(JSON.stringify({ error: `Unexpected GitHub URL: ${u}` }), { status: 500 });
};

const env = {
  GITHUB_TOKEN: "ghp_e2e_mock_token",
  GITHUB_REPO: "tomermayost/pdf2musescore",
};

const server = http.createServer(async (req, res) => {
  if (req.method === "GET" && req.url === "/__mock_state") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(state));
    return;
  }
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  const rawBody = Buffer.concat(chunks);
  const headers = new Headers();
  for (const [k, v] of Object.entries(req.headers)) {
    if (typeof v === "string") headers.set(k, v);
  }
  if (!headers.has("cf-connecting-ip")) {
    headers.set("cf-connecting-ip", "192.0.2.50");
  }
  const request = new Request(`http://127.0.0.1${req.url}`, {
    method: req.method,
    headers,
    body: req.method === "GET" || req.method === "HEAD" ? undefined : rawBody,
  });
  const response = await worker.fetch(request, env);
  const text = await response.text();
  res.writeHead(response.status, {
    "Content-Type": response.headers.get("Content-Type") || "application/json",
  });
  res.end(text);
});

server.listen(0, "127.0.0.1", () => {
  const addr = server.address();
  console.log(JSON.stringify({ port: addr.port }));
});
"""


def _wait_ready(proc: subprocess.Popen[str]) -> int:
    assert proc.stdout is not None
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if line:
            data = json.loads(line)
            return int(data["port"])
        if proc.poll() is not None:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Node bridge exited early ({proc.returncode}): {stderr}")
        time.sleep(0.05)
    raise TimeoutError("Node bridge did not print listening port in time")


def test_python_to_worker_e2e_auto_report_dedup_feedback_and_rate_limit(tmp_path: Path) -> None:
    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("Node.js executable not found on PATH")

    bridge_path = tmp_path / "worker_bridge.mjs"
    bridge_path.write_text(_BRIDGE_JS, encoding="utf-8")

    env = dict(os.environ)
    env["WORKER_URI"] = WORKER_JS.resolve().as_uri()
    proc = subprocess.Popen(
        [node_exe, str(bridge_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        port = _wait_ready(proc)
        base_url = f"http://127.0.0.1:{port}"

        # 1. GET /health
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["service"] == "pdf2musescore-bug-report"
            assert health["auth_mode"] == "pat"

        src_pdf = Path(r"C:\Users\Alice\Desktop\Confidential Score.pdf")
        out_mscz = Path(r"C:\Users\Alice\Desktop\Confidential Score.mscz")
        fake_env = {
            "app": "0.6.0",
            "homr": "0.7.1",
            "os": "Windows-11",
            "memory": "RAM available 8.0 GB of 16.0 GB (50% in use)",
            "edition": "standalone",
            "python": sys.version.split()[0],
            "onnxruntime_providers": "CPUExecutionProvider",
        }

        # 2. First auto-report -> Issue #1 with bug + auto-report labels and sanitized context
        rep1 = collect_bug_report(
            user_message="MuseScore could not save the file.",
            error_detail="ExportError: MuseScore export failed (code 1320): err: [2009] Incomplete measure",
            error_type="ExportError",
            stage="Saving MuseScore file...",
            mode="Full Score",
            source_path=src_pdf,
            output_path=out_mscz,
            conversion_options={"dpi": 500, "full_score": True, "pages": "1-3"},
            musescore_status="installed",
            env_info=fake_env,
        )
        res1 = submit_bug_report(rep1, base_url)
        assert res1.duplicate is False
        assert res1.issue_number == 1

        # 3. Second identical auto-report with multiline note -> duplicates onto Issue #1
        rep2 = rep1.with_user_note("Happened on bar 46\nSecond line note", extra_paths=[src_pdf, out_mscz])
        res2 = submit_bug_report(rep2, base_url)
        assert res2.duplicate is True
        assert res2.issue_number == 1

        # 4. Feedback submission -> creates Issue #2 with user-feedback label without deduplicating
        fb = collect_bug_report(
            report_kind="feedback",
            user_message="User-submitted feedback or issue report.",
            error_type="UserFeedback",
            stage="Feedback",
            mode="Single Part",
            source_path=src_pdf,
            user_note="Triplet spacing on C:\\Users\\Alice\\Desktop\\Private.jpg looks tight",
            conversion_options={"dpi": 300, "cleanup": "faded"},
            musescore_status="installed",
            env_info=fake_env,
        )
        res_fb = submit_bug_report(fb, base_url)
        assert res_fb.duplicate is False
        assert res_fb.issue_number == 2

        # Verify mock GitHub state
        with urllib.request.urlopen(f"{base_url}/__mock_state", timeout=5) as resp:
            mock_state = json.loads(resp.read().decode("utf-8"))

        assert len(mock_state["issues"]) == 2
        iss1, iss2 = mock_state["issues"]
        assert iss1["labels"] == ["bug", "auto-report"]
        assert "Alice" not in iss1["body"]
        assert "Confidential Score" not in iss1["body"]
        assert "**MuseScore:** installed" in iss1["body"]
        assert "dpi=500, full_score=True, pages=1-3" in iss1["body"]

        assert iss2["labels"] == ["user-feedback"]
        assert "Alice" not in iss2["body"]
        assert "<IMAGE_FILE>" in iss2["body"]

        assert len(mock_state["comments"]) == 1
        assert "> Happened on bar 46\n> Second line note" in mock_state["comments"][0]["body"]

        # 5. Rate limit: 3 POSTs so far, 2 more succeed, 6th returns HTTP 429
        submit_bug_report(fb, base_url)
        submit_bug_report(fb, base_url)
        with pytest.raises(BugReportError, match="HTTP 429"):
            submit_bug_report(fb, base_url)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
