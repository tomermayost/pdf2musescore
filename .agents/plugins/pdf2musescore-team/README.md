# PDF to MuseScore Agent Team (`pdf2musescore-team`)

Repository-tracked Antigravity plugin (`v1.5.1`, also compatible with Claude Code via `CLAUDE.md` and `.claude/agents/code-reviewer.md`) providing a role-separated 6-role engineering, automated bug-triage, and visual QA workflow for `pdf2musescore`:

- **1 Main Tech Lead Coordinator** + **5 specialized subagents** (`code-reviewer` also handles pre-implementation Plan Review mode).
- **Multi-provider quota-aware routing:** high-volume / multimodal workloads on `antigravity` (personal Google AI Ultra); high-leverage targeted diffs and plan reviews on `claudeAgent` (Claude Pro).
- **Strict cross-family review (`Google Gemini` <-> `Anthropic Claude`):** never reviews a model family with itself; includes a user-approved overflow ladder (`claudeAgent` -> `antigravity/claude-*` on personal Ultra -> explicitly flagged same-family fallback).
- **Pre-Approval Team Plan Review, Iterative Convergence & Proactive CI Supervision:** non-trivial solution plans undergo read-only specialist consultation and cross-family Plan Review before user approval, review handoffs iterate until `APPROVED` with zero `Critical`/`Major` findings, and every PR push runs local `ruff` lint and proactively watches CI (`watch_pull_request`) until green.
- **Hybrid collaboration:** Antigravity-native P2P `send_message` when inside one harness, and Coordinator-relayed briefs when delegating across providers via T3 Code `delegate_task`.

See [`rules/AGENTS.md`](rules/AGENTS.md) for the canonical capability-tier table (`T1-Fast` through `T4-Deep`), live model IDs, bidirectional review matrix, and dispatch rules.

## Subagents

| Agent | Role | Primary Routing (Default: Coordinator on Ultra) | Code Edit Access |
| :--- | :--- | :--- | :--- |
| `omr-pipeline-engineer` | Image preprocessing, `homr`, `RapidOCR`, MusicXML 4.0 post-processing, Full Score alignment, and MuseScore 4 export | `antigravity` `T1-Fast`/`T2-Standard` (scoped), `T4-Deep`/`T3-Frontier` (complex OMR); optional `claudeAgent` `T3-Frontier` | `src/` |
| `desktop-release-engineer` | Windows Tkinter studio UI, High-DPI/DWM, MSIX & Inno Setup packaging, SHA-256 updater, privacy-redacted bug reporting, Cloudflare Worker, and docs | `antigravity` `T1-Fast` (docs/bumps), `T2-Standard` (standard); optional `claudeAgent` `T2-Standard` (Win32/security) | UI, `packaging/`, `workers/`, `docs/` |
| `qa-automation-engineer` | `pytest` unit suite (>= 85% branch coverage), real `homr`/`MuseScore 4` integration tests, Node.js Worker tests, and repo hygiene | `antigravity` `T1-Fast` (execution) / `T2-Standard` (routine authoring); optional `claudeAgent` `T2-Standard` (adversarial test design) | `tests/` |
| `visual-score-inspector` | Manual visual Before/After comparison of source sheet music vs. MuseScore 4 renders with zoomed crops and GitHub-ready English QA reports | `antigravity` `T1-Fast`/`T2-Standard` (standard), `T4-Deep` (dense 20–35+ staff Full Scores); optional Claude crop-only second opinion | **Read-Only on code** (writes only to `<workspace>/tmp/visual_qa/`) |
| `code-reviewer` | Senior general code, architecture, performance, concurrency, test quality, upstream `homr`, MSIX, security/privacy, and pre-implementation Plan Review | **Opposite model family to author** (`Gemini` -> `claudeAgent`; `Claude` -> `antigravity`) across `T1-Fast`–`T4-Deep` | **Strictly Read-Only** |

## Claude Code Bridge (Tracked in Git)

All agent-team files (`.agents/`, `.claude/`, and `CLAUDE.md`) are tracked directly in `pdf2musescore` so fresh clones and `git worktree` checkouts receive them automatically without duplicating prompts:
- `CLAUDE.md` (at workspace root) points Claude Code to `rules/AGENTS.md` as the single source of truth and overrides conflicting global chat defaults (English-only code/reports/reviews and Coordinator-managed branch/commit/PR flow for delegated subagents).
- `.claude/agents/code-reviewer.md` is a thin read-only wrapper restricting tool access for Claude-side reviews while referencing `agents/code-reviewer.md`.

## Skills

- `visual-score-qa`: Runbook and CLI helper (`skills/visual-score-qa/scripts/prepare_visual_qa.py`) for rendering aligned and reflowed MuseScore 4 previews, slicing overlapping horizontal inspection strips, generating zoomed Before/After discrepancy crops, and authoring structured English visual QA reports.
- `bug-triage`: Runbook and stdlib-only Python 3.11+ CLI helper (`skills/bug-triage/scripts/triage_poller.py`) for hourly hybrid GitHub bug discovery, stale-lock recovery, prompt-injection-hardened fetching, read-only team brainstorming with cross-family Plan Review, and vetted `plan-ready` ticket publication.

## Running Plugin Tests (Windows PowerShell)

```powershell
$pluginDir = ".agents\plugins\pdf2musescore-team"
$wsDir = (Get-Location).Path
$env:COVERAGE_FILE = "$wsDir\tmp\plugin_tests\.coverage"
New-Item -ItemType Directory -Force "$wsDir\tmp\plugin_tests" | Out-Null
& "$wsDir\.venv\Scripts\pytest.exe" -c "$pluginDir\pyproject.toml" "$pluginDir" --cov=prepare_visual_qa --cov=triage_poller --cov-branch --cov-report=term-missing "--cov-report=html:$wsDir\tmp\plugin_tests\cov_html"
& "$wsDir\.venv\Scripts\coverage.exe" report --data-file="$env:COVERAGE_FILE" --rcfile="$pluginDir\pyproject.toml" --include="*prepare_visual_qa.py" --fail-under=85
& "$wsDir\.venv\Scripts\coverage.exe" report --data-file="$env:COVERAGE_FILE" --rcfile="$pluginDir\pyproject.toml" --include="*triage_poller.py" --fail-under=85
```
