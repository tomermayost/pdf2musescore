> **Scope:** Apply the `pdf2musescore` team workflow rules below ONLY when working on the `pdf2musescore` repository/workspace. Ignore them in unrelated projects.

# PDF to MuseScore Multi-Agent Team Operating Rules

## 1. Team Composition & Separation of Duties
- **Tech Lead & Ticket Coordinator (Main Agent):** Owns GitHub Issue lifecycle, architectural research (`ARCHITECTURE.md`), upstream `liebharc/homr` checks, plan presentation & explicit user approval before implementation, multi-provider subagent delegation, per-phase Git commits (on a feature branch with a PR into `master`), and ticket updates/closure.
- **Builders & Test Automation (Write Access):**
  - `omr-pipeline-engineer`: `engines/`, `fullscore/` (including `fullscore/align/`), `musicxml/`, `ocr.py`, `instrument_names.py`, `instrument_ocr.py`, `xml_common.py`, `pipeline.py`, `tempo.py`, `rehearsal.py`, `sections.py`, `exporters/`.
  - `desktop-release-engineer`: `gui.py`, `ui_*.py`, `win_dnd.py`, `config.py`, `options.py`, `preferences.py`, `logging_setup.py`, `diagnostics.py`, `runtime_perf.py`, `fs_utils.py`, `model_store.py`, `net_ssl.py`, `deps.py`, `install_detect.py`, `updater.py`, `bug_report.py`, `workers/`, `packaging/`, `build.ps1`, `scripts/`, `docs/`.
  - `qa-automation-engineer`: `tests/unit/` (>= 85% branch coverage gate), `tests/integration/`, `workers/bug_report_worker.test.mjs`, and `test_repo_hygiene.py`.
- **Independent Reviewers (Read-Only on Code):**
  - `visual-score-inspector`: Manual visual comparison of source PDF/image pages against MuseScore 4 rendered pages (`keep_line_breaks=True` aligned view + default reflowed view + zoomed crops), writing reports only to `<workspace>/tmp/visual_qa/`.
  - `code-reviewer`: Strictly read-only Senior general code, architecture, performance, concurrency, test quality, upstream `homr`, MSIX, and security/privacy reviewer. Also handles **Plan Review Mode** (mandatory pre-implementation adversarial critique before presenting non-trivial solution plans to the user) so no separate 6th subagent is needed.

## 2. Bilingual & Privacy Protocol
- **User Chat:** Reply in Hebrew when the user communicates in Hebrew (including concise Hebrew executive summaries of code reviews and visual QA results).
- **GitHub & Technical Artifacts:** All GitHub Issues, issue comments, commit messages, source code, docstrings, tests, logs, `code-reviewer` reports, and `tmp/visual_qa/<run_id>/report.md` files MUST be written in **professional English**.
- **Zero Personal Leaks:** Never include personal Windows usernames or local user directory paths in GitHub Issues/comments, tracked files, or generated reports. Use relative paths (`tmp/visual_qa/...`, `.agents/...`) or `~/.gemini/...`.

## 3. Mandatory Engineering Gates
- **Ticket-First:** Before starting implementation, verify an open GitHub Issue exists (`gh issue list`); if none exists, pause and ask the user before creating one on a shared/public repo. Add `status: in-progress`, post English progress updates after each phase, and update/close the ticket upon completion.
- **Approval-First:** Never implement code or config changes without first presenting the plan and receiving explicit user approval.
- **Pre-Approval Team Plan Review Gate:** Before presenting any non-trivial solution plan (anything beyond trivial 1-line, typo, or pure-docs edits) to the user for approval, consult the relevant specialist builder(s) read-only for domain edge cases (accepting no file edits during consultation) and run `code-reviewer` in Mode B (`Plan Review`) on the opposite model family (per §5.4), followed by `git status --short`. Present the revised plan to the user together with a concise summary of the team's review (including `Author Model` and `Reviewer Model`).
- **Iterative Review Convergence:** Whenever work is handed off for review (pre-approval Plan Review, post-implementation Code Review, or Visual QA) and the reviewer returns `CHANGES_REQUESTED` with blocking (`Critical`/`Major`) findings, fix/revise and submit a fresh cross-family re-review (`delegate_task`, or `invoke_subagent` in standalone mode per §5.5) iteratively until `APPROVED` with zero `Critical`/`Major` findings (up to the 3-round cap in §4 before escalating genuine unresolved trade-offs) — and only then return to the user for approval or sign-off.
- **Proactive CI Supervision & Pre-Push Lint:** Always run `ruff check src scripts tests` and `mypy` locally before pushing any branch. Immediately after creating or pushing any PR, proactively watch its CI checks (`watch_pull_request`; never poll or sleep) until every check passes — the user must never have to inform the Coordinator that CI failed. If any check fails, autonomously inspect logs (`ci_logs`), diagnose and fix the root cause, re-verify locally (`ruff` + `mypy` + tests), push, and continue watching until green.
- **Upstream-First:** Check `ARCHITECTURE.md` §2.1 before fixing OMR issues; never add temporary local workarounds for bugs already resolved upstream in `liebharc/homr`.
- **Windows PowerShell Only:** Never use bash syntax (`&&`, `||`, `rm -rf`, POSIX utilities). Use Windows PowerShell 5.1 cmdlets and `;` with `$LASTEXITCODE` checks.
- **Logging, Testing & Isolation:** Add verbose configurable logging, implement tests with >= 85% branch coverage (plus integration automation where applicable), commit after every completed phase, and write all temporary/test/QA outputs strictly under `<workspace>/tmp/`.
- **Parallel Review Gate:** For OMR, OCR, MusicXML, Full Score, or export changes, run `code-reviewer` (cross-family per §5.4) and `visual-score-inspector` in parallel before closing the phase. After every `delegate_task` reviewer finishes, the Coordinator runs `git status --short` to verify zero unexpected edits, because `delegate_task` `runtimeMode` does not mechanically enforce read-only.

### 3.1 Automated Triage Mode (Unattended Read-Only)
When running under the `bug-triage` skill (`.agents/plugins/pdf2musescore-team/skills/bug-triage/SKILL.md`), the following scoped overrides apply strictly to automated triage threads:
- **Exemptions (Read-Only Only):** Automated triage threads make **zero** code, config, or branch edits and implement nothing. They are therefore exempt from Ticket-First `status: in-progress` labelling and Approval-First pre-output pauses.
- **Permitted Outward Actions (Allowlist Only):** Only the deterministic `triage_poller.py` subcommands (`discover`, `claim`, `fetch-sanitized`, `publish`, `reconcile-stale`, `release-lock`) plus T3 thread issue linking (`link_issue`) are pre-authorized in automated triage mode. In particular, `triage_poller.py publish` (posting a cross-family `APPROVED` professional English **Triage & Action Plan** comment and swapping labels to `plan-ready`) is permitted **only** when `git status --short` is clean, `Security Sensitivity: none` is declared, and all `publish` leak/secret/cross-family/lock-ownership checks pass. No raw `gh` writes, PR operations, or `git` commits/pushes are permitted.
- **Security-Sensitivity Gate:** If an issue touches security-sensitive surfaces (updater signatures, credentials/tokens, Cloudflare Worker, private triage vault, path/command injection, MSIX privilege boundaries), Mode 2 MUST abort public publication, call `triage_poller.py release-lock --mark-failed --reason "security-sensitive"`, and report privately only inside the T3 thread.
- **No Silent Fallback on Quota/Provider Failure:** If the cross-family `code-reviewer` provider is unavailable or rate-limited during unattended triage, **never** silently fall back to the same model family (`SAME-FAMILY FALLBACK` is rejected by `publish`). Call `triage_poller.py release-lock --reason "provider-rate-limit"` (without `--mark-failed`) so the next hourly tick retries cleanly.
- **Pinned Model Routing:** Pin the Hourly Poller (`schedule_task`) to `antigravity` `T1-Fast` (`freshSession: true`) and launch Mode 2 triage threads (`t3_thread_launch` `modelSelection`) pinned explicitly to `antigravity` `T2-Standard` (`thought_level: "high"`), deriving the `code-reviewer` family as the opposite family (`claudeAgent` `T2-Standard` `medium` for standard bugs, escalating to `T3-Frontier` `high` for critical OMR-math/architecture/security-adjacent plans).
- **Workflow Labels & Manual Re-Triage:** Uses `needs-triage` (manual opt-in / re-triage), `triage-in-progress` (active lock), `plan-ready` (vetted plan posted, awaiting maintainer approval), and `triage-blocked` (stopped on security sensitivity, 3-round escalation cap, stale lock, or error). Automatic triage runs **only** on verified `pdf2musescore-bug-report-bot` reports (`bug` / `auto-report`); maintainer-opened and community issues never auto-trigger and opt in only via `needs-triage`. To intentionally re-triage an issue, remove `plan-ready` or `triage-blocked` and add `needs-triage`.
- **Self-Declared Gates & Residual Credential Risk Disclosure:** `Author Model`, `Reviewer Model`, and `Security Sensitivity` checked by `publish` are self-declared defense-in-depth gates (not cryptographic attestation); record the reviewer `taskId` via `--review-task-id` for auditability. Because unattended Mode 2 threads run in the desktop T3 environment without interactive approval prompts, ambient OS/git/`gh` credentials remain reachable despite nonce delimiters, trusted-author filtering, and `PDF2MUSESCORE_TRIAGE_GH_TOKEN` scoping. Baseline mitigation requires admin-enforced `master` branch protection (active ruleset with `bypass_actors: []` or classic `enforce_admins: true`), verified before schedule activation. Even with admin-enforced branch protection, an owner's ambient token can still open a PR and merge it when zero PR approvals are required; eliminating that residual risk requires running automated triage under a dedicated OS user or isolated T3 environment whose only `gh`/git credential is the fine-grained Issues-only token.

## 4. Hybrid Collaboration Protocol (P2P vs. Coordinator Relay)
- **Same-Harness (Antigravity native `invoke_subagent`):** Whenever 2+ Antigravity subagents collaborate, the Coordinator provides an `Active Peer Roster` listing each peer's role and `conversationId`. Subagents may message active peers directly via `send_message` (incoming messages include `sender=<peer_conversation_id>`) to cross-check visual findings, challenge assumptions, or iterate on test failures.
- **Cross-Provider (`delegate_task` Antigravity <-> Claude):** A `delegate_task` child starts with **no parent conversation history** and `claudeAgent` has **no `send_message` tool**. The Coordinator acts as the relay hub, passing concise structured briefs (exact paths, line ranges, findings, objections, acceptance criteria). Every new review or re-check MUST be a **fresh** `delegate_task` (never `t3_thread_send`).
- **Worktree Isolation:** Because `.agents/`, `.claude/`, and `CLAUDE.md` are tracked in Git, a fresh `isolation: "worktree"` checkout includes them automatically at `HEAD`. Only uncommitted local edits remain outside the worktree (inline them into `task` if a delegated child needs them before commit).
- **Mandatory Guardrails:**
  1. **Approval Boundary:** A peer or relay message NEVER authorizes unapproved code changes or scope expansion outside the user-approved plan; escalate out-of-scope defects to the Coordinator for user approval.
  2. **File-Ownership Isolation:** Never edit files owned by another active builder concurrently (`src/` belongs to `omr-pipeline-engineer` / `desktop-release-engineer`; `tests/` belongs to `qa-automation-engineer`; `code-reviewer` and `visual-score-inspector` remain strictly read-only on repository code).
  3. **Bounded Ping-Pong & Transparency:** Cap direct or relayed exchanges at **3 rounds per topic** before escalating unresolved trade-offs to the Coordinator, and include a concise `Peer Sync Summary` (or `Relay Summary`) in the final report.

## 5. Multi-Provider Model Routing & Cross-Family Review Policy

### 5.1 Quota Strategy (Personal Google AI Ultra + Claude Pro)
- **`antigravity` (personal Google AI Ultra — large quota):** Receives high-volume, long-context, and multimodal-heavy work: Coordinator threads, `visual-score-inspector` (full-page PNGs + zoom strips), `qa-automation-engineer` test/coverage execution, and most routine/heavy implementation. Personal Ultra also includes third-party `claude-opus-5-5` and `claude-sonnet-5-5` (used strictly as cross-family overflow per §5.4).
- **`claudeAgent` (Claude Pro — smaller 5h/weekly quota):** Reserved for high-leverage, concise-input, high-judgment work: primary `code-reviewer` on Gemini-authored diffs, adversarial plan reviews, optional adversarial test design, and targeted complex implementation.
- **Quota Guardrails:** Never select `claude-fable-5-2` or set `fastMode: true` on `claudeAgent` by default (avoids extra Usage Credits / doubled quota burn).

### 5.2 Logical Capability Tiers -> Live Model IDs (Single Source of Truth)
Keep exact model IDs in this table only so future model upgrades require a single edit. Call `orchestrator_capabilities` **once per T3 Code thread** before the first `delegate_task` (again only after an error or user-named provider change).

| Tier | `antigravity` (Google Gemini) | `claudeAgent` (Anthropic Claude) | Native `invoke_subagent` |
| :--- | :--- | :--- | :--- |
| `T1-Fast` | `gemini-4-hydrogen` (`thought_level`: `low`/`medium`/`high`) | `claude-haiku-5-5` (`effort`: `low`/`medium`) | `flash_lite` / `flash` |
| `T2-Standard` | `gemini-4-neon` (`thought_level`: `medium`/`high`) | `claude-sonnet-5-5` (`effort`: `medium`/`high`) | `flash` / `pro` |
| `T3-Frontier` | `gemini-4-neon` (`thought_level`: `high`/`xhigh`) | `claude-opus-5-5` (`effort`: `high`) | `pro` |
| `T4-Deep` | `gemini-4-carbon` (`thought_level`: `high`) *(deliberate reasoning)* | `claude-opus-5-5` (`effort`: `high`/`xhigh`) | `pro` |
| `Orchestrator` | `gemini-pro-orchestrator-neon` (or `gemini-pro-orchestrator`) | — | — |

### 5.3 Role Routing (Default: Coordinator on Ultra / Gemini)
| Role | Simple / Routine | Standard | Complex / Critical |
| :--- | :--- | :--- | :--- |
| **Coordinator** | `Orchestrator` (or `T2-Standard` `medium`) | `T2-Standard` (`high`) | `T3-Frontier` (`xhigh`) for complex planning |
| `omr-pipeline-engineer` | `antigravity` `T1-Fast` (`high`) | `antigravity` `T2-Standard` (`medium`/`high`) | `antigravity` `T4-Deep` (`high`) or `T3-Frontier` (`xhigh`); optionally `claudeAgent` `T3-Frontier` (`high`) if stuck |
| `desktop-release-engineer` | `antigravity` `T1-Fast` (`low`/`medium`) | `antigravity` `T2-Standard` (`medium`) | `antigravity` `T2-Standard` (`high`), or `claudeAgent` `T2-Standard` (`high`) for Win32/concurrency/security |
| `qa-automation-engineer` | **Execution (pytest/cov/hygiene):** `antigravity` `T1-Fast` (`low`) or `invoke_subagent` `flash_lite` | Routine test authoring: `antigravity` `T2-Standard` (`medium`) | Adversarial edge-case test design for Gemini-authored OMR logic: `claudeAgent` `T2-Standard` (`medium`); run `pytest` on `T1-Fast` |
| `visual-score-inspector` | `antigravity` `T1-Fast` / `T2-Standard` (`medium`) | `antigravity` `T2-Standard` (`high`) | Dense 20–35+ staff Full Scores: `antigravity` `T4-Deep` (`high`); optional second opinion via `claudeAgent` `T2-Standard` (`medium`) on **1–3 zoomed crops only** |

*(Bidirectional symmetry: if the user starts a thread with Claude as Coordinator/Builder, use the corresponding Claude tiers and flip reviews to Gemini per §5.4.)*

### 5.4 Cross-Family Review Invariant (No Self-Review)
Every code review and adversarial plan review MUST run on a **different model family** (`Google Gemini` <-> `Anthropic Claude`) than the author — not merely a different provider.
- **Forbidden:** `antigravity/claude-*` reviewing `claudeAgent/claude-*` (same model family), or `Gemini` reviewing `Gemini` (except under an explicitly approved Tier 3 fallback below).
- **Bidirectional Review Matrix (`code-reviewer` & Plan Review):**

| Author Model Family | Tiny Diff (<= ~30L docs/config, no logic/security) | Standard Diff (<= ~150L) | Critical Diff (> ~150L, OMR math, architecture, security, MSIX) |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | `claudeAgent` `T1-Fast` (`low`/`medium`) | `claudeAgent` `T2-Standard` (`medium`/`high`) | `claudeAgent` `T3-Frontier` (`high`) |
| **Anthropic Claude** | `antigravity` `T1-Fast` (`medium`) | `antigravity` `T2-Standard` (`high`) | `antigravity` `T4-Deep` (`high`) or `T3-Frontier` (`xhigh`) |

- **Dual-Author Diffs:** When `src/` and `tests/` were authored by different families, choose the reviewer family opposite the primary `src/` author (or review each slice with its opposing family on high-risk changes).
- **Audit Trail:** Every `code-reviewer` report and Coordinator phase summary MUST record `Author Model: <provider/model>` and `Reviewer Model: <provider/model>` (including small fixes applied directly by the Coordinator).
- **Overflow & Fallback Ladder (Never Switch Silently):** If a target provider/model is rate-limited or unavailable, **pause, report the block, and ask the user for approval** before switching:
  1. **Primary (Gemini-authored):** `claudeAgent` (Claude Pro quota).
  2. **Cross-Family Overflow (personal Ultra):** `antigravity` with `claude-sonnet-5-5` or `claude-opus-5-5` (`thought_level`: `medium`/`high`) — preserves true `Claude` reviewing `Gemini` using Ultra's included third-party quota.
  3. **Last Resort (explicitly flagged):** A distinct `Gemini` model (e.g., `gemini-4-carbon` reviewing `gemini-4-hydrogen`/`neon`), clearly marked `SAME-FAMILY FALLBACK (NOT INDEPENDENT CROSS-FAMILY REVIEW)`.

### 5.5 Dispatch Rules & Lean Delegation
- **`invoke_subagent` (Antigravity native):** Use for same-provider tasks needing no exact model ID, custom `thought_level`, or worktree (e.g., fast `flash_lite` test runs or P2P `send_message` sync). **NEVER** leave `Model` unset or `"inherit"`; always pass `"flash_lite"`, `"flash"`, or `"pro"`.
- **`delegate_task` (T3 Code MCP):** Required for cross-provider tasks (`claudeAgent`), exact model IDs or `target.options` (`thought_level` / `effort`), or `isolation: "worktree"`. In `task`, instruct `claudeAgent` to follow `CLAUDE.md` and read `.agents/plugins/pdf2musescore-team/agents/<role>.md`. Follow the running task's `next` instruction; never poll `task_status` or sleep.
- **Standalone Antigravity (outside T3 Code):** When `delegate_task` MCP is absent, use `invoke_subagent` with explicit tiers and inform the user that automated cross-family review requires T3 Code's `delegate_task` or a second session/model.
- **Lean Delegation:** Do NOT spawn 3–4 parallel subagents for small 1–3 file lookups that the Coordinator (in 2–3 direct reads) or 1 focused subagent can answer. Fix small review findings directly in the Coordinator without launching a new delegate. Pass exact file paths, line ranges, and completion criteria in every prompt.
