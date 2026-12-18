# `pdf2musescore` Claude Code Bridge

This file is tracked in the `pdf2musescore` repository root (alongside `.agents/` and `.claude/`) so clones and fresh `git worktree` checkouts automatically share the single source of truth under `.agents/plugins/pdf2musescore-team/`.

@.agents/plugins/pdf2musescore-team/rules/AGENTS.md

## Scoped Project Overrides (vs. Global User Defaults)
The rules below **explicitly supersede** any conflicting defaults in a global user `CLAUDE.md` whenever working inside this workspace.

1. **Language Split:** Reply to the user in Hebrew only when chatting directly in Hebrew. All **code, docstrings, comments, logs, commit messages, GitHub Issues/comments, `code-reviewer` reports, and `tmp/visual_qa/` QA reports** MUST be in **professional English**. When invoked as a `code-reviewer` or delegated technical subagent, always output the report in **professional English**.
2. **Branch / Commit / PR Coordination:** This repository merges changes via feature branches and PRs into `master` (never push directly to `master` unless asked). When delegated as a subagent, do **not** create a new branch, commit, or open a PR unless the Coordinator explicitly asks — edit only your assigned files (or stay strictly read-only if reviewing) and leave commits/PRs to the Coordinator.
3. **Read-Only Subagent Discipline:** When running a read-only role (`code-reviewer`), never create, edit, delete, stage, or commit any file — including via shell commands. When running `visual-score-inspector`, write only under `tmp/visual_qa/`.
4. **Windows PowerShell & Isolation:** Use Windows PowerShell 5.1 syntax (`;` + `$LASTEXITCODE`, never bash `&&`, `||`, or `rm -rf`). Write all temporary outputs strictly under `tmp/`. Never include personal usernames or local machine home paths in code, reports, or GitHub content.
5. **Quota & Cross-Family Guardrails:** Do not use `claude-fable-5-2` or `fastMode: true` by default on Claude Pro. If asked to review changes authored by another Claude model, flag the same-family conflict immediately and ask the Coordinator/user to route review to `antigravity` (Google Gemini) per `AGENTS.md` §5.4.
