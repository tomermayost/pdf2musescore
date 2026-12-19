"""Deterministic configuration, routing-invariant, and hygiene tests for pdf2musescore-team."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PLUGIN_ROOT.parent.parent.parent
AGENTS_DIR = PLUGIN_ROOT / "agents"
RULES_FILE = PLUGIN_ROOT / "rules" / "AGENTS.md"
SKILL_FILE = PLUGIN_ROOT / "skills" / "visual-score-qa" / "SKILL.md"
SKILL_SCRIPT = PLUGIN_ROOT / "skills" / "visual-score-qa" / "scripts" / "prepare_visual_qa.py"
BUG_TRIAGE_SKILL = PLUGIN_ROOT / "skills" / "bug-triage" / "SKILL.md"
BUG_TRIAGE_SCRIPT = PLUGIN_ROOT / "skills" / "bug-triage" / "scripts" / "triage_poller.py"
BUG_TRIAGE_TESTS = PLUGIN_ROOT / "skills" / "bug-triage" / "tests" / "test_triage_poller.py"
README_FILE = PLUGIN_ROOT / "README.md"
MANIFEST_FILE = PLUGIN_ROOT / "plugin.json"
CLAUDE_MD_FILE = WORKSPACE_ROOT / "CLAUDE.md"
CLAUDE_LOCAL_LEGACY = WORKSPACE_ROOT / "CLAUDE.local.md"
CLAUDE_REVIEWER_WRAPPER = WORKSPACE_ROOT / ".claude" / "agents" / "code-reviewer.md"

EXPECTED_AGENTS = {
    "code-reviewer",
    "desktop-release-engineer",
    "omr-pipeline-engineer",
    "qa-automation-engineer",
    "visual-score-inspector",
}

LIVE_MODEL_IDS = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-2",
)

FORBIDDEN_PATTERNS = (
    "tm" + "ayo",
    "bob" + "jp_feedback",
    "C:\\" + "Users\\",
    "C:/" + "Users/",
)


def _parse_frontmatter(path: Path) -> tuple[dict[str, str], str]:
    """Parse minimal flat YAML frontmatter from a Markdown file without external deps."""
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n(.*)$", text, flags=re.DOTALL)
    assert match is not None, f"Missing or malformed YAML frontmatter in {path.name}"
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert ":" in stripped, f"Unexpected frontmatter line {stripped!r} in {path.name}"
        key, value = stripped.split(":", 1)
        meta[key.strip()] = value.strip()
    return meta, match.group(2)


def test_plugin_manifest_and_readme_version_match() -> None:
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    for key in ("name", "displayName", "version", "description", "author", "suggestedPrompts"):
        assert manifest.get(key), f"Missing manifest key: {key}"
    assert manifest["name"] == "pdf2musescore-team"
    assert re.fullmatch(r"\d+\.\d+\.\d+", manifest["version"])
    readme = README_FILE.read_text(encoding="utf-8")
    assert f"v{manifest['version']}" in readme


def test_expected_files_and_agents_exist() -> None:
    for required in (
        RULES_FILE,
        SKILL_FILE,
        SKILL_SCRIPT,
        BUG_TRIAGE_SKILL,
        BUG_TRIAGE_SCRIPT,
        BUG_TRIAGE_TESTS,
        README_FILE,
        MANIFEST_FILE,
    ):
        assert required.is_file(), f"Missing required plugin file: {required.name}"
    found = {p.stem for p in AGENTS_DIR.glob("*.md")}
    assert found == EXPECTED_AGENTS

    triage_meta, triage_body = _parse_frontmatter(BUG_TRIAGE_SKILL)
    assert triage_meta.get("name") == "bug-triage"
    assert triage_meta.get("description")
    for path, content in (
        (BUG_TRIAGE_SKILL, triage_body),
        (BUG_TRIAGE_SCRIPT, BUG_TRIAGE_SCRIPT.read_text(encoding="utf-8")),
        (BUG_TRIAGE_TESTS, BUG_TRIAGE_TESTS.read_text(encoding="utf-8")),
    ):
        for model_id in LIVE_MODEL_IDS:
            assert model_id not in content, f"{path.name} should not hardcode live model ID {model_id}"


@pytest.mark.parametrize("agent_name", sorted(EXPECTED_AGENTS))
def test_agent_frontmatter_and_single_source_of_model_ids(agent_name: str) -> None:
    path = AGENTS_DIR / f"{agent_name}.md"
    meta, body = _parse_frontmatter(path)
    assert meta.get("name") == agent_name
    assert meta.get("description")
    assert meta.get("subagent") == "true"
    assert meta.get("mainAgent") == "false"
    tools = meta.get("tools", "")
    assert tools.startswith("[") and tools.endswith("]")

    for model_id in LIVE_MODEL_IDS:
        assert model_id not in body, f"{path.name} should reference capability tiers, not {model_id}"


def test_reviewer_and_inspector_tool_restrictions() -> None:
    reviewer_meta, reviewer_body = _parse_frontmatter(AGENTS_DIR / "code-reviewer.md")
    for forbidden_tool in ("edit_file", "write_file"):
        assert forbidden_tool not in reviewer_meta["tools"]
    for required_token in (
        "Author Model",
        "Reviewer Model",
        "Plan Review",
        "Mandatory Before User Approval",
        "Cross-Family",
    ):
        assert required_token in reviewer_body

    inspector_meta, inspector_body = _parse_frontmatter(AGENTS_DIR / "visual-score-inspector.md")
    assert "edit_file" not in inspector_meta["tools"]
    assert "Inspector Model" in inspector_body


def test_rules_define_tiers_models_and_cross_family_invariants() -> None:
    rules = RULES_FILE.read_text(encoding="utf-8")
    for tier in ("T1-Fast", "T2-Standard", "T3-Frontier", "T4-Deep", "Orchestrator"):
        assert tier in rules
    for model_id in LIVE_MODEL_IDS:
        assert model_id in rules, f"Expected live model ID {model_id} in AGENTS.md tier table"
    for phrase in (
        "Google Gemini",
        "Anthropic Claude",
        "antigravity/claude-*",
        "claudeAgent/claude-*",
        "fastMode: true",
        "Author Model",
        "Reviewer Model",
        "orchestrator_capabilities",
        "SAME-FAMILY FALLBACK",
        "CLAUDE.md",
        "Pre-Approval Team Plan Review Gate",
        "Iterative Review Convergence",
        "Proactive CI Supervision",
        "watch_pull_request",
        "ruff check",
        "Automated Triage Mode",
        "plan-ready",
        "triage-in-progress",
        "triage-blocked",
        "Security Sensitivity",
        "release-lock",
        "bypass_actors",
        "enforce_admins",
        "PDF2MUSESCORE_TRIAGE_GH_TOKEN",
    ):
        assert phrase in rules, f"Missing required policy clause {phrase!r} in AGENTS.md"

    readme = README_FILE.read_text(encoding="utf-8")
    for model_id in LIVE_MODEL_IDS:
        assert model_id not in readme, f"README.md should reference tiers, not hardcoded {model_id}"


def test_claude_bridge_and_git_tracking() -> None:
    assert CLAUDE_MD_FILE.is_file(), "CLAUDE.md must exist at workspace root"
    assert not CLAUDE_LOCAL_LEGACY.exists(), "Legacy CLAUDE.local.md should not remain beside CLAUDE.md"
    assert not (PLUGIN_ROOT / ".git").exists(), "Plugin directory must not contain a nested .git repo"

    claude_md = CLAUDE_MD_FILE.read_text(encoding="utf-8")
    assert "@.agents/plugins/pdf2musescore-team/rules/AGENTS.md" in claude_md
    assert "professional English" in claude_md
    assert "claude-fable-5-2" in claude_md
    assert "fastMode: true" in claude_md

    assert CLAUDE_REVIEWER_WRAPPER.is_file(), ".claude/agents/code-reviewer.md must exist"
    wrapper_meta, wrapper_body = _parse_frontmatter(CLAUDE_REVIEWER_WRAPPER)
    assert wrapper_meta.get("name") == "code-reviewer"
    disallowed = wrapper_meta.get("disallowedTools", "")
    assert "Edit" in disallowed and "Write" in disallowed
    assert ".agents/plugins/pdf2musescore-team/agents/code-reviewer.md" in wrapper_body

    ignore_res = subprocess.run(
        ["git", "check-ignore", "CLAUDE.md", ".claude/agents/code-reviewer.md", ".agents/plugins/pdf2musescore-team/plugin.json"],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
    )
    assert ignore_res.stdout.strip() == "", f"Agent files must not be git-ignored: {ignore_res.stdout}"

    stage_res = subprocess.run(
        ["git", "ls-files", "--stage", "--", "CLAUDE.md", ".claude", ".agents"],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line for line in stage_res.stdout.splitlines() if line.strip()]
    assert lines, "Expected CLAUDE.md, .claude, and .agents files to be tracked in Git"
    gitlinks = [line for line in lines if line.startswith("160000 ")]
    assert gitlinks == [], f"Unexpected nested gitlink entries: {gitlinks}"
    tracked_paths = {line.split("\t", 1)[1] for line in lines}
    for required in (
        "CLAUDE.md",
        ".claude/agents/code-reviewer.md",
        ".agents/plugins/pdf2musescore-team/plugin.json",
        ".agents/plugins/pdf2musescore-team/rules/AGENTS.md",
    ):
        assert required in tracked_paths, f"{required!r} must be tracked in Git"


def test_no_personal_paths_or_usernames() -> None:
    files_to_scan = [
        MANIFEST_FILE,
        README_FILE,
        RULES_FILE,
        SKILL_FILE,
        BUG_TRIAGE_SKILL,
        BUG_TRIAGE_SCRIPT,
        BUG_TRIAGE_TESTS,
        CLAUDE_MD_FILE,
        CLAUDE_REVIEWER_WRAPPER,
        *sorted(AGENTS_DIR.glob("*.md")),
    ]
    hits: list[str] = []
    for path in files_to_scan:
        content = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_PATTERNS:
            if token in content:
                hits.append(f"{path.name}: contains {token!r}")
    assert hits == []
