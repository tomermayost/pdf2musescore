"""Integration test verifying every package module imports cleanly in an isolated process."""

from __future__ import annotations

import os
import pkgutil
import subprocess
import sys

import pytest

import pdf2musescore

pytestmark = pytest.mark.integration


def test_all_package_modules_import_cleanly_in_fresh_subprocesses() -> None:
    modules = sorted(info.name for info in pkgutil.walk_packages(pdf2musescore.__path__, "pdf2musescore."))
    assert len(modules) >= 39, f"Expected >= 39 pdf2musescore modules, got {len(modules)}"

    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"

    failures: list[str] = []
    for mod_name in modules:
        proc = subprocess.run(
            [sys.executable, "-c", f"import {mod_name}"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            failures.append(f"{mod_name} (rc={proc.returncode}): {proc.stderr.strip()}")

    assert failures == [], "Module(s) failed isolated subprocess import:\n" + "\n".join(failures)
