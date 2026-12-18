"""Unified CLI entrypoint: ``python -m scripts.omr_benchmark <subcommand> ...``."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from scripts.omr_benchmark import compare, report, runner, show_diff, staff_structure

_DISPATCH = {
    "run": runner.main,
    "compare": compare.main,
    "diff": show_diff.main,
    "report": report.main,
    "structure": staff_structure.main,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help") or args[0] not in _DISPATCH:
        cmds = ", ".join(_DISPATCH)
        sys.stdout.write(f"Usage: python -m scripts.omr_benchmark <{cmds}> [args...]\n")
        return 0 if (args and args[0] in ("-h", "--help")) else 2
    return _DISPATCH[args[0]](args[1:])


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
