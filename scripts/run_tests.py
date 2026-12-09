"""Automated pytest runner script."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    args = [str(PROJECT_ROOT / "tests"), "-v", "--tb=short"] + sys.argv[1:]
    return pytest.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
