"""Download and verify ISIC 2018 Task 1 (plan step 3).

Usage: uv run --frozen python scripts/get_isic2018.py [--root DIR] [--verify-only]
       [--keep-archives] [--manifest PATH]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from uncertainty_seg.data.isic import VerifyError, run

REPO = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=os.environ.get("ISIC_DATA_ROOT") or str(REPO / "data" / "raw"))
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--keep-archives", action="store_true")
    p.add_argument("--manifest", default=str(REPO / "data" / "checksums" / "isic2018_task1.sha256"))
    a = p.parse_args(argv)
    try:
        return run(Path(a.root), Path(a.manifest), a.verify_only, a.keep_archives,
                   log=lambda s: print(s, flush=True))
    except VerifyError as exc:
        print(f"FAILED: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
