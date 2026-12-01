"""Evaluate one run on the val or test split (01 plan steps 12-13).

Usage: uv run --frozen python scripts/evaluate.py --method deterministic \
           --run results/01-baseline-confidence/seed1 --split val|test [--rerun-reason TEXT]
Exit 2 if the test set is locked (frozen file missing, or already used without --rerun-reason).
"""
import sys

from uncertainty_seg.evaluate import main

if __name__ == "__main__":
    sys.exit(main())
