"""Experiment 03 stages (ensemble against MC dropout).

Usage: uv run --frozen python scripts/exp03.py --stage val|test|figures [--rerun-reason TEXT]
       [--config PATH] [--results-root DIR] [--device mps|cpu]
Exit 2: the test set is locked (a frozen file is missing, or the test set was used before).
"""
import sys

from uncertainty_seg.experiments.e03 import main

if __name__ == "__main__":
    sys.exit(main())
