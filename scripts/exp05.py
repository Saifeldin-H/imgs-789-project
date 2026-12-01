"""Experiment 05 stages (inference cost).

Usage: uv run --frozen python scripts/exp05.py --stage time|figures [--rerun-reason TEXT]
       [--config PATH] [--results-root DIR] [--device mps|cpu]
"""
import sys

from uncertainty_seg.experiments.e05 import main

if __name__ == "__main__":
    sys.exit(main())
