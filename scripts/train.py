"""Train one experiment 01 model (plan step 9).

Usage: uv run --frozen python scripts/train.py --config configs/01-baseline-confidence.yaml --seed 1
       [--out DIR] [--max-epochs N] [--limit-train N] [--limit-val N] [--device mps|cpu]
"""
import sys

from uncertainty_seg.train import main

if __name__ == "__main__":  # macOS DataLoader workers use "spawn"
    sys.exit(main())
