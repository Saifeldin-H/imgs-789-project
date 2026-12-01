"""Experiment 06 figures: AURC against severity, one panel per corruption type.

Usage: uv run python -m analysis.06_corruption [--summary results/06-corruption-robustness/test/summary.json]
       [--out analysis/figures]
Reads the test summary only and does not change `results/`. Writes
`06-aurc-vs-severity.{pdf,png}` and `06-aurc-table.{csv,md}` (fixed rounding, same bytes on re-run).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METHODS = ("deterministic", "mc_dropout", "ensemble")
LABELS = {"deterministic": "baseline", "mc_dropout": "MC dropout", "ensemble": "ensemble"}


def _series(summary: dict, ctype: str, method: str) -> tuple[list[int], list[float]]:
    conds = summary["conditions"]
    sev = sorted(int(k.rsplit("_s", 1)[1]) for k in conds if k.startswith(ctype + "_s"))
    xs = [0] + sev
    ys = [conds["clean"][method]["aurc"]] + [conds[f"{ctype}_s{s}"][method]["aurc"] for s in sev]
    return xs, ys


def make_table(summary: dict, types: list[str]) -> list[dict]:
    rows = []
    for name in sorted(summary["conditions"], key=lambda n: (n != "clean", n)):
        c = summary["conditions"][name]
        for m in METHODS:
            rows.append({"condition": name, "method": m, "aurc": f"{c[m]['aurc']:.6f}",
                         "mean_dice": f"{c[m]['mean_dice']:.6f}", "coverage_at_fixed_threshold": f"{c[m]['coverage']:.6f}",
                         "risk_at_fixed_threshold": f"{c[m]['risk']:.6f}"})
    return rows


def write_table(rows: list[dict], stem: Path) -> None:
    keys = list(rows[0])
    stem.with_suffix(".csv").write_text("\n".join([",".join(keys)] + [",".join(r[k] for k in keys) for r in rows]) + "\n",
                                        encoding="utf-8")
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + ["| " + " | ".join(r[k] for k in keys) + " |" for r in rows]
    stem.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")


def make_figures(summary_path: Path, out_dir: Path, types: list[str]) -> list[Path]:
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(types), figsize=(4 * len(types), 3.4), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], types):
        for m in METHODS:
            xs, ys = _series(summary, t, m)
            ax.plot(xs, ys, marker="o", label=LABELS[m])
        ax.set_title(t.replace("_", " "))
        ax.set_xlabel("severity (0 = clean)")
        ax.set_xticks(range(0, 6))
    axes[0][0].set_ylabel("AURC (lower is better)")
    axes[0][-1].legend(frameon=False)
    fig.tight_layout()
    made = []
    for ext in ("pdf", "png"):
        p = out_dir / f"06-aurc-vs-severity.{ext}"
        fig.savefig(p, dpi=200)
        made.append(p)
    plt.close(fig)
    write_table(make_table(summary, types), out_dir / "06-aurc-table")
    made += [out_dir / "06-aurc-table.csv", out_dir / "06-aurc-table.md"]
    return made


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", default="results/06-corruption-robustness/test/summary.json")
    p.add_argument("--out", default="analysis/figures")
    p.add_argument("--types", nargs="*", default=["gaussian_noise", "gaussian_blur", "contrast", "illumination_gradient"])
    a = p.parse_args(argv)
    for f in make_figures(Path(a.summary), Path(a.out), a.types):
        print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
