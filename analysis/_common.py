"""Figure and table helpers (contract A0)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DECIMALS = 6
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def plot_risk_coverage(curves: dict[str, tuple[np.ndarray, np.ndarray]], aurc: dict[str, float],
                       out_stem: str | Path) -> None:
    """Draw one risk-coverage curve per label; write <out_stem>.pdf and <out_stem>.png."""
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    for i, (label, (cov, risk)) in enumerate(curves.items()):
        name = f"{label} (AURC {aurc[label]:.4f})" if label in aurc else label
        ax.plot(cov, risk, label=name, color=COLORS[i % len(COLORS)], lw=1.8)
    for c in (0.8, 0.9):
        ax.axvline(c, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("Coverage k/N")
    ax.set_ylabel("Retained risk (mean 1 - Dice)")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_name(stem.name + ".pdf"), metadata={"CreationDate": None, "Creator": None})
    fig.savefig(stem.with_name(stem.name + ".png"), dpi=200)
    plt.close(fig)


def _cell(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{float(v):.{DECIMALS}f}"
    return str(v)


def write_table(rows: list[dict], out_stem: str | Path) -> None:
    """Write <out_stem>.csv and <out_stem>.md with fixed rounding (byte-identical on re-run)."""
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    cells = [[_cell(r.get(f)) for f in fields] for r in rows]
    csv_text = "".join(",".join(f'"{c}"' if "," in c else c for c in line) + "\n"
                       for line in [fields] + cells)
    md = ["| " + " | ".join(fields) + " |", "|" + "|".join("---" for _ in fields) + "|"]
    md += ["| " + " | ".join(line) + " |" for line in cells]
    stem.with_name(stem.name + ".csv").write_text(csv_text, encoding="utf-8")
    stem.with_name(stem.name + ".md").write_text("\n".join(md) + "\n", encoding="utf-8")
