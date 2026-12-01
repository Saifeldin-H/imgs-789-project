"""Figure and table helpers (contract A0). Stream A fills the bodies."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_risk_coverage(curves: dict[str, tuple[np.ndarray, np.ndarray]], aurc: dict[str, float],
                       out_stem: str | Path) -> None:
    """Draw one risk-coverage curve per label; write <out_stem>.pdf and <out_stem>.png."""
    raise NotImplementedError("stream A")


def write_table(rows: list[dict], out_stem: str | Path) -> None:
    """Write <out_stem>.csv and <out_stem>.md with fixed rounding (byte-identical on re-run)."""
    raise NotImplementedError("stream A")
