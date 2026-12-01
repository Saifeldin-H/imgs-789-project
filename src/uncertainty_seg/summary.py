"""Results summary for the presentation (plan part 3 item 9). The runner's `summary` stage calls it.

Reads only each experiment's `test/headline.json`, its figure PNGs, `03-.../ensemble_size.json` and the runner
records under `_runner/`. Writes:
- `<results root>/summary/summary.json`: {git_sha, created_utc, results_root, cuts, ensemble_size, timings,
  experiments: {"01": {hypothesis, decision, metrics, cuts, figures, headline}, ..., "06": ...}}
- `<results root>/summary/figures/*.png`: a copy of every experiment figure PNG, plus `00-headlines.png`
  (one row per experiment: hypothesis and decision).
A missing or unreadable headline gives decision "not run" with the failed or skipped stage id. Exits 0.

Usage: uv run --frozen python -m uncertainty_seg.summary [--results-root DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runstatus import write_status

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_ROOT = Path("/Users/saif/datasets/imgs-789-results")

# Experiment key -> (dir under the results root with test/headline.json, figures dir, hypothesis)
EXPERIMENTS: dict[str, tuple[str, str, str]] = {
    "01": ("01-baseline-confidence/seed1", "01-baseline-confidence/seed1/figures", "H01"),
    "02": ("02-mc-dropout-vs-baseline", "02-mc-dropout-vs-baseline/figures", "H02"),
    "03": ("03-ensemble-vs-mc-dropout", "03-ensemble-vs-mc-dropout/figures", "H03"),
    "04": ("04-temperature-scaling", "04-temperature-scaling/figures", "H04"),
    "05": ("05-inference-cost", "05-inference-cost/figures", "H05"),
    "06": ("06-corruption-robustness", "06-corruption-robustness/figures", "H06"),
}
NOT_RUN = "not run"


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def runner_timings(root: Path) -> dict[str, float]:
    """Minutes of the last successful end event of each stage in `_runner/state.jsonl`."""
    out: dict[str, float] = {}
    try:
        lines = (root / "_runner" / "state.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("event") == "end" and e.get("exit_code") == 0 and e.get("minutes") is not None:
            out[e["id"]] = float(e["minutes"])
    return out


def _stage_problem(key: str, runner_status: dict | None) -> tuple[str | None, str | None]:
    """The first failed, else skipped, stage of experiment `key` in the runner status, with its reason."""
    if not runner_status:
        return None, None
    for group in ("failed", "skipped"):
        for d in runner_status.get(group) or []:
            if str(d.get("id", "")).startswith(f"{key}-"):
                return d["id"], f"{group}: {d.get('reason', '')}"
    return None, None


def _copy_figures(src_dir: Path, key: str, dest: Path) -> list[str]:
    out = []
    if not src_dir.is_dir():
        return out
    for png in sorted(src_dir.rglob("*.png")):
        name = png.name if png.name.startswith(f"{key}-") else f"{key}-{png.name}"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png, dest / name)
        out.append(f"figures/{name}")
    return out


def experiment_entry(root: Path, key: str, runner_status: dict | None, fig_dest: Path) -> dict:
    run_dir, fig_dir, hyp = EXPERIMENTS[key]
    head_path = root / run_dir / "test" / "headline.json"
    head = _read_json(head_path)
    figures = _copy_figures(root / fig_dir, key, fig_dest)
    if not isinstance(head, dict) or not head.get("decision"):
        stage, reason = _stage_problem(key, runner_status)
        why = reason or ("headline.json unreadable" if head_path.exists() else "headline.json missing")
        return {"hypothesis": hyp, "decision": NOT_RUN, "failed_stage": stage, "reason": why, "metrics": {},
                "cuts": [], "figures": figures, "headline": None}
    return {"hypothesis": head.get("hypothesis", hyp), "decision": head["decision"],
            "metrics": head.get("metrics") or {}, "cuts": list(head.get("cuts") or []), "figures": figures,
            "headline": str(head_path.relative_to(root))}


def headlines_figure(experiments: dict[str, dict], out_png: Path) -> bool:
    """One table figure: experiment, hypothesis, decision (wrapped). Returns False if matplotlib fails."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001 - the summary must not fail on a figure
        return False
    rows = [[k, e["hypothesis"], textwrap.fill(str(e["decision"]), 90)] for k, e in sorted(experiments.items())]
    fig, ax = plt.subplots(figsize=(13, 0.9 + 0.9 * len(rows)))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["Exp.", "Hypothesis", "Decision"], colWidths=[0.06, 0.1, 0.84],
                     loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r, _), cell in table.get_celld().items():
        cell.set_height(0.8 / (len(rows) + 1))
        if r == 0:
            cell.set_text_props(weight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def build_summary(root: Path) -> dict:
    root = Path(root)
    out_dir = root / "summary"
    fig_dest = out_dir / "figures"
    runner_status = _read_json(root / "_runner" / "status.json")
    experiments = {k: experiment_entry(root, k, runner_status, fig_dest) for k in EXPERIMENTS}
    size = _read_json(root / "03-ensemble-vs-mc-dropout" / "ensemble_size.json")
    figs = []
    if headlines_figure(experiments, fig_dest / "00-headlines.png"):
        figs.append("figures/00-headlines.png")
    return {
        "git_sha": _git_sha(), "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results_root": str(root),
        "cuts": [f"{k}: {c}" for k, e in sorted(experiments.items()) for c in e["cuts"]],
        "ensemble_size": size.get("M") if isinstance(size, dict) else None,
        "timings": runner_timings(root),
        "runner": {k: (runner_status or {}).get(k) for k in ("state", "failed", "skipped")},
        "figures": figs,
        "experiments": experiments,
    }


def write_summary(root: Path) -> Path:
    s = build_summary(Path(root))
    path = Path(root) / "summary" / "summary.json"
    _write_json(path, s)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write summary/summary.json and summary/figures/*.png")
    ap.add_argument("--results-root", default=None,
                    help=f"default: env RESULTS_ROOT, else {DEFAULT_RESULTS_ROOT}")
    a = ap.parse_args(argv)
    root = Path(a.results_root or os.environ.get("RESULTS_ROOT") or DEFAULT_RESULTS_ROOT)
    sdir = root / "summary"
    write_status(sdir, state="running", stage="summary", exit_code=None, error=None)
    try:
        path = write_summary(root)
    except Exception as e:  # noqa: BLE001 - the summary always exits 0; the error goes to status.json
        write_status(sdir, state="failed", exit_code=0, error=f"{type(e).__name__}: {e}")
        print(f"WARNING: summary failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 0
    s = json.loads(path.read_text(encoding="utf-8"))
    for k, e in sorted(s["experiments"].items()):
        print(f"{k} {e['hypothesis']}: {e['decision']}")
    print(f"wrote {path}")
    write_status(sdir, state="done", exit_code=0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
