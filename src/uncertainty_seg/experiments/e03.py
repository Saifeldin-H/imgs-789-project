"""Experiment 03: deep ensemble against MC dropout (stream C).

Also holds the helpers that e04 and e05 share (layout, data, statistics, CLI).
Stages: val, test, figures. The test stage opens the test set only through `TestGuard`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import evaluate as ev
from ..config import load_config
from ..data.dataset import IsicDataset, processed_dir
from ..evaluation.bootstrap import paired_bootstrap
from ..evaluation.selective import aurc as aurc_fn
from ..guard import TestGuard, TestSetLocked, open_split
from .. import predictors
from ..predictors import load_prediction, save_prediction
from ..runstatus import write_status
from ..predictors.base import Prediction
from ..predictors.ensemble import combine
from ..train import REPO, git_sha, resolve

# Candidate order is the tie order of the plan: a (mean), b (fg), d (p95), c (band).
ENTROPY_COLS = ["score_mean", "score_fg", "score_p95", "score_band"]
VARIANCE_COLS = ["var_mean", "var_fg", "var_p95", "var_band"]
DIR01, DIR02, DIR03 = "01-baseline-confidence", "02-mc-dropout-vs-baseline", "03-ensemble-vs-mc-dropout"
DIR04, DIR05 = "04-temperature-scaling", "05-inference-cost"


# ---------------------------------------------------------------- layout and small helpers

def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_jsonable) + "\n", encoding="utf-8")


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def member_dir(root: Path, k: int) -> Path:
    """Ensemble member k: seed 1 is the experiment 01 model, seeds 2.. belong to experiment 03."""
    return root / DIR01 / "seed1" if k == 1 else root / DIR03 / f"seed{k}"


def ensemble_size(root: Path) -> int:
    return int(read_json(root / DIR03 / "ensemble_size.json")["M"])


def mc_info(root: Path) -> tuple[float, int, Path]:
    """Chosen rate p and passes T from 02 `selection.json`; the dir `p<p>`."""
    sel = read_json(root / DIR02 / "selection.json")
    p, T = sel["p"], int(sel["T"])
    return p, T, root / DIR02 / f"p{p}"


def mc_headline_dir(root: Path) -> Path:
    """Run dir of the chosen seed-1 MC model: key `headline_dir` of 02 `selection.json`
    (relative to the 02 root); `p<p>/seed1` if the key is absent."""
    sel = read_json(root / DIR02 / "selection.json")
    return root / DIR02 / sel.get("headline_dir", f"p{sel['p']}/seed1")


def choose_score(rows: list[dict], candidates: list[str]) -> dict:
    """Lowest val AURC among `candidates`; a tie goes to the earlier candidate (order a, b, d, c).

    Own code, because the return keys of `evaluate.select_score` are not in the A0 contract."""
    aurcs = {c: aurc_rows(rows, c) for c in candidates}
    best = min(candidates, key=lambda c: (aurcs[c], candidates.index(c)))
    return {"chosen": best, "aurc": aurcs}


def select_families(rows: list[dict]) -> dict:
    """Entropy family, variance family (if the rows hold variance scores) and the overall best."""
    out = {"entropy": choose_score(rows, ENTROPY_COLS)}
    cands = list(ENTROPY_COLS)
    if VARIANCE_COLS[0] in rows[0]:
        out["variance"] = choose_score(rows, VARIANCE_COLS)
        cands += VARIANCE_COLS
    out["overall"] = choose_score(rows, cands)
    return out


def precheck(frozen: list[Path]) -> None:
    """Raise TestSetLocked if a frozen file is missing. Run it first in a test stage, before any read,
    so that a stage that cannot start leaves no lock behind. The guard checks again in `acquire`."""
    missing = [str(p) for p in frozen if not p.is_file()]
    if missing:
        raise TestSetLocked(f"frozen file missing: {', '.join(missing)}")


def done_marker(exp_dir: Path, stage: str, inputs: list[Path]) -> None:
    """Last action of a stage: <exp_dir>/<stage>.done.json with time, git SHA and input hashes."""
    hashes = {str(p): sha256_file(p) for p in inputs if p.is_file()}
    ev.write_done_marker(exp_dir, stage, {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                          "git_sha": git_sha(), "inputs_sha256": hashes})


def write_headline(exp_dir: Path, hypothesis: str, decision: str, metrics: dict, cuts: list[str]) -> None:
    write_json(exp_dir / "test" / "headline.json",
               {"hypothesis": hypothesis, "decision": decision, "metrics": metrics, "cuts": cuts})


def metric(value: float, lo: float | None = None, hi: float | None = None) -> dict:
    return {"value": float(value), "ci_low": None if lo is None else float(lo),
            "ci_high": None if hi is None else float(hi)}


# ---------------------------------------------------------------- data

class Data:
    """One split of ISIC: dataset, loader and reference masks (N, H, W) uint8."""

    def __init__(self, ds: IsicDataset, batch_size: int = 16):
        self.ds = ds
        self.ids = list(ds.ids)
        self.loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        self._refs: np.ndarray | None = None

    @property
    def refs(self) -> np.ndarray:
        if self._refs is None:
            self._refs = np.stack([self.ds.load(i)[1] for i in range(len(self.ds))])
        return self._refs


def val_data(cfg: dict) -> Data:
    d = cfg["data"]
    return Data(IsicDataset(resolve(d["split_file"]), "val", processed_dir(resolve(d["root"]))))


def test_data(cfg: dict, guard: TestGuard) -> Data:
    d = cfg["data"]
    return Data(open_split(resolve(d["split_file"]), "test", processed_dir(resolve(d["root"])), guard=guard))


def member_pred(root: Path, k: int, split: str, data: Data, cfg: dict, device: torch.device) -> Prediction:
    """Logits of member k on `split`: read the saved file, or run the member and save logits and rows."""
    d = member_dir(root, k)
    if (d / split / f"logits_{split}.npy").exists():
        p = load_prediction(d / split, split)
        if p.ids != data.ids:
            raise ValueError(f"saved ids of member {k} differ from the {split} split")
    else:
        p = predictors.get_predictor("deterministic", ckpt=d / "best.pt", cfg=cfg).predict(data.loader, device)
        if p.ids != data.ids:
            raise ValueError(f"predicted ids of member {k} differ from the {split} split")
        save_prediction(p, d / split, split)
    rows_path = d / split / f"per_image_{split}.csv"
    if not rows_path.exists():
        ev.write_rows(ev.per_image_rows(p, data.refs), rows_path)
    return p


# ---------------------------------------------------------------- statistics

def _sorted(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: r["image_id"])


def aurc_rows(rows: list[dict], score_col: str) -> float:
    r = _sorted(rows)
    return aurc_fn([x[score_col] for x in r], [x["loss"] for x in r], [x["image_id"] for x in r])


def mean_col(rows: list[dict], col: str) -> float:
    return float(np.mean([r[col] for r in rows]))


def paired_diff(rows_a: list[dict], rows_b: list[dict], kind: str, col_a: str, col_b: str | None = None,
                seed: int = 42, B: int = 10000) -> dict:
    """Paired bootstrap of stat(a) - stat(b), resampling images. `kind` is "mean" (of a column) or
    "aurc" (col = score column; the loss column is `loss`). Return {value, ci_low, ci_high}."""
    a, b = _sorted(rows_a), _sorted(rows_b)
    ids = [r["image_id"] for r in a]
    if ids != [r["image_id"] for r in b]:
        raise ValueError("rows of the two methods do not hold the same images")
    col_b = col_b or col_a
    va = {c: np.array([r[c] for r in a], dtype=np.float64) for c in {col_a, "loss"}}
    vb = {c: np.array([r[c] for r in b], dtype=np.float64) for c in {col_b, "loss"}}
    id_arr = np.array(ids)
    if kind == "mean":
        def stat(i: np.ndarray) -> float:
            return float(va[col_a][i].mean() - vb[col_b][i].mean())
    elif kind == "aurc":
        def stat(i: np.ndarray) -> float:
            return (aurc_fn(va[col_a][i], va["loss"][i], id_arr[i])
                    - aurc_fn(vb[col_b][i], vb["loss"][i], id_arr[i]))
    else:
        raise ValueError(kind)
    r = paired_bootstrap(stat, len(ids), B, seed)
    return metric(r["point"], r["lo"], r["hi"])


# ---------------------------------------------------------------- CLI plumbing

class Ctx:
    def __init__(self, args: argparse.Namespace, default_cfg: str):
        """Cheap part only (no config read), so that a failure in `setup` can still write status.json."""
        self.args = args
        self.default_cfg = default_cfg
        root = args.results_root or os.environ.get("RESULTS_ROOT")
        self.root = Path(root) if root else REPO / "results"
        self.run_dir: Path | None = None

    def setup(self) -> None:
        a = self.args
        self.cfg = load_config(resolve(a.config or self.default_cfg))
        train = self.cfg.get("train")
        dev = a.device or (train.get("device") if isinstance(train, dict) else None) or "mps"
        self.device = torch.device(dev)
        self.fig_dir = Path(a.fig_dir) if a.fig_dir else REPO / "analysis" / "figures"
        self.seed = int(self.cfg["statistics"]["bootstrap_seed"])
        self.B = int(a.resamples or self.cfg["statistics"]["bootstrap_resamples"])

    def begin(self, run_dir: Path, stage: str, argv: list[str]) -> None:
        """Write status.json with state running (plan 5.2); `step` updates it once per step."""
        self.run_dir = run_dir
        write_status(run_dir, state="running", exit_code=None, error=None, stage=stage, last_step="start",
                     command=" ".join(["python", *argv]), git_sha=git_sha(), host=socket.gethostname(),
                     pid=os.getpid(), start_time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def step(self, what: str, **extra: Any) -> None:
        if self.run_dir is not None:
            write_status(self.run_dir, last_step=what, **extra)


def run_cli(prog: str, default_cfg: str, exp: str, stages: dict[str, Callable[[Ctx], None]],
            argv: list[str] | None = None, extra: Callable | None = None) -> int:
    p = argparse.ArgumentParser(prog=prog)
    p.add_argument("--stage", required=True, choices=sorted(stages))
    p.add_argument("--config", default=None)
    p.add_argument("--results-root", default=None, help="default: env RESULTS_ROOT, else <repo>/results")
    p.add_argument("--fig-dir", default=None, help="default: <repo>/analysis/figures")
    p.add_argument("--device", choices=["mps", "cpu"], default=None)
    p.add_argument("--resamples", type=int, default=None, help="bootstrap resamples (tests only)")
    p.add_argument("--rerun-reason", default=None, help="needed to use the test set a second time")
    if extra:
        extra(p)
    a = p.parse_args(argv)
    ctx = Ctx(a, default_cfg)
    (ctx.root / exp / f"{a.stage}.done.json").unlink(missing_ok=True)  # no stale marker from an earlier run
    ctx.begin(ctx.root / exp / a.stage, a.stage, [prog, *(argv if argv is not None else sys.argv[1:])])
    try:
        ctx.setup()
        stages[a.stage](ctx)
    except TestSetLocked as e:
        print(f"ERROR: test set locked: {e}", file=sys.stderr)
        ctx.step("locked", state="failed", exit_code=2, error=str(e))
        return 2
    except Exception as e:  # noqa: BLE001 - the status file must record every failure
        traceback.print_exc()
        ctx.step("failed", state="failed", exit_code=1, error=f"{type(e).__name__}: {e}")
        return 1
    ctx.step("done", state="done", exit_code=0)
    return 0


def load_analysis(name: str):
    """Import analysis/<name>.py (module names start with a digit, so use importlib)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    return importlib.import_module(f"analysis.{name}")


# ---------------------------------------------------------------- stage val

def ensemble_sizes(M: int) -> list[int]:
    return [M, 3] if M > 3 else [M]


def stage_val(ctx: Ctx) -> None:
    root, cfg = ctx.root, ctx.cfg
    M = ensemble_size(root)
    out = root / DIR03
    data = val_data(cfg)
    members = {}
    for k in range(1, M + 1):
        ctx.step(f"val member {k} of {M}")
        members[k] = member_pred(root, k, "val", data, cfg, ctx.device)
    selections: dict[str, dict] = {}
    for m in ensemble_sizes(M):
        ctx.step(f"val ensemble M = {m}")
        pred = combine([members[k] for k in range(1, m + 1)])
        d = out / f"ensemble_m{m}"
        save_prediction(pred, d / "val", "val")
        rows = ev.per_image_rows(pred, data.refs)
        ev.write_rows(rows, d / "val" / "per_image_val.csv")
        selections[f"ensemble_m{m}"] = select_families(rows)
    write_json(out / "val" / "score_selection.json",
               {"M": M, "primary": f"ensemble_m{M}", **selections[f"ensemble_m{M}"], "ensembles": selections})
    done_marker(out, "val", [out / "ensemble_size.json"] + [member_dir(root, k) / "run.json" for k in members])


# ---------------------------------------------------------------- stage test

def method_table(root: Path, M: int) -> dict[str, tuple[list[dict], dict]]:
    """Per method: (test rows, score selection). Read from saved files; the ensemble rows are
    empty here. The frozen scores of 01 and 02 are chosen again on their val rows with the same rule."""
    mc_head = mc_headline_dir(root)
    sel03 = read_json(root / DIR03 / "val" / "score_selection.json")["ensembles"]

    def load(d: Path, sel: dict | None = None) -> tuple[list[dict], dict]:
        return (ev.read_rows(d / "test" / "per_image_test.csv"),
                sel or select_families(ev.read_rows(d / "val" / "per_image_val.csv")))

    out = {"baseline": load(root / DIR01 / "seed1"), "mc_dropout": load(mc_head)}
    for m in ensemble_sizes(M):  # test rows of the ensembles are made by the test stage, after the guard
        out[f"ensemble_m{m}"] = ([], sel03[f"ensemble_m{m}"])
    return out


def stage_test(ctx: Ctx) -> None:
    root, cfg = ctx.root, ctx.cfg
    out = root / DIR03
    frozen = [out / "val" / "score_selection.json", out / "ensemble_size.json"]
    precheck(frozen)
    M = ensemble_size(root)
    tab = method_table(root, M)  # reads val files and saved test rows of 01 and 02: no test image
    p, _, mc_dir = mc_info(root)
    mc_seeds = {k: ev.read_rows(mc_dir / f"seed{k}" / "test" / "per_image_test.csv")
                for k in (2, 3) if (mc_dir / f"seed{k}" / "test" / "per_image_test.csv").exists()}
    guard = TestGuard(frozen, out / "test" / "test_lock.json")
    guard.acquire(ctx.args.rerun_reason, {"stage": "03-test", "git_sha": git_sha()})
    data = test_data(cfg, guard)
    members = {}
    for k in range(1, M + 1):
        ctx.step(f"test member {k} of {M}")
        members[k] = member_pred(root, k, "test", data, cfg, ctx.device)
    ctx.step("test statistics")
    rows_ens: dict[str, list[dict]] = {}
    for m in ensemble_sizes(M):
        pred = combine([members[k] for k in range(1, m + 1)])
        d = out / f"ensemble_m{m}"
        save_prediction(pred, d / "test", "test")
        rows_ens[f"ensemble_m{m}"] = ev.per_image_rows(pred, data.refs)
        ev.write_rows(rows_ens[f"ensemble_m{m}"], d / "test" / "per_image_test.csv")
    tab = {k: (rows_ens.get(k, v[0]), v[1]) for k, v in tab.items()}  # ensemble rows now exist

    name = f"ensemble_m{M}"
    (er, esel), (mr, msel) = tab[name], tab["mc_dropout"]
    ecol, mcol = esel["overall"]["chosen"], msel["overall"]["chosen"]
    s, B = ctx.seed, ctx.B
    metrics = {
        "dice_delta": paired_diff(er, mr, "mean", "dice", seed=s, B=B),
        "nll_delta": paired_diff(er, mr, "mean", "nll", seed=s, B=B),
        "aurc_delta": paired_diff(er, mr, "aurc", ecol, mcol, seed=s, B=B),
        "aurc_entropy_delta": paired_diff(er, mr, "aurc", esel["entropy"]["chosen"], msel["entropy"]["chosen"],
                                          seed=s, B=B),
    }
    for k, rows in mc_seeds.items():  # context: the other MC dropout seeds, same selected score
        metrics[f"dice_delta_vs_mc_seed{k}"] = paired_diff(er, rows, "mean", "dice", seed=s, B=B)
        metrics[f"nll_delta_vs_mc_seed{k}"] = paired_diff(er, rows, "mean", "nll", seed=s, B=B)
        metrics[f"aurc_delta_vs_mc_seed{k}"] = paired_diff(er, rows, "aurc", ecol, mcol, seed=s, B=B)
    table = {n: {"dice": mean_col(r, "dice"), "nll": mean_col(r, "nll"), "score": sel["overall"]["chosen"],
                 "aurc": aurc_rows(r, sel["overall"]["chosen"]),
                 "aurc_entropy": aurc_rows(r, sel["entropy"]["chosen"])} for n, (r, sel) in tab.items()}
    refuted = []
    if not metrics["dice_delta"]["ci_low"] > 0:
        refuted.append("Dice")
    if not metrics["nll_delta"]["ci_high"] < 0:
        refuted.append("NLL")
    if not metrics["aurc_delta"]["ci_high"] < 0:
        refuted.append("AURC")
    decision = ("supported: ensemble beats MC dropout on Dice, NLL and AURC" if not refuted
                else "refuted on " + ", ".join(refuted))
    size = read_json(out / "ensemble_size.json")
    cuts = [f"M = {M}: {size.get('reason', 'see ensemble_size.json')}"] if M != 5 else []
    for n, t in table.items():
        metrics[f"{n}_dice"] = metric(t["dice"])
        metrics[f"{n}_aurc"] = metric(t["aurc"])
    # data for the risk-coverage figure: per method the loss and the selected score of each image
    ids = sorted(r["image_id"] for r in er)
    rc: list[dict] = [{"image_id": i} for i in ids]
    for n, (r, sel) in tab.items():
        by = {x["image_id"]: x for x in r}
        for row in rc:
            row[f"loss_{n}"] = by[row["image_id"]]["loss"]
            row[f"score_{n}"] = by[row["image_id"]][sel["overall"]["chosen"]]
    ev.write_rows(rc, out / "test" / "rc_data.csv")
    write_json(out / "test" / "summary_test.json", {"M": M, "table": table, "decision": decision})
    write_headline(out, "H03", decision, metrics, cuts)
    done_marker(out, "test", frozen)


def stage_figures(ctx: Ctx) -> None:
    out = ctx.root / DIR03
    load_analysis("03_ensemble").main(["--results-root", str(ctx.root), "--fig-dir", str(ctx.fig_dir)])
    done_marker(out, "figures", [])


def main(argv: list[str] | None = None) -> int:
    return run_cli("exp03", "configs/03-ensemble-vs-mc-dropout.yaml", DIR03,
                   {"val": stage_val, "test": stage_test, "figures": stage_figures}, argv)
