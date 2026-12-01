"""Training loop with one gain rule for LR halving, early stop and checkpoint (plan step 9, D13)."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import random
import resource
import socket
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from .config import config_hash, load_config
from .evaluate import write_done_marker
from .data.dataset import IsicDataset, processed_dir, worker_init_fn
from .data.transforms import build_train_transform
from .models.losses import DiceBCELoss, build_optimizer
from .models.mc_dropout import build_model
from .models.unet import encoder_weights_file
from .runstatus import write_status

REPO = Path(__file__).resolve().parents[2]
LOG_FIELDS = ["epoch", "train_loss", "val_dice", "gain", "lr", "epoch_seconds", "mps_driver_mb"]


class GainSchedule:
    """One gain rule (D13): gain if val_dice > best + threshold (absolute).

    Drives ReduceLROnPlateau (halves the LR at the end of the (patience+1)-th
    consecutive epoch without a gain) and early stop (stop at the end of the
    `stop_patience`-th consecutive epoch without a gain; a halving does not
    reset this count).
    """

    def __init__(self, optimizer: torch.optim.Optimizer, train_cfg: dict[str, Any]):
        imp = train_cfg["improvement"]
        if imp["mode"] != "abs":
            raise ValueError("only the absolute improvement mode is supported")
        self.threshold = float(imp["threshold"])
        self.stop_patience = int(train_cfg["early_stop_patience"])
        pl = train_cfg["lr_plateau"]
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=pl["factor"], patience=pl["patience"],
            threshold=self.threshold, threshold_mode="abs", cooldown=0)
        self.best = -float("inf")
        self.no_gain = 0

    def update(self, val_dice: float) -> tuple[bool, bool]:
        """Record one epoch. Return (gain, stop)."""
        gain = val_dice > self.best + self.threshold
        if gain:
            self.best = val_dice
            self.no_gain = 0
        else:
            self.no_gain += 1
        self.scheduler.step(val_dice)
        return gain, self.no_gain >= self.stop_patience


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def git_sha() -> str | None:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def chip_name() -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True).stdout.strip() or None
    except OSError:
        return None


def results_root(arg: str | Path | None = None) -> Path:
    """`--results-root`, else the env var RESULTS_ROOT, else <repo>/results."""
    r = arg or os.environ.get("RESULTS_ROOT")
    return Path(r) if r else REPO / "results"


def output_dir(cfg: dict[str, Any], root: str | Path | None = None) -> Path:
    """`cfg["output_dir"]` with a leading `results/` moved under the results root."""
    p = Path(cfg["output_dir"])
    if not p.is_absolute() and p.parts and p.parts[0] == "results":
        return results_root(root).joinpath(*p.parts[1:])
    return resolve(p)


class RunStatus:
    """`status.json` of one run: running -> done | failed. Pass `with RunStatus(dir, command) as st:`
    and call `st.update(progress)` at least once per epoch or stage. An exception sets state failed
    with the error text and exit code, and is raised again. `exit_code` defaults to 1."""

    def __init__(self, run_dir: str | Path, command: list[str] | str, exit_code_on_error: int = 1):
        self.run_dir = Path(run_dir)
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.fields: dict[str, Any] = {
            "command": command if isinstance(command, str) else " ".join(command),
            "git_sha": git_sha(), "host": socket.gethostname(), "pid": os.getpid(), "start_time": now,
            "state": "running", "exit_code": None, "last_update": now, "progress": None, "error": None}
        self.exit_code_on_error = exit_code_on_error

    def _write(self, **kw: Any) -> None:
        self.fields.update(kw, last_update=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        write_status(self.run_dir, **self.fields)

    def update(self, progress: Any) -> None:
        self._write(progress=progress)

    def __enter__(self) -> "RunStatus":
        self._write()
        return self

    def __exit__(self, et, ev, tb) -> bool:
        if et is None:
            self._write(state="done", exit_code=0)
        else:
            code = getattr(ev, "exit_code", None)
            self._write(state="failed", exit_code=code if isinstance(code, int) else self.exit_code_on_error,
                        error=f"{et.__name__}: {ev}")
        return False


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def mps_mb(device: torch.device) -> float | None:
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return None


@torch.no_grad()
def validate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Mean per-image Dice at p > 0.5; empty/empty = 1."""
    model.eval()
    dices = []
    for x, y, _ in loader:
        pred = model(x.to(device)) > 0
        g = y.to(device) > 0.5
        inter = (pred & g).sum(dim=(1, 2, 3)).float()
        s = (pred.sum(dim=(1, 2, 3)) + g.sum(dim=(1, 2, 3))).float()
        d = torch.where(s == 0, torch.ones_like(s), 2 * inter / s.clamp(min=1))
        dices.append(d.cpu())
    return float(torch.cat(dices).mean())


def train(cfg: dict[str, Any], seed: int, out: Path, max_epochs: int | None = None,
          limit_train: int | None = None, limit_val: int | None = None,
          device_name: str | None = None, num_workers: int = 4,
          encoder_weights: str | None = "config", dropout_p: float | None = None,
          lr: float | None = None, status: "RunStatus | None" = None) -> dict[str, Any]:
    t_start = time.time()
    cfg = copy.deepcopy(cfg)
    if dropout_p is not None:
        cfg["model"]["dropout_p"] = dropout_p
    if lr is not None:
        cfg["train"]["lr"] = lr
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    device = torch.device(device_name or cfg["train"].get("device", "mps"))
    tc = cfg["train"]
    max_epochs = max_epochs or int(tc["max_epochs"])

    split = resolve(cfg["data"]["split_file"])
    pdir = processed_dir(cfg["data"]["root"])
    train_ds = IsicDataset(split, "train", pdir, build_train_transform(cfg["data"]["augment"], seed))
    val_ds = IsicDataset(split, "val", pdir, None)
    train_set = Subset(train_ds, range(limit_train)) if limit_train else train_ds
    val_set = Subset(val_ds, range(limit_val)) if limit_val else val_ds

    def loader(ds, shuffle: bool, workers: int, gen_seed: int) -> DataLoader:
        return DataLoader(ds, batch_size=tc["batch_size"], shuffle=shuffle, num_workers=workers,
                          persistent_workers=workers > 0, worker_init_fn=worker_init_fn,
                          generator=torch.Generator().manual_seed(gen_seed))

    train_loader = loader(train_set, True, num_workers, seed)
    val_loader = loader(val_set, False, min(num_workers, 2), seed)

    model = build_model(cfg, encoder_weights).to(device)
    w_name = cfg["model"].get("encoder_weights") if encoder_weights == "config" else encoder_weights
    w_path = encoder_weights_file(cfg["model"]["encoder"], w_name) if w_name else None
    loss_fn = DiceBCELoss(tc["loss"]["dice"], tc["loss"]["bce"])
    opt = build_optimizer(model.parameters(), cfg)
    sched = GainSchedule(opt, tc)

    chash = config_hash(cfg)
    sha = git_sha()
    with (out / "config_resolved.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=True)
    log_f = (out / "train_log.csv").open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_f, fieldnames=LOG_FIELDS)
    writer.writeheader()
    log_f.flush()

    best_epoch, best_dice, stop_reason, peak_mb = None, None, "epoch_cap", 0.0
    lr_halvings: list[int] = []
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        model.train()
        total, count = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * x.shape[0]
            count += x.shape[0]
        train_loss = total / count
        mb = mps_mb(device)
        val_dice = validate(model, val_loader, device)
        gain, stop = sched.update(val_dice)
        if opt.param_groups[0]["lr"] < lr:
            lr_halvings.append(epoch)
        if gain:
            best_epoch, best_dice = epoch, val_dice
            ckpt = {"state_dict": model.state_dict(), "epoch": epoch, "val_dice": val_dice,
                    "config_hash": chash, "git_sha": sha, "seed": seed,
                    "dropout_p": cfg["model"].get("dropout_p")}
            torch.save(ckpt, out / "best.pt.tmp")
            (out / "best.pt.tmp").replace(out / "best.pt")
        mb2 = mps_mb(device)
        mb = max(x for x in (mb, mb2, 0.0) if x is not None) if device.type == "mps" else None
        peak_mb = max(peak_mb, mb or 0.0)
        secs = time.time() - t0
        writer.writerow({"epoch": epoch, "train_loss": f"{train_loss:.6f}", "val_dice": f"{val_dice:.6f}",
                         "gain": int(gain), "lr": f"{lr:.3e}", "epoch_seconds": f"{secs:.2f}",
                         "mps_driver_mb": "" if mb is None else f"{mb:.0f}"})
        log_f.flush()
        print(f"epoch {epoch:3d} loss {train_loss:.4f} val_dice {val_dice:.4f} gain {int(gain)} "
              f"lr {lr:.2e} {secs:.1f}s mps_mb {mb if mb is None else round(mb)}", flush=True)
        if status is not None:
            status.update({"epoch": epoch, "of": max_epochs, "val_dice": val_dice, "best_val_dice": best_dice})
        if stop:
            stop_reason = "early_stop"
            break
    log_f.close()
    if stop_reason == "epoch_cap":
        print("WARNING: the run reached the epoch cap. Log it and extend the run (design S2).", flush=True)

    ckpt_path = out / "best.pt"
    run = {
        "seed": seed, "dropout_p": cfg["model"].get("dropout_p"), "lr": cfg["train"]["lr"],
        "git_sha": sha, "config_hash": chash,
        "torch": torch.__version__, "smp": version("segmentation-models-pytorch"),
        "albumentations": version("albumentations"),
        "macos": platform.mac_ver()[0] or None, "chip": chip_name(), "device": device.type,
        "n_train": len(train_set), "n_val": len(val_set),
        "epochs_run": epoch, "best_epoch": best_epoch, "best_val_dice": best_dice,
        "lr_halving_epochs": lr_halvings, "stop_reason": stop_reason,
        "total_wall_seconds": round(time.time() - t_start, 2),
        "peak_mps_driver_mb": round(peak_mb) if device.type == "mps" else None,
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
                             if sys.platform == "darwin"
                             else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path) if ckpt_path.exists() else None,
        "encoder_weights_path": str(w_path) if w_path else None,
        "encoder_weights_sha256": sha256_file(w_path) if w_path else None,
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    return run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train the experiment 01 U-Net (plan step 9).")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", default=None, help="default: <output_dir>/seed<N>")
    p.add_argument("--results-root", default=None, help="default: env RESULTS_ROOT, else <repo>/results")
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--limit-train", type=int, default=None)
    p.add_argument("--limit-val", type=int, default=None)
    p.add_argument("--device", choices=["mps", "cpu"], default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--dropout-p", type=float, default=None, help="MC dropout rate; default: config")
    p.add_argument("--lr", type=float, default=None, help="learning rate; default: config")
    p.add_argument("--no-pretrained", action="store_true", help="encoder_weights=None (tests only)")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    out = resolve(a.out) if a.out else output_dir(cfg, a.results_root) / f"seed{a.seed}"
    if (out / "run.json").exists():
        print(f"ERROR: {out / 'run.json'} exists; a finished run is never overwritten.", file=sys.stderr)
        return 2
    with RunStatus(out, [sys.executable, *sys.argv] if argv is None else ["train", *argv]) as st:
        train(cfg, a.seed, out, a.max_epochs, a.limit_train, a.limit_val, a.device, a.num_workers,
              None if a.no_pretrained else "config", a.dropout_p, a.lr, st)
        write_done_marker(out, "train", {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_sha": git_sha(),
                                         "inputs_sha256": {}})
    return 0
