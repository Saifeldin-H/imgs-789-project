"""Overnight runner: every training and evaluation stage of experiments 01-06, in sequence (plan part 3, 5.1, 5.2).

Start for the night (detached, under `caffeinate -i`, survives the end of the shell or chat):
    RESULTS_ROOT=<results root> ISIC_DATA_ROOT=<data root> \
        uv run --frozen python scripts/run_all.py --detach --allow-test --deadline 08:00 --backup-dir <backup dir>

Rules:
- Each stage runs as its own child process in its own session (`start_new_session=True`, stdin closed). stdout and
  stderr go to `_runner/logs/<NN>_<id>.log`; the same file is hard-linked as `run.log` in the stage's run dir.
- Resume: a stage whose marker exists is done (`run.json` with `stop_reason` for training, `<stage>.done.json` for
  the other stages). A training dir without `run.json` is renamed to `<dir>.partial-<UTC>` before a new attempt.
- A training stage gets one retry. A test stage never retries and never gets `--rerun-reason`; it runs only with
  `--allow-test` and only after its experiment's val marker exists. A failed stage skips every stage that needs it.
- Stale rule: a stage status.json in state `running` whose process is gone counts as a failed attempt; a test stage
  with such a status, or with a test lock but no done marker, is failed and never started again.
- `_runner/status.json` (current stage, finished, failed, skipped, measured minutes, projected end) and
  `_runner/state.jsonl` (one line per stage start and end) change at every stage start and end.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from .runstatus import is_stale, read_status

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_ROOT = REPO / "results"                        # the night run sets RESULTS_ROOT outside the repo
DEFAULT_BACKUP_DIR = Path.home() / "imgs-789-results-backup"    # else env RESULTS_BACKUP_DIR or --backup-dir
STALE_MINUTES = 10.0
TRAIN_RETRIES = 1                 # a training stage runs at most 1 + TRAIN_RETRIES times
DEFAULT_TRAIN_MIN = 20.0          # before any run.json exists; 01 seed 1 measured 18.3 min (46 epochs x 23 s)
MIN_FREE_GB = 20.0
HEARTBEAT_SECONDS = 60.0

E01, E02, E03 = "01-baseline-confidence", "02-mc-dropout-vs-baseline", "03-ensemble-vs-mc-dropout"
E04, E05, E06 = "04-temperature-scaling", "05-inference-cost", "06-corruption-robustness"
CONFIGS = {"01": f"{E01}.yaml", "02": f"{E02}.yaml", "03": f"{E03}.yaml", "04": f"{E04}.yaml",
           "05": f"{E05}.yaml", "06": f"{E06}.yaml"}
RATES = (0.1, 0.3, 0.5)           # plan 5.1: 02 rate sweep at seed 1
MC_EXTRA_SEEDS = (2, 3)           # plan 5.1: 02 seeds 2 and 3 at the chosen rate
ENSEMBLE_M = 5                    # plan 5.1: owner decision M = 5
ENSEMBLE_SEEDS = tuple(range(2, ENSEMBLE_M + 1))   # member 1 = 01 seed 1

Kind = Literal["train", "eval", "test", "internal", "summary", "backup"]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def git_sha(repo: Path = REPO) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:  # an exited child of this process is a zombie until reaped; os.kill would still find it
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_json_done(run_dir: Path) -> bool:
    """A training run is done when run.json exists and has a stop_reason."""
    r = read_json(Path(run_dir) / "run.json")
    return isinstance(r, dict) and bool(r.get("stop_reason"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- context and stages

@dataclass
class Ctx:
    """Paths and settings that the stage commands need."""
    root: Path
    config_dir: Path = REPO / "configs"
    data_root: Path | None = None     # None: env ISIC_DATA_ROOT as is, else data.root of the configs
    device: str | None = "mps"
    python: str = sys.executable
    backup_dir: Path = DEFAULT_BACKUP_DIR

    def r(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def cfg(self, exp: str) -> str:
        return str(self.config_dir / CONFIGS[exp])

    def dev(self) -> list[str]:
        return ["--device", self.device] if self.device else []

    def train_min(self) -> float:
        """Mean measured training time (run.json total_wall_seconds) of every finished run, else the default."""
        secs = []
        runs = [*self.root.glob(f"{E01}/seed*/run.json"), *self.root.glob(f"{E02}/p*/seed*/run.json"),
                *self.root.glob(f"{E03}/seed*/run.json")]
        for p in sorted(runs):
            r = read_json(p)
            if isinstance(r, dict) and r.get("stop_reason") and r.get("total_wall_seconds"):
                secs.append(float(r["total_wall_seconds"]))
        return sum(secs) / len(secs) / 60.0 if secs else DEFAULT_TRAIN_MIN

    def env(self) -> dict[str, str]:
        e = dict(os.environ)
        e.update({"RESULTS_ROOT": str(self.root), "PYTHONUNBUFFERED": "1"})
        if self.data_root is not None:
            e["ISIC_DATA_ROOT"] = str(self.data_root)
        return e


Fn = Callable[[Ctx], Any]


@dataclass
class Stage:
    id: str
    kind: Kind
    done: Callable[[Ctx], bool]
    cmd: Callable[[Ctx], list[str]] | None = None
    needs: tuple[str, ...] = ()
    est: float | Callable[[Ctx], float] = 1.0
    status_file: Callable[[Ctx], Path] | None = None     # the stage CLI's status.json (stale rule)
    status_stage: str | None = None                       # shared status.json: its "stage" must start with this
    log_dir: Callable[[Ctx], Path] | None = None          # where run.log is linked
    partial_dirs: Callable[[Ctx], list[Path]] = field(default=lambda c: [])
    val_marker: Callable[[Ctx], Path] | None = None       # test stages: the experiment's val marker
    lock_file: Callable[[Ctx], Path] | None = None        # test stages: the TestGuard lock
    action: Callable[[Ctx], None] | None = None           # internal stages run in the runner process
    always: bool = False                                  # runs at every start (no marker); exit 0 = success

    @property
    def test(self) -> bool:
        return self.kind == "test"

    def estimate(self, ctx: Ctx) -> float:
        return float(self.est(ctx) if callable(self.est) else self.est)


def _marker(*parts: str) -> Callable[[Ctx], bool]:
    return lambda c: c.r(*parts).is_file()


def _path(*parts: str) -> Callable[[Ctx], Path]:
    return lambda c: c.r(*parts)


def _selection(c: Ctx) -> dict:
    s = read_json(c.r(E02, "selection.json"))
    return s if isinstance(s, dict) else {}


def _chosen_rate(c: Ctx) -> float | None:
    p = _selection(c).get("dropout_p", _selection(c).get("p"))
    return float(p) if p is not None else None


PASS_SECONDS = 10.0      # one inference pass over the 547 val or test images (plan part 3: 5-15 s)
DEFAULT_T = 20           # MC passes before 02 select-passes writes T


def _passes(c: Ctx) -> int:
    t = _selection(c).get("T")
    return int(t) if t else DEFAULT_T


def mc_eval_min(c: Ctx) -> float:
    """02 val or test: seeds 1-3 at T passes."""
    return (1 + len(MC_EXTRA_SEEDS)) * _passes(c) * PASS_SECONDS / 60.0


def e06_test_min(c: Ctx) -> float:
    """06 test: 20 conditions x (baseline 1 + MC T + ensemble M passes)."""
    return 20 * (1 + _passes(c) + ENSEMBLE_M) * PASS_SECONDS / 60.0


def _fallback_needed(c: Ctx) -> bool | None:
    fb = read_json(c.r(E02, "fallback.json"))
    return bool(fb["needed"]) if isinstance(fb, dict) and "needed" in fb else None


def _mc_partial_dirs(names: Callable[[float], list[str]]) -> Callable[[Ctx], list[Path]]:
    def f(c: Ctx) -> list[Path]:
        p = _chosen_rate(c)
        return [] if p is None else [c.r(E02, f"p{p:g}", n) for n in names(p)]
    return f


def write_ensemble_size(c: Ctx) -> None:
    """Plan 5.1: the owner chose M = 5 (full design). Written before any 03 run; never overwritten."""
    path = c.r(E03, "ensemble_size.json")
    if path.is_file():
        return
    write_json_atomic(path, {"M": ENSEMBLE_M, "reason": "owner decision 2026-12-02 (plan 5.1): full design, M = 5",
                             "written_by": "scripts/run_all.py", "time": utc_now()})


def build_stages(ctx: Ctx) -> list[Stage]:
    """The static, ordered stage list of the night (plan part 3 with the 5.1 full design)."""
    py = [ctx.python]
    r01 = ctx.r(E01, "seed1")

    def train(sid: str, exp: str, seed: int, out: Path, extra: list[str], needs: tuple[str, ...] = ()) -> Stage:
        return Stage(sid, "train", done=lambda c: run_json_done(out), needs=needs, est=lambda c: c.train_min(),
                     cmd=lambda c: py + ["scripts/train.py", "--config", c.cfg(exp), "--seed", str(seed),
                                         "--out", str(out)] + extra + c.dev(),
                     status_file=lambda c: out / "status.json", log_dir=lambda c: out,
                     partial_dirs=lambda c: [out])

    def e01(split: str, kind: Kind, needs: tuple[str, ...], est: float) -> Stage:
        return Stage(f"01-{split}", kind, done=lambda c: (r01 / split / f"{split}.done.json").is_file(),
                     needs=needs, est=est,
                     cmd=lambda c: py + ["scripts/evaluate.py", "--method", "deterministic", "--run", str(r01),
                                         "--split", split, "--results-root", str(c.root)] + c.dev(),
                     status_file=lambda c: r01 / split / "status.json", log_dir=lambda c: r01 / split,
                     val_marker=(lambda c: r01 / "val" / "val.done.json") if kind == "test" else None,
                     lock_file=(lambda c: r01 / "test" / "test_lock.json") if kind == "test" else None)

    def e02(stage: str, kind: Kind, needs: tuple[str, ...], est: float | Fn, **kw: Any) -> Stage:
        extra = ["--out-figures", str(ctx.r(E02, "figures"))] if stage == "figures" else []
        return Stage(f"02-{stage}", kind, done=_marker(E02, f"{stage}.done.json"), needs=needs, est=est,
                     cmd=lambda c: py + ["scripts/exp02.py", stage, "--config", c.cfg("02"),
                                         "--results-root", str(c.root)] + extra + c.dev(),
                     status_file=_path(E02, "_status", stage, "status.json"), log_dir=_path(E02, "_status", stage),
                     val_marker=_path(E02, "val.done.json") if kind == "test" else None,
                     lock_file=_path(E02, "test", "test_lock.json") if kind == "test" else None, **kw)

    def e0345(exp: str, d: str, stage: str, kind: Kind, needs: tuple[str, ...], est: float,
              val_stage: str | None = None) -> Stage:
        script = f"scripts/exp{exp}.py"
        return Stage(f"{exp}-{stage}", kind, done=_marker(d, f"{stage}.done.json"), needs=needs, est=est,
                     cmd=lambda c: py + [script, "--stage", stage, "--config", c.cfg(exp), "--results-root",
                                         str(c.root), "--fig-dir", str(c.r(d, "figures"))] + c.dev(),
                     status_file=_path(d, stage, "status.json"), log_dir=_path(d, stage),
                     val_marker=_path(d, f"{val_stage}.done.json") if kind == "test" else None,
                     lock_file=_path(d, "test", "test_lock.json") if kind == "test" else None)

    def e06(stage: str, kind: Kind, needs: tuple[str, ...], est: float | Fn) -> Stage:
        return Stage(f"06-{stage}", kind, done=_marker(E06, f"{stage}.done.json"), needs=needs, est=est,
                     cmd=lambda c: py + ["scripts/exp06.py", stage, "--config", c.cfg("06"), "--results-root",
                                         str(c.root), "--fig-dir", str(c.r(E06, "figures"))] + c.dev(),
                     status_file=_path(E06, "status.json"), status_stage=stage, log_dir=_path(E06, stage),
                     val_marker=_path(E06, "thresholds.done.json") if kind == "test" else None,
                     lock_file=_path(E06, "test", "test_lock.json") if kind == "test" else None)

    rate_ids = tuple(f"02-train-p{p:g}-s1" for p in RATES)
    ens_ids = tuple(f"03-train-s{s}" for s in ENSEMBLE_SEEDS)
    stages = [
        train("01-train-s1", "01", 1, r01, []),
        *[train(f"02-train-p{p:g}-s1", "02", 1, ctx.r(E02, f"p{p:g}", "seed1"), ["--dropout-p", f"{p:g}"])
          for p in RATES],
        e02("select-rate", "eval", rate_ids, 10),
        e02("select-passes", "eval", ("02-select-rate",), 9),
        e02("fallback", "eval", ("02-select-passes", "01-train-s1"), 1),
        # Training inside exp02: one retry; partial run dirs are renamed before a retry and after a final failure.
        Stage("02-train-fallback", "train", done=_marker(E02, "train-fallback.done.json"), needs=("02-fallback",),
              est=lambda c: 1.0 if _fallback_needed(c) is False else c.train_min(),
              cmd=lambda c: py + ["scripts/exp02.py", "train-fallback", "--config", c.cfg("02"), "--results-root",
                                  str(c.root)] + c.dev(),
              status_file=_path(E02, "_status", "train-fallback", "status.json"),
              log_dir=_path(E02, "_status", "train-fallback"),
              partial_dirs=_mc_partial_dirs(lambda p: ["seed1_lr1e-5"])),
        Stage("02-train-seeds", "train", done=_marker(E02, "train-seeds.done.json"), needs=("02-train-fallback",),
              est=lambda c: len(MC_EXTRA_SEEDS) * c.train_min(),
              cmd=lambda c: py + ["scripts/exp02.py", "train-seeds", "--config", c.cfg("02"), "--results-root",
                                  str(c.root)] + c.dev(),
              status_file=_path(E02, "_status", "train-seeds", "status.json"),
              log_dir=_path(E02, "_status", "train-seeds"),
              partial_dirs=_mc_partial_dirs(lambda p: [f"seed{s}" for s in MC_EXTRA_SEEDS])),
        e01("val", "eval", ("01-train-s1",), 3),
        e01("test", "test", ("01-val",), 3),
        Stage("01-figures", "eval", done=lambda c: (r01 / "01-figures.done.json").is_file(), needs=("01-test",),
              est=2, cmd=lambda c: py + ["-m", "analysis.01_baseline_confidence", "--run", str(r01),
                                         "--results-root", str(c.root), "--out", str(r01 / "figures"),
                                         "--data-out", str(r01 / "figures" / "01-per-image-test.csv")],
              status_file=lambda c: r01 / "figures" / "status.json", log_dir=lambda c: r01 / "figures"),
        # 02 val and test need the seed-1 run; seeds 2-3 (02-train-seeds) are a soft need: the list order runs
        # them first, and 02 test writes the seed-1 headline without them (stream B review note 4).
        e02("val", "eval", ("02-train-fallback", "01-val"), mc_eval_min),
        e02("test", "test", ("02-val", "01-test"), mc_eval_min),
        e02("figures", "eval", ("02-test",), 1),
        Stage("03-ensemble-size", "internal", done=_marker(E03, "ensemble_size.json"), est=0,
              action=write_ensemble_size),
        *[train(f"03-train-s{s}", "03", s, ctx.r(E03, f"seed{s}"), [], ("03-ensemble-size",))
          for s in ENSEMBLE_SEEDS],
        e0345("03", E03, "val", "eval", ens_ids + ("01-val", "03-ensemble-size"), 4),
        e0345("03", E03, "test", "test", ("03-val", "01-test", "02-test"), 5, "val"),
        e0345("03", E03, "figures", "eval", ("03-test",), 1),
        e0345("04", E04, "fit", "eval", ("02-val", "03-val"), 10),
        e0345("04", E04, "test", "test", ("04-fit", "03-test"), 8, "fit"),
        e0345("04", E04, "figures", "eval", ("04-test",), 1),
        e0345("05", E05, "time", "eval", ("02-val", "03-val"), 10),
        e0345("05", E05, "figures", "eval", ("05-time", "03-test"), 1),
        e06("thresholds", "eval", ("04-fit",), 2),
        e06("test", "test", ("06-thresholds", "04-test"), e06_test_min),
        e06("figures", "eval", ("06-test",), 2),
        Stage("summary", "summary", done=lambda c: False, est=1,
              cmd=lambda c: py + ["-m", "uncertainty_seg.summary", "--results-root", str(c.root)],
              status_file=_path("summary", "status.json"), log_dir=_path("summary"), always=True),
        Stage("backup", "backup", done=lambda c: False, est=5,
              cmd=lambda c: py + ["-m", "uncertainty_seg.runner", "backup", "--results-root", str(c.root),
                                  "--backup-dir", str(c.backup_dir)],
              log_dir=_path("_runner", "backup"), always=True),
    ]
    return stages


# ---------------------------------------------------------------- the runner

def parse_deadline(text: str, now: float) -> float:
    """HH:MM local time; the next time that comes after `now` (22:00 -> 08:00 is the next morning)."""
    hh, mm = (int(x) for x in text.split(":"))
    base = datetime.fromtimestamp(now)
    t = base.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if t.timestamp() <= now:
        t += timedelta(days=1)
    return t.timestamp()


def _iso(ts: float | None) -> str | None:
    return None if ts is None else datetime.fromtimestamp(ts).astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def free_name(path: Path, tag: str) -> Path:
    """`<path>.<tag>-<UTC>`, with -2, -3, ... if that name exists (two renames can fall in one second)."""
    base = path.with_name(f"{path.name}.{tag}-{utc_stamp()}")
    new, n = base, 1
    while new.exists() or new.is_symlink():
        n += 1
        new = base.with_name(f"{base.name}-{n}")
    return new


def link_log(src: Path, dst: Path) -> None:
    """Make `dst` show the stage log: hard link (same file), else a symlink. Never deletes an older run.log."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        try:
            if dst.exists() and os.path.samefile(src, dst):
                return
        except OSError:
            pass
        dst.rename(free_name(dst, "prev"))
    try:
        os.link(src, dst)
    except OSError:
        dst.symlink_to(src)


class Runner:
    def __init__(self, stages: list[Stage], ctx: Ctx, *, allow_test: bool = False, deadline: float | None = None,
                 only: str | None = None, now: Callable[[], float] = time.time, poll_seconds: float = 15.0,
                 log: Callable[[str], None] | None = None):
        ids = [s.id for s in stages]
        if len(set(ids)) != len(ids):
            raise ValueError("stage ids are not unique")
        self.stages, self.ctx = stages, ctx
        self.by_id = {s.id: s for s in stages}
        self.allow_test, self.deadline, self.only = allow_test, deadline, only
        self.now, self.poll = now, poll_seconds
        self.log = log or (lambda m: print(m, flush=True))
        self.rdir = ctx.root / "_runner"
        self.finished: list[str] = []
        self.failed: list[dict] = []
        self.skipped: list[dict] = []
        self.minutes: dict[str, float] = {}
        self.current: dict | None = None
        self.sha = git_sha()
        self.started = utc_now()
        self.prev_status: dict = {}
        self.ignored_failures = {"backup"}    # the backup never fails the night

    # -------------------------------------------------- records

    def _event(self, **kw: Any) -> None:
        kw = {"time": utc_now(), "git_sha": self.sha, **kw}
        with (self.rdir / "state.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(kw, sort_keys=True) + "\n")

    def _bad(self) -> set[str]:
        return {d["id"] for d in self.failed} | {d["id"] for d in self.skipped}

    def projected_end(self, from_index: int = 0) -> float:
        rest = 0.0
        bad = self._bad()
        for s in self.stages[from_index:]:
            if s.id in bad or s.id in self.finished or (self.only and s.id != self.only):
                continue
            if not s.done(self.ctx):
                rest += s.estimate(self.ctx)
        return self.now() + rest * 60.0

    def _write_status(self, state: str, index: int = 0) -> None:
        write_json_atomic(self.rdir / "status.json", {
            "state": state, "pid": os.getpid(), "host": socket.gethostname(), "git_sha": self.sha,
            "started": self.started, "last_update": utc_now(), "results_root": str(self.ctx.root),
            "allow_test": self.allow_test, "deadline": _iso(self.deadline), "only": self.only,
            "current": self.current, "finished": self.finished, "failed": self.failed, "skipped": self.skipped,
            "measured_minutes": self.minutes, "projected_end": _iso(self.projected_end(index)),
        })

    def _finish(self, s: Stage, minutes: float | None = None) -> None:
        if s.id not in self.finished:
            self.finished.append(s.id)
        if minutes is not None:
            self.minutes[s.id] = round(minutes, 2)

    def _fail(self, s: Stage, reason: str) -> None:
        self.failed.append({"id": s.id, "reason": reason})
        self.log(f"FAILED {s.id}: {reason}")
        self._event(event="failed", id=s.id, reason=reason)

    def _skip(self, s: Stage, reason: str) -> None:
        self.skipped.append({"id": s.id, "reason": reason})
        self.log(f"skip {s.id}: {reason}")
        self._event(event="skip", id=s.id, reason=reason)

    # -------------------------------------------------- stale and orphan rule

    def prior_attempt(self, s: Stage) -> tuple[str | None, int | None]:
        """("running", pid) if an earlier start of this stage still runs, ("crashed", pid) if its status says
        running but the process is gone, ("hung", pid) if the process lives but the status is stale, else None."""
        cur = self.prev_status.get("current") or {}
        if cur.get("id") == s.id and cur.get("host") in (None, socket.gethostname()) and pid_alive(cur.get("pid")):
            return "running", cur["pid"]
        st = self._stage_status(s)
        if not st or st.get("state") != "running":
            return None, None
        pid = st.get("pid")
        same_host = st.get("host") in (None, socket.gethostname())
        stale = is_stale(st, STALE_MINUTES)
        if same_host and pid_alive(pid) and pid != os.getpid():
            return ("hung" if stale else "running"), pid
        if same_host or stale:
            return "crashed", pid
        return "running", pid     # another host, fresh status: do not start a second copy

    def _stage_status(self, s: Stage) -> dict | None:
        st = read_status(s.status_file(self.ctx).parent) if s.status_file else None
        if st and s.status_stage and not str(st.get("stage") or "").startswith(s.status_stage):
            return None   # a shared status.json that belongs to another stage
        return st

    def _mark_status_failed(self, s: Stage, why: str) -> None:
        if not s.status_file or self._stage_status(s) is None:
            return
        p = s.status_file(self.ctx)
        st = read_status(p.parent) or {}
        st.update({"state": "failed", "error": why, "last_update": utc_now()})
        write_json_atomic(p, st)

    def _wait_orphan(self, s: Stage, pid: int) -> bool:
        """Wait for an earlier start of this stage. True if it ended with its marker; False if it failed."""
        self.log(f"{s.id}: an earlier start (pid {pid}) still runs; waiting for it")
        self._event(event="wait", id=s.id, pid=pid)
        while pid_alive(pid):
            st = self._stage_status(s)
            if st and is_stale(st, STALE_MINUTES):
                return False
            time.sleep(self.poll)
        return s.done(self.ctx)

    # -------------------------------------------------- one stage

    def _rename_partials(self, s: Stage) -> None:
        for d in s.partial_dirs(self.ctx):
            if d.is_dir() and not (d / "run.json").exists():
                new = free_name(d, "partial")
                d.rename(new)
                self.log(f"{s.id}: renamed partial dir {d} -> {new.name}")
                self._event(event="partial_renamed", id=s.id, path=str(d), to=str(new))

    def _spawn(self, index: int, s: Stage, attempt: int) -> int:
        cmd = s.cmd(self.ctx)
        if s.test and any(a.startswith("--rerun-reason") for a in cmd):
            raise RuntimeError(f"{s.id}: the runner never passes --rerun-reason to a test stage")
        log_path = self.rdir / "logs" / f"{index:02d}_{s.id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as f:
            f.write(f"=== {utc_now()} {s.id} attempt {attempt}: {' '.join(cmd)}\n".encode())
            f.flush()
            if s.log_dir:
                link_log(log_path, s.log_dir(self.ctx) / "run.log")
            t0 = time.time()
            proc = subprocess.Popen(cmd, cwd=REPO, env=self.ctx.env(), stdin=subprocess.DEVNULL, stdout=f,
                                    stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        self.current = {"id": s.id, "index": index, "pid": proc.pid, "host": socket.gethostname(),
                        "attempt": attempt, "started": utc_now(), "log": str(log_path), "cmd": cmd}
        self._event(event="start", id=s.id, attempt=attempt, pid=proc.pid, cmd=cmd)
        self._write_status("running", index - 1)
        while True:
            try:
                code = proc.wait(timeout=HEARTBEAT_SECONDS)
                break
            except subprocess.TimeoutExpired:
                self._write_status("running", index - 1)
        minutes = (time.time() - t0) / 60.0
        done = s.done(self.ctx)
        self._event(event="end", id=s.id, attempt=attempt, exit_code=code, minutes=round(minutes, 2), done=done)
        self.current = None
        if code == 0 and (done or s.always):
            self.minutes[s.id] = round(minutes, 2)
        return code if code != 0 or done or s.always else -1000

    def _execute(self, index: int, s: Stage) -> None:
        if s.kind == "internal":
            s.action(self.ctx)  # type: ignore[misc]
            self._event(event="end", id=s.id, exit_code=0, minutes=0.0, done=s.done(self.ctx))
            if s.done(self.ctx):
                self._finish(s, 0.0)
            else:
                self._fail(s, "internal action did not write its marker")
            return
        used = 0
        state, pid = self.prior_attempt(s)
        if state == "running":
            if self._wait_orphan(s, pid):  # type: ignore[arg-type]
                self._finish(s)
                return
            used = 1
            self._mark_status_failed(s, "earlier start ended without a marker")
        elif state == "hung":
            self._fail(s, f"status.json older than {STALE_MINUTES:g} min while pid {pid} still lives; not started again")
            return
        elif state == "crashed":
            why = f"status.json says running but process {pid} is gone (stale): counts as failed"
            self._event(event="stale", id=s.id, pid=pid, reason=why)
            self._mark_status_failed(s, why)
            if s.test:
                self._fail(s, why + "; a test stage is never started again")
                return
            if s.kind == "train":
                used = 1
        if s.test and s.lock_file and s.lock_file(self.ctx).exists():
            self._fail(s, "test lock exists without a done marker: the test set was used; "
                          "a re-run needs --rerun-reason by hand and a log entry")
            return
        max_attempts = 1 + TRAIN_RETRIES if s.kind == "train" else 1
        if used >= max_attempts:
            self._fail(s, "earlier attempt failed and no retry is left")
            return
        reason = ""
        for attempt in range(used + 1, max_attempts + 1):
            if s.kind == "train":
                self._rename_partials(s)
            self.log(f"start {s.id} (attempt {attempt} of {max_attempts})")
            code = self._spawn(index, s, attempt)
            if code == 0:
                self._finish(s)
                self.log(f"done {s.id} in {self.minutes.get(s.id, 0):.1f} min")
                return
            reason = "exit 0 but no done marker" if code == -1000 else f"exit {code}"
            if attempt < max_attempts:
                self.log(f"{s.id}: {reason}; retry")
                self._event(event="retry", id=s.id, reason=reason)
        if s.kind == "train":
            self._rename_partials(s)   # a partial checkpoint must never feed a later stage
        self._fail(s, reason)

    # -------------------------------------------------- the night

    def _gate(self, s: Stage) -> str | None:
        """Why the stage must not start now, or None."""
        unmet = [n for n in s.needs if not self.by_id[n].done(self.ctx)]
        if unmet:
            bad = [n for n in unmet if n in self._bad()]
            return f"needs {(bad or unmet)[0]}" + (" (failed or skipped)" if bad else " (not done)")
        if s.test:
            if not self.allow_test:
                return "test stage needs --allow-test"
            if s.val_marker is None or not s.val_marker(self.ctx).is_file():
                return "the experiment's val marker is missing"
        if self.deadline is not None and s.kind not in ("summary", "backup"):
            if self.now() + s.estimate(self.ctx) * 60.0 > self.deadline:
                return f"deadline: estimate {s.estimate(self.ctx):.0f} min ends after {_iso(self.deadline)}"
        return None

    def run(self) -> int:
        self.rdir.mkdir(parents=True, exist_ok=True)
        lock_f = (self.rdir / "runner.lock").open("w")
        try:
            fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.log("ERROR: another runner holds _runner/runner.lock")
            return 2
        try:
            return self._run()
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)
            lock_f.close()

    def _run(self) -> int:
        self.prev_status = read_json(self.rdir / "status.json") or {}
        if self.only and self.only not in self.by_id:
            self.log(f"ERROR: unknown stage {self.only}")
            return 2
        self._event(event="runner_start", pid=os.getpid(), allow_test=self.allow_test,
                    deadline=_iso(self.deadline), only=self.only)
        self._write_status("running")
        for index, s in enumerate(self.stages, 1):
            if self.only and s.id != self.only:
                continue
            if s.done(self.ctx):
                self._finish(s)
                continue
            why = self._gate(s)
            if why is not None:
                if self.only:
                    self.log(f"ERROR: {s.id} cannot start: {why}")
                    self._write_status("stopped", index)
                    return 2
                self._skip(s, why)
                self._write_status("running", index)
                continue
            try:
                self._execute(index, s)
            except Exception as e:  # noqa: BLE001 - one broken stage must not stop the night
                self.current = None
                self._fail(s, f"runner error: {type(e).__name__}: {e}")
            self._write_status("running", index)
        real_failures = [d for d in self.failed if d["id"] not in self.ignored_failures]
        state = "failed" if real_failures else "done"
        self._write_status(state, len(self.stages))
        self._event(event="runner_end", state=state, failed=[d["id"] for d in self.failed],
                    skipped=[d["id"] for d in self.skipped])
        self.log(f"runner {state}: {len(self.finished)} done, {len(self.failed)} failed, {len(self.skipped)} skipped")
        return 1 if real_failures else 0

    # -------------------------------------------------- --plan

    def plan_lines(self) -> list[str]:
        """Every stage with done or pending, its estimate and the projected end. Writes nothing."""
        prev = read_json(self.rdir / "status.json") or {}
        failed = {d["id"]: d.get("reason", "") for d in prev.get("failed", [])}
        t = self.now()
        lines = [f"results root: {self.ctx.root}", f"{'#':>2}  {'stage':<22} {'kind':<8} {'state':<8} "
                 f"{'est min':>7}  {'ends':<5}  needs"]
        total, blocked = 0.0, set()
        for i, s in enumerate(self.stages, 1):
            if self.only and s.id != self.only:
                continue
            est = s.estimate(self.ctx)
            note = ""
            if s.done(self.ctx):
                state, ends = "done", ""
            else:
                state = "pending"
                if any(n in blocked for n in s.needs):
                    note = "  (blocked)"
                elif s.test and not self.allow_test:
                    note = "  (skip: needs --allow-test)"
                elif self.deadline is not None and s.kind not in ("summary", "backup") and t + est * 60 > self.deadline:
                    note = "  (skip: deadline)"
                if note:
                    blocked.add(s.id)
                    ends = ""
                else:
                    t += est * 60.0
                    total += est
                    ends = datetime.fromtimestamp(t).strftime("%H:%M")
                if s.id in failed:
                    note += f"  (failed before: {failed[s.id]})"
            if s.done(self.ctx):
                note = ""
            lines.append(f"{i:>2}  {s.id:<22} {s.kind:<8} {state:<8} {est:>7.1f}  {ends:<5}  {','.join(s.needs)}{note}")
        lines.append(f"pending work: {total:.0f} min ({total / 60:.1f} h); training estimate "
                     f"{self.ctx.train_min():.1f} min per run; projected end {datetime.fromtimestamp(t):%Y-%m-%d %H:%M}"
                     + (f"; deadline {_iso(self.deadline)}" if self.deadline else ""))
        return lines


# ---------------------------------------------------------------- pre-flight, launcher, backup

def preflight(ctx: Ctx, min_free_gb: float = MIN_FREE_GB, require_clean: bool = True) -> list[str]:
    """Problems that stop the night (empty list: go). Writes nothing."""
    problems = []
    if require_clean:
        r = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True)
        if r.returncode != 0 or r.stdout.strip():
            problems.append("git status --porcelain is not empty (commit or remove the changes first)")
    from .config import load_config
    from .data.dataset import processed_dir
    data_root = ctx.data_root
    try:
        cfg = load_config(ctx.config_dir / CONFIGS["01"])
        split = Path(cfg["data"]["split_file"])
        split = split if split.is_absolute() else REPO / split
        if not split.is_file():
            problems.append(f"split file missing: {split}")
        if data_root is None:
            data_root = Path(cfg["data"]["root"])
            data_root = data_root if data_root.is_absolute() else REPO / data_root
    except (OSError, KeyError, ValueError) as e:
        problems.append(f"cannot read {ctx.config_dir / CONFIGS['01']}: {e}")
    if data_root is not None and not processed_dir(data_root).is_dir():
        problems.append(f"processed data missing: {processed_dir(data_root)} (set ISIC_DATA_ROOT or --data-root)")
    probe = ctx.root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_gb = shutil.disk_usage(probe).free / 2**30
    if free_gb < min_free_gb:
        problems.append(f"only {free_gb:.1f} GB free under {probe} (need {min_free_gb:g} GB)")
    return problems


def launch_detached(argv: list[str], root: Path, popen: Callable[..., Any] = subprocess.Popen) -> int:
    """Start this runner again in its own session under `caffeinate -i`, stdin closed, output to
    `_runner/runner.log`. Write `_runner/runner.pid`, print the pid and return at once."""
    rdir = root / "_runner"
    rdir.mkdir(parents=True, exist_ok=True)
    args = [a for a in argv if a != "--detach"]
    if not any(a == "--results-root" or a.startswith("--results-root=") for a in args):
        args += ["--results-root", str(root)]
    cmd = [sys.executable, str(REPO / "scripts" / "run_all.py"), *args]
    caf = shutil.which("caffeinate")
    if caf:
        cmd = [caf, "-i", *cmd]
    with (rdir / "runner.log").open("ab") as out:
        proc = popen(cmd, cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                     start_new_session=True, close_fds=True)
    (rdir / "runner.pid").write_text(f"{proc.pid}\n", encoding="utf-8")
    print(proc.pid, flush=True)
    return 0


def backup(root: Path, dest: Path) -> dict:
    """rsync -a <root>/ <dest>/, then count the files and bytes and compare every best.pt SHA-256."""
    dest.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["rsync", "-a", f"{root}/", f"{dest}/"], capture_output=True, text=True)
    files, nbytes, checks = 0, 0, []
    for p in dest.rglob("*"):
        if p.is_file() and not p.is_symlink():
            files += 1
            nbytes += p.stat().st_size
    for src in sorted(root.rglob("best.pt")):
        rel = src.relative_to(root)
        copy = dest / rel
        a = sha256_file(src)
        b = sha256_file(copy) if copy.is_file() else None
        expected = (read_json(src.parent / "run.json") or {}).get("checkpoint_sha256")
        checks.append({"model_dir": str(rel.parent), "sha256": a, "backup_sha256": b, "match": a == b,
                       "run_json_sha256": expected, "run_json_match": None if expected is None else expected == a})
    ok = r.returncode == 0 and all(c["match"] for c in checks)
    info = {"time": utc_now(), "source": str(root), "dest": str(dest), "rsync_exit_code": r.returncode,
            "rsync_stderr": r.stderr[-2000:], "files": files, "bytes": nbytes, "checkpoints": checks, "ok": ok}
    write_json_atomic(dest / "backup.done.json", info)
    write_json_atomic(root / "_runner" / "backup.done.json", info)
    return info


def backup_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="uncertainty_seg.runner backup")
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--backup-dir", required=True)
    a = ap.parse_args(argv)
    info = backup(Path(a.results_root), Path(a.backup_dir))
    print(json.dumps({k: info[k] for k in ("files", "bytes", "rsync_exit_code", "ok")}), flush=True)
    for c in info["checkpoints"]:
        print(f"{'ok ' if c['match'] else 'BAD'} {c['model_dir']} {c['sha256'][:12]}", flush=True)
    return 0 if info["ok"] else 1


# ---------------------------------------------------------------- CLI

def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_all.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default=None, help="default: env RESULTS_ROOT, else <repo>/results")
    ap.add_argument("--data-root", default=None, help="default: env ISIC_DATA_ROOT, else data.root of the configs")
    ap.add_argument("--config-dir", default=str(REPO / "configs"), help="configs for every stage (dry runs only)")
    ap.add_argument("--device", choices=["mps", "cpu"], default="mps")
    ap.add_argument("--backup-dir", default=None, help="default: env RESULTS_BACKUP_DIR, else ~/imgs-789-results-backup")
    ap.add_argument("--plan", action="store_true", help="print the stages, done or pending, and the projected end")
    ap.add_argument("--only", default=None, help="run one stage (its needs must be done)")
    ap.add_argument("--deadline", default=None, help="HH:MM local; do not start a stage that would end later")
    ap.add_argument("--allow-test", action="store_true", help="owner sign-off: test stages use the test set once")
    ap.add_argument("--detach", action="store_true", help="start the runner in its own session and return")
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    return ap


def make_ctx(a: argparse.Namespace) -> Ctx:
    root = Path(a.results_root or os.environ.get("RESULTS_ROOT") or DEFAULT_RESULTS_ROOT).expanduser().resolve()
    data = a.data_root or os.environ.get("ISIC_DATA_ROOT")
    backup_dir = Path(a.backup_dir or os.environ.get("RESULTS_BACKUP_DIR") or DEFAULT_BACKUP_DIR).expanduser()
    return Ctx(root=root, config_dir=Path(a.config_dir).resolve(), data_root=Path(data).expanduser() if data else None,
               device=a.device, backup_dir=backup_dir)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["backup"]:
        return backup_main(argv[1:])
    a = parser().parse_args(argv)
    ctx = make_ctx(a)
    deadline = parse_deadline(a.deadline, time.time()) if a.deadline else None
    runner = Runner(build_stages(ctx), ctx, allow_test=a.allow_test, deadline=deadline, only=a.only)
    if a.plan:
        print("\n".join(runner.plan_lines()))
        problems = preflight(ctx, a.min_free_gb)
        print("pre-flight: " + ("ok" if not problems else "; ".join(problems)))
        return 0
    problems = preflight(ctx, a.min_free_gb)
    if problems:
        for p in problems:
            print(f"ERROR (pre-flight): {p}", file=sys.stderr)
        return 2
    if a.detach:
        return launch_detached(argv, ctx.root)
    os.environ["RESULTS_ROOT"] = str(ctx.root)
    if ctx.data_root is not None:
        os.environ["ISIC_DATA_ROOT"] = str(ctx.data_root)
    print(f"runner pid {os.getpid()} git {git_sha()} results {ctx.root}", flush=True)
    return runner.run()


if __name__ == "__main__":
    sys.exit(main())
