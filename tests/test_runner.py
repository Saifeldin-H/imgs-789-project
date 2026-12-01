"""Overnight runner (plan part 3 Done means) with fake stage commands."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from uncertainty_seg import runner as rn
from uncertainty_seg.runner import Ctx, Runner, Stage, build_stages, launch_detached, parse_deadline

PY = sys.executable


def write_marker(path: Path) -> list[str]:
    """A fake stage command: append one line to <path>.ran, then write the marker <path>."""
    code = (f"import pathlib; p = pathlib.Path({str(path)!r}); p.parent.mkdir(parents=True, exist_ok=True); "
            f"open(str(p) + '.ran', 'a').write('x\\n'); p.write_text('{{}}')")
    return [PY, "-c", code]


def fail_cmd(path: Path, code: int = 1) -> list[str]:
    """A fake stage command that records each start in <path>.ran and exits non-zero."""
    py = (f"import pathlib, sys; p = pathlib.Path({str(path)!r}); p.parent.mkdir(parents=True, exist_ok=True); "
          f"open(str(p) + '.ran', 'a').write('x\\n'); sys.exit({code})")
    return [PY, "-c", py]


def runs(path: Path) -> int:
    ran = Path(str(path) + ".ran")
    return len(ran.read_text().splitlines()) if ran.exists() else 0


def stage(sid: str, marker: Path, kind="eval", needs=(), cmd=None, est=1.0, **kw) -> Stage:
    return Stage(sid, kind, done=lambda c: marker.is_file(), cmd=lambda c: cmd or write_marker(marker),
                 needs=tuple(needs), est=est, **kw)


def make(tmp_path: Path, stages, **kw) -> Runner:
    return Runner(stages, Ctx(root=tmp_path / "results"), log=lambda m: None, poll_seconds=0.05, **kw)


def events(tmp_path: Path) -> list[dict]:
    return [json.loads(x) for x in (tmp_path / "results" / "_runner" / "state.jsonl").read_text().splitlines()]


def test_resume_skips_finished_stages(tmp_path):
    a, b = tmp_path / "a.done", tmp_path / "b.done"
    a.write_text("{}")
    r = make(tmp_path, [stage("a", a), stage("b", b, needs=["a"])])
    assert r.run() == 0
    assert runs(a) == 0 and runs(b) == 1
    st = json.loads((tmp_path / "results" / "_runner" / "status.json").read_text())
    assert st["finished"] == ["a", "b"] and st["failed"] == [] and st["state"] == "done"
    assert make(tmp_path, [stage("a", a), stage("b", b, needs=["a"])]).run() == 0
    assert runs(b) == 1                                   # second run: nothing starts again


def test_partial_train_dir_is_renamed(tmp_path):
    out = tmp_path / "results" / "01" / "seed1"
    out.mkdir(parents=True)
    (out / "best.pt").write_text("half")                  # a crash left no run.json
    cmd = [PY, "-c", f"import json, pathlib; d = pathlib.Path({str(out)!r}); d.mkdir(parents=True, exist_ok=True); "
                     f"assert not (d / 'best.pt').exists(); (d / 'run.json').write_text(json.dumps({{'stop_reason': 'early_stop'}}))"]
    s = Stage("01-train-s1", "train", done=lambda c: rn.run_json_done(out), cmd=lambda c: cmd,
              partial_dirs=lambda c: [out], log_dir=lambda c: out)
    assert make(tmp_path, [s]).run() == 0
    partial = list(out.parent.glob("seed1.partial-*"))
    assert len(partial) == 1 and (partial[0] / "best.pt").read_text() == "half"
    assert rn.run_json_done(out) and (out / "run.log").exists()


def test_no_test_stage_without_allow_test(tmp_path):
    v, t, f, other = (tmp_path / n for n in ("val.done", "test.done", "fig.done", "other.done"))
    stages = [stage("01-val", v), stage("01-test", t, kind="test", needs=["01-val"], val_marker=lambda c: v),
              stage("01-figures", f, needs=["01-test"]), stage("02-other", other)]
    r = make(tmp_path, stages)
    assert r.run() == 0
    assert runs(t) == 0 and runs(f) == 0
    assert runs(v) == 1 and runs(other) == 1             # independent stages still run
    skipped = {d["id"]: d["reason"] for d in r.skipped}
    assert "allow-test" in skipped["01-test"] and "01-test" in skipped["01-figures"]


def test_test_stage_never_runs_before_val_marker(tmp_path):
    v, t = tmp_path / "val.done", tmp_path / "test.done"
    s = stage("01-test", t, kind="test", val_marker=lambda c: v)     # no needs: the marker is the barrier
    r = make(tmp_path, [s], allow_test=True)
    r.run()
    assert runs(t) == 0 and "val marker" in r.skipped[0]["reason"]
    v.write_text("{}")
    assert make(tmp_path, [s], allow_test=True).run() == 0 and runs(t) == 1


def test_failed_stage_skips_only_its_dependants(tmp_path):
    a, b, c, d = (tmp_path / n for n in ("a", "b", "c", "d"))
    stages = [stage("a", a, cmd=fail_cmd(a)), stage("b", b, needs=["a"]), stage("c", c, needs=["b"]),
              stage("d", d)]
    r = make(tmp_path, stages)
    assert r.run() == 1
    assert [x["id"] for x in r.failed] == ["a"] and [x["id"] for x in r.skipped] == ["b", "c"]
    assert runs(b) == 0 and runs(c) == 0 and runs(d) == 1
    assert runs(a) == 1                                   # an eval stage is not retried


def test_training_stage_gets_one_retry(tmp_path):
    out = tmp_path / "results" / "02" / "seed2"
    counter = tmp_path / "count"
    cmd = [PY, "-c", f"import json, pathlib, sys; c = pathlib.Path({str(counter)!r}); n = int(c.read_text()) if c.exists() else 0; "
                     f"c.write_text(str(n + 1)); d = pathlib.Path({str(out)!r}); d.mkdir(parents=True, exist_ok=True); "
                     f"(d / 'best.pt').write_text('x'); sys.exit(1) if n == 0 else "
                     f"(d / 'run.json').write_text(json.dumps({{'stop_reason': 'early_stop'}}))"]
    s = Stage("02-train", "train", done=lambda c: rn.run_json_done(out), cmd=lambda c: cmd,
              partial_dirs=lambda c: [out])
    assert make(tmp_path, [s]).run() == 0
    assert counter.read_text() == "2"
    assert len(list(out.parent.glob("seed2.partial-*"))) == 1     # the failed attempt was set aside
    assert [e["event"] for e in events(tmp_path)].count("retry") == 1


def test_training_fails_after_one_retry_and_partial_dir_is_moved(tmp_path):
    out = tmp_path / "results" / "02" / "seed3"
    cmd = [PY, "-c", f"import pathlib, sys; d = pathlib.Path({str(out)!r}); d.mkdir(parents=True, exist_ok=True); "
                     f"(d / 'best.pt').write_text('x'); open({str(tmp_path / 'n')!r}, 'a').write('x'); sys.exit(3)"]
    s = Stage("02-train", "train", done=lambda c: rn.run_json_done(out), cmd=lambda c: cmd,
              partial_dirs=lambda c: [out])
    r = make(tmp_path, [s])
    assert r.run() == 1
    assert (tmp_path / "n").read_text() == "xx" and r.failed[0]["reason"] == "exit 3"
    assert not out.exists()                               # no partial best.pt is left for a later stage


def test_test_stage_is_never_retried(tmp_path):
    v, t, dep = tmp_path / "val.done", tmp_path / "test.done", tmp_path / "dep.done"
    v.write_text("{}")
    stages = [stage("01-test", t, kind="test", cmd=fail_cmd(t, 2), val_marker=lambda c: v),
              stage("01-figures", dep, needs=["01-test"])]
    r = make(tmp_path, stages, allow_test=True)
    assert r.run() == 1
    assert runs(t) == 1 and runs(dep) == 0
    assert r.failed == [{"id": "01-test", "reason": "exit 2"}] and r.skipped[0]["id"] == "01-figures"
    assert "retry" not in [e["event"] for e in events(tmp_path)]


def test_runner_refuses_rerun_reason_in_a_test_command(tmp_path):
    v, t = tmp_path / "val.done", tmp_path / "test.done"
    v.write_text("{}")
    s = stage("01-test", t, kind="test", cmd=write_marker(t) + ["--rerun-reason", "x"], val_marker=lambda c: v)
    r = make(tmp_path, [s], allow_test=True)
    assert r.run() == 1 and runs(t) == 0 and "rerun-reason" in r.failed[0]["reason"]


def test_test_lock_without_marker_is_failed_not_started(tmp_path):
    v, t, lock = tmp_path / "val.done", tmp_path / "test.done", tmp_path / "test_lock.json"
    v.write_text("{}")
    lock.write_text("{}")
    s = stage("01-test", t, kind="test", val_marker=lambda c: v, lock_file=lambda c: lock)
    r = make(tmp_path, [s], allow_test=True)
    assert r.run() == 1 and runs(t) == 0 and "test lock" in r.failed[0]["reason"]


def test_deadline_stops_before_a_long_stage(tmp_path):
    short, long_, after, summ = (tmp_path / n for n in ("short", "long", "after", "summary"))
    now = time.time()
    stages = [stage("short", short, est=5), stage("long", long_, est=120), stage("after", after, needs=["long"]),
              stage("summary", summ, kind="summary", est=1)]
    r = make(tmp_path, stages, deadline=now + 30 * 60, now=lambda: now)
    assert r.run() == 0
    assert runs(short) == 1 and runs(long_) == 0 and runs(after) == 0 and runs(summ) == 1
    assert r.skipped[0]["reason"].startswith("deadline")


def dead_pid() -> int:
    p = subprocess.Popen([PY, "-c", "pass"])
    p.wait()
    return p.pid


def stale_status(d: Path, pid: int) -> None:
    d.mkdir(parents=True, exist_ok=True)
    old = (datetime.now(timezone.utc) - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (d / "status.json").write_text(json.dumps({"state": "running", "pid": pid, "host": os.uname().nodename,
                                               "last_update": old, "stage": "test"}))


def test_stale_status_of_a_test_stage_counts_as_failed(tmp_path):
    v, t, sdir = tmp_path / "val.done", tmp_path / "test.done", tmp_path / "results" / "01" / "test"
    v.write_text("{}")
    stale_status(sdir, dead_pid())
    s = stage("01-test", t, kind="test", val_marker=lambda c: v, status_file=lambda c: sdir / "status.json")
    r = make(tmp_path, [s], allow_test=True)
    assert r.run() == 1 and runs(t) == 0 and "stale" in r.failed[0]["reason"]
    assert json.loads((sdir / "status.json").read_text())["state"] == "failed"


def test_stale_status_of_an_eval_stage_is_recorded_then_run(tmp_path):
    m, sdir = tmp_path / "val.done", tmp_path / "results" / "01" / "val"
    stale_status(sdir, dead_pid())
    s = stage("01-val", m, status_file=lambda c: sdir / "status.json")
    assert make(tmp_path, [s]).run() == 0 and runs(m) == 1
    assert "stale" in [e["event"] for e in events(tmp_path)]


def test_live_earlier_start_is_awaited_not_duplicated(tmp_path):
    m, sdir = tmp_path / "val.done", tmp_path / "results" / "01" / "val"
    sdir.mkdir(parents=True)
    child = subprocess.Popen([PY, "-c", f"import time, pathlib; time.sleep(1); pathlib.Path({str(m)!r}).write_text('{{}}')"])
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (sdir / "status.json").write_text(json.dumps({"state": "running", "pid": child.pid, "host": os.uname().nodename,
                                                  "last_update": now}))
    s = stage("01-val", m, status_file=lambda c: sdir / "status.json")
    assert make(tmp_path, [s]).run() == 0
    child.wait()
    assert runs(m) == 0 and m.is_file()                  # the runner waited and did not start a second copy


def test_each_stage_runs_in_its_own_session_with_logs(tmp_path):
    out = tmp_path / "sid.txt"
    code = (f"import os, sys; print('hello'); print('err', file=sys.stderr); "
            f"open({str(out)!r}, 'w').write(str(os.getsid(0) == os.getpid()) + ' ' + str(sys.stdin.read() == ''))")
    m = tmp_path / "m"
    s = Stage("01-val", "eval", done=lambda c: out.exists(), cmd=lambda c: [PY, "-c", code],
              log_dir=lambda c: tmp_path / "results" / "01" / "val")
    assert make(tmp_path, [s]).run() == 0
    assert out.read_text() == "True True"                # new session leader; stdin closed (empty)
    log = tmp_path / "results" / "_runner" / "logs" / "01_01-val.log"
    run_log = tmp_path / "results" / "01" / "val" / "run.log"
    assert "hello" in log.read_text() and "err" in log.read_text() and os.path.samefile(log, run_log)
    ev = events(tmp_path)
    assert [e["event"] for e in ev if e.get("id") == "01-val"] == ["start", "end"]
    assert ev[-1]["event"] == "runner_end" and all("git_sha" in e for e in ev)
    st = json.loads((tmp_path / "results" / "_runner" / "status.json").read_text())
    assert {"current", "finished", "failed", "skipped", "measured_minutes", "projected_end"} <= st.keys()
    assert "01-val" in st["measured_minutes"] and st["current"] is None
    del m


def test_exit_zero_without_marker_is_a_failure(tmp_path):
    m = tmp_path / "m"
    s = Stage("01-val", "eval", done=lambda c: m.exists(), cmd=lambda c: [PY, "-c", "pass"])
    r = make(tmp_path, [s])
    assert r.run() == 1 and r.failed[0]["reason"] == "exit 0 but no done marker"


def test_always_stages_succeed_on_exit_zero_without_marker(tmp_path):
    out = tmp_path / "summary.json"
    s = Stage("summary", "summary", done=lambda c: False, always=True,
              cmd=lambda c: [PY, "-c", f"open({str(out)!r}, 'a').write('x')"])
    r = make(tmp_path, [s])
    assert r.run() == 0 and r.finished == ["summary"] and r.failed == []
    assert make(tmp_path, [s]).run() == 0 and out.read_text() == "xx"   # runs again at every start


def test_real_summary_and_backup_stages_always_run(tmp_path):
    by = {s.id: s for s in build_stages(Ctx(root=tmp_path / "results"))}
    assert by["summary"].always and by["backup"].always and not by["01-val"].always


def test_backup_failure_does_not_fail_the_night(tmp_path):
    m = tmp_path / "m"
    stages = [stage("a", m), Stage("backup", "backup", done=lambda c: False, cmd=lambda c: [PY, "-c", "raise SystemExit(1)"])]
    r = make(tmp_path, stages)
    assert r.run() == 0 and r.failed[0]["id"] == "backup"


def test_launcher_starts_a_new_detached_session(tmp_path, monkeypatch):
    calls = {}

    class FakeProc:
        pid = 4242

    def fake_popen(cmd, **kw):
        calls["cmd"], calls["kw"] = cmd, kw
        return FakeProc()

    monkeypatch.setattr(rn.shutil, "which", lambda name: "/usr/bin/caffeinate" if name == "caffeinate" else None)
    root = tmp_path / "results"
    assert launch_detached(["--detach", "--allow-test", "--deadline", "08:00"], root, popen=fake_popen) == 0
    cmd, kw = calls["cmd"], calls["kw"]
    assert cmd[:2] == ["/usr/bin/caffeinate", "-i"] and cmd[3].endswith("scripts/run_all.py")
    assert "--detach" not in cmd and "--allow-test" in cmd and cmd[-2:] == ["--results-root", str(root)]
    assert kw["start_new_session"] is True and kw["stdin"] is subprocess.DEVNULL
    assert kw["stderr"] is subprocess.STDOUT
    assert (root / "_runner" / "runner.pid").read_text().strip() == "4242"


def test_backup_copies_and_checks_checkpoints(tmp_path):
    root, dest = tmp_path / "results", tmp_path / "backup"
    for d in ("01-baseline-confidence/seed1", "03-ensemble-vs-mc-dropout/seed2"):
        (root / d).mkdir(parents=True)
        (root / d / "best.pt").write_bytes(os.urandom(64))
        (root / d / "run.json").write_text(json.dumps({"checkpoint_sha256": rn.sha256_file(root / d / "best.pt")}))
    (root / "summary").mkdir()
    (root / "summary" / "summary.json").write_text("{}")
    info = rn.backup(root, dest)
    assert info["ok"] and info["rsync_exit_code"] == 0 and len(info["checkpoints"]) == 2
    assert all(c["match"] and c["run_json_match"] for c in info["checkpoints"])
    assert info["files"] == 5 and info["bytes"] > 128     # 2 best.pt + 2 run.json + summary.json
    assert (dest / "summary" / "summary.json").exists()
    assert json.loads((dest / "backup.done.json").read_text())["files"] == 5
    assert (root / "_runner" / "backup.done.json").exists()
    (dest / "01-baseline-confidence" / "seed1" / "best.pt").write_bytes(b"changed")
    (root / "01-baseline-confidence" / "seed1" / "best.pt").touch()
    assert rn.backup_main(["--results-root", str(root), "--backup-dir", str(dest)]) == 0  # rsync repairs it


def test_parse_deadline_is_the_next_morning():
    evening = datetime(2026, 12, 2, 22, 0).timestamp()
    assert datetime.fromtimestamp(parse_deadline("08:00", evening)) == datetime(2026, 12, 3, 8, 0)
    assert datetime.fromtimestamp(parse_deadline("23:30", evening)) == datetime(2026, 12, 2, 23, 30)


# ---------------------------------------------------------------- the real stage list

def test_real_stage_list_order_and_test_safety(tmp_path):
    ctx = Ctx(root=tmp_path / "results")
    stages = build_stages(ctx)
    ids = [s.id for s in stages]
    assert len(ids) == len(set(ids)) == 33
    assert ids[0] == "01-train-s1" and ids[-2:] == ["summary", "backup"]
    seen = set()
    for s in stages:
        assert set(s.needs) <= seen, f"{s.id} needs a later stage"
        seen.add(s.id)
        if s.kind != "internal":
            cmd = s.cmd(ctx)
            assert not any("rerun-reason" in a for a in cmd)
            assert cmd[0] == sys.executable
        if s.test:
            assert s.val_marker is not None and s.lock_file is not None
    tests = [s.id for s in stages if s.test]
    assert tests == ["01-test", "02-test", "03-test", "04-test", "06-test"]
    order = {sid: i for i, sid in enumerate(ids)}
    for a, b in [("01-val", "03-val"), ("01-test", "03-test"), ("02-test", "03-test"), ("03-test", "04-test"),
                 ("03-test", "05-figures"), ("04-fit", "06-thresholds"), ("04-test", "06-test"),
                 ("03-ensemble-size", "03-train-s2"), ("02-train-seeds", "02-val")]:
        assert order[a] < order[b]
    by = {s.id: s for s in stages}
    assert {"01-test", "02-test"} <= set(by["03-test"].needs) and "03-test" in by["04-test"].needs
    assert "04-fit" in by["06-thresholds"].needs and "04-test" in by["06-test"].needs
    assert [s for s in stages if s.kind == "train"][0].cmd(ctx)[:2] == [sys.executable, "scripts/train.py"]
    assert "--device" in by["02-val"].cmd(ctx) and "mps" in by["06-test"].cmd(ctx)


def test_ensemble_size_is_five_and_written_once(tmp_path):
    ctx = Ctx(root=tmp_path / "results")
    rn.write_ensemble_size(ctx)
    p = ctx.r(rn.E03, "ensemble_size.json")
    assert json.loads(p.read_text())["M"] == 5 and "5.1" in json.loads(p.read_text())["reason"]
    p.write_text(json.dumps({"M": 3}))
    rn.write_ensemble_size(ctx)
    assert json.loads(p.read_text())["M"] == 3            # never overwritten


def test_training_estimate_uses_measured_runs(tmp_path):
    ctx = Ctx(root=tmp_path / "results")
    assert ctx.train_min() == rn.DEFAULT_TRAIN_MIN
    d = ctx.r(rn.E01, "seed1")
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"stop_reason": "early_stop", "total_wall_seconds": 1200}))
    probe = ctx.r(rn.E01, "probe")
    probe.mkdir()
    (probe / "run.json").write_text(json.dumps({"stop_reason": "epoch_cap", "total_wall_seconds": 60}))
    assert ctx.train_min() == pytest.approx(20.0)        # the probe is not a training stage


def test_plan_lists_every_stage_and_writes_nothing(tmp_path, capsys):
    root = tmp_path / "results"
    d = root / rn.E01 / "seed1"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"stop_reason": "early_stop", "total_wall_seconds": 1100}))
    assert rn.main(["--plan", "--results-root", str(root), "--allow-test"]) == 0
    out = capsys.readouterr().out
    assert all(s.id in out for s in build_stages(Ctx(root=root)))
    assert "projected end" in out and "01-train-s1" in out.splitlines()[2] and "done" in out.splitlines()[2]
    assert sorted(p.name for p in root.iterdir()) == [rn.E01]   # --plan wrote nothing


def test_estimates_follow_the_chosen_pass_count(tmp_path):
    ctx = Ctx(root=tmp_path / "results")
    by = {s.id: s for s in build_stages(ctx)}
    assert by["06-test"].estimate(ctx) == pytest.approx(20 * 26 * 10 / 60)      # T = 20 before selection
    sel = ctx.r(rn.E02, "selection.json")
    sel.parent.mkdir(parents=True)
    sel.write_text(json.dumps({"dropout_p": 0.3, "T": 50}))
    assert by["06-test"].estimate(ctx) == pytest.approx(20 * 56 * 10 / 60)
    assert by["02-test"].estimate(ctx) == pytest.approx(3 * 50 * 10 / 60)
