"""Results summary (plan part 3 item 9): six experiment keys, "not run" for a missing headline, exit 0."""
import json
from pathlib import Path

from uncertainty_seg import summary as sm


def headline(root: Path, key: str, decision: str, cuts=()) -> None:
    run_dir = sm.EXPERIMENTS[key][0]
    p = root / run_dir / "test" / "headline.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"hypothesis": f"H{key}", "decision": decision, "cuts": list(cuts),
                             "metrics": {"aurc": {"value": 0.1, "ci_low": 0.05, "ci_high": 0.15}}}))


def png(path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(1, 1))
    fig.savefig(path)
    plt.close(fig)


def test_six_keys_when_one_headline_is_missing(tmp_path):
    root = tmp_path / "results"
    for k in ("01", "02", "03", "04", "05"):
        headline(root, k, f"H{k} supported", cuts=["severities 1-5"] if k == "05" else [])
    png(root / "01-baseline-confidence" / "seed1" / "figures" / "01-risk-coverage-clean-test.png")
    png(root / "04-temperature-scaling" / "figures" / "reliability.png")
    (root / "_runner").mkdir(parents=True)
    (root / "_runner" / "status.json").write_text(json.dumps(
        {"state": "failed", "failed": [{"id": "06-test", "reason": "exit 1"}],
         "skipped": [{"id": "06-figures", "reason": "needs 06-test"}]}))
    (root / "_runner" / "state.jsonl").write_text(
        json.dumps({"event": "end", "id": "01-val", "exit_code": 0, "minutes": 2.5}) + "\n"
        + json.dumps({"event": "end", "id": "06-test", "exit_code": 1, "minutes": 9.0}) + "\n")
    (root / "03-ensemble-vs-mc-dropout" / "ensemble_size.json").write_text(json.dumps({"M": 5}))

    assert sm.main(["--results-root", str(root)]) == 0
    s = json.loads((root / "summary" / "summary.json").read_text())
    assert sorted(s["experiments"]) == ["01", "02", "03", "04", "05", "06"]
    e6 = s["experiments"]["06"]
    assert e6["decision"] == "not run" and e6["failed_stage"] == "06-test" and e6["hypothesis"] == "H06"
    assert s["experiments"]["01"]["decision"] == "H01 supported"
    assert s["experiments"]["01"]["metrics"]["aurc"]["value"] == 0.1
    assert s["ensemble_size"] == 5 and s["timings"] == {"01-val": 2.5}
    assert s["cuts"] == ["05: severities 1-5"] and s["git_sha"] and s["created_utc"]
    figs = root / "summary" / "figures"
    assert (figs / "01-risk-coverage-clean-test.png").is_file() and (figs / "04-reliability.png").is_file()
    assert (figs / "00-headlines.png").is_file()
    assert s["experiments"]["04"]["figures"] == ["figures/04-reliability.png"]


def test_empty_results_root_gives_six_not_run_and_exit_zero(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    assert sm.main(["--results-root", str(root)]) == 0
    s = json.loads((root / "summary" / "summary.json").read_text())
    assert [e["decision"] for e in s["experiments"].values()] == ["not run"] * 6
    assert s["ensemble_size"] is None and s["timings"] == {}


def test_unreadable_headline_is_not_run(tmp_path):
    root = tmp_path / "results"
    p = root / "02-mc-dropout-vs-baseline" / "test" / "headline.json"
    p.parent.mkdir(parents=True)
    p.write_text("{broken")
    s = sm.build_summary(root)
    assert s["experiments"]["02"]["decision"] == "not run"
    assert s["experiments"]["02"]["reason"] == "headline.json unreadable"
