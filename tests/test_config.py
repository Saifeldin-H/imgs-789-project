from pathlib import Path

from uncertainty_seg.config import config_hash, load_config

REPO = Path(__file__).resolve().parents[1]
CFG = REPO / "configs" / "01-baseline-confidence.yaml"


def test_experiment_01_values(monkeypatch):
    monkeypatch.delenv("ISIC_DATA_ROOT", raising=False)
    c = load_config(CFG)
    assert c["train"]["batch_size"] == 16
    assert c["train"]["lr"] == 1e-4
    assert c["train"]["weight_decay"] == 1e-4
    assert c["train"]["early_stop_patience"] == 15
    assert c["train"]["max_epochs"] == 100
    assert c["train"]["lr_plateau"] == {"factor": 0.5, "patience": 5}
    assert c["data"]["split_sizes"] == {"train": 1500, "val": 547, "test": 547}
    assert c["metrics"]["calibration"]["ece_bins"] == 15
    assert c["statistics"]["bootstrap_resamples"] == 10000
    assert c["methods"]["deterministic"]["seeds"] == [1]
    assert c["output_dir"] == "results/01-baseline-confidence"
    assert "base" not in c
    assert c["data"]["root"] == "data/raw"


def test_step_0_keys_exist(monkeypatch):
    monkeypatch.delenv("ISIC_DATA_ROOT", raising=False)
    c = load_config(CFG)
    assert c["data"]["augment"]["rotate90_p"] == 0.5
    assert c["data"]["augment"]["affine_p"] == 0.5
    assert c["data"]["augment"]["elastic_p"] == 0.5
    assert c["data"]["augment"]["elastic_params"]["sigma_px"] == 5
    assert c["data"]["split_grouping"] == "lesion_if_available"
    assert c["metrics"]["hd95"]["both_empty_px"] == 0
    assert c["metrics"]["hd95"]["one_empty_px"] == 362
    assert c["metrics"]["selective"]["coverage_index"] == "ceil_integer"
    assert c["statistics"]["bootstrap_seed"] == 42
    assert c["train"]["improvement"] == {"threshold": 1e-4, "mode": "abs"}
    assert c["eval"]["calibration_metrics"] == ["nll", "brier", "ece"]


def test_isic_data_root_override(monkeypatch):
    monkeypatch.setenv("ISIC_DATA_ROOT", "/tmp/x")
    assert load_config(CFG)["data"]["root"] == "/tmp/x"


def test_deep_merge_keeps_sibling_keys(tmp_path):
    (tmp_path / "b.yaml").write_text("a: {x: 1, y: 2}\nl: [1, 2]\n")
    (tmp_path / "e.yaml").write_text("base: b.yaml\na: {y: 3}\nl: [9]\n")
    c = load_config(tmp_path / "e.yaml")
    assert c == {"a": {"x": 1, "y": 3}, "l": [9]}


def test_config_hash_is_canonical():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})
    assert len(config_hash({})) == 64
