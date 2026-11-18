import pytest

from detector.config import load_config


def test_defaults_without_file():
    cfg = load_config()
    assert cfg.model.max_len == 512
    assert cfg.eval.target_fpr == 0.01


def test_yaml_and_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("train:\n  epochs: 5\nmodel:\n  name: foo\n")
    cfg = load_config(p, ["train.lr=3e-5", "data.holdout_values=[a, b]"])
    assert cfg.train.epochs == 5
    assert cfg.model.name == "foo"
    assert cfg.train.lr == pytest.approx(3e-5)
    assert cfg.data.holdout_values == ["a", "b"]


def test_unknown_key_rejected():
    with pytest.raises(ValueError):
        load_config(None, ["train.learning_rate=1e-5"])


def test_bad_override_format():
    with pytest.raises(ValueError):
        load_config(None, ["epochs=3"])


def test_shipped_configs_load():
    load_config("configs/default.yaml")
    load_config("configs/smoke.yaml")
