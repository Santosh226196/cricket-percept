"""Configuration loading and the shipped YAML files."""

from __future__ import annotations

import pytest

from cricketvision.config import Config, env_override, load_config, resolve_path
from cricketvision.constants import CONFIG_DIR, PROJECT_ROOT

SHIPPED_CONFIGS = ["detection", "training", "inference", "shots"]


@pytest.mark.parametrize("name", SHIPPED_CONFIGS)
def test_shipped_configs_load(name: str) -> None:
    cfg = load_config(name)
    assert isinstance(cfg, Config)
    assert len(cfg) > 0
    assert cfg.source == CONFIG_DIR / f"{name}.yaml"


def test_dotted_get_and_default() -> None:
    cfg = Config({"ball": {"kalman": {"process_noise": 12.0}}})
    assert cfg.get("ball.kalman.process_noise") == 12.0
    assert cfg.get("ball.kalman.missing", 3) == 3
    # A missing intermediate key must return the default, not raise.
    assert cfg.get("nothing.here.at.all", "fallback") == "fallback"


def test_section_returns_config_even_when_absent() -> None:
    cfg = Config({"a": {"b": 1}})
    assert cfg.section("a").get("b") == 1
    empty = cfg.section("does.not.exist")
    assert isinstance(empty, Config)
    assert len(empty) == 0


def test_getitem_raises_for_missing_key() -> None:
    with pytest.raises(KeyError):
        Config({})["nope"]


def test_merged_is_deep_and_non_mutating() -> None:
    base = Config({"a": {"x": 1, "y": 2}, "b": 3})
    merged = base.merged({"a": {"y": 20, "z": 30}})
    assert merged.get("a.x") == 1  # untouched sibling survives
    assert merged.get("a.y") == 20
    assert merged.get("a.z") == 30
    assert base.get("a.y") == 2  # original unchanged


def test_env_override_coerces_types(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CV_TEST_DEVICE", "cpu")
    monkeypatch.setenv("CV_TEST_ENABLED", "false")
    monkeypatch.setenv("CV_TEST_EPOCHS", "42")
    monkeypatch.setenv("CV_TEST_LR", "0.001")

    cfg = env_override(
        Config({"device": "cuda:0", "shots": {"enabled": True}}),
        {
            "CV_TEST_DEVICE": "device",
            "CV_TEST_ENABLED": "shots.enabled",
            "CV_TEST_EPOCHS": "train.epochs",
            "CV_TEST_LR": "train.lr",
        },
    )
    assert cfg.get("device") == "cpu"
    assert cfg.get("shots.enabled") is False
    assert cfg.get("train.epochs") == 42
    assert cfg.get("train.lr") == pytest.approx(0.001)


def test_env_override_ignores_unset_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CV_DEFINITELY_UNSET", raising=False)
    cfg = Config({"device": "cuda:0"})
    assert env_override(cfg, {"CV_DEFINITELY_UNSET": "device"}).get("device") == "cuda:0"


def test_resolve_path_is_relative_to_project_root() -> None:
    resolved = resolve_path("models/detector/best.pt")
    assert resolved == PROJECT_ROOT / "models" / "detector" / "best.pt"
    assert resolved.is_absolute()


def test_resolve_path_handles_empty_values() -> None:
    assert resolve_path(None) is None
    assert resolve_path("") is None
    assert resolve_path("null") is None


def test_resolve_path_must_exist_raises() -> None:
    with pytest.raises(FileNotFoundError):
        resolve_path("does/not/exist.pt", must_exist=True)


def test_load_config_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("no_such_config")


def test_load_config_rejects_non_mapping(tmp_path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)


def test_inference_config_declares_every_pipeline_stage() -> None:
    """The pipeline reads these keys; a rename here breaks it silently."""
    cfg = load_config("inference")
    for section in ("detection", "tracking", "ball", "pose", "shots", "events", "output"):
        assert len(cfg.section(section)) > 0, f"inference.yaml is missing '{section}'"


def test_training_config_lists_experiments() -> None:
    """Spec section 14 requires controlled experiments, not one training run."""
    cfg = load_config("training")
    experiments = cfg.section("experiments")
    assert len(experiments) > 0, "training.yaml must define experiments"
    assert "E1" in experiments
    assert len(experiments) >= 4, "spec section 14 asks for at least four experiments"
    for name in experiments:
        assert experiments.get(f"{name}.model"), f"experiment {name} has no model"
