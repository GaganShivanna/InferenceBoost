"""Config layering.

The precedence rule (defaults < YAML < environment) is load-bearing: SLURM and
Colab override knobs through the environment, and a silent inversion would
make a benchmark measure something other than what its filename says.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from inferboost.config import AppConfig, deep_merge, load_config, load_yaml, resolve_config_path

pytestmark = pytest.mark.usefixtures("clean_env")


class TestDeepMerge:
    def test_overlay_wins_for_scalars(self) -> None:
        assert deep_merge({"a": 1, "b": 2}, {"b": 3}) == {"a": 1, "b": 3}

    def test_nested_dicts_merge_key_by_key(self) -> None:
        base = {"model": {"name": "qwen", "dtype": "auto"}}
        overlay = {"model": {"dtype": "float16"}}
        assert deep_merge(base, overlay) == {"model": {"name": "qwen", "dtype": "float16"}}

    def test_lists_are_replaced_not_appended(self) -> None:
        assert deep_merge({"xs": [1, 2]}, {"xs": [3]}) == {"xs": [3]}

    def test_inputs_are_not_mutated(self) -> None:
        base: dict[str, Any] = {"model": {"name": "qwen"}}
        deep_merge(base, {"model": {"name": "llama"}})
        assert base == {"model": {"name": "qwen"}}


class TestDefaults:
    def test_defaults_are_valid(self) -> None:
        config = AppConfig()
        assert config.model.name == "Qwen/Qwen2.5-0.5B-Instruct"
        assert config.cache.kind == "contiguous"
        assert config.sampling.temperature == 0.0
        assert config.optim.cuda_graphs is False

    def test_greedy_by_default(self) -> None:
        # Benchmarks compare token streams across configurations, which is only
        # meaningful if decoding is deterministic unless asked otherwise.
        assert AppConfig().sampling.temperature == 0.0


class TestPrecedence:
    def test_yaml_overrides_defaults(self, write_yaml: Any) -> None:
        path = write_yaml("a.yaml", {"model": {"dtype": "float16"}})
        config = load_config(path)
        assert config.model.dtype == "float16"
        assert config.model.name == AppConfig().model.name  # untouched key keeps its default

    def test_later_yaml_overrides_earlier(self, write_yaml: Any) -> None:
        first = write_yaml("a.yaml", {"model": {"dtype": "float16"}, "seed": 1})
        second = write_yaml("b.yaml", {"model": {"dtype": "bfloat16"}})
        config = load_config(first, second)
        assert config.model.dtype == "bfloat16"
        assert config.seed == 1

    def test_overrides_beat_yaml(self, write_yaml: Any) -> None:
        path = write_yaml("a.yaml", {"seed": 1})
        assert load_config(path, overrides={"seed": 99}).seed == 99

    def test_env_beats_yaml(self, write_yaml: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        path = write_yaml("a.yaml", {"seed": 1})
        monkeypatch.setenv("INFERBOOST_SEED", "42")
        assert load_config(path).seed == 42

    def test_env_beats_explicit_overrides(
        self, write_yaml: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = write_yaml("a.yaml", {"seed": 1})
        monkeypatch.setenv("INFERBOOST_SEED", "42")
        assert load_config(path, overrides={"seed": 99}).seed == 42

    def test_env_nested_delimiter(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INFERBOOST_MODEL__DTYPE", "float16")
        assert load_config().model.dtype == "float16"

    def test_env_does_not_clobber_siblings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INFERBOOST_MODEL__DTYPE", "float16")
        config = load_config()
        assert config.model.max_model_len == AppConfig().model.max_model_len


class TestValidation:
    def test_unknown_key_is_rejected(self, write_yaml: Any) -> None:
        # A typo must fail loudly; silently ignoring it produces a run that
        # does not test what it claims to.
        path = write_yaml("a.yaml", {"modle": {"dtype": "float16"}})
        with pytest.raises(ValidationError):
            load_config(path)

    def test_unknown_nested_key_is_rejected(self, write_yaml: Any) -> None:
        path = write_yaml("a.yaml", {"model": {"dtypee": "float16"}})
        with pytest.raises(ValidationError):
            load_config(path)

    def test_invalid_dtype_is_rejected(self, write_yaml: Any) -> None:
        path = write_yaml("a.yaml", {"model": {"dtype": "float8"}})
        with pytest.raises(ValidationError):
            load_config(path)

    def test_paged_block_size_must_be_power_of_two(self) -> None:
        with pytest.raises(ValidationError):
            AppConfig(cache={"kind": "paged", "block_size": 12})

    def test_contiguous_cache_ignores_power_of_two_rule(self) -> None:
        assert AppConfig(cache={"kind": "contiguous", "block_size": 12}).cache.block_size == 12

    def test_memory_fraction_bounds(self) -> None:
        with pytest.raises(ValidationError):
            AppConfig(cache={"memory_fraction": 1.5})

    def test_watermark_must_be_below_one(self) -> None:
        with pytest.raises(ValidationError):
            AppConfig(scheduler={"watermark": 1.0})


class TestResolution:
    def test_resolves_bare_name_against_category(self) -> None:
        assert resolve_config_path("base", category="engine").name == "base.yaml"

    def test_missing_config_names_what_it_searched(self) -> None:
        with pytest.raises(FileNotFoundError, match="looked in"):
            resolve_config_path("does-not-exist", category="engine")

    def test_non_mapping_yaml_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("- just\n- a list\n", encoding="utf-8")
        with pytest.raises(TypeError, match="mapping"):
            load_yaml(path)

    def test_shipped_configs_all_load(self) -> None:
        # Guards against a config file drifting out of sync with the schema.
        from inferboost.config import config_dir

        for path in sorted((config_dir() / "engine").glob("*.yaml")):
            load_config(path)


class TestSerialisation:
    def test_round_trips_through_dict(self, write_yaml: Any) -> None:
        path = write_yaml("a.yaml", {"model": {"dtype": "float16"}, "seed": 7})
        config = load_config(path)
        assert AppConfig(**config.to_dict()) == config

    def test_to_dict_is_json_serialisable(self) -> None:
        import json

        json.dumps(AppConfig().to_dict())
