"""检查实验配置的读取和校验。"""

from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from mapf_grid.config import (
    ORDER_NAMES,
    ConfigError,
    RunSpec,
    load_config,
    parse_config,
)
from mapf_grid.instances import make_instance

CONFIG_DIR = Path(__file__).parents[2] / "configs"


def make_data(**changes: Any) -> dict[str, Any]:
    """返回一份合法的配置内容，可以替换其中的字段。"""
    data = {
        "experiment": "test",
        "time_limit_s": 10,
        "seeds": {"first": 0, "last": 1},
        "num_agents": [4],
        "maps": [{"name": "random", "density": 0.2}, {"name": "room"}],
        "methods": [
            {"name": "independent"},
            {"name": "prioritized", "order": "random"},
        ],
    }
    return data | changes


def test_parse_config_expands_every_combination() -> None:
    config = parse_config(make_data())
    assert config.experiment == "test"
    assert config.time_limit_s == 10.0
    # 2 种地图 x 1 种数量 x 2 个种子 x 2 种方法。
    assert len(config.runs) == len(set(config.runs)) == 8
    assert config.runs[1] == RunSpec(
        experiment="test",
        map_name="random",
        density=0.2,
        num_agents=4,
        seed=0,
        method="prioritized",
        order="random",
    )
    assert config.runs[-2] == RunSpec(
        experiment="test",
        map_name="room",
        density=None,
        num_agents=4,
        seed=1,
        method="independent",
        order=None,
    )


def test_parse_config_keeps_methods_of_one_instance_together() -> None:
    runs = parse_config(make_data()).runs
    for first, second in zip(runs[::2], runs[1::2], strict=True):
        assert (first.map_name, first.seed) == (second.map_name, second.seed)
        assert first.method != second.method


@pytest.mark.parametrize("field", sorted(make_data()))
def test_parse_config_rejects_missing_field(field: str) -> None:
    data = make_data()
    del data[field]
    with pytest.raises(ConfigError, match=rf"missing fields: \['{field}'\]"):
        parse_config(data)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"seed": 1}, r"unknown fields: \['seed'\]"),
        ({"experiment": " "}, "experiment must be"),
        ({"time_limit_s": 0}, "time_limit_s must be"),
        ({"time_limit_s": "10"}, "time_limit_s must be"),
        ({"time_limit_s": True}, "time_limit_s must be"),
        ({"time_limit_s": float("nan")}, "time_limit_s must be"),
        ({"seeds": [0, 1]}, "seeds must be a mapping"),
        ({"seeds": {"first": 0}}, r"seeds is missing fields: \['last'\]"),
        ({"seeds": {"first": 2, "last": 1}}, "first <= last"),
        ({"seeds": {"first": 0, "last": 1.5}}, "first <= last"),
        ({"num_agents": 4}, "num_agents must be a non-empty list"),
        ({"num_agents": []}, "num_agents must be a non-empty list"),
        ({"num_agents": [4, 0]}, r"num_agents\[1\] must be a positive"),
        ({"num_agents": [4, 4]}, r"num_agents\[1\] is a duplicate"),
        ({"maps": ["room"]}, r"maps\[0\] must be a mapping"),
        ({"maps": [{"name": "maze"}]}, r"maps\[0\].name must be one of"),
        ({"maps": [{"name": "random"}]}, r"missing fields: \['density'\]"),
        (
            {"maps": [{"name": "random", "density": 1}]},
            r"maps\[0\].density must be",
        ),
        (
            {"maps": [{"name": "room", "density": 0.2}]},
            r"\(room\) has unknown fields: \['density'\]",
        ),
        ({"methods": [{"name": "dfs"}]}, r"methods\[0\].name must be one of"),
        (
            {"methods": [{"name": "prioritized"}]},
            r"missing fields: \['order'\]",
        ),
        (
            {"methods": [{"name": "prioritized", "order": "longest"}]},
            r"methods\[0\].order must be one of",
        ),
        (
            {"methods": [{"name": "cbs", "order": "random"}]},
            r"\(cbs\) has unknown fields: \['order'\]",
        ),
    ],
)
def test_parse_config_rejects_invalid_content(
    changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_config(make_data(**changes))


@pytest.mark.parametrize(
    ("content", "message"),
    [("", "config must be a mapping"), ("maps: [", "Invalid YAML")],
)
def test_load_config_rejects_unusable_file(
    tmp_path: Path, content: str, message: str
) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(path)


@pytest.mark.parametrize(
    ("name", "runs_per_method"), [("main", 360), ("density", 80)]
)
def test_formal_configs_match_experiment_plan(
    name: str, runs_per_method: int
) -> None:
    config = load_config(CONFIG_DIR / f"{name}.yaml")
    assert config.experiment == name
    assert config.time_limit_s == 10
    assert Counter(run.method for run in config.runs) == {
        "independent": runs_per_method,
        "prioritized": runs_per_method,
        "cbs": runs_per_method,
    }
    # 开题表规定正式实验只用测试种子 100-119。
    assert {run.seed for run in config.runs} == set(range(100, 120))


def test_ablation_config_adds_other_orders_on_main_instances() -> None:
    config = load_config(CONFIG_DIR / "ablation.yaml")
    main = load_config(CONFIG_DIR / "main.yaml")
    assert config.experiment == "ablation"
    assert config.time_limit_s == main.time_limit_s
    # 主实验已有 longest_first，这里再跑会重复。
    assert {run.order for run in main.runs} == {None, "longest_first"}
    assert Counter((run.method, run.order) for run in config.runs) == {
        ("prioritized", "random"): 360,
        ("prioritized", "shortest_first"): 360,
    }
    # 实例必须完全相同，三种顺序才能比较。
    assert {
        (run.map_name, run.density, run.num_agents, run.seed)
        for run in config.runs
    } == {
        (run.map_name, run.density, run.num_agents, run.seed)
        for run in main.runs
    }


def test_order_dev_config_matches_main_except_seeds_and_methods() -> None:
    config = load_config(CONFIG_DIR / "order_dev.yaml")
    main = load_config(CONFIG_DIR / "main.yaml")
    assert config.experiment == "order_dev"
    assert config.time_limit_s == main.time_limit_s
    assert Counter((run.method, run.order) for run in config.runs) == {
        ("prioritized", order): 180 for order in ORDER_NAMES
    }
    # 选参数只能用开发种子，不能碰测试种子。
    assert {run.seed for run in config.runs} == set(range(10))
    assert {
        (run.map_name, run.density, run.num_agents) for run in config.runs
    } == {(run.map_name, run.density, run.num_agents) for run in main.runs}


def test_smoke_config_builds_instances_from_development_seeds() -> None:
    config = load_config(CONFIG_DIR / "smoke.yaml")
    assert {run.seed for run in config.runs} <= set(range(10))
    for run in config.runs:
        instance = make_instance(
            run.map_name, run.num_agents, run.seed, run.density
        )
        assert instance.num_agents == run.num_agents
