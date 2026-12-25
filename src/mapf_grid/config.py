"""读取实验配置，并展开成逐次运行的列表。"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import yaml

from mapf_grid.instances import MAP_NAMES, RANDOM_MAP

PRIORITIZED = "prioritized"
METHOD_NAMES = ("independent", PRIORITIZED, "cbs")
ORDER_NAMES = ("random", "longest_first", "shortest_first")


class ConfigError(ValueError):
    """配置缺字段、有多余字段或取值不合法时抛出。"""


@dataclass(frozen=True)
class RunSpec:
    """一次运行的全部条件。

    Attributes:
        experiment: 实验名。
        map_name: 地图类型，取值见 MAP_NAMES。
        density: 随机地图的障碍比例，其他地图为 None。
        num_agents: 智能体数量。
        seed: 实例的随机种子。
        method: 规划方法，取值见 METHOD_NAMES。
        order: 优先级规划的顺序，取值见 ORDER_NAMES，其他方法为 None。
    """

    experiment: str
    map_name: str
    density: float | None
    num_agents: int
    seed: int
    method: str
    order: str | None


@dataclass(frozen=True)
class ExperimentConfig:
    """一个实验的配置。

    Attributes:
        experiment: 实验名。
        time_limit_s: 单次运行的时限（秒）。
        runs: 全部运行，同一实例的各方法排在一起。
    """

    experiment: str
    time_limit_s: float
    runs: tuple[RunSpec, ...]


def load_config(path: str | Path) -> ExperimentConfig:
    """读取并检查 YAML 配置。

    Args:
        path: 配置文件路径。

    Returns:
        展开后的实验配置。

    Raises:
        ConfigError: 不是合法的 YAML，或内容不合要求。
        OSError: 文件无法读取。
    """
    content = Path(path).read_bytes()
    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML: {error}") from error
    return parse_config(data)


def parse_config(data: Any) -> ExperimentConfig:
    """检查配置内容，并把各项条件组合成逐次运行。

    Args:
        data: 从 YAML 读出的内容。

    Returns:
        展开后的实验配置。

    Raises:
        ConfigError: 内容不合要求，错误信息会指出具体字段。
    """
    fields = (
        "experiment",
        "time_limit_s",
        "seeds",
        "num_agents",
        "maps",
        "methods",
    )
    _check_fields(data, "config", required=fields)

    experiment = data["experiment"]
    if not isinstance(experiment, str) or not experiment.strip():
        raise ConfigError(
            f"experiment must be a non-empty string, got {experiment!r}"
        )
    time_limit_s = data["time_limit_s"]
    if not _is_number(time_limit_s) or time_limit_s <= 0:
        raise ConfigError(
            f"time_limit_s must be a positive number, got {time_limit_s!r}"
        )

    seeds = _parse_seeds(data["seeds"])
    agent_counts = _parse_list(data["num_agents"], "num_agents", _parse_count)
    maps = _parse_list(data["maps"], "maps", _parse_map)
    methods = _parse_list(data["methods"], "methods", _parse_method)

    runs = tuple(
        RunSpec(
            experiment=experiment,
            map_name=map_name,
            density=density,
            num_agents=num_agents,
            seed=seed,
            method=method,
            order=order,
        )
        for (map_name, density), num_agents, seed, (method, order) in product(
            maps, agent_counts, seeds, methods
        )
    )
    return ExperimentConfig(experiment, float(time_limit_s), runs)


def _check_fields(
    data: Any,
    where: str,
    required: Sequence[str],
    optional: Sequence[str] = (),
) -> None:
    """检查是否为映射，字段是否齐全且没有多余。"""
    if not isinstance(data, dict):
        raise ConfigError(f"{where} must be a mapping, got {data!r}")
    missing = [name for name in required if name not in data]
    if missing:
        raise ConfigError(f"{where} is missing fields: {missing}")
    # 多余的字段多半是拼写错误，不能忽略。
    unknown = [n for n in data if n not in required and n not in optional]
    if unknown:
        raise ConfigError(f"{where} has unknown fields: {unknown}")


def _is_int(value: Any) -> bool:
    """判断是否为整数。bool 是 int 的子类，要排除。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """判断是否为有限的数，排除 bool、inf 和 nan。"""
    return _is_int(value) or (
        isinstance(value, float) and math.isfinite(value)
    )


def _parse_seeds(data: Any) -> range:
    """把 first 和 last 转成种子范围，两端都包含。"""
    _check_fields(data, "seeds", required=("first", "last"))
    first, last = data["first"], data["last"]
    if not (_is_int(first) and _is_int(last) and 0 <= first <= last):
        raise ConfigError(
            "seeds must be integers with 0 <= first <= last, "
            f"got first={first!r}, last={last!r}"
        )
    return range(first, last + 1)


def _parse_list(
    data: Any, where: str, parse_item: Callable[[Any, str], Any]
) -> list[Any]:
    """逐项检查列表，不允许为空或有重复项。"""
    if not isinstance(data, list) or not data:
        raise ConfigError(f"{where} must be a non-empty list, got {data!r}")
    items = []
    for index, value in enumerate(data):
        item = parse_item(value, f"{where}[{index}]")
        if item in items:
            raise ConfigError(f"{where}[{index}] is a duplicate: {value!r}")
        items.append(item)
    return items


def _parse_count(data: Any, where: str) -> int:
    """检查智能体数量。"""
    if not _is_int(data) or data < 1:
        raise ConfigError(f"{where} must be a positive integer, got {data!r}")
    return data


def _parse_map(data: Any, where: str) -> tuple[str, float | None]:
    """检查地图类型，密度只有随机地图需要。"""
    _check_fields(data, where, required=("name",), optional=("density",))
    name = data["name"]
    if name not in MAP_NAMES:
        raise ConfigError(
            f"{where}.name must be one of {MAP_NAMES}, got {name!r}"
        )
    if name != RANDOM_MAP:
        _check_fields(data, f"{where} ({name})", required=("name",))
        return name, None
    _check_fields(data, f"{where} ({name})", required=("name", "density"))
    density = data["density"]
    if not _is_number(density) or not 0 <= density < 1:
        raise ConfigError(
            f"{where}.density must be a number in [0, 1), got {density!r}"
        )
    return name, float(density)


def _parse_method(data: Any, where: str) -> tuple[str, str | None]:
    """检查规划方法，顺序只有优先级规划需要。"""
    _check_fields(data, where, required=("name",), optional=("order",))
    name = data["name"]
    if name not in METHOD_NAMES:
        raise ConfigError(
            f"{where}.name must be one of {METHOD_NAMES}, got {name!r}"
        )
    if name != PRIORITIZED:
        _check_fields(data, f"{where} ({name})", required=("name",))
        return name, None
    _check_fields(data, f"{where} ({name})", required=("name", "order"))
    order = data["order"]
    if order not in ORDER_NAMES:
        raise ConfigError(
            f"{where}.order must be one of {ORDER_NAMES}, got {order!r}"
        )
    return name, order
