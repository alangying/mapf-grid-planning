"""三种规划方法共用的数据结构。"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, get_args

from mapf_grid.grid import Cell, Grid, Path

PlanStatus = Literal["ok", "no_solution", "timeout"]


class PlanningTimeout(Exception):
    """单智能体搜索超过截止时间时抛出。"""


@dataclass(frozen=True)
class Instance:
    """一个多智能体路径规划实例。

    第 i 个智能体从 starts[i] 走到 goals[i]。

    Attributes:
        grid: 栅格地图。
        starts: 各智能体的起点，互不相同。
        goals: 各智能体的终点，互不相同。
        map_name: 地图类型名称，用于记录结果。
        seed: 生成该实例的随机种子。
    """

    grid: Grid
    starts: tuple[Cell, ...]
    goals: tuple[Cell, ...]
    map_name: str
    seed: int

    def __post_init__(self) -> None:
        """检查起点和终点是否合法，不检查两者是否连通。

        Raises:
            ValueError: 数量不一致、没有智能体、位置重复或位置不可用。
        """
        if len(self.starts) != len(self.goals):
            raise ValueError(
                f"Got {len(self.starts)} starts but {len(self.goals)} goals"
            )
        if not self.starts:
            raise ValueError("An instance needs at least one agent")
        for name, cells in (("starts", self.starts), ("goals", self.goals)):
            if len(set(cells)) != len(cells):
                raise ValueError(f"Duplicate cells in {name}: {cells}")
            unusable = [c for c in cells if not self.grid.is_free(c)]
            if unusable:
                raise ValueError(f"Not free cells in {name}: {unusable}")

    @property
    def num_agents(self) -> int:
        """智能体数量。"""
        return len(self.starts)


@dataclass(frozen=True)
class Constraints:
    """单个智能体规划时必须避开的位置和移动。

    Attributes:
        vertex: (格子, 时刻)，该时刻不能位于该格子。
        edge: (从, 到, 到达时刻)，不能在该时刻完成这次移动。
        parked: 格子到时刻的映射，从该时刻起格子一直被占用。
    """

    vertex: frozenset[tuple[Cell, int]] = frozenset()
    edge: frozenset[tuple[Cell, Cell, int]] = frozenset()
    parked: Mapping[Cell, int] = field(default_factory=dict)


@dataclass(frozen=True)
class PlanResult:
    """一次规划的结果。

    status 为 "ok" 只表示方法返回了路径。独立 A* 的路径可能有冲突，
    是否成功要由指标模块判断。

    Attributes:
        status: "ok"、"no_solution" 或 "timeout"。
        paths: 各智能体的路径，只有 status 为 "ok" 时才有。
        expanded: A* 或时空 A* 扩展的节点总数。
        high_level_nodes: CBS 上层扩展的节点数，其他方法为 0。
    """

    status: PlanStatus
    paths: list[Path] | None
    expanded: int
    high_level_nodes: int = 0

    def __post_init__(self) -> None:
        """检查状态取值，以及状态与路径是否一致。

        Raises:
            ValueError: 状态未知，或状态与是否有路径不一致。
        """
        if self.status not in get_args(PlanStatus):
            raise ValueError(f"Unknown plan status: {self.status!r}")
        if (self.status == "ok") != (self.paths is not None):
            raise ValueError(
                f"Paths must be given only when status is 'ok', "
                f"got status={self.status!r}"
            )
