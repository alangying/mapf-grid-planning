"""优先级规划：按顺序逐个规划，后面的避开前面已定的路径。"""

import random
import time
from collections.abc import Sequence

from mapf_grid.grid import Cell, Path, bfs_distances
from mapf_grid.models import (
    Constraints,
    Instance,
    PlanningTimeout,
    PlanResult,
)
from mapf_grid.planners.space_time_astar import space_time_astar

RANDOM = "random"
LONGEST_FIRST = "longest_first"
SHORTEST_FIRST = "shortest_first"
ORDERS = (RANDOM, LONGEST_FIRST, SHORTEST_FIRST)


def plan(instance: Instance, time_limit_s: float, *, order: str) -> PlanResult:
    """按优先级顺序规划所有智能体。

    先规划的智能体不会给后面的让路，所以 "no_solution" 只表示按
    这个顺序没有找到解，实例本身可能有解。

    Args:
        instance: 要规划的实例。
        time_limit_s: 时限，单位为秒，包含启发值的计算时间。
        order: 优先级顺序，取值见 ORDERS。随机顺序由实例的种子决定。

    Returns:
        规划结果，路径按智能体编号排列。超时时 expanded 不含最后
        一次没有完成的搜索，是一个下限。

    Raises:
        ValueError: 优先级顺序未知。
    """
    if order not in ORDERS:
        raise ValueError(f"Unknown order {order!r}, choose from {ORDERS}")
    deadline = time.perf_counter() + time_limit_s
    heuristics = [bfs_distances(instance.grid, g) for g in instance.goals]
    distances = []
    for start, heuristic in zip(instance.starts, heuristics, strict=True):
        if start not in heuristic:
            return PlanResult("no_solution", None, 0)
        distances.append(heuristic[start])

    paths: dict[int, Path] = {}
    vertex: set[tuple[Cell, int]] = set()
    edge: set[tuple[Cell, Cell, int]] = set()
    parked: dict[Cell, int] = {}
    expanded = 0
    for agent in _priority_order(distances, order, instance.seed):
        constraints = Constraints(frozenset(vertex), frozenset(edge), parked)
        try:
            path, nodes = space_time_astar(
                instance.grid,
                instance.starts[agent],
                instance.goals[agent],
                heuristics[agent],
                constraints,
                deadline,
            )
        except PlanningTimeout:
            return PlanResult("timeout", None, expanded)
        expanded += nodes
        if path is None:
            return PlanResult("no_solution", None, expanded)
        paths[agent] = path

        # 后面的智能体要避开这条路径：不能同时在同一格，不能对向
        # 交换（所以边要反过来），也不能进入它停下的终点。
        arrival = len(path) - 1
        vertex.update((cell, now) for now, cell in enumerate(path))
        edge.update(
            (path[now], path[now - 1], now) for now in range(1, len(path))
        )
        parked[path[-1]] = arrival
    return PlanResult(
        "ok", [paths[agent] for agent in range(len(paths))], expanded
    )


def _priority_order(
    distances: Sequence[int], order: str, seed: int
) -> list[int]:
    """返回规划的先后次序，排在前面的优先级高。

    Args:
        distances: 各智能体从起点到终点的最短步数。
        order: 优先级顺序，取值见 ORDERS。
        seed: 实例的种子，只影响随机顺序。

    Returns:
        智能体编号的排列。距离相同时，编号小的在前。
    """
    agents = list(range(len(distances)))
    if order == RANDOM:
        # 加前缀，避免与生成实例时使用同一串随机数。
        random.Random(f"priority-{seed}").shuffle(agents)
    elif order == LONGEST_FIRST:
        agents.sort(key=lambda agent: -distances[agent])
    else:
        agents.sort(key=lambda agent: distances[agent])
    return agents
