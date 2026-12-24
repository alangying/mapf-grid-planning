"""独立 A* 基线：每个智能体单独规划，不考虑其他智能体。"""

import heapq
import time
from collections.abc import Mapping
from itertools import count

from mapf_grid.grid import Cell, Grid, Path, bfs_distances
from mapf_grid.models import Instance, PlanResult, PlanStatus


def plan(
    instance: Instance, time_limit_s: float, **params: object
) -> PlanResult:
    """为每个智能体单独求一条最短路径。

    返回的路径之间可能有冲突，是否成功由指标模块判断。

    Args:
        instance: 要规划的实例。
        time_limit_s: 时限，单位为秒，包含启发值的计算时间。
        **params: 为统一接口保留，本方法不接受任何额外参数。

    Returns:
        规划结果。任何一个智能体到不了终点时，状态为
        "no_solution"；超过时限时，状态为 "timeout"。

    Raises:
        TypeError: 传入了额外参数。
    """
    if params:
        raise TypeError(f"Unexpected parameters: {sorted(params)}")
    deadline = time.perf_counter() + time_limit_s
    paths: list[Path] = []
    expanded = 0
    for start, goal in zip(instance.starts, instance.goals, strict=True):
        heuristic = bfs_distances(instance.grid, goal)
        status, path, nodes = _astar(
            instance.grid, start, goal, heuristic, deadline
        )
        expanded += nodes
        if path is None:
            return PlanResult(status, None, expanded)
        paths.append(path)
    return PlanResult("ok", paths, expanded)


def _astar(
    grid: Grid,
    start: Cell,
    goal: Cell,
    heuristic: Mapping[Cell, int],
    deadline: float,
) -> tuple[PlanStatus, Path | None, int]:
    """用 A* 求单个智能体的最短路径。

    Args:
        grid: 栅格地图。
        start: 起点。
        goal: 终点。
        heuristic: 格子到终点的估计步数，必须满足一致性，并包含
            所有能到终点的格子。起点不在其中表示到不了终点。
        deadline: 截止时刻，与 time.perf_counter() 使用同一时钟。

    Returns:
        状态、路径和扩展节点数。状态不是 "ok" 时路径为 None。
    """
    if start not in heuristic:
        return "no_solution", None, 0
    # 堆元素为 (f, h, 入队序号, 格子)：f 相同时先取 h 小的，再按
    # 入队顺序，保证结果可以复现。
    order = count()
    open_heap = [(heuristic[start], heuristic[start], next(order), start)]
    cost = {start: 0}
    parent: dict[Cell, Cell] = {}
    closed: set[Cell] = set()
    while open_heap:
        if time.perf_counter() >= deadline:
            return "timeout", None, len(closed)
        cell = heapq.heappop(open_heap)[-1]
        if cell in closed:
            continue  # 找到更短路径后留下的旧记录。
        closed.add(cell)
        if cell == goal:
            return "ok", _rebuild_path(parent, goal), len(closed)
        new_cost = cost[cell] + 1
        for neighbor in grid.neighbors(cell):
            if neighbor in cost and new_cost >= cost[neighbor]:
                continue
            cost[neighbor] = new_cost
            parent[neighbor] = cell
            h = heuristic[neighbor]
            heapq.heappush(open_heap, (new_cost + h, h, next(order), neighbor))
    return "no_solution", None, len(closed)


def _rebuild_path(parent: Mapping[Cell, Cell], goal: Cell) -> Path:
    """沿前驱从终点回溯，得到从起点到终点的路径。"""
    path = [goal]
    while path[-1] in parent:
        path.append(parent[path[-1]])
    path.reverse()
    return path
