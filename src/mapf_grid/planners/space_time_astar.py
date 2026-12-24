"""时空 A*：在满足约束的前提下，求单个智能体的最短路径。

优先级规划和 CBS 都用它做单智能体搜索。
"""

import heapq
import time
from collections.abc import Mapping
from itertools import chain, count

from mapf_grid.grid import Cell, Grid, Path
from mapf_grid.models import Constraints, PlanningTimeout

State = tuple[Cell, int]
"""搜索状态 (格子, 时刻)，最后一个约束之后的时刻合并为一个。"""


def space_time_astar(
    grid: Grid,
    start: Cell,
    goal: Cell,
    heuristic: Mapping[Cell, int],
    constraints: Constraints,
    deadline: float,
) -> tuple[Path | None, int]:
    """求一条满足约束、到达后能一直停在终点的最短路径。

    最后一个约束的时刻记为 T。T 之后约束不再变化，同一格子在不同
    时刻的后续走法完全相同，所以把 T 之后的时刻都当作 T。这样状态
    数有限，无解时搜索也会结束，并且不影响最短路径。

    Args:
        grid: 栅格地图。
        start: 时刻 0 的位置。
        goal: 终点。
        heuristic: 格子到终点的估计步数，通常由 bfs_distances 得到。
            必须满足一致性，并包含所有能到终点的格子。
        constraints: 必须避开的位置和移动。
        deadline: 截止时刻，与 time.perf_counter() 使用同一时钟。

    Returns:
        路径和扩展节点数，无解时路径为 None。路径在到达终点时结束，
        总步数等于 len(path) - 1。

    Raises:
        PlanningTimeout: 搜索超过了截止时刻。
    """
    if start not in heuristic or goal in constraints.parked:
        return None, 0
    if _is_occupied(constraints, start, 0):
        return None, 0
    last_time = _last_constraint_time(constraints)
    # 终点在这个时刻之后才不再被占用，到得更早就停不住。
    goal_busy_until = max(
        (t for cell, t in constraints.vertex if cell == goal), default=-1
    )

    # 堆元素为 (f, h, 入队序号, 实际时刻, 状态)，f 相同时先取 h 小的。
    order = count()
    root: State = (start, 0)
    h = heuristic[start]
    open_heap = [(h, h, next(order), 0, root)]
    cost = {root: 0}
    parent: dict[State, State] = {}
    closed: set[State] = set()
    while open_heap:
        if time.perf_counter() >= deadline:
            raise PlanningTimeout
        _, _, _, now, state = heapq.heappop(open_heap)
        if state in closed:
            continue  # 找到更短路径后留下的旧记录。
        closed.add(state)
        cell = state[0]
        if cell == goal and now > goal_busy_until:
            return _rebuild_path(parent, state), len(closed)
        arrival = now + 1
        for target in chain(grid.neighbors(cell), (cell,)):
            if (cell, target, arrival) in constraints.edge:
                continue
            if _is_occupied(constraints, target, arrival):
                continue
            successor = (target, min(arrival, last_time))
            if successor in cost and arrival >= cost[successor]:
                continue
            cost[successor] = arrival
            parent[successor] = state
            h = heuristic[target]
            heapq.heappush(
                open_heap, (arrival + h, h, next(order), arrival, successor)
            )
    return None, len(closed)


def _is_occupied(constraints: Constraints, cell: Cell, now: int) -> bool:
    """判断某时刻的格子是否被约束占用。"""
    if (cell, now) in constraints.vertex:
        return True
    parked_from = constraints.parked.get(cell)
    return parked_from is not None and now >= parked_from


def _last_constraint_time(constraints: Constraints) -> int:
    """返回最后一个约束的时刻，含永久占用开始的时刻，没有则为 0。"""
    return max(
        chain(
            (t for _, t in constraints.vertex),
            (t for _, _, t in constraints.edge),
            constraints.parked.values(),
        ),
        default=0,
    )


def _rebuild_path(parent: Mapping[State, State], state: State) -> Path:
    """沿前驱回溯，得到从起点到该状态的路径。"""
    path = [state[0]]
    while state in parent:
        state = parent[state]
        path.append(state[0])
    path.reverse()
    return path
