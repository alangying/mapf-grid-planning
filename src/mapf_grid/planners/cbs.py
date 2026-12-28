"""CBS（基于冲突的搜索）：求总代价最低的无冲突解。

上层在约束树上做最优优先搜索，每次把一个冲突拆成两支；下层用时空
A* 为受影响的那个智能体重新规划。
"""

import heapq
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import count

from mapf_grid.conflicts import Conflict, find_conflicts
from mapf_grid.grid import Path, bfs_distances
from mapf_grid.models import (
    Constraints,
    Instance,
    PlanningTimeout,
    PlanResult,
)
from mapf_grid.planners.space_time_astar import space_time_astar


@dataclass(frozen=True)
class _Node:
    """约束树的一个节点。

    paths[i] 是智能体 i 满足 constraints[i] 的最短路径，所以 cost
    不高于满足这些约束的任何解。各节点会共用路径，建好后不再修改。
    """

    constraints: list[Constraints]
    paths: list[Path]
    conflicts: list[Conflict]

    @property
    def cost(self) -> int:
        """总代价。下层返回的路径到达终点就结束，长度即到达时刻。"""
        return sum(len(path) - 1 for path in self.paths)


def plan(
    instance: Instance,
    time_limit_s: float,
    *,
    on_node: Callable[[int, Conflict | None], None] | None = None,
    **params: object,
) -> PlanResult:
    """求所有智能体总代价最低的无冲突路径。

    实例没有无冲突解时，约束树没有尽头，搜索会一直持续到超时。所以
    "timeout" 不表示实例一定有解。

    Args:
        instance: 要规划的实例。
        time_limit_s: 时限，单位为秒，包含启发值的计算时间。
        on_node: 分析搜索过程时使用。每取出一个约束树节点就调用一次，
            传入它的总代价和要拆分的冲突，作为解的节点没有冲突，传入
            None。默认不调用，也不影响搜索结果。
        **params: 为统一接口保留，本方法不接受任何额外参数。

    Returns:
        规划结果。有智能体到不了终点时，状态为 "no_solution"。
        high_level_nodes 是取出的约束树节点数，包括作为解的节点。
        超时时 expanded 不含最后一次没有完成的下层搜索，是一个
        下限。

    Raises:
        TypeError: 传入了额外参数。
    """
    if params:
        raise TypeError(f"Unexpected parameters: {sorted(params)}")
    deadline = time.perf_counter() + time_limit_s
    heuristics = [bfs_distances(instance.grid, g) for g in instance.goals]
    expanded = 0
    high_level_nodes = 0

    def replan(agent: int, constraints: Constraints) -> Path | None:
        nonlocal expanded
        path, nodes = space_time_astar(
            instance.grid,
            instance.starts[agent],
            instance.goals[agent],
            heuristics[agent],
            constraints,
            deadline,
        )
        expanded += nodes
        return path

    try:
        root_paths = []
        for agent in range(instance.num_agents):
            path = replan(agent, Constraints())
            if path is None:
                return PlanResult("no_solution", None, expanded)
            root_paths.append(path)

        # 先取总代价低的节点，保证最优；相同时先取冲突少的，再按生成
        # 顺序，只影响速度，并让结果可以复现。
        order = count()
        open_heap: list[tuple[int, int, int, _Node]] = []

        def push(node: _Node) -> None:
            key = (node.cost, len(node.conflicts), next(order))
            heapq.heappush(open_heap, (*key, node))

        no_constraints = [Constraints()] * instance.num_agents
        push(_Node(no_constraints, root_paths, find_conflicts(root_paths)))
        # 堆不会变空：约束从不禁止“所有智能体都先原地等待”，所以总有
        # 一支能等到约束结束后再走到终点。
        while True:
            if time.perf_counter() >= deadline:
                raise PlanningTimeout
            node = heapq.heappop(open_heap)[-1]
            high_level_nodes += 1
            conflict = node.conflicts[0] if node.conflicts else None
            if on_node is not None:
                on_node(node.cost, conflict)
            if conflict is None:
                return PlanResult("ok", node.paths, expanded, high_level_nodes)
            for agent in (conflict.agent_a, conflict.agent_b):
                # 子节点只改这个智能体，其他内容照抄父节点。
                constraints = node.constraints.copy()
                constraints[agent] = _forbid(
                    node.constraints[agent], conflict, agent
                )
                path = replan(agent, constraints[agent])
                if path is None:
                    continue
                paths = node.paths.copy()
                paths[agent] = path
                push(_Node(constraints, paths, find_conflicts(paths)))
    except PlanningTimeout:
        return PlanResult("timeout", None, expanded, high_level_nodes)


def _forbid(
    constraints: Constraints, conflict: Conflict, agent: int
) -> Constraints:
    """加上一条约束，禁止 agent 再参与这个冲突。"""
    if conflict.from_cell is None:
        banned = (conflict.cell, conflict.time)
        return replace(constraints, vertex=constraints.vertex | {banned})
    # 冲突按 agent_a 的移动方向记录，agent_b 的方向相反。
    source, target = conflict.from_cell, conflict.cell
    if agent == conflict.agent_b:
        source, target = target, source
    move = (source, target, conflict.time)
    return replace(constraints, edge=constraints.edge | {move})
