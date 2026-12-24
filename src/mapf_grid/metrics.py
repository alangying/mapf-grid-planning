"""按统一定义把一次规划的结果换算成评价指标。"""

from dataclasses import dataclass

from mapf_grid.conflicts import find_conflicts
from mapf_grid.grid import Cell, Grid, Path
from mapf_grid.models import Instance, PlanResult


@dataclass(frozen=True)
class Metrics:
    """一次规划的评价指标。

    没有路径时，总代价、等待步数和冲突数为 None，而不是 0，避免
    在汇总时被当成很好的结果。

    Attributes:
        success: 返回了路径、没有冲突，且没有超过时限。
        total_cost: 各智能体最后一次到达终点的时刻之和。
        wait_steps: 最后一次到达终点之前，原地不动的步数之和。
        num_conflicts: 点冲突和边冲突的总数。
        planning_time_s: 规划时间（秒），超时记为时限。
    """

    success: bool
    total_cost: int | None
    wait_steps: int | None
    num_conflicts: int | None
    planning_time_s: float


def arrival_time(path: Path) -> int:
    """返回最后一次到达终点的时刻，终点是路径的最后一格。

    Raises:
        ValueError: 路径为空。
    """
    if not path:
        raise ValueError("Path is empty")
    time = len(path) - 1
    while time > 0 and path[time - 1] == path[-1]:
        time -= 1
    return time


def count_wait_steps(path: Path) -> int:
    """统计最后一次到达终点之前，原地不动的步数。

    Raises:
        ValueError: 路径为空。
    """
    return sum(
        path[time] == path[time - 1]
        for time in range(1, arrival_time(path) + 1)
    )


def _check_path(
    grid: Grid, start: Cell, goal: Cell, path: Path, agent: int
) -> None:
    """检查单条路径是否从起点合法地走到终点。"""
    if not path:
        raise ValueError(f"Agent {agent} has an empty path")
    if path[0] != start or path[-1] != goal:
        raise ValueError(
            f"Agent {agent} must go from {start} to {goal}, "
            f"got {path[0]} to {path[-1]}"
        )
    for time in range(1, len(path)):
        source, target = path[time - 1], path[time]
        if target != source and target not in grid.neighbors(source):
            raise ValueError(
                f"Agent {agent} makes an illegal move at time {time}: "
                f"{source} to {target}"
            )


def evaluate(
    instance: Instance,
    result: PlanResult,
    elapsed_s: float,
    time_limit_s: float,
) -> Metrics:
    """计算一次规划的全部指标。

    Args:
        instance: 被求解的实例。
        result: 规划方法返回的结果。
        elapsed_s: 从调用 plan 到返回的实际用时（秒）。
        time_limit_s: 单个实例的时限（秒）。

    Returns:
        按任务说明第 2.3 节定义的指标。

    Raises:
        ValueError: 路径数量不对，或有路径不合法。这说明规划方法
            有错误，不能当作普通的失败记录。
    """
    timed_out = result.status == "timeout" or elapsed_s > time_limit_s
    planning_time_s = time_limit_s if timed_out else elapsed_s

    if result.paths is None:
        return Metrics(False, None, None, None, planning_time_s)

    if len(result.paths) != instance.num_agents:
        raise ValueError(
            f"Got {len(result.paths)} paths for {instance.num_agents} agents"
        )
    for agent, path in enumerate(result.paths):
        _check_path(
            instance.grid,
            instance.starts[agent],
            instance.goals[agent],
            path,
            agent,
        )

    num_conflicts = len(find_conflicts(result.paths))
    return Metrics(
        success=num_conflicts == 0 and not timed_out,
        total_cost=sum(arrival_time(path) for path in result.paths),
        wait_steps=sum(count_wait_steps(path) for path in result.paths),
        num_conflicts=num_conflicts,
        planning_time_s=planning_time_s,
    )
