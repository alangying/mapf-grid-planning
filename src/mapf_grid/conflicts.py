"""检测多条路径之间的点冲突和边冲突。"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from mapf_grid.grid import Cell, Path


@dataclass(frozen=True)
class Conflict:
    """两个智能体在某一时刻的一次冲突。

    CBS 可以直接用这些字段拆分约束：

    - 点冲突：禁止 agent_a 或 agent_b 在 time 占用 cell。
    - 边冲突：禁止 agent_a 走 (from_cell, cell, time)，或禁止
      agent_b 走 (cell, from_cell, time)。

    Attributes:
        agent_a: 编号较小的智能体。
        agent_b: 编号较大的智能体。
        time: 冲突时刻。边冲突记到达时刻，与 Constraints.edge 一致。
        cell: 点冲突的格子，或边冲突中 agent_a 到达的格子。
        from_cell: 边冲突中 agent_a 离开的格子，点冲突为 None。
    """

    agent_a: int
    agent_b: int
    time: int
    cell: Cell
    from_cell: Cell | None = None


def _position_at(path: Path, time: int) -> Cell:
    """返回某时刻的位置，路径走完后一直停在最后一格。"""
    return path[min(time, len(path) - 1)]


def find_conflicts(paths: Sequence[Path]) -> list[Conflict]:
    """找出所有点冲突和边冲突。

    检查到最长的路径结束为止，较短的路径按停在终点处理。前一个
    智能体离开的同时后一个进入该格，属于允许的跟随移动。

    Args:
        paths: 各智能体的路径，下标就是智能体编号。

    Returns:
        按时刻、再按智能体编号排序的冲突。每个时刻、每对智能体
        最多一个。

    Raises:
        ValueError: 有路径为空。
    """
    empty = [agent for agent, path in enumerate(paths) if not path]
    if empty:
        raise ValueError(f"Empty paths for agents: {empty}")

    conflicts = []
    horizon = max((len(path) for path in paths), default=0)
    previous: list[Cell] = []
    for time in range(horizon):
        current = [_position_at(path, time) for path in paths]
        for a, b in combinations(range(len(paths)), 2):
            if current[a] == current[b]:
                conflicts.append(Conflict(a, b, time, current[a]))
            elif (
                time > 0
                and current[a] == previous[b]
                and current[b] == previous[a]
            ):
                conflicts.append(Conflict(a, b, time, current[a], previous[a]))
        previous = current
    return conflicts
