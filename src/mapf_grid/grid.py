"""四连通栅格地图，以及地图上的最短距离计算。"""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

Cell = tuple[int, int]
"""格子坐标 (row, col)，从 0 开始。"""

Path = list[Cell]
"""单个智能体的路径，path[t] 是时刻 t 的位置。"""

# 固定的扩展顺序（上、下、左、右）让搜索结果可以复现。
_DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class Grid:
    """四连通栅格地图。

    Attributes:
        height: 行数。
        width: 列数。
        blocked: 障碍格子的集合。
    """

    height: int
    width: int
    blocked: frozenset[Cell]

    def __post_init__(self) -> None:
        """检查尺寸和障碍位置是否合法。

        Raises:
            ValueError: 尺寸不是正数，或障碍在地图之外。
        """
        if self.height <= 0 or self.width <= 0:
            raise ValueError(
                f"Grid size must be positive, got {self.height}x{self.width}"
            )
        outside = [cell for cell in self.blocked if not self.contains(cell)]
        if outside:
            raise ValueError(f"Blocked cells outside the grid: {outside}")

    def contains(self, cell: Cell) -> bool:
        """判断格子是否在地图范围内。"""
        row, col = cell
        return 0 <= row < self.height and 0 <= col < self.width

    def is_free(self, cell: Cell) -> bool:
        """判断格子是否在地图内且不是障碍。"""
        return self.contains(cell) and cell not in self.blocked

    def neighbors(self, cell: Cell) -> Iterator[Cell]:
        """按上、下、左、右的顺序给出可以走到的相邻格子。

        不包含原地等待，等待由时空搜索自己处理。
        """
        row, col = cell
        for d_row, d_col in _DIRECTIONS:
            candidate = (row + d_row, col + d_col)
            if self.is_free(candidate):
                yield candidate


def bfs_distances(grid: Grid, goal: Cell) -> dict[Cell, int]:
    """计算每个格子到终点的最短步数。

    移动是双向的，所以从终点做一次广度优先搜索就能得到所有格子
    的距离。这个距离忽略其他智能体，不会高估真实代价，可以直接
    作为 A* 的启发值。

    Args:
        grid: 栅格地图。
        goal: 终点格子。

    Returns:
        从格子到最短步数的映射。到不了终点的格子不在映射中。

    Raises:
        ValueError: 终点在地图外或是障碍。
    """
    if not grid.is_free(goal):
        raise ValueError(f"Goal is not a free cell: {goal}")
    distances = {goal: 0}
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        for neighbor in grid.neighbors(cell):
            if neighbor not in distances:
                distances[neighbor] = distances[cell] + 1
                queue.append(neighbor)
    return distances
