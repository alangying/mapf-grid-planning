"""检查栅格地图和最短距离。"""

import pytest

from mapf_grid.grid import Grid, bfs_distances


def grid_from_rows(*rows: str) -> Grid:
    """用字符画建立地图，# 表示障碍。"""
    blocked = frozenset(
        (r, c)
        for r, row in enumerate(rows)
        for c, char in enumerate(row)
        if char == "#"
    )
    return Grid(len(rows), len(rows[0]), blocked)


def test_neighbors_skip_blocked_cells_and_borders() -> None:
    grid = grid_from_rows(
        ".#.",
        "...",
    )
    assert list(grid.neighbors((0, 0))) == [(1, 0)]
    assert list(grid.neighbors((1, 1))) == [(1, 0), (1, 2)]


def test_grid_rejects_non_positive_size() -> None:
    with pytest.raises(ValueError, match="positive"):
        Grid(0, 3, frozenset())


def test_grid_rejects_blocked_cell_outside_map() -> None:
    with pytest.raises(ValueError, match="outside"):
        Grid(2, 2, frozenset({(2, 0)}))


def test_bfs_distances_go_around_wall() -> None:
    grid = grid_from_rows(
        ".#.",
        ".#.",
        "...",
    )
    # 手算：从 (0, 0) 向下 2 步、向右 2 步、向上 2 步。
    assert bfs_distances(grid, (0, 2)) == {
        (0, 2): 0,
        (1, 2): 1,
        (2, 2): 2,
        (2, 1): 3,
        (2, 0): 4,
        (1, 0): 5,
        (0, 0): 6,
    }


def test_bfs_distances_in_shared_corridor_example() -> None:
    # 任务说明第 5 节的窄通道，三种方法的测试都会用到。
    grid = grid_from_rows(
        ".....",
        "##.##",
    )
    distances = bfs_distances(grid, (0, 4))
    assert distances[(0, 0)] == 4
    assert distances[(1, 2)] == 3


def test_bfs_distances_omit_unreachable_cells() -> None:
    grid = grid_from_rows(".#.")
    assert bfs_distances(grid, (0, 0)) == {(0, 0): 0}


@pytest.mark.parametrize("goal", [(0, 1), (5, 5), (-1, 0)])
def test_bfs_distances_reject_unusable_goal(goal: tuple[int, int]) -> None:
    grid = grid_from_rows(".#.")
    with pytest.raises(ValueError, match="not a free cell"):
        bfs_distances(grid, goal)
