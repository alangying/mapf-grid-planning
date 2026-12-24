"""检查独立 A* 基线。"""

import math
import random
from itertools import count, pairwise
from types import SimpleNamespace

import pytest

from mapf_grid.grid import Cell, Grid, Path, bfs_distances
from mapf_grid.models import Instance
from mapf_grid.planners import independent


def grid_from_rows(*rows: str) -> Grid:
    """用字符画建立地图，# 表示障碍。"""
    blocked = frozenset(
        (r, c)
        for r, row in enumerate(rows)
        for c, char in enumerate(row)
        if char == "#"
    )
    return Grid(len(rows), len(rows[0]), blocked)


def random_case(seed: int) -> tuple[Grid, Cell, Cell]:
    """生成 8x8 随机地图和一对起终点，两者不一定连通。"""
    rng = random.Random(seed)
    cells = [(r, c) for r in range(8) for c in range(8)]
    rng.shuffle(cells)
    grid = Grid(8, 8, frozenset(cells[:22]))
    return grid, cells[22], cells[23]


def make_instance(grid: Grid, *agents: tuple[Cell, Cell]) -> Instance:
    starts, goals = zip(*agents, strict=True)
    return Instance(grid, starts, goals, map_name="test", seed=0)


def assert_valid_path(grid: Grid, path: Path, start: Cell, goal: Cell) -> None:
    assert path[0] == start
    assert path[-1] == goal
    assert all(b in grid.neighbors(a) for a, b in pairwise(path))


@pytest.mark.parametrize("seed", range(30))
def test_plan_matches_bfs_distance_on_random_grids(seed: int) -> None:
    grid, start, goal = random_case(seed)
    distances = bfs_distances(grid, goal)
    result = independent.plan(make_instance(grid, (start, goal)), 10)
    if start not in distances:
        assert result.status == "no_solution"
        return
    assert result.status == "ok"
    (path,) = result.paths
    assert_valid_path(grid, path, start, goal)
    assert len(path) - 1 == distances[start]


@pytest.mark.parametrize("weight", [0, 1])
@pytest.mark.parametrize("seed", range(30))
def test_astar_is_optimal_with_weaker_heuristic(
    seed: int, weight: int
) -> None:
    # 准确的启发值会掩盖搜索本身的错误，所以换成全 0（weight=0）和
    # 曼哈顿距离（weight=1）再查一遍。
    grid, start, goal = random_case(seed)
    distances = bfs_distances(grid, goal)
    heuristic = {
        (r, c): weight * (abs(r - goal[0]) + abs(c - goal[1]))
        for r in range(8)
        for c in range(8)
    }
    status, path, _ = independent._astar(
        grid, start, goal, heuristic, math.inf
    )
    if start not in distances:
        assert (status, path) == ("no_solution", None)
        return
    assert status == "ok"
    assert_valid_path(grid, path, start, goal)
    assert len(path) - 1 == distances[start]


def test_plan_ignores_conflicts_in_shared_corridor_example() -> None:
    # 任务说明第 5 节的窄通道：总代价 8，时刻 2 同在 (0, 2)。
    grid = grid_from_rows(
        ".....",
        "##.##",
    )
    instance = make_instance(grid, ((0, 0), (0, 4)), ((0, 4), (0, 0)))
    result = independent.plan(instance, 10)
    assert result.status == "ok"
    first, second = result.paths
    assert (len(first) - 1) + (len(second) - 1) == 8
    meetings = [t for t in range(5) if first[t] == second[t]]
    assert meetings == [2]
    assert first[2] == (0, 2)


def test_plan_expands_only_one_shortest_path_on_open_grid() -> None:
    grid = Grid(6, 6, frozenset())
    result = independent.plan(make_instance(grid, ((0, 0), (5, 5))), 10)
    # 距离 10，加上起点共 11 个节点，终点也计入。
    assert result.expanded == 11


def test_plan_returns_single_cell_when_start_is_goal() -> None:
    grid = Grid(2, 2, frozenset())
    result = independent.plan(make_instance(grid, ((0, 0), (0, 0))), 10)
    assert result.paths == [[(0, 0)]]


def test_plan_reports_no_solution_when_one_agent_is_blocked() -> None:
    grid = grid_from_rows("..#.")
    instance = make_instance(grid, ((0, 0), (0, 1)), ((0, 1), (0, 3)))
    result = independent.plan(instance, 10)
    assert result.status == "no_solution"
    assert result.paths is None
    # 只有第一个智能体扩展了 2 个节点。
    assert result.expanded == 2


def test_plan_times_out_with_zero_limit() -> None:
    grid = Grid(3, 3, frozenset())
    result = independent.plan(make_instance(grid, ((0, 0), (2, 2))), 0)
    assert result.status == "timeout"
    assert result.paths is None
    assert result.expanded == 0


def test_plan_keeps_expanded_count_when_timing_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 假时钟每读一次加 1：时刻 0 开始，第 4 次检查时到达截止时刻。
    ticks = count()
    fake_time = SimpleNamespace(perf_counter=lambda: next(ticks))
    monkeypatch.setattr(independent, "time", fake_time)
    grid = Grid(1, 9, frozenset())
    result = independent.plan(make_instance(grid, ((0, 0), (0, 8))), 4)
    assert result.status == "timeout"
    assert result.expanded == 3


def test_plan_rejects_unknown_parameters() -> None:
    grid = Grid(1, 2, frozenset())
    instance = make_instance(grid, ((0, 0), (0, 1)))
    with pytest.raises(TypeError, match="order"):
        independent.plan(instance, 10, order="random")
