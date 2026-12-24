"""检查时空 A*。"""

import math
import random
import time

import pytest

from mapf_grid.grid import Cell, Grid, Path, bfs_distances
from mapf_grid.models import Constraints, PlanningTimeout
from mapf_grid.planners.space_time_astar import space_time_astar

ROW = Grid(1, 4, frozenset())
# 任务说明第 5 节的窄通道，第 1 行只有 (1, 2) 可以走。
CORRIDOR = Grid(2, 5, frozenset({(1, 0), (1, 1), (1, 3), (1, 4)}))


def search(
    grid: Grid, start: Cell, goal: Cell, constraints: Constraints
) -> tuple[Path | None, int]:
    heuristic = bfs_distances(grid, goal)
    return space_time_astar(
        grid, start, goal, heuristic, constraints, math.inf
    )


def is_occupied(constraints: Constraints, cell: Cell, now: int) -> bool:
    parked_from = constraints.parked.get(cell, math.inf)
    return (cell, now) in constraints.vertex or now >= parked_from


def shortest_length(
    grid: Grid, start: Cell, goal: Cell, constraints: Constraints
) -> int | None:
    """逐时刻穷举所有可能的位置，作为对照答案。"""
    times = [t for _, t in constraints.vertex]
    times += [t for _, _, t in constraints.edge]
    times += constraints.parked.values()
    last_time = max(times, default=0)
    horizon = last_time + grid.height * grid.width
    reachable = set() if is_occupied(constraints, start, 0) else {start}
    for now in range(horizon + 1):
        can_stay = not any(
            is_occupied(constraints, goal, later)
            for later in range(now, last_time + 1)
        )
        if goal in reachable and can_stay:
            return now
        reachable = {
            target
            for cell in reachable
            for target in (cell, *grid.neighbors(cell))
            if (cell, target, now + 1) not in constraints.edge
            and not is_occupied(constraints, target, now + 1)
        }
    return None


def random_case(seed: int) -> tuple[Grid, Cell, Cell, Constraints]:
    """生成 4x4 随机地图和随机约束。"""
    rng = random.Random(seed)
    cells = [(r, c) for r in range(4) for c in range(4)]
    rng.shuffle(cells)
    grid = Grid(4, 4, frozenset(cells[:3]))
    start, goal, *others = cells[3:]
    free = [start, goal, *others]
    vertex = {(rng.choice(free), rng.randint(1, 8)) for _ in range(20)}
    edge = set()
    for _ in range(15):
        source = rng.choice(free)
        for target in grid.neighbors(source):
            edge.add((source, target, rng.randint(1, 8)))
    parked = {cell: rng.randint(1, 8) for cell in others[:2]}
    constraints = Constraints(frozenset(vertex), frozenset(edge), parked)
    return grid, start, goal, constraints


def assert_follows_constraints(
    grid: Grid, path: Path, constraints: Constraints
) -> None:
    assert not is_occupied(constraints, path[0], 0)
    for now in range(1, len(path)):
        source, target = path[now - 1], path[now]
        assert target == source or target in grid.neighbors(source)
        assert (source, target, now) not in constraints.edge
        assert not is_occupied(constraints, target, now)


@pytest.mark.parametrize("seed", range(20))
def test_search_matches_bfs_distance_without_constraints(seed: int) -> None:
    grid, start, goal, _ = random_case(seed)
    distance = bfs_distances(grid, goal).get(start)
    path, _ = search(grid, start, goal, Constraints())
    assert (path and len(path) - 1) == distance


@pytest.mark.parametrize("seed", range(200))
def test_search_matches_exhaustive_answer(seed: int) -> None:
    grid, start, goal, constraints = random_case(seed)
    expected = shortest_length(grid, start, goal, constraints)
    path, _ = search(grid, start, goal, constraints)
    if expected is None:
        assert path is None
        return
    assert path is not None
    assert (path[0], path[-1]) == (start, goal)
    assert len(path) - 1 == expected
    assert_follows_constraints(grid, path, constraints)


def test_search_waits_for_vertex_constraint() -> None:
    constraints = Constraints(vertex=frozenset({((0, 1), 1)}))
    path, _ = search(ROW, (0, 0), (0, 2), constraints)
    assert path == [(0, 0), (0, 0), (0, 1), (0, 2)]


def test_search_applies_edge_constraint_only_in_its_direction() -> None:
    constraints = Constraints(edge=frozenset({((0, 0), (0, 1), 1)}))
    path, _ = search(ROW, (0, 0), (0, 1), constraints)
    assert path == [(0, 0), (0, 0), (0, 1)]
    path, _ = search(ROW, (0, 1), (0, 0), constraints)
    assert path == [(0, 1), (0, 0)]


@pytest.mark.parametrize(
    ("parked_from", "expected"),
    [
        # 时刻 2 要经过 (0, 2)：从 3 开始占用还来得及，从 2 开始不行。
        (3, [(0, 0), (0, 1), (0, 2), (0, 3)]),
        (2, None),
    ],
)
def test_search_respects_start_of_parking(
    parked_from: int, expected: Path | None
) -> None:
    constraints = Constraints(parked={(0, 2): parked_from})
    path, _ = search(ROW, (0, 0), (0, 3), constraints)
    assert path == expected


def test_search_does_not_stop_at_goal_that_is_used_later() -> None:
    # 时刻 1 就能到终点，但时刻 3 有人经过，所以时刻 4 才能停下。
    constraints = Constraints(vertex=frozenset({((0, 1), 3)}))
    path, _ = search(ROW, (0, 0), (0, 1), constraints)
    assert path is not None
    assert len(path) - 1 == 4
    assert path[3] != (0, 1)


def test_search_leaves_and_returns_when_start_is_goal() -> None:
    constraints = Constraints(vertex=frozenset({((0, 0), 2)}))
    path, _ = search(ROW, (0, 0), (0, 0), constraints)
    assert path is not None
    assert len(path) - 1 == 3
    assert path[2] == (0, 1)


@pytest.mark.parametrize(
    "constraints",
    [
        Constraints(parked={(0, 3): 9}),
        Constraints(vertex=frozenset({((0, 0), 0)})),
        Constraints(parked={(0, 0): 0}),
    ],
    ids=["goal_parked", "start_vertex", "start_parked"],
)
def test_search_fails_at_once_when_ends_are_unusable(
    constraints: Constraints,
) -> None:
    assert search(ROW, (0, 0), (0, 3), constraints) == (None, 0)


def test_search_returns_none_when_goal_is_unreachable() -> None:
    grid = Grid(1, 3, frozenset({(0, 1)}))
    assert search(grid, (0, 0), (0, 2), Constraints()) == (None, 0)


def test_search_terminates_for_second_agent_in_corridor() -> None:
    # A 从 (0, 0) 直走到 (0, 4) 并停下，B 反向走，来不及到凹处避让。
    first = [(0, c) for c in range(5)]
    constraints = Constraints(
        vertex=frozenset((cell, t) for t, cell in enumerate(first)),
        edge=frozenset(
            (first[t], first[t - 1], t) for t in range(1, len(first))
        ),
        parked={(0, 4): 4},
    )
    path, expanded = search(CORRIDOR, (0, 4), (0, 0), constraints)
    assert path is None
    # 6 个空闲格，时刻 0 到 4，状态数不超过 30。
    assert 0 < expanded <= 30


def test_search_counts_goal_as_expanded() -> None:
    _, expanded = search(ROW, (0, 0), (0, 3), Constraints())
    assert expanded == 4


def test_search_raises_when_deadline_has_passed() -> None:
    heuristic = bfs_distances(ROW, (0, 3))
    with pytest.raises(PlanningTimeout):
        space_time_astar(
            ROW,
            (0, 0),
            (0, 3),
            heuristic,
            Constraints(),
            deadline=time.perf_counter(),
        )
