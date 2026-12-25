"""检查优先级规划。"""

from itertools import count
from types import SimpleNamespace

import pytest

from mapf_grid.conflicts import find_conflicts
from mapf_grid.grid import Cell, Grid
from mapf_grid.instances import make_instance
from mapf_grid.metrics import evaluate
from mapf_grid.models import Instance
from mapf_grid.planners import independent, prioritized, space_time_astar
from mapf_grid.planners.prioritized import ORDERS, _priority_order

# 任务说明第 5 节的窄通道，第 1 行只有 (1, 2) 可以走。
CORRIDOR = Grid(2, 5, frozenset({(1, 0), (1, 1), (1, 3), (1, 4)}))
LEFT_END, RIGHT_END, NOOK = (0, 0), (0, 4), (1, 2)


def instance_of(grid: Grid, *agents: tuple[Cell, Cell]) -> Instance:
    starts, goals = zip(*agents, strict=True)
    return Instance(grid, starts, goals, map_name="test", seed=0)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize(
    ("map_name", "density"),
    [("random", 0.2), ("warehouse", None), ("room", None)],
)
def test_plan_returns_conflict_free_paths(
    map_name: str, density: float | None, order: str
) -> None:
    solved = 0
    for seed in range(10):
        instance = make_instance(map_name, 8, seed, density)
        result = prioritized.plan(instance, 60, order=order)
        if result.status != "ok":
            assert result.status == "no_solution"
            continue
        solved += 1
        # evaluate 还会检查每条路径的起终点和每一步是否合法。
        metrics = evaluate(instance, result, 0, 60)
        assert metrics.num_conflicts == 0
        lower_bound = independent.plan(instance, 60)
        shortest = evaluate(instance, lower_bound, 0, 60)
        assert metrics.total_cost >= shortest.total_cost
    assert solved > 0


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("swapped", [False, True])
def test_plan_fails_in_shared_corridor_for_both_priorities(
    order: str, swapped: bool
) -> None:
    # 两人距离相同，对调编号才能换成另一人先规划。
    agents = [(LEFT_END, RIGHT_END), (RIGHT_END, LEFT_END)]
    if swapped:
        agents.reverse()
    result = prioritized.plan(instance_of(CORRIDOR, *agents), 60, order=order)
    assert result.status == "no_solution"
    assert result.paths is None
    # 先规划的直走，扩展 5 个节点；其余来自后规划的那次搜索。
    assert result.expanded > 5


def test_plan_depends_on_order() -> None:
    # 智能体 0 从左走到右，距离 4；智能体 1 从右端走进凹处，距离 3。
    instance = instance_of(CORRIDOR, (LEFT_END, RIGHT_END), (RIGHT_END, NOOK))
    # 1 先走，0 等 1 步后通过。
    result = prioritized.plan(instance, 60, order="shortest_first")
    assert result.status == "ok"
    assert [len(path) - 1 for path in result.paths] == [5, 3]
    assert find_conflicts(result.paths) == []
    # 0 先直走，1 被堵在右端，无处可让。
    result = prioritized.plan(instance, 60, order="longest_first")
    assert result.status == "no_solution"


def test_plan_moves_low_priority_agent_out_of_the_way() -> None:
    # 智能体 1 已在终点上，但会被先规划的 0 经过，要让开再回来。
    grid = Grid(2, 3, frozenset())
    instance = instance_of(grid, ((0, 0), (0, 2)), ((0, 1), (0, 1)))
    result = prioritized.plan(instance, 60, order="longest_first")
    assert result.status == "ok"
    assert result.paths[0] == [(0, 0), (0, 1), (0, 2)]
    assert len(result.paths[1]) - 1 == 2
    assert find_conflicts(result.paths) == []


def test_plan_sums_expanded_nodes_of_all_searches() -> None:
    # 两人各走一行，互不影响，每次搜索扩展 3 个节点。
    grid = Grid(2, 3, frozenset())
    instance = instance_of(grid, ((0, 0), (0, 2)), ((1, 0), (1, 2)))
    result = prioritized.plan(instance, 60, order="longest_first")
    assert (result.status, result.expanded) == ("ok", 6)


def test_priority_order_sorts_by_distance_then_index() -> None:
    distances = [3, 5, 3, 7]
    assert _priority_order(distances, "longest_first", 0) == [3, 1, 0, 2]
    assert _priority_order(distances, "shortest_first", 0) == [0, 2, 1, 3]


def test_priority_order_is_reproducible_for_random() -> None:
    orders = [_priority_order([1] * 8, "random", s) for s in range(10)]
    assert orders == [_priority_order([9] * 8, "random", s) for s in range(10)]
    assert all(sorted(order) == list(range(8)) for order in orders)
    assert len(set(map(tuple, orders))) > 1


def test_plan_reports_no_solution_when_goal_is_unreachable() -> None:
    grid = Grid(1, 4, frozenset({(0, 2)}))
    instance = instance_of(grid, ((0, 0), (0, 1)), ((0, 1), (0, 3)))
    result = prioritized.plan(instance, 60, order="random")
    assert (result.status, result.expanded) == ("no_solution", 0)


def test_plan_times_out_with_zero_limit() -> None:
    instance = instance_of(CORRIDOR, (LEFT_END, RIGHT_END))
    result = prioritized.plan(instance, 0, order="random")
    assert (result.status, result.paths) == ("timeout", None)


def test_plan_keeps_finished_searches_in_count_when_timing_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 假时钟每读一次加 1。第一个智能体用 3 次，第二个中途超时。
    ticks = count()
    clock = SimpleNamespace(perf_counter=lambda: next(ticks))
    monkeypatch.setattr(prioritized, "time", clock)
    monkeypatch.setattr(space_time_astar, "time", clock)
    grid = Grid(2, 3, frozenset())
    instance = instance_of(grid, ((0, 0), (0, 2)), ((1, 0), (1, 2)))
    result = prioritized.plan(instance, 5, order="longest_first")
    assert (result.status, result.expanded) == ("timeout", 3)


def test_plan_requires_known_order() -> None:
    instance = instance_of(CORRIDOR, (LEFT_END, RIGHT_END))
    with pytest.raises(ValueError, match="Unknown order"):
        prioritized.plan(instance, 60, order="fastest")
    with pytest.raises(TypeError, match="order"):
        prioritized.plan(instance, 60)
