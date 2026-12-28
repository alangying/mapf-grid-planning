"""检查 CBS，重点是无冲突和总代价最优。"""

import heapq
import random
from itertools import product

import pytest

from mapf_grid.conflicts import Conflict
from mapf_grid.grid import Cell, Grid, bfs_distances
from mapf_grid.instances import largest_component
from mapf_grid.metrics import evaluate
from mapf_grid.models import Instance, PlanResult
from mapf_grid.planners import cbs, prioritized


def grid_from_rows(*rows: str) -> Grid:
    """用字符画建立地图，# 表示障碍。"""
    blocked = frozenset(
        (r, c)
        for r, row in enumerate(rows)
        for c, char in enumerate(row)
        if char == "#"
    )
    return Grid(len(rows), len(rows[0]), blocked)


def make_instance(grid: Grid, *agents: tuple[Cell, Cell]) -> Instance:
    starts, goals = zip(*agents, strict=True)
    return Instance(grid, starts, goals, map_name="test", seed=0)


def solved_cost(instance: Instance, result: PlanResult) -> int:
    """确认结果是合法的无冲突解，返回总代价。"""
    assert result.status == "ok"
    # evaluate 会检查起终点和每一步移动，不合法时抛出异常。
    metrics = evaluate(instance, result, elapsed_s=0, time_limit_s=1)
    assert metrics.num_conflicts == 0
    return metrics.total_cost


def optimal_cost(instance: Instance) -> int | None:
    """穷举所有智能体的联合状态，求最低总代价，无解时返回 None。

    状态为 (各自位置, 是否已停在终点)。没有停下的智能体每个时刻
    代价为 1，停下后不再移动，也不再增加代价。
    """
    grid, goals = instance.grid, instance.goals
    agents = range(instance.num_agents)
    root = (instance.starts, (False,) * instance.num_agents)
    cost = {root: 0}
    open_heap = [(0, root)]
    while open_heap:
        spent, state = heapq.heappop(open_heap)
        if spent > cost[state]:
            continue
        cells, done = state
        if all(done):
            return spent
        successors = []
        # 不花时间：位于终点的智能体决定从此停下。
        for i in agents:
            if cells[i] == goals[i] and not done[i]:
                stopped = (*done[:i], True, *done[i + 1 :])
                successors.append((spent, (cells, stopped)))
        # 过一个时刻：没有停下的智能体各走一步或等待。
        options = [
            [cells[i]] if done[i] else [cells[i], *grid.neighbors(cells[i])]
            for i in agents
        ]
        for moved in product(*options):
            swapped = any(
                moved[a] == cells[b] and moved[b] == cells[a]
                for a in agents
                for b in range(a)
            )
            if len(set(moved)) == len(moved) and not swapped:
                successors.append((spent + done.count(False), (moved, done)))
        for new_cost, successor in successors:
            if new_cost < cost.get(successor, new_cost + 1):
                cost[successor] = new_cost
                heapq.heappush(open_heap, (new_cost, successor))
    return None


def random_instance(
    seed: int,
    *,
    height: int = 3,
    width: int = 4,
    num_blocked: int = 3,
    num_agents: int = 3,
) -> Instance:
    """生成随机小实例，默认的地图很小，所以冲突多。"""
    rng = random.Random(seed)
    cells = list(product(range(height), range(width)))
    grid = Grid(height, width, frozenset(rng.sample(cells, num_blocked)))
    free = largest_component(grid)
    starts = rng.sample(free, num_agents)
    goals = rng.sample(free, num_agents)
    return make_instance(grid, *zip(starts, goals, strict=True))


def test_plan_solves_shared_corridor_example() -> None:
    # 任务说明第 5 节：一个进入凹处，另一个等 1 步后通过。
    grid = grid_from_rows(
        ".....",
        "##.##",
    )
    instance = make_instance(grid, ((0, 0), (0, 4)), ((0, 4), (0, 0)))

    result = cbs.plan(instance, 10)

    assert solved_cost(instance, result) == 11
    assert any((1, 2) in path for path in result.paths)
    assert result.high_level_nodes > 1


def test_plan_matches_exhaustive_optimum_on_small_grids() -> None:
    extra_costs = []
    for seed in range(60):
        instance = random_instance(seed)
        optimum = optimal_cost(instance)
        if optimum is None:
            continue
        shortest = sum(
            bfs_distances(instance.grid, goal)[start]
            for start, goal in zip(
                instance.starts, instance.goals, strict=True
            )
        )
        # 上层节点数随“为避让多付的代价”指数增长，差距很大的实例即使
        # 地图很小也会超时，所以跳过。是否跳过与 CBS 的结果无关。
        if optimum - shortest > 7:
            continue
        result = cbs.plan(instance, 10)
        assert solved_cost(instance, result) == optimum, f"seed {seed}"
        extra_costs.append(optimum - shortest)
    # 确认样本里有足够多需要避让的实例。
    assert len(extra_costs) >= 50
    assert sum(extra > 0 for extra in extra_costs) >= 25


def test_plan_costs_no_more_than_prioritized_in_any_order() -> None:
    savings = []
    for seed in range(40):
        instance = random_instance(
            seed, height=5, width=5, num_blocked=5, num_agents=4
        )
        cost = solved_cost(instance, cbs.plan(instance, 10))
        for order in prioritized.ORDERS:
            result = prioritized.plan(instance, 10, order=order)
            # 优先级规划不完备，按某个顺序可能无解，这时没有可比的代价。
            if result.status == "no_solution":
                continue
            saving = solved_cost(instance, result) - cost
            assert saving >= 0, f"seed {seed}, order {order}"
            savings.append(saving)
    # 确认比较次数足够，并且样本能区分两种方法。
    assert len(savings) >= 90
    assert sum(saving > 0 for saving in savings) >= 25


def test_plan_returns_shortest_paths_when_no_conflicts() -> None:
    grid = grid_from_rows("...", "...")
    instance = make_instance(grid, ((0, 0), (0, 2)), ((1, 0), (1, 2)))
    result = cbs.plan(instance, 10)
    assert solved_cost(instance, result) == 4
    assert result.high_level_nodes == 1


def test_plan_resolves_swap_conflict() -> None:
    grid = grid_from_rows("..", "..")
    instance = make_instance(grid, ((0, 0), (0, 1)), ((0, 1), (0, 0)))
    # 一个直接走 1 步，另一个绕行 3 步。
    assert solved_cost(instance, cbs.plan(instance, 10)) == 4


def test_plan_moves_parked_agent_out_of_the_way() -> None:
    grid = grid_from_rows(
        "...",
        "#.#",
    )
    # 智能体 1 一开始就在终点，必须先让开再回来。
    instance = make_instance(grid, ((0, 0), (0, 2)), ((0, 1), (0, 1)))
    result = cbs.plan(instance, 10)
    assert solved_cost(instance, result) == 4
    assert result.paths[1] == [(0, 1), (1, 1), (0, 1)]


def test_plan_is_reproducible() -> None:
    instance = random_instance(2)
    result = cbs.plan(instance, 10)
    assert result.high_level_nodes > 1
    assert cbs.plan(instance, 10) == result


def test_plan_reports_every_node_to_callback() -> None:
    grid = grid_from_rows(".....", "##.##")
    instance = make_instance(grid, ((0, 0), (0, 4)), ((0, 4), (0, 0)))
    visits: list[tuple[int, Conflict | None]] = []

    result = cbs.plan(
        instance,
        10,
        on_node=lambda cost, conflict: visits.append((cost, conflict)),
    )

    assert result == cbs.plan(instance, 10)
    assert len(visits) == result.high_level_nodes
    assert visits[0] == (8, Conflict(0, 1, time=2, cell=(0, 2)))
    assert visits[-1] == (11, None)
    assert all(conflict is not None for _, conflict in visits[:-1])
    # 最优优先搜索按总代价从低到高取节点。
    costs = [cost for cost, _ in visits]
    assert costs == sorted(costs)


def test_plan_reports_no_solution_when_goal_unreachable() -> None:
    grid = grid_from_rows("..#.")
    instance = make_instance(grid, ((0, 0), (0, 1)), ((0, 1), (0, 3)))
    result = cbs.plan(instance, 10)
    assert (result.status, result.high_level_nodes) == ("no_solution", 0)


def test_plan_times_out_when_agents_cannot_pass() -> None:
    # 两格宽的走廊里无法交换位置，约束树没有尽头。
    instance = make_instance(
        grid_from_rows(".."), ((0, 0), (0, 1)), ((0, 1), (0, 0))
    )
    result = cbs.plan(instance, 0.05)
    assert result.status == "timeout"
    assert result.expanded > 0
    assert result.high_level_nodes > 0


def test_plan_times_out_when_limit_is_zero() -> None:
    instance = make_instance(grid_from_rows(".."), ((0, 0), (0, 1)))
    result = cbs.plan(instance, 0)
    assert (result.status, result.high_level_nodes) == ("timeout", 0)


def test_plan_rejects_extra_parameters() -> None:
    instance = make_instance(grid_from_rows(".."), ((0, 0), (0, 1)))
    with pytest.raises(TypeError, match="order"):
        cbs.plan(instance, 10, order="random")
