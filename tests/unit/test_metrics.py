"""检查评价指标的计算。"""

import pytest

from mapf_grid.conflicts import Conflict, find_conflicts
from mapf_grid.grid import Grid, Path
from mapf_grid.metrics import (
    Metrics,
    arrival_time,
    count_wait_steps,
    evaluate,
)
from mapf_grid.models import Instance, PlanResult

# 任务说明第 5 节的窄通道：第 1 行只有 (1, 2) 可以走。
CORRIDOR = Instance(
    grid=Grid(2, 5, frozenset({(1, 0), (1, 1), (1, 3), (1, 4)})),
    starts=((0, 0), (0, 4)),
    goals=((0, 4), (0, 0)),
    map_name="corridor",
    seed=0,
)
RIGHT: Path = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
LEFT: Path = RIGHT[::-1]
# 智能体 0 进入凹处避让，智能体 1 等 1 步后通过，代价为 6 + 5。
DODGE: Path = [(0, 0), (0, 1), (0, 2), (1, 2), (0, 2), (0, 3), (0, 4)]
WAIT_ONCE: Path = [(0, 4), (0, 4), (0, 3), (0, 2), (0, 1), (0, 0)]


@pytest.mark.parametrize(
    ("path", "arrival", "waits"),
    [
        ([(0, 0)], 0, 0),
        ([(0, 0), (0, 0)], 0, 0),
        ([(0, 0), (0, 1), (0, 1), (0, 1)], 1, 0),
        ([(0, 0), (0, 0), (0, 1), (0, 1)], 2, 1),
        # 时刻 1、2 停在终点，离开后在时刻 4 才最后一次到达。
        ([(0, 0), (0, 1), (0, 1), (0, 2), (0, 1), (0, 1)], 4, 1),
    ],
)
def test_arrival_time_and_waits_ignore_final_stay(
    path: Path, arrival: int, waits: int
) -> None:
    assert arrival_time(path) == arrival
    assert count_wait_steps(path) == waits


def test_arrival_time_rejects_empty_path() -> None:
    with pytest.raises(ValueError, match="empty"):
        arrival_time([])


def test_evaluate_reports_conflict_of_independent_paths_in_corridor() -> None:
    result = PlanResult("ok", [RIGHT, LEFT], expanded=0)
    assert find_conflicts([RIGHT, LEFT]) == [Conflict(0, 1, 2, (0, 2))]
    assert evaluate(CORRIDOR, result, 0.5, 10.0) == Metrics(
        success=False,
        total_cost=8,
        wait_steps=0,
        num_conflicts=1,
        planning_time_s=0.5,
    )


def test_evaluate_accepts_conflict_free_paths_in_corridor() -> None:
    result = PlanResult("ok", [DODGE, WAIT_ONCE], expanded=0)
    assert evaluate(CORRIDOR, result, 0.5, 10.0) == Metrics(
        success=True,
        total_cost=11,
        wait_steps=1,
        num_conflicts=0,
        planning_time_s=0.5,
    )


@pytest.mark.parametrize(
    ("status", "elapsed_s", "expected_time_s"),
    [
        ("no_solution", 0.5, 0.5),
        ("timeout", 10.2, 10.0),
        # 方法可能略早于时限就停止，仍记为时限。
        ("timeout", 9.9, 10.0),
    ],
)
def test_evaluate_leaves_path_metrics_empty_without_paths(
    status: str, elapsed_s: float, expected_time_s: float
) -> None:
    result = PlanResult(status, None, expanded=0)
    assert evaluate(CORRIDOR, result, elapsed_s, 10.0) == Metrics(
        success=False,
        total_cost=None,
        wait_steps=None,
        num_conflicts=None,
        planning_time_s=expected_time_s,
    )


@pytest.mark.parametrize(
    ("elapsed_s", "success"), [(10.0, True), (10.1, False)]
)
def test_evaluate_requires_result_within_time_limit(
    elapsed_s: float, success: bool
) -> None:
    result = PlanResult("ok", [DODGE, WAIT_ONCE], expanded=0)
    metrics = evaluate(CORRIDOR, result, elapsed_s, 10.0)
    assert metrics.success is success
    assert metrics.planning_time_s == 10.0


@pytest.mark.parametrize(
    ("paths", "message"),
    [
        ([RIGHT], "1 paths for 2 agents"),
        ([RIGHT, []], "Agent 1 has an empty path"),
        ([RIGHT[1:], LEFT], "Agent 0 must go from"),
        ([RIGHT, LEFT[:-1]], "Agent 1 must go from"),
        ([[(0, 0), (0, 4)], LEFT], "illegal move at time 1"),
        (
            [[(0, 0), (0, 1), (1, 1), *RIGHT[1:]], LEFT],
            "illegal move at time 2",
        ),
    ],
)
def test_evaluate_rejects_invalid_paths(
    paths: list[Path], message: str
) -> None:
    result = PlanResult("ok", paths, expanded=0)
    with pytest.raises(ValueError, match=message):
        evaluate(CORRIDOR, result, 0.5, 10.0)
