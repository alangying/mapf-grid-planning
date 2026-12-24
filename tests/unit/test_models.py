"""检查共用数据结构的合法性校验。"""

import pytest

from mapf_grid.grid import Cell, Grid, Path
from mapf_grid.models import Constraints, Instance, PlanResult

GRID = Grid(2, 3, frozenset({(1, 1)}))


def make_instance(
    starts: tuple[Cell, ...], goals: tuple[Cell, ...]
) -> Instance:
    return Instance(GRID, starts, goals, map_name="test", seed=0)


def test_instance_reports_number_of_agents() -> None:
    instance = make_instance(((0, 0), (0, 2)), ((0, 2), (0, 0)))
    assert instance.num_agents == 2


@pytest.mark.parametrize(
    ("starts", "goals", "message"),
    [
        (((0, 0),), ((0, 1), (0, 2)), "1 starts but 2 goals"),
        ((), (), "at least one agent"),
        (((0, 0), (0, 0)), ((0, 1), (0, 2)), "Duplicate cells in starts"),
        (((0, 0), (0, 1)), ((0, 2), (0, 2)), "Duplicate cells in goals"),
        (((1, 1),), ((0, 0),), "Not free cells in starts"),
        (((0, 0),), ((9, 9),), "Not free cells in goals"),
    ],
)
def test_instance_rejects_invalid_agents(
    starts: tuple[Cell, ...], goals: tuple[Cell, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        make_instance(starts, goals)


def test_constraints_are_empty_by_default() -> None:
    constraints = Constraints()
    assert not constraints.vertex
    assert not constraints.edge
    assert not constraints.parked


def test_plan_result_accepts_paths_when_ok() -> None:
    result = PlanResult("ok", [[(0, 0), (0, 1)]], expanded=2)
    assert result.high_level_nodes == 0


def test_plan_result_rejects_unknown_status() -> None:
    with pytest.raises(ValueError, match="Unknown plan status"):
        PlanResult("done", None, expanded=0)


@pytest.mark.parametrize(
    ("status", "paths"), [("ok", None), ("timeout", [[(0, 0)]])]
)
def test_plan_result_rejects_status_and_paths_mismatch(
    status: str, paths: list[Path] | None
) -> None:
    with pytest.raises(ValueError, match="only when status is 'ok'"):
        PlanResult(status, paths, expanded=0)
