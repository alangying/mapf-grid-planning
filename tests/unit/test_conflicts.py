"""检查点冲突和边冲突的检测。"""

import pytest

from mapf_grid.conflicts import Conflict, find_conflicts


def test_find_conflicts_reports_vertex_conflict() -> None:
    paths = [
        [(0, 0), (0, 1), (0, 2)],
        [(1, 1), (0, 1), (1, 1)],
    ]
    assert find_conflicts(paths) == [Conflict(0, 1, 1, (0, 1))]


def test_find_conflicts_reports_edge_conflict_at_arrival_time() -> None:
    paths = [
        [(0, 0), (0, 0), (0, 1)],
        [(0, 1), (0, 1), (0, 0)],
    ]
    assert find_conflicts(paths) == [
        Conflict(0, 1, 2, cell=(0, 1), from_cell=(0, 0))
    ]


def test_find_conflicts_allows_following() -> None:
    paths = [
        [(0, 1), (0, 2), (0, 3)],
        [(0, 0), (0, 1), (0, 2)],
    ]
    assert find_conflicts(paths) == []


def test_find_conflicts_allows_rotation_of_four_agents() -> None:
    # 四个智能体绕 2x2 方格同向转一步，没有任何一对在交换位置。
    ring = [(0, 0), (0, 1), (1, 1), (1, 0)]
    paths = [[ring[i], ring[(i + 1) % 4]] for i in range(4)]
    assert find_conflicts(paths) == []


@pytest.mark.parametrize("parked_first", [True, False])
def test_find_conflicts_detects_hit_on_agent_parked_at_goal(
    parked_first: bool,
) -> None:
    parked = [(0, 1), (0, 2)]
    passing = [(1, 0), (1, 1), (1, 2), (0, 2), (0, 3)]
    paths = [parked, passing] if parked_first else [passing, parked]
    assert find_conflicts(paths) == [Conflict(0, 1, 3, (0, 2))]


def test_find_conflicts_counts_every_time_step_of_overlap() -> None:
    paths = [
        [(0, 0)],
        [(0, 1), (0, 0), (0, 0), (0, 1)],
    ]
    assert find_conflicts(paths) == [
        Conflict(0, 1, 1, (0, 0)),
        Conflict(0, 1, 2, (0, 0)),
    ]


def test_find_conflicts_sorts_by_time_then_agents() -> None:
    paths = [
        [(0, 0), (0, 1), (0, 2)],
        [(2, 2), (1, 2), (0, 2)],
        [(1, 1), (0, 1), (0, 2)],
    ]
    found = [(c.time, c.agent_a, c.agent_b) for c in find_conflicts(paths)]
    assert found == [(1, 0, 2), (2, 0, 1), (2, 0, 2), (2, 1, 2)]


def test_find_conflicts_returns_nothing_without_paths() -> None:
    assert find_conflicts([]) == []


def test_find_conflicts_rejects_empty_path() -> None:
    with pytest.raises(ValueError, match=r"agents: \[1\]"):
        find_conflicts([[(0, 0)], []])
