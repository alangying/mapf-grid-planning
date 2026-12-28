"""检查 CBS 超时案例的统计、图和命令。

真正的案例要跑一分多钟，这里换成同一张地图上很快就能解出的种子。
"""

import csv
from pathlib import Path

import pytest

from mapf_grid import cbs_timeout_case
from mapf_grid.cbs_timeout_case import (
    count_nodes,
    draw_figure,
    keep_agents,
    main,
    make_case,
    solve,
)
from mapf_grid.conflicts import Conflict, find_conflicts
from mapf_grid.models import PlanResult
from mapf_grid.planners import independent

MAIN_RESULTS = Path(__file__).parents[2] / "results" / "raw" / "main.csv"
QUICK_SEED = 112


@pytest.fixture
def quick_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """换成很快就能解出的种子。"""
    monkeypatch.setattr(cbs_timeout_case, "SEED", QUICK_SEED)


def test_make_case_matches_main_experiment_record() -> None:
    instance = make_case()
    result = independent.plan(instance, 10)
    assert result.paths is not None

    with MAIN_RESULTS.open(encoding="utf-8", newline="") as file:
        [record] = [
            row
            for row in csv.DictReader(file)
            if (row["map_name"], row["num_agents"], row["seed"])
            == ("warehouse", "8", "111")
            and row["method"] == "independent"
        ]
    cost = sum(len(path) - 1 for path in result.paths)
    assert cost == int(record["sum_of_costs"]) == 102
    assert len(find_conflicts(result.paths)) == int(record["conflicts"]) == 4


def test_shown_agents_meet_at_parked_goal() -> None:
    paths = independent.plan(make_case(), 10).paths
    assert paths is not None
    goal = paths[6][-1]
    # 6 号先停下，4 号和 1 号之后才到这一格。
    assert goal == (3, 16)
    assert len(paths[6]) - 1 == 8
    assert paths[4].index(goal) == 18
    assert paths[1].index(goal) == 22


def test_keep_agents_keeps_their_starts_and_goals() -> None:
    instance = make_case()
    smaller = keep_agents(instance, (2, 5, 7))
    assert smaller.starts == tuple(instance.starts[i] for i in (2, 5, 7))
    assert smaller.goals == tuple(instance.goals[i] for i in (2, 5, 7))
    assert smaller.grid == instance.grid


def test_groups_cover_every_agent_once() -> None:
    assert sorted(sum(cbs_timeout_case.GROUPS, ())) == list(range(8))


def test_count_nodes_groups_by_cost_pair_time_and_cell() -> None:
    visits = [
        (5, Conflict(0, 2, time=1, cell=(1, 1))),
        (5, Conflict(0, 2, time=3, cell=(1, 1))),
        (5, Conflict(0, 2, time=3, cell=(1, 1))),
        (5, Conflict(0, 1, time=1, cell=(1, 1))),
        (6, Conflict(0, 2, time=1, cell=(1, 1), from_cell=(1, 0))),
        (6, None),
    ]
    assert [tuple(row.values()) for row in count_nodes(visits)] == [
        (5, 0, 1, 1, 1, 1, 1),
        (5, 0, 2, 1, 1, 1, 1),
        (5, 0, 2, 3, 1, 1, 2),
        (6, None, None, None, None, None, 1),
        (6, 0, 2, 1, 1, 1, 1),
    ]


def test_solve_fails_clearly_when_search_is_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cbs_timeout_case.cbs,
        "plan",
        lambda *args, **kwargs: PlanResult("timeout", None, 0),
    )
    with pytest.raises(RuntimeError, match="timeout"):
        solve(make_case())


@pytest.mark.usefixtures("quick_case")
def test_draw_figure_shows_nodes_of_every_cost() -> None:
    instance = make_case()
    _, visits = solve(instance)
    _, right = draw_figure(instance, visits).axes

    widths = [bar.get_width() for bar in right.patches]
    assert sum(widths) == len(visits)
    labels = [label.get_text() for label in right.get_yticklabels()]
    assert labels == [str(cost) for cost in sorted({c for c, _ in visits})]


@pytest.mark.usefixtures("quick_case")
def test_main_writes_same_tables_every_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    nodes = tmp_path / "raw" / "cbs_timeout_nodes.csv"
    runs = tmp_path / "raw" / "cbs_timeout_runs.csv"
    figure = tmp_path / "summary" / "cbs_timeout_case.png"
    arguments = ["--results-dir", str(tmp_path)]

    assert main(arguments) == 0
    first = nodes.read_bytes(), runs.read_bytes()
    assert main(arguments) == 0
    assert (nodes.read_bytes(), runs.read_bytes()) == first
    assert b"\r" not in first[0] + first[1]

    with runs.open(encoding="utf-8", newline="") as file:
        run_rows = list(csv.DictReader(file))
    with nodes.open(encoding="utf-8", newline="") as file:
        node_rows = list(csv.DictReader(file))
    assert [row["agents"].replace(" ", "") for row in run_rows] == [
        "01234567",
        "1234567",
        "0234567",
        "0134567",
        "0124567",
        "0123567",
        "0123467",
        "0123457",
        "0123456",
        "01346",
        "257",
    ]
    total = sum(int(row["nodes"]) for row in node_rows)
    assert total == int(run_rows[0]["high_level_nodes"])
    assert figure.read_bytes().startswith(b"\x89PNG")
    output = capsys.readouterr().out
    assert all(str(path) in output for path in (nodes, runs, figure))
