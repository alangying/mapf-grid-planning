"""检查窄通道案例的结果、推算和输出文件。"""

import csv
from pathlib import Path

import pytest

from mapf_grid import corridor_case
from mapf_grid.conflicts import find_conflicts
from mapf_grid.corridor_case import (
    collect_rows,
    draw_figure,
    main,
    make_corridor,
    reachable_cells,
)
from mapf_grid.grid import Grid
from mapf_grid.models import PlanResult

STRAIGHT = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]


def _parse_path(text: str) -> list[tuple[int, int]]:
    cells = (cell.split(":") for cell in text.split())
    return [(int(row), int(col)) for row, col in cells]


def test_make_corridor_matches_task_example() -> None:
    instance = make_corridor(2)
    assert instance.grid == Grid(
        2, 5, frozenset({(1, 0), (1, 1), (1, 3), (1, 4)})
    )
    assert instance.starts == ((0, 0), (0, 4))
    assert instance.goals == ((0, 4), (0, 0))


def test_make_corridor_changes_only_numbering_when_b_is_first() -> None:
    instance = make_corridor(2, "BA")
    assert instance.grid == make_corridor(2).grid
    assert instance.starts == ((0, 4), (0, 0))
    assert instance.goals == ((0, 0), (0, 4))


def test_reachable_cells_shrink_to_nothing_with_middle_alcove() -> None:
    cells = reachable_cells(make_corridor(2).grid, (0, 4), STRAIGHT)
    assert cells == [
        {(0, 4)},
        {(0, 3), (0, 4)},
        {(0, 3), (0, 4)},
        {(0, 4)},
        set(),
    ]


def test_reachable_cells_include_alcove_when_reached_in_time() -> None:
    cells = reachable_cells(make_corridor(3).grid, (0, 4), STRAIGHT)
    assert cells[2] == {(0, 3), (0, 4), (1, 3)}
    # 躲进凹处后，A 从上面走过，B 就能接着往左走。
    assert cells[4] == {(0, 3), (1, 3)}


def test_collect_rows_gives_expected_status_and_cost() -> None:
    results = [
        (
            row["alcove_col"],
            row["method"],
            row["first_agent"],
            row["status"],
            row["total_cost"],
        )
        for row in collect_rows()
    ]
    assert results == [
        (1, "prioritized", "A", "no_solution", None),
        (1, "prioritized", "B", "ok", 11),
        (1, "cbs", None, "ok", 11),
        (2, "prioritized", "A", "no_solution", None),
        (2, "prioritized", "B", "no_solution", None),
        (2, "cbs", None, "ok", 11),
        (3, "prioritized", "A", "ok", 11),
        (3, "prioritized", "B", "no_solution", None),
        (3, "cbs", None, "ok", 11),
    ]


def test_collect_rows_puts_paths_under_the_right_agent() -> None:
    solved = [row for row in collect_rows() if row["status"] == "ok"]
    assert len(solved) == 5
    for row in solved:
        path_a = _parse_path(str(row["path_a"]))
        path_b = _parse_path(str(row["path_b"]))
        assert (path_a[0], path_a[-1]) == ((0, 0), (0, 4))
        assert (path_b[0], path_b[-1]) == ((0, 4), (0, 0))
        assert not find_conflicts([path_a, path_b])


def test_draw_figure_shows_every_time_step() -> None:
    figure = draw_figure()
    titles = [ax.get_title() for ax in figure.get_axes()]
    # 上排 5 个时刻，后面留两个空位；下排 7 个时刻。
    assert titles[:7] == ["t=0", "t=1", "t=2", "t=3", "t=4", "", ""]
    assert titles[7:] == [f"t={now}" for now in range(7)]

    # 每幅图里先写时刻，再在格子中央写智能体名称。
    texts = [
        [(text.get_text(), text.get_position()) for text in ax.texts]
        for ax in figure.get_axes()
    ]
    assert texts[2] == [("A", (2, 0)), ("B", (3, 0)), ("B", (4, 0))]
    assert [text for text, _ in texts[4]] == ["A", "no cell for B"]
    assert sorted(texts[7 + 3]) == [("A", (2, 0)), ("B", (2, 1))]
    assert sorted(texts[7 + 6]) == [("A", (4, 0)), ("B", (0, 0))]


def test_draw_figure_fails_clearly_when_cbs_has_no_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        corridor_case.cbs,
        "plan",
        lambda instance, limit: PlanResult("timeout", None, 0),
    )
    with pytest.raises(RuntimeError, match="CBS"):
        draw_figure()


def test_main_writes_same_table_every_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    table = tmp_path / "raw" / "corridor_case.csv"
    figure = tmp_path / "summary" / "corridor_case.png"
    arguments = ["--results-dir", str(tmp_path)]

    assert main(arguments) == 0
    first = table.read_bytes()
    assert main(arguments) == 0
    assert table.read_bytes() == first
    assert b"\r" not in first

    with table.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert tuple(rows[0]) == corridor_case.CSV_HEADER
    assert len(rows) == 9
    # 没有解时留空，不写 0。
    assert rows[0]["total_cost"] == rows[0]["path_a"] == ""
    assert figure.read_bytes().startswith(b"\x89PNG")
    output = capsys.readouterr().out
    assert str(table) in output
    assert str(figure) in output
