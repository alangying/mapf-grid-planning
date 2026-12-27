"""检查汇总与绘图，全部使用手工编写的假数据。"""

import csv
from dataclasses import replace
from pathlib import Path

import pytest

from mapf_grid import plotting
from mapf_grid.plotting import (
    INDEPENDENT,
    Method,
    Run,
    check_runs,
    load_runs,
    make_report,
    summarize,
    wilson_interval,
)
from mapf_grid.runner import COLUMNS

LONGEST = ("prioritized", "longest_first")
SHORTEST = ("prioritized", "shortest_first")
RANDOM = ("prioritized", "random")
CBS = ("cbs", "")


def solved(method: Method, seed: int, cost: int, *, conflicts: int = 0) -> Run:
    """一次返回了路径的运行，有冲突时不算成功。"""
    return Run(
        condition=("room", "", 4),
        seed=seed,
        method=method,
        status="ok",
        success=conflicts == 0,
        total_cost=cost,
        conflicts=conflicts,
        time_s=0.5,
        time_limit_s=10.0,
        git_commit="abc",
    )


def failed(method: Method, seed: int, status: str, time_s: float) -> Run:
    """一次没有返回路径的运行。"""
    return replace(
        solved(method, seed, 0),
        status=status,
        success=False,
        total_cost=None,
        conflicts=None,
        time_s=time_s,
    )


# 3 个实例：第 0 个三种方法都成功，第 1 个独立 A* 有冲突，第 2 个
# CBS 超时。
EXAMPLE = [
    solved(INDEPENDENT, 0, 10),
    solved(LONGEST, 0, 11),
    solved(CBS, 0, 10),
    solved(INDEPENDENT, 1, 20, conflicts=2),
    solved(LONGEST, 1, 26),
    solved(CBS, 1, 21),
    solved(INDEPENDENT, 2, 40, conflicts=5),
    solved(LONGEST, 2, 80),
    failed(CBS, 2, "timeout", 10.0),
]


def write_runs(path: Path, runs: list[Run]) -> None:
    """按批量运行的格式写出 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, restval="", lineterminator="\n")
        writer.writeheader()
        for run in runs:
            map_name, density, num_agents = run.condition
            row = {
                "experiment": path.stem,
                "map_name": map_name,
                "density": density,
                "num_agents": num_agents,
                "seed": run.seed,
                "method": run.method[0],
                "order": run.method[1],
                "status": run.status,
                "success": run.success,
                "sum_of_costs": run.total_cost,
                "conflicts": run.conflicts,
                "planning_time_s": run.time_s,
                "git_commit": run.git_commit,
                "time_limit_s": run.time_limit_s,
            }
            writer.writerow(
                {k: "" if v is None else v for k, v in row.items()}
            )


def test_load_runs_restores_written_runs(tmp_path: Path) -> None:
    path = tmp_path / "main.csv"
    write_runs(path, EXAMPLE)
    assert load_runs(path) == EXAMPLE


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("sum_of_costs", "cost", "Unexpected header"),
        (",timeout,", ",error,", "Failed run at .*main.csv:10"),
        (",26,", ",x,", "Damaged row at .*main.csv:6"),
        (",26,", ",", "Damaged row at .*main.csv:6"),
    ],
)
def test_load_runs_rejects_bad_file(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    path = tmp_path / "main.csv"
    write_runs(path, EXAMPLE)
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_runs(path)


def test_summarize_compares_costs_only_where_avoiding_methods_succeed() -> (
    None
):
    independent, prioritized, cbs = summarize(EXAMPLE)
    # 第 2 个实例 CBS 超时，不参与比较；第 1 个只有独立 A* 失败，
    # 仍然参与。
    assert [r["compared"] for r in (independent, prioritized, cbs)] == [2] * 3
    assert independent["mean_cost"] == 15
    assert prioritized["mean_cost"] == 18.5
    assert cbs["mean_cost"] == 15.5
    # 两个实例分别多出 10% 和 30%，以及 0% 和 5%。
    assert prioritized["extra_cost_pct"] == pytest.approx(20)
    assert prioritized["extra_cost_pct_low"] == pytest.approx(15)
    assert prioritized["extra_cost_pct_high"] == pytest.approx(25)
    assert cbs["extra_cost_pct"] == pytest.approx(2.5)


def test_summarize_counts_all_runs_for_success_and_time() -> None:
    independent, _, cbs = summarize(EXAMPLE)
    assert (independent["runs"], independent["successes"]) == (3, 1)
    assert independent["conflicts"] == 2
    assert (cbs["runs"], cbs["successes"], cbs["timeouts"]) == (3, 2, 1)
    assert cbs["success_pct"] == pytest.approx(200 / 3)
    # 用时为 0.5、0.5、10，超时的一次也计入。
    assert cbs["time_s"] == 0.5
    assert cbs["time_s_high"] == 5.25


def test_summarize_leaves_cost_empty_when_nothing_to_compare() -> None:
    runs = [
        solved(INDEPENDENT, 0, 10),
        failed(LONGEST, 0, "no_solution", 0.1),
        solved(CBS, 0, 10),
    ]
    row = summarize(runs)[1]
    assert (row["compared"], row["no_solution"]) == (0, 1)
    assert row["mean_cost"] is None
    assert row["extra_cost_pct"] is None


@pytest.mark.parametrize(
    ("successes", "total", "expected"),
    # 手工代入公式：0/20 的上限为 z^2 / (20 + z^2)。
    [
        (0, 20, (0.0, 0.1611)),
        (20, 20, (0.8389, 1.0)),
        (10, 20, (0.2993, 0.7007)),
    ],
)
def test_wilson_interval_matches_known_values(
    successes: int, total: int, expected: tuple[float, float]
) -> None:
    interval = wilson_interval(successes, total)
    assert interval == pytest.approx(expected, abs=1e-4)


def test_check_runs_accepts_complete_results(
    caplog: pytest.LogCaptureFixture,
) -> None:
    check_runs(EXAMPLE)
    assert not caplog.records


@pytest.mark.parametrize(
    ("runs", "message"),
    [
        ([], "no runs"),
        (EXAMPLE[:-1], "Expected 9 runs .* got 8"),
        ([*EXAMPLE, EXAMPLE[0]], "Duplicate run"),
        ([r for r in EXAMPLE if r.method != INDEPENDENT], "independent"),
        (
            [replace(EXAMPLE[0], time_limit_s=5.0), *EXAMPLE[1:]],
            "Mixed time limits",
        ),
        (
            [failed(INDEPENDENT, 0, "timeout", 10.0), *EXAMPLE[1:]],
            "No lower bound",
        ),
        # 标为成功，但有冲突。
        (
            [EXAMPLE[0], replace(EXAMPLE[1], conflicts=1), *EXAMPLE[2:]],
            "Invalid success",
        ),
        # 优先级规划低于 CBS 的最优值。
        (
            [*EXAMPLE[:4], solved(LONGEST, 1, 20), *EXAMPLE[5:]],
            "costs 20 .* seed 1, less than the lower bound 21",
        ),
        # CBS 低于独立 A* 给出的下界。
        (
            [*EXAMPLE[:2], solved(CBS, 0, 9), *EXAMPLE[3:]],
            "costs 9 .* seed 0, less than the lower bound 10",
        ),
    ],
)
def test_check_runs_rejects_unusable_results(
    runs: list[Run], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        check_runs(runs)


@pytest.mark.parametrize("commit", ["abc-dirty", "def"])
def test_check_runs_warns_when_not_from_one_clean_commit(
    commit: str, caplog: pytest.LogCaptureFixture
) -> None:
    check_runs([replace(EXAMPLE[0], git_commit=commit), *EXAMPLE[1:]])
    assert commit in caplog.text


def test_make_report_writes_tables_and_figures(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    write_runs(tmp_path / "main.csv", EXAMPLE)
    # 消融只补跑另外两种顺序，长路径优先和下界取自主实验。
    write_runs(
        tmp_path / "ablation.csv",
        [
            solved(method, seed, cost)
            for method in (RANDOM, SHORTEST)
            for seed, cost in enumerate((12, 24, 60))
        ],
    )
    output = tmp_path / "summary"

    written = make_report(tmp_path, output)

    assert [path.name for path in written] == [
        "main.csv",
        "ablation.csv",
        "main_success.png",
        "main_extra_cost.png",
        "main_time.png",
        "main_conflicts.png",
        "ablation.png",
    ]
    assert all(path.stat().st_size > 0 for path in written)
    assert "Skipping density" in caplog.text
    with (output / "ablation.csv").open(encoding="utf-8") as file:
        rows = {row["order"]: row for row in csv.DictReader(file)}
    assert set(rows) == {"", "random", "shortest_first", "longest_first"}
    # 三种顺序在 3 个实例上都成功，长路径优先多出 10%、30%、100%。
    assert rows["longest_first"]["compared"] == "3"
    assert rows["longest_first"]["extra_cost_pct"] == "30"


def test_make_report_draws_density_experiment(tmp_path: Path) -> None:
    runs = [
        replace(run, condition=("random", density, 12))
        for density in ("0.0", "0.1")
        for run in EXAMPLE
    ]
    write_runs(tmp_path / "density.csv", runs)
    written = make_report(tmp_path, tmp_path / "summary")
    assert [path.name for path in written] == ["density.csv", "density.png"]


def test_make_report_writes_nothing_when_any_experiment_is_bad(
    tmp_path: Path,
) -> None:
    write_runs(tmp_path / "main.csv", EXAMPLE)
    write_runs(tmp_path / "density.csv", EXAMPLE[:-1])
    output = tmp_path / "summary"
    with pytest.raises(ValueError, match="finish the experiment"):
        make_report(tmp_path, output)
    assert not output.exists()


def test_make_report_needs_main_for_ablation(tmp_path: Path) -> None:
    write_runs(tmp_path / "ablation.csv", [solved(RANDOM, 0, 12)])
    with pytest.raises(ValueError, match="needs main.csv"):
        make_report(tmp_path, tmp_path / "summary")


def test_figures_show_units_repeats_and_spread() -> None:
    rows = summarize(EXAMPLE)
    figures = plotting._draw("main", rows, EXAMPLE)
    for suffix, label, note in (
        ("_success", "成功率（%）", "95% 置信区间"),
        ("_extra_cost", "比下界多出的代价（%）", "四分位区间"),
        ("_time", "规划时间（秒，对数轴）", "四分位区间"),
        ("_conflicts", "冲突数（次）", "四分位区间"),
    ):
        figure = figures[suffix]
        ax = figure.axes[0]
        assert ax.get_ylabel() == label
        assert ax.get_xlabel() == "智能体数量（个）"
        assert "每种条件 3 个实例" in figure.get_supxlabel()
        assert note in figure.get_supxlabel()
    # 代价图的刻度下方注明参与比较的实例数。
    ticks = figures["_extra_cost"].axes[0].get_xticklabels()
    assert [tick.get_text() for tick in ticks] == ["4\nn=2"]


def test_font_settings_warn_without_chinese_font(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(plotting, "get_font_names", lambda: ["DejaVu Sans"])
    assert plotting._font_settings()["font.family"] == ["DejaVu Sans"]
    assert "No Chinese font" in caplog.text
