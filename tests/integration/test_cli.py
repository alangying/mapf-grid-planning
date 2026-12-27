"""检查命令行入口和各个子命令。"""

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mapf_grid import cli
from mapf_grid.cli import main

SMOKE_CONFIG = Path(__file__).parents[2] / "configs" / "smoke.yaml"


def test_module_help_lists_all_commands() -> None:
    # 用子进程确认 python -m 的方式可用。
    result = subprocess.run(
        [sys.executable, "-m", "mapf_grid.cli", "--help"],
        capture_output=True,
        encoding="utf-8",
        env=os.environ | {"PYTHONUTF8": "1"},
        check=True,
    )
    for command in ("demo", "run", "plot"):
        assert f"\n    {command} " in result.stdout


@pytest.mark.parametrize("command", ["demo", "run", "plot"])
def test_command_supports_help(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        main([command, "--help"])
    assert error.value.code == 0
    assert f"mapf_grid.cli {command}" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [[], ["unknown"], ["run"]])
def test_main_rejects_wrong_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2


def test_demo_shows_conflict_in_corridor(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["demo"]) == 0
    output = capsys.readouterr().out
    assert "时刻 2，智能体 0 和 1，格子 (0, 2)" in output
    assert "是否成功: 否" in output
    assert "总代价: 8" in output
    assert "冲突数: 1" in output


def test_run_dry_run_reports_number_of_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["run", "--config", str(SMOKE_CONFIG), "--dry-run"]) == 0
    assert "运行次数: 36" in capsys.readouterr().out


def test_run_reports_invalid_config(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("experiment: test\n", encoding="utf-8")
    assert main(["run", "--config", str(path), "--dry-run"]) == 2
    assert "missing fields" in caplog.text


def test_run_reports_missing_config(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert main(["run", "--config", str(tmp_path / "none.yaml")]) == 2
    assert "none.yaml" in caplog.text


RUN_CONFIG = """
experiment: cli
time_limit_s: 10
seeds: {first: 0, last: 1}
num_agents: [4]
maps:
  - {name: random, density: 0.2}
  - {name: warehouse}
  - {name: room}
methods:
  - {name: independent}
  - {name: prioritized, order: longest_first}
  - {name: cbs}
"""


@pytest.fixture
def run_argv(tmp_path: Path) -> list[str]:
    """用真实的实例、规划方法和指标运行，结果写到临时目录。"""
    config = tmp_path / "cli.yaml"
    config.write_text(RUN_CONFIG, encoding="utf-8")
    return ["run", "--config", str(config), "--output-dir", str(tmp_path)]


def test_run_writes_one_row_per_run_and_skips_them_next_time(
    run_argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(run_argv) == 0
    output = tmp_path / "cli.csv"
    content = output.read_bytes()
    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 18
    assert {row["status"] for row in rows} == {"ok"}
    # 同一实例的三种方法排在一起。独立 A* 的总代价是下界，CBS 最优。
    for start in range(0, len(rows), 3):
        methods = [row["method"] for row in rows[start : start + 3]]
        assert methods == ["independent", "prioritized", "cbs"]
        lower, prioritized, optimal = (
            int(row["sum_of_costs"]) for row in rows[start : start + 3]
        )
        assert lower <= optimal <= prioritized
        assert rows[start + 1]["success"] == "True"
        assert rows[start + 2]["success"] == "True"
    assert "新完成: 18 次" in capsys.readouterr().out

    assert main(run_argv) == 0
    assert "新完成: 0 次" in capsys.readouterr().out
    assert output.read_bytes() == content


def test_run_refuses_method_without_planner(
    run_argv: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delitem(cli._PLANNERS, "cbs")
    assert main(run_argv) == 1
    assert "Unknown methods: ['cbs']" in caplog.text
    assert not (tmp_path / "cli.csv").exists()


def test_run_explains_how_to_continue_after_interrupt(
    run_argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def interrupt(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setitem(cli._PLANNERS, "independent", interrupt)
    assert main(run_argv) == 1
    assert "已中断" in caplog.text


def test_plot_reads_results_written_by_run(
    run_argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = Path(run_argv[2])
    config.write_text(
        RUN_CONFIG.replace("experiment: cli", "experiment: main"),
        encoding="utf-8",
    )
    output = tmp_path / "summary"
    argv = ["plot", "--input-dir", str(tmp_path), "--output-dir", str(output)]

    assert main(run_argv) == 0
    assert main(argv) == 0

    printed = capsys.readouterr().out
    for name in ("main.csv", "main_success.png", "main_time.png"):
        assert (output / name).stat().st_size > 0
        assert str(output / name) in printed


def test_plot_reports_missing_results(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert main(["plot", "--input-dir", str(tmp_path)]) == 1
    assert "No experiment results" in caplog.text
