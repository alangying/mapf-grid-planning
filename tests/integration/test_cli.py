"""检查命令行入口和各个子命令。"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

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


@pytest.mark.parametrize(
    "argv", [["run", "--config", str(SMOKE_CONFIG)], ["plot"]]
)
def test_unfinished_commands_fail_clearly(
    argv: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    assert main(argv) == 1
    assert "尚未接入" in caplog.text
