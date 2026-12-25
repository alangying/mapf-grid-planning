"""用假的规划方法和手写实例检查批量运行。"""

import csv
import os
import subprocess
import time
from pathlib import Path

import pytest

from mapf_grid import runner
from mapf_grid.config import RunSpec
from mapf_grid.grid import Grid
from mapf_grid.metrics import evaluate
from mapf_grid.models import Instance, PlanResult
from mapf_grid.runner import COLUMNS, read_git_commit, run_batch

# 1x2 的地图，唯一的智能体从左走到右。
TINY = Instance(
    Grid(1, 2, frozenset()), ((0, 0),), ((0, 1),), map_name="tiny", seed=0
)
OK = PlanResult("ok", [[(0, 0), (0, 1)]], expanded=2, high_level_nodes=1)


@pytest.fixture(autouse=True)
def tiny_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认用手写实例代替随机生成的实例，方便手算结果。"""
    monkeypatch.setattr(runner, "make_instance", lambda *args: TINY)


def make_spec(seed: int = 0, method: str = "fake", **changes) -> RunSpec:
    values = {
        "experiment": "demo",
        "map_name": "random",
        "density": 0.2,
        "num_agents": 1,
        "seed": seed,
        "method": method,
        "order": None,
    }
    return RunSpec(**(values | changes))


def make_specs(count: int = 4) -> list[RunSpec]:
    return [make_spec(seed) for seed in range(count)]


def plan_ok(instance: Instance, time_limit_s: float) -> PlanResult:
    return OK


def run(output_path: Path, specs: list[RunSpec], plan=plan_ok, **changes):
    """用假的规划方法运行，changes 替换其中的参数。"""
    arguments = {"time_limit_s": 10, "git_commit": "abc123"} | changes
    return run_batch(
        specs, planners={"fake": plan}, output_path=output_path, **arguments
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture
def output(tmp_path: Path) -> Path:
    return tmp_path / "raw" / "demo.csv"


class FakeClock:
    """由测试控制的计时器，不需要真的等待。"""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(time, "perf_counter", fake)
    return fake


def test_run_batch_writes_all_columns_for_successful_run(
    output: Path, clock: FakeClock
) -> None:
    def plan(instance: Instance, time_limit_s: float) -> PlanResult:
        clock.now += 1.5
        return OK

    assert run(output, make_specs(1), plan) == 1

    assert output.read_text(encoding="utf-8").splitlines() == [
        ",".join(COLUMNS),
        "demo,random,0.2,1,0,fake,,ok,True,1,0,0,2,1,1.500000,abc123,10.0,",
    ]


def test_run_batch_generates_instance_from_spec(
    output: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received = []

    def record(*args: object) -> Instance:
        received.append(args)
        return TINY

    monkeypatch.setattr(runner, "make_instance", record)
    specs = [
        make_spec(seed=3, num_agents=5),
        make_spec(seed=4, map_name="room", density=None),
    ]
    run(output, specs)

    assert received == [("random", 5, 3, 0.2), ("room", 1, 4, None)]
    assert [row["density"] for row in read_rows(output)] == ["0.2", ""]


def test_planning_time_excludes_instance_and_metrics(
    output: Path, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def slow_instance(*args: object) -> Instance:
        clock.now += 100
        return TINY

    def slow_metrics(*args: object) -> object:
        clock.now += 100
        return evaluate(*args)

    def plan(instance: Instance, time_limit_s: float) -> PlanResult:
        clock.now += 2
        return OK

    monkeypatch.setattr(runner, "make_instance", slow_instance)
    monkeypatch.setattr(runner, "evaluate", slow_metrics)
    run(output, make_specs(1), plan)

    row = read_rows(output)[0]
    assert row["status"] == "ok"
    assert float(row["planning_time_s"]) == 2


def test_run_batch_passes_order_only_when_given(output: Path) -> None:
    received = []

    def plan(instance: Instance, limit: float, **params) -> PlanResult:
        received.append((limit, params))
        return OK

    run(output, [make_spec(), make_spec(order="random")], plan)

    assert received == [(10, {}), (10, {"order": "random"})]
    assert [row["order"] for row in read_rows(output)] == ["", "random"]


def test_run_batch_keeps_metrics_but_not_success_when_conflicts(
    output: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 两个智能体对向交换位置，各走 1 步，有 1 次边冲突。
    cells = ((0, 0), (0, 1))
    swap = Instance(TINY.grid, cells, cells[::-1], map_name="tiny", seed=0)
    paths = [list(cells), list(cells[::-1])]
    monkeypatch.setattr(runner, "make_instance", lambda *args: swap)

    run(output, make_specs(1), lambda *args: PlanResult("ok", paths, 2))

    row = read_rows(output)[0]
    assert (row["status"], row["success"]) == ("ok", "False")
    assert (row["sum_of_costs"], row["conflicts"]) == ("2", "1")


def test_run_batch_leaves_metrics_blank_when_no_solution(
    output: Path,
) -> None:
    def plan(instance: Instance, time_limit_s: float) -> PlanResult:
        return PlanResult("no_solution", None, expanded=7)

    run(output, make_specs(1), plan)

    row = read_rows(output)[0]
    assert (row["status"], row["success"]) == ("no_solution", "False")
    assert row["expanded"] == "7"
    assert row["sum_of_costs"] == row["wait_steps"] == row["conflicts"] == ""


@pytest.mark.parametrize(
    ("result", "elapsed"),
    [
        (PlanResult("timeout", None, expanded=5), 9.9),
        (PlanResult("timeout", None, expanded=5), 10.3),
        (PlanResult("ok", [[(0, 0), (0, 1)]], expanded=5), 10.3),
        (PlanResult("no_solution", None, expanded=5), 10.3),
    ],
)
def test_run_batch_records_limit_as_time_when_timed_out(
    output: Path, clock: FakeClock, result: PlanResult, elapsed: float
) -> None:
    def plan(instance: Instance, time_limit_s: float) -> PlanResult:
        clock.now += elapsed
        return result

    run(output, make_specs(1), plan)

    row = read_rows(output)[0]
    assert (row["status"], row["success"]) == ("timeout", "False")
    assert float(row["planning_time_s"]) == 10
    assert row["expanded"] == "5"
    assert row["sum_of_costs"] == ""


def fail(*args: object) -> None:
    raise RuntimeError('bad "input",\nsecond line')


def test_run_batch_records_exception_and_continues(output: Path) -> None:
    assert run(output, make_specs(2), fail) == 2

    rows = read_rows(output)
    assert [row["seed"] for row in rows] == ["0", "1"]
    for row in rows:
        assert (row["status"], row["success"]) == ("error", "False")
        assert row["error"] == 'RuntimeError: bad "input", second line'
        assert row["planning_time_s"] == ""
    # 表头加两条记录，异常信息里的换行没有拆开记录。
    assert len(output.read_bytes().splitlines()) == 3


def test_run_batch_records_instance_failure(
    output: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "make_instance", fail)
    run(output, make_specs(1))
    row = read_rows(output)[0]
    assert row["status"] == "error"
    assert "RuntimeError" in row["error"]


def test_run_batch_records_illegal_path_as_error(output: Path) -> None:
    # 路径没有走到终点，说明规划方法有错误，不能当作普通失败。
    illegal = PlanResult("ok", [[(0, 0)]], expanded=1)
    run(output, make_specs(1), lambda *args: illegal)
    row = read_rows(output)[0]
    assert row["status"] == "error"
    assert "must go from" in row["error"]


def test_run_batch_resumes_without_gaps_or_repeats_after_interrupt(
    output: Path,
) -> None:
    calls = []

    def interrupted(instance: Instance, time_limit_s: float) -> PlanResult:
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append("first")
        return OK

    def resumed(instance: Instance, time_limit_s: float) -> PlanResult:
        calls.append("second")
        return OK

    with pytest.raises(KeyboardInterrupt):
        run(output, make_specs(), interrupted)
    assert run(output, make_specs(), resumed) == 2

    assert calls == ["first", "first", "second", "second"]
    assert [row["seed"] for row in read_rows(output)] == ["0", "1", "2", "3"]


def test_run_batch_does_not_repeat_recorded_errors(output: Path) -> None:
    run(output, make_specs(), fail)
    before = output.read_bytes()

    assert run(output, make_specs()) == 0
    assert output.read_bytes() == before


def test_run_batch_recovers_from_file_cut_at_any_byte(
    output: Path, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 要重跑几百次，跳过较慢的强制存盘，它不影响文件内容。
    monkeypatch.setattr(os, "fsync", lambda descriptor: None)
    # 时钟不走，规划时间恒为 0，重跑后的文件应逐字节相同。
    run(output, make_specs(2))
    full = output.read_bytes()

    for size in range(len(full)):
        output.write_bytes(full[:size])
        run(output, make_specs(2))
        assert output.read_bytes() == full, f"cut at byte {size}"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (b"experiment,", b"name,", "Unexpected header"),
        (b"demo,random,0.2,1,0", b"demo,random,0.2,0", "Damaged row"),
        (b"demo,random,0.2,1,1", b"demo,random,0.2,1,0", "Duplicate run"),
    ],
)
def test_run_batch_rejects_damaged_file_without_changing_it(
    output: Path, old: bytes, new: bytes, message: str
) -> None:
    run(output, make_specs(2))
    # 末尾加半行，确认报错时连半行也不会删。
    damaged = output.read_bytes().replace(old, new) + b"demo,ran"
    output.write_bytes(damaged)

    with pytest.raises(ValueError, match=message):
        run(output, make_specs(2))
    assert output.read_bytes() == damaged


def test_run_batch_rejects_unrelated_file(output: Path) -> None:
    output.parent.mkdir()
    output.write_bytes(b"some notes")
    with pytest.raises(ValueError, match="not a result file"):
        run(output, make_specs(1))
    assert output.read_bytes() == b"some notes"


@pytest.mark.parametrize(
    "changes", [{"git_commit": "def456"}, {"time_limit_s": 5}]
)
def test_run_batch_refuses_to_mix_commits_or_limits(
    output: Path, changes: dict
) -> None:
    run(output, make_specs(1))
    with pytest.raises(ValueError, match="write to a new file"):
        run(output, make_specs(2), **changes)
    assert len(read_rows(output)) == 1


@pytest.mark.parametrize(
    ("specs", "changes", "message"),
    [
        (make_specs(1) * 2, {}, "Duplicate run"),
        ([make_spec(method="typo")], {}, "Unknown methods"),
        (make_specs(1), {"time_limit_s": 0}, "must be positive"),
    ],
)
def test_run_batch_rejects_bad_arguments_before_writing(
    output: Path, specs: list[RunSpec], changes: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        run(output, specs, **changes)
    assert not output.exists()


def test_read_git_commit_marks_changes_outside_results(
    tmp_path: Path,
) -> None:
    def git(*args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        return subprocess.run(
            ["git", *identity, *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init")
    git("commit", "--allow-empty", "--no-gpg-sign", "-m", "init")
    commit = git("rev-parse", "HEAD")
    results = tmp_path / "results" / "raw"
    results.mkdir(parents=True)
    (results / "demo.csv").write_text("data", encoding="utf-8")
    assert read_git_commit(tmp_path) == commit
    # 从子目录调用时，结果应相同。
    assert read_git_commit(results) == commit

    (tmp_path / "code.py").write_text("x = 1", encoding="utf-8")
    assert read_git_commit(tmp_path) == f"{commit}-dirty"
    assert read_git_commit(results) == f"{commit}-dirty"
