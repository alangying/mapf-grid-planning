"""用假的规划方法和手写实例检查批量运行。"""

import csv
import os
import subprocess
import time
from pathlib import Path as FilePath

import pytest

from mapf_grid.grid import Grid, Path
from mapf_grid.models import Instance, PlanResult
from mapf_grid.runner import (
    COLUMNS,
    PathMetrics,
    RunSpec,
    read_git_commit,
    run_batch,
)

PATHS: list[Path] = [[(0, 0), (0, 1)]]


def make_specs(count: int = 4, method: str = "fake") -> list[RunSpec]:
    return [
        RunSpec("demo", "random", 0.2, 1, seed, method)
        for seed in range(count)
    ]


def make_instance(spec: RunSpec) -> Instance:
    grid = Grid(1, 2, frozenset())
    return Instance(grid, ((0, 0),), ((0, 1),), spec.map_name, spec.seed)


def plan_ok(instance: Instance, time_limit_s: float) -> PlanResult:
    return PlanResult("ok", PATHS, expanded=2, high_level_nodes=1)


def no_conflicts(instance: Instance, paths: list[Path]) -> PathMetrics:
    return PathMetrics(sum_of_costs=1, wait_steps=0, conflicts=0)


def run(output_path: FilePath, specs: list[RunSpec], **changes) -> int:
    """用默认的假实现运行，changes 替换其中的参数。"""
    arguments = {
        "make_instance": make_instance,
        "planners": {"fake": plan_ok},
        "evaluate": no_conflicts,
        "time_limit_s": 10,
        "git_commit": "abc123",
    }
    return run_batch(specs, output_path=output_path, **(arguments | changes))


def read_rows(path: FilePath) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture
def output(tmp_path: FilePath) -> FilePath:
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
    output: FilePath, clock: FakeClock
) -> None:
    def plan(instance: Instance, time_limit_s: float) -> PlanResult:
        clock.now += 1.5
        return plan_ok(instance, time_limit_s)

    assert run(output, make_specs(1), planners={"fake": plan}) == 1

    assert output.read_text(encoding="utf-8").splitlines() == [
        ",".join(COLUMNS),
        "demo,random,0.2,1,0,fake,,ok,True,1,0,0,2,1,1.500000,abc123,10.0,",
    ]


def test_planning_time_excludes_instance_and_metrics(
    output: FilePath, clock: FakeClock
) -> None:
    def slow_instance(spec: RunSpec) -> Instance:
        clock.now += 100
        return make_instance(spec)

    def slow_metrics(instance: Instance, paths: list[Path]) -> PathMetrics:
        clock.now += 100
        return no_conflicts(instance, paths)

    def plan(instance: Instance, time_limit_s: float) -> PlanResult:
        clock.now += 2
        return plan_ok(instance, time_limit_s)

    run(
        output,
        make_specs(1),
        make_instance=slow_instance,
        evaluate=slow_metrics,
        planners={"fake": plan},
    )

    row = read_rows(output)[0]
    assert row["status"] == "ok"
    assert float(row["planning_time_s"]) == 2


def test_run_batch_passes_order_only_when_given(output: FilePath) -> None:
    received = []

    def plan(instance: Instance, limit: float, **params) -> PlanResult:
        received.append((limit, params))
        return plan_ok(instance, limit)

    specs = [
        RunSpec("demo", "rooms", None, 1, 0, "fake"),
        RunSpec("demo", "rooms", None, 1, 0, "fake", order="random"),
    ]
    run(output, specs, planners={"fake": plan})

    assert received == [(10, {}), (10, {"order": "random"})]
    rows = read_rows(output)
    assert [row["order"] for row in rows] == ["", "random"]
    assert [row["density"] for row in rows] == ["", ""]


def test_run_batch_keeps_metrics_but_not_success_when_conflicts(
    output: FilePath,
) -> None:
    run(
        output,
        make_specs(1),
        evaluate=lambda instance, paths: PathMetrics(8, 0, 1),
    )

    row = read_rows(output)[0]
    assert (row["status"], row["success"]) == ("ok", "False")
    assert (row["sum_of_costs"], row["conflicts"]) == ("8", "1")


def test_run_batch_leaves_metrics_blank_when_no_solution(
    output: FilePath,
) -> None:
    def plan(instance: Instance, time_limit_s: float) -> PlanResult:
        return PlanResult("no_solution", None, expanded=7)

    run(output, make_specs(1), planners={"fake": plan})

    row = read_rows(output)[0]
    assert (row["status"], row["success"]) == ("no_solution", "False")
    assert row["expanded"] == "7"
    assert row["sum_of_costs"] == row["wait_steps"] == row["conflicts"] == ""


@pytest.mark.parametrize(
    ("result", "elapsed"),
    [
        (PlanResult("timeout", None, expanded=5), 9.9),
        (PlanResult("timeout", None, expanded=5), 10.3),
        (PlanResult("ok", PATHS, expanded=5), 10.3),
        (PlanResult("no_solution", None, expanded=5), 10.3),
    ],
)
def test_run_batch_records_limit_as_time_when_timed_out(
    output: FilePath, clock: FakeClock, result: PlanResult, elapsed: float
) -> None:
    def plan(instance: Instance, time_limit_s: float) -> PlanResult:
        clock.now += elapsed
        return result

    run(output, make_specs(1), planners={"fake": plan})

    row = read_rows(output)[0]
    assert (row["status"], row["success"]) == ("timeout", "False")
    assert float(row["planning_time_s"]) == 10
    assert row["expanded"] == "5"
    assert row["sum_of_costs"] == ""


def fail(*args: object) -> None:
    raise RuntimeError('bad "input",\nsecond line')


@pytest.mark.parametrize(
    "changes",
    [
        {"make_instance": fail},
        {"planners": {"fake": fail}},
        {"evaluate": fail},
    ],
)
def test_run_batch_records_exception_and_continues(
    output: FilePath, changes: dict
) -> None:
    assert run(output, make_specs(2), **changes) == 2

    rows = read_rows(output)
    assert [row["seed"] for row in rows] == ["0", "1"]
    for row in rows:
        assert (row["status"], row["success"]) == ("error", "False")
        assert row["error"] == 'RuntimeError: bad "input", second line'
        assert row["planning_time_s"] == ""
    # 表头加两条记录，异常信息里的换行没有拆开记录。
    assert len(output.read_bytes().splitlines()) == 3


def test_run_batch_resumes_without_gaps_or_repeats_after_interrupt(
    output: FilePath,
) -> None:
    planned = []

    def interrupted(instance: Instance, time_limit_s: float) -> PlanResult:
        if len(planned) == 2:
            raise KeyboardInterrupt
        planned.append(instance.seed)
        return plan_ok(instance, time_limit_s)

    def recording(instance: Instance, time_limit_s: float) -> PlanResult:
        planned.append(instance.seed)
        return plan_ok(instance, time_limit_s)

    with pytest.raises(KeyboardInterrupt):
        run(output, make_specs(), planners={"fake": interrupted})
    assert run(output, make_specs(), planners={"fake": recording}) == 2

    assert planned == [0, 1, 2, 3]
    assert [row["seed"] for row in read_rows(output)] == ["0", "1", "2", "3"]


def test_run_batch_does_not_repeat_recorded_errors(output: FilePath) -> None:
    run(output, make_specs(), planners={"fake": fail})
    before = output.read_bytes()

    assert run(output, make_specs()) == 0
    assert output.read_bytes() == before


def test_run_batch_recovers_from_file_cut_at_any_byte(
    output: FilePath, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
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
    output: FilePath, old: bytes, new: bytes, message: str
) -> None:
    run(output, make_specs(2))
    # 末尾加半行，确认报错时连半行也不会删。
    damaged = output.read_bytes().replace(old, new) + b"demo,ran"
    output.write_bytes(damaged)

    with pytest.raises(ValueError, match=message):
        run(output, make_specs(2))
    assert output.read_bytes() == damaged


def test_run_batch_rejects_unrelated_file(output: FilePath) -> None:
    output.parent.mkdir()
    output.write_bytes(b"some notes")
    with pytest.raises(ValueError, match="not a result file"):
        run(output, make_specs(1))
    assert output.read_bytes() == b"some notes"


@pytest.mark.parametrize(
    "changes", [{"git_commit": "def456"}, {"time_limit_s": 5}]
)
def test_run_batch_refuses_to_mix_commits_or_limits(
    output: FilePath, changes: dict
) -> None:
    run(output, make_specs(1))
    with pytest.raises(ValueError, match="write to a new file"):
        run(output, make_specs(2), **changes)
    assert len(read_rows(output)) == 1


@pytest.mark.parametrize(
    ("specs", "changes", "message"),
    [
        (make_specs(1) * 2, {}, "Duplicate run"),
        (make_specs(1, method="typo"), {}, "Unknown methods"),
        (make_specs(1), {"time_limit_s": 0}, "must be positive"),
    ],
)
def test_run_batch_rejects_bad_arguments_before_writing(
    output: FilePath, specs: list[RunSpec], changes: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        run(output, specs, **changes)
    assert not output.exists()


def test_read_git_commit_marks_changes_outside_results(
    tmp_path: FilePath,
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
