"""批量运行实验，每次运行写成 CSV 的一行，中断后可以继续。

实例生成、规划方法和指标计算都由参数传入，本模块只负责调度、计时
和记录。
"""

import csv
import logging
import os
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path as FilePath

from mapf_grid.grid import Path
from mapf_grid.models import Instance, PlanResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSpec:
    """一次运行的设定，全部字段合起来唯一标识这次运行。

    Attributes:
        experiment: 实验名。
        map_name: 地图类型名称。
        density: 设定的障碍密度，只用于随机地图，其他地图为 None。
        num_agents: 智能体数量。
        seed: 实例的随机种子。
        method: 规划方法名称。
        order: 优先级顺序，只有优先级规划使用，其他方法为 None。
    """

    experiment: str
    map_name: str
    density: float | None
    num_agents: int
    seed: int
    method: str
    order: str | None = None

    @property
    def key(self) -> tuple[str, ...]:
        """按 CSV 中的写法给出唯一标识。"""
        density = "" if self.density is None else str(float(self.density))
        return (
            self.experiment,
            self.map_name,
            density,
            str(self.num_agents),
            str(self.seed),
            self.method,
            self.order or "",
        )


@dataclass(frozen=True)
class PathMetrics:
    """根据一组路径算出的指标，定义见任务说明第 2.3 节。"""

    sum_of_costs: int
    wait_steps: int
    conflicts: int


KEY_COLUMNS = tuple(field.name for field in fields(RunSpec))
COLUMNS = (
    *KEY_COLUMNS,
    "status",
    "success",
    "sum_of_costs",
    "wait_steps",
    "conflicts",
    "expanded",
    "high_level_nodes",
    "planning_time_s",
    "git_commit",
    "time_limit_s",
    "error",
)

InstanceFactory = Callable[[RunSpec], Instance]
Planner = Callable[..., PlanResult]
"""调用方式为 plan(instance, time_limit_s, **params)。"""
Evaluator = Callable[[Instance, list[Path]], PathMetrics]


def run_batch(
    specs: Iterable[RunSpec],
    *,
    make_instance: InstanceFactory,
    planners: Mapping[str, Planner],
    evaluate: Evaluator,
    output_path: FilePath,
    time_limit_s: float,
    git_commit: str,
) -> int:
    """依次执行尚未完成的运行，每完成一次就往 CSV 追加一行。

    某次运行出错时记录异常并继续。文件里已有的运行会跳过，包括
    出错的运行。

    Args:
        specs: 要执行的全部运行，按给出的顺序执行。
        make_instance: 根据运行设定生成实例。
        planners: 方法名称到规划函数的映射。
        evaluate: 根据实例和路径计算指标。
        output_path: 结果 CSV，不存在时新建。
        time_limit_s: 单次运行的时限，单位秒。
        git_commit: 当前代码的提交号，见 read_git_commit。

    Returns:
        本次新写入的行数。

    Raises:
        ValueError: 设定重复、方法未知、时限不是正数，或已有文件
            损坏、与本次的提交号或时限不一致。
    """
    specs = list(specs)
    _check_arguments(specs, planners, time_limit_s)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_completed(output_path, git_commit, time_limit_s)
    pending = [spec for spec in specs if spec.key not in completed]
    logger.info(
        "%d runs in total, %d already recorded, %d to do",
        len(specs),
        len(specs) - len(pending),
        len(pending),
    )
    # newline="" 让 csv 模块自己决定换行符，各系统写出的文件一致。
    with output_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        if file.tell() == 0:
            writer.writerow(COLUMNS)
        for index, spec in enumerate(pending, start=1):
            outcome = _run_safely(
                spec,
                make_instance,
                planners[spec.method],
                evaluate,
                time_limit_s,
            )
            row = dict(zip(KEY_COLUMNS, spec.key, strict=True))
            row |= outcome
            row["git_commit"] = git_commit
            row["time_limit_s"] = str(float(time_limit_s))
            writer.writerow([row.get(column, "") for column in COLUMNS])
            # 立即存盘，中断时最多丢失正在执行的这一次。
            file.flush()
            os.fsync(file.fileno())
            logger.info(
                "[%d/%d] %s: %s",
                index,
                len(pending),
                " ".join(filter(None, spec.key)),
                row["status"],
            )
    return len(pending)


def read_git_commit(repo_dir: FilePath) -> str:
    """读取当前提交号，有未提交的改动时加上 "-dirty"。

    results/ 里的改动不算，因为写结果本身就会改动它。

    Args:
        repo_dir: 仓库内的任意目录。

    Returns:
        完整的提交号，可能带 "-dirty" 后缀。

    Raises:
        subprocess.CalledProcessError: 目录不在 Git 仓库中，或仓库
            还没有提交。
    """

    def git(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return completed.stdout.strip()

    commit = git("rev-parse", "HEAD")
    changes = git(
        "status", "--porcelain", "--", ":(top)", ":(top,exclude)results"
    )
    return f"{commit}-dirty" if changes else commit


def _check_arguments(
    specs: list[RunSpec],
    planners: Mapping[str, Planner],
    time_limit_s: float,
) -> None:
    """在开始运行前检查参数，配置写错时不产生任何记录。"""
    if time_limit_s <= 0:
        raise ValueError(f"Time limit must be positive, got {time_limit_s}")
    unknown = sorted({spec.method for spec in specs} - set(planners))
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    seen = set()
    for spec in specs:
        if spec.key in seen:
            raise ValueError(f"Duplicate run: {spec}")
        seen.add(spec.key)


def _run_safely(
    spec: RunSpec,
    make_instance: InstanceFactory,
    plan: Planner,
    evaluate: Evaluator,
    time_limit_s: float,
) -> dict[str, str]:
    """执行一次运行，把异常转成 status 为 "error" 的记录。"""
    try:
        return _run_once(spec, make_instance, plan, evaluate, time_limit_s)
    # 不捕获 KeyboardInterrupt，按 Ctrl+C 会直接停止整批运行。
    except Exception as error:
        logger.exception("Run failed: %s", spec)
        # 合并空白字符，保证一条记录只占文件的一行。
        message = " ".join(f"{type(error).__name__}: {error}".split())
        return {"status": "error", "success": "False", "error": message}


def _run_once(
    spec: RunSpec,
    make_instance: InstanceFactory,
    plan: Planner,
    evaluate: Evaluator,
    time_limit_s: float,
) -> dict[str, str]:
    """执行一次运行，返回结果列。没有路径时不填路径指标。"""
    instance = make_instance(spec)
    params = {} if spec.order is None else {"order": spec.order}

    started = time.perf_counter()
    result = plan(instance, time_limit_s, **params)
    elapsed = time.perf_counter() - started

    # 规划方法可能在检查时限之前就返回，这里统一按实际用时判断。
    timed_out = result.status == "timeout" or elapsed > time_limit_s
    outcome = {
        "status": "timeout" if timed_out else result.status,
        "success": "False",
        "expanded": str(result.expanded),
        "high_level_nodes": str(result.high_level_nodes),
        "planning_time_s": f"{time_limit_s if timed_out else elapsed:.6f}",
    }
    if not timed_out and result.paths is not None:
        metrics = evaluate(instance, result.paths)
        outcome["success"] = str(metrics.conflicts == 0)
        outcome["sum_of_costs"] = str(metrics.sum_of_costs)
        outcome["wait_steps"] = str(metrics.wait_steps)
        outcome["conflicts"] = str(metrics.conflicts)
    return outcome


def _load_completed(
    path: FilePath, git_commit: str, time_limit_s: float
) -> set[tuple[str, ...]]:
    """读取已完成的运行，并删掉上次中断时写到一半的最后一行。

    先检查完整的行，全部合格后才改动文件，避免误改别的文件。
    """
    if not path.exists():
        return set()
    content = path.read_bytes()
    # 每行都以换行符结尾，最后一个换行符之后的内容没有写完。
    complete_size = content.rfind(b"\n") + 1
    complete, partial = content[:complete_size], content[complete_size:]
    header = ",".join(COLUMNS).encode()
    if not complete and not header.startswith(partial):
        raise ValueError(f"{path} is not a result file of this runner")

    completed = _parse_rows(
        path, complete.decode("utf-8"), git_commit, time_limit_s
    )
    if partial:
        logger.warning("Dropping an incomplete last line in %s", path)
        os.truncate(path, complete_size)
    return completed


def _parse_rows(
    path: FilePath, text: str, git_commit: str, time_limit_s: float
) -> set[tuple[str, ...]]:
    """检查每一行，返回已完成运行的标识。"""
    completed: set[tuple[str, ...]] = set()
    lines = text.splitlines()
    if not lines:
        return completed
    if lines[0] != ",".join(COLUMNS):
        raise ValueError(f"Unexpected header in {path}")
    for number, values in enumerate(csv.reader(lines[1:]), start=2):
        if len(values) != len(COLUMNS):
            raise ValueError(f"Damaged row at {path}:{number}")
        row = dict(zip(COLUMNS, values, strict=True))
        for column, expected in (
            ("git_commit", git_commit),
            ("time_limit_s", str(float(time_limit_s))),
        ):
            if row[column] != expected:
                raise ValueError(
                    f"{path}:{number} has {column}={row[column]!r}, "
                    f"but this run uses {expected!r}; "
                    f"write to a new file instead"
                )
        key = tuple(row[column] for column in KEY_COLUMNS)
        if key in completed:
            raise ValueError(f"Duplicate run at {path}:{number}")
        completed.add(key)
    return completed
