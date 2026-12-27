"""从原始结果生成汇总表和图，报告中的数字都来自这里。"""

import csv
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, quantiles

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import get_font_names

from mapf_grid.config import PRIORITIZED
from mapf_grid.runner import COLUMNS

logger = logging.getLogger(__name__)

Method = tuple[str, str]
"""(方法, 顺序)，不分顺序的方法第二项为空字符串。"""
Condition = tuple[str, str, int]
"""(地图, 障碍密度, 智能体数)，密度保留 CSV 中的写法。"""
Row = dict[str, object]
"""汇总表的一行，列名见 SUMMARY_COLUMNS，没有的值为 None。"""

INDEPENDENT: Method = ("independent", "")

# 每个指标有三列：代表值，以及波动范围的下限和上限。
_MEASURES = ("success_pct", "conflicts", "time_s", "extra_cost_pct")
SUMMARY_COLUMNS = (
    "map_name",
    "density",
    "num_agents",
    "method",
    "order",
    "runs",
    "successes",
    "no_solution",
    "timeouts",
    "compared",
    "mean_cost",
    *(
        f"{measure}{suffix}"
        for measure in _MEASURES
        for suffix in ("", "_low", "_high")
    ),
)

_MAP_LABELS = {
    "random": "随机障碍",
    "warehouse": "仓库",
    "room": "房间",
}
# 名称、颜色和标记。同一种方法在所有图中样式相同。
_STYLES: dict[Method, tuple[str, str, str]] = {
    INDEPENDENT: ("独立 A*", "#7a7a7a", "D"),
    (PRIORITIZED, "longest_first"): ("优先级（长路径优先）", "#f47230", "s"),
    (PRIORITIZED, "shortest_first"): ("优先级（短路径优先）", "#00b894", "^"),
    (PRIORITIZED, "random"): ("优先级（随机顺序）", "#6a4ce2", "v"),
    ("cbs", ""): ("CBS", "#257de0", "o"),
}
_AXIS_LABELS = {
    "success_pct": "成功率（%）",
    "conflicts": "冲突数（次）",
    "time_s": "规划时间（秒，对数轴）",
    "extra_cost_pct": "比下界多出的代价（%）",
    "num_agents": "智能体数量（个）",
    "density": "障碍密度（障碍格占比）",
}
_NOTES = {
    "success_pct": "成功率的误差线为 95% 置信区间",
    "conflicts": "冲突数为中位数，误差线为四分位区间",
    "time_s": "规划时间为中位数，误差线为四分位区间，超时按时限计",
    "extra_cost_pct": "下界为独立 A* 的总代价；代价为中位数，误差线为"
    "四分位区间；只比较其余方法都成功的 n 个实例",
}
_INK = "#191919"
_MUTED = "#666666"
_GRID_LINE = "#e7e7e7"
_FONTS = (
    "Microsoft YaHei",
    "SimHei",
    "PingFang SC",
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
)


@dataclass(frozen=True)
class Run:
    """原始结果中的一次运行，只保留汇总用到的列。

    Attributes:
        condition: 地图、障碍密度和智能体数。
        seed: 实例的随机种子，与 condition 一起确定一个实例。
        method: 方法和顺序。
        status: 规划方法返回的状态。
        success: 是否成功，定义见 metrics.Metrics。
        total_cost: 总代价，没有路径时为 None。
        conflicts: 冲突数，没有路径时为 None。
        time_s: 规划时间（秒），超时记为时限。
        time_limit_s: 时限（秒）。
        git_commit: 运行时的提交号。
    """

    condition: Condition
    seed: int
    method: Method
    status: str
    success: bool
    total_cost: int | None
    conflicts: int | None
    time_s: float
    time_limit_s: float
    git_commit: str


def make_report(input_dir: Path, output_dir: Path) -> list[Path]:
    """读取全部实验的原始结果，生成汇总表和图。

    全部数据检查通过后才开始写文件。没有结果文件的实验会跳过。

    Args:
        input_dir: 原始结果目录，读取其中的 main.csv、ablation.csv
            和 density.csv。
        output_dir: 输出目录，同名文件会被覆盖。

    Returns:
        写出的文件。

    Raises:
        ValueError: 没有任何结果，或结果损坏、不完整、自相矛盾。
        OSError: 文件无法读写。
    """
    experiments = _load_experiments(input_dir)
    if not experiments:
        raise ValueError(f"No experiment results in {input_dir}")
    figures: dict[str, Figure] = {}
    tables: dict[str, list[Row]] = {}
    with matplotlib.rc_context(_font_settings()):
        for name, runs in experiments.items():
            logger.info("%s: %d runs", name, len(runs))
            check_runs(runs)
            tables[name] = summarize(runs)
            for suffix, figure in _draw(name, tables[name], runs).items():
                figures[f"{name}{suffix}"] = figure

        output_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for name, rows in tables.items():
            written.append(output_dir / f"{name}.csv")
            _write_table(rows, written[-1])
        for name, figure in figures.items():
            written.append(output_dir / f"{name}.png")
            figure.savefig(written[-1], dpi=300)
    return written


def load_runs(path: Path) -> list[Run]:
    """读取批量运行写出的 CSV。

    Args:
        path: 结果文件，格式见 runner.COLUMNS。

    Returns:
        按文件顺序排列的全部运行。

    Raises:
        ValueError: 列名不对，某行损坏，或某次运行出现过异常。
    """
    runs = []
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"Unexpected header in {path}")
        for row in reader:
            where = f"{path}:{reader.line_num}"
            if row["status"] == "error":
                raise ValueError(f"Failed run at {where}: {row['error']}")
            try:
                runs.append(_parse_run(row))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Damaged row at {where}") from error
    return runs


def _parse_run(row: dict[str, str]) -> Run:
    """把 CSV 的一行转成 Run。"""

    def optional_int(text: str) -> int | None:
        return int(text) if text else None

    return Run(
        condition=(row["map_name"], row["density"], int(row["num_agents"])),
        seed=int(row["seed"]),
        method=(row["method"], row["order"]),
        status=row["status"],
        success={"True": True, "False": False}[row["success"]],
        total_cost=optional_int(row["sum_of_costs"]),
        conflicts=optional_int(row["conflicts"]),
        time_s=float(row["planning_time_s"]),
        time_limit_s=float(row["time_limit_s"]),
        git_commit=row["git_commit"],
    )


def _load_experiments(input_dir: Path) -> dict[str, list[Run]]:
    """读取有结果的实验，并把消融实验需要的主实验结果合进去。"""
    experiments = {}
    for name in ("main", "ablation", "density"):
        path = input_dir / f"{name}.csv"
        if path.exists():
            experiments[name] = load_runs(path)
        else:
            logger.warning("Skipping %s: %s not found", name, path)
    if "ablation" in experiments:
        if "main" not in experiments:
            raise ValueError("The ablation study also needs main.csv")
        # 消融只补跑另外两种顺序，其余顺序和下界取自主实验。
        experiments["ablation"] += [
            run
            for run in experiments["main"]
            if run.method == INDEPENDENT or run.method[0] == PRIORITIZED
        ]
    return experiments


def check_runs(runs: Sequence[Run]) -> None:
    """检查一个实验的结果是否完整，并且符合方法的性质。

    Args:
        runs: 一个实验的全部运行。

    Raises:
        ValueError: 没有结果，运行重复或缺失，时限不一致，或违反
            “独立 A* <= CBS <= 优先级规划”的代价关系。
    """
    if not runs:
        raise ValueError("The experiment has no runs")
    instances: dict[tuple[Condition, int], dict[Method, Run]]
    instances = defaultdict(dict)
    for run in runs:
        same_instance = instances[run.condition, run.seed]
        if run.method in same_instance:
            raise ValueError(f"Duplicate run: {run}")
        same_instance[run.method] = run

    # 任何一种方法少跑了实例，比较都不公平。
    methods = {run.method for run in runs}
    conditions = {run.condition for run in runs}
    seeds = {run.seed for run in runs}
    expected = len(methods) * len(conditions) * len(seeds)
    if INDEPENDENT not in methods:
        raise ValueError("Runs of independent A* are needed as lower bounds")
    if len(runs) != expected:
        raise ValueError(
            f"Expected {expected} runs ({len(conditions)} conditions x "
            f"{len(seeds)} seeds x {len(methods)} methods), got {len(runs)}; "
            f"finish the experiment first"
        )
    limits = {run.time_limit_s for run in runs}
    if len(limits) > 1:
        raise ValueError(f"Mixed time limits: {sorted(limits)}")

    for (condition, seed), by_method in instances.items():
        where = f"{condition}, seed {seed}"
        costs = {
            method: run.total_cost
            for method, run in by_method.items()
            if run.success
        }
        lower = by_method[INDEPENDENT].total_cost
        if lower is None:
            raise ValueError(f"No lower bound for {where}")
        # 其他方法的总代价都不会低于最优值，没有最优值时与下界比较。
        optimum = costs.get(("cbs", ""), lower)
        for method, cost in costs.items():
            if cost is None or by_method[method].conflicts != 0:
                raise ValueError(f"Invalid success of {method} at {where}")
            bound = lower if method == INDEPENDENT else max(lower, optimum)
            if cost < bound:
                raise ValueError(
                    f"{method} costs {cost} at {where}, "
                    f"less than the lower bound {bound}"
                )

    commits = {run.git_commit for run in runs}
    if len(commits) > 1 or any(c.endswith("-dirty") for c in commits):
        logger.warning(
            "Not from a single clean commit: %s", ", ".join(sorted(commits))
        )


def summarize(runs: Sequence[Run]) -> list[Row]:
    """按条件和方法汇总，每种组合一行。

    总代价只在除独立 A* 以外的方法都成功的实例上比较，否则方法在
    难题上失败反而显得代价更低。独立 A* 不避让，它的总代价是下界，
    成功与否不影响比较范围。

    Args:
        runs: 一个实验的全部运行，已经通过 check_runs。

    Returns:
        汇总表的各行，顺序与 runs 中首次出现的顺序一致。
    """
    # 用字典代替集合，保留首次出现的顺序。
    conditions = dict.fromkeys(run.condition for run in runs)
    methods = dict.fromkeys(run.method for run in runs)
    rows = []
    for condition in conditions:
        by_method = {
            method: {
                run.seed: run
                for run in runs
                if run.condition == condition and run.method == method
            }
            for method in methods
        }
        lower = by_method[INDEPENDENT]
        compared = [
            seed
            for seed in lower
            if all(
                by_method[method][seed].success
                for method in methods
                if method != INDEPENDENT
            )
        ]
        for method, by_seed in by_method.items():
            costs = [by_seed[seed].total_cost for seed in compared]
            extra = [
                # 起点都在终点上时下界为 0，此时多出的代价也是 0。
                100 * (cost / lower[seed].total_cost - 1)
                if lower[seed].total_cost
                else 0.0
                for seed, cost in zip(compared, costs, strict=True)
            ]
            rows.append(
                _summarize_method(condition, method, list(by_seed.values()))
                | {
                    "compared": len(compared),
                    "mean_cost": mean(costs) if costs else None,
                }
                | _spread("extra_cost_pct", extra)
            )
    return rows


def _summarize_method(
    condition: Condition, method: Method, runs: Sequence[Run]
) -> Row:
    """汇总一种方法在一个条件下的运行，不含总代价。"""
    map_name, density, num_agents = condition
    statuses = [run.status for run in runs]
    successes = sum(run.success for run in runs)
    low, high = wilson_interval(successes, len(runs))
    conflicts = [run.conflicts for run in runs if run.conflicts is not None]
    return {
        "map_name": map_name,
        "density": float(density) if density else None,
        "num_agents": num_agents,
        "method": method[0],
        "order": method[1],
        "runs": len(runs),
        "successes": successes,
        "no_solution": statuses.count("no_solution"),
        "timeouts": statuses.count("timeout"),
        "success_pct": 100 * successes / len(runs),
        "success_pct_low": 100 * low,
        "success_pct_high": 100 * high,
        **_spread("conflicts", conflicts),
        # 失败的运行也计入，否则超时多的方法反而显得更快。
        **_spread("time_s", [run.time_s for run in runs]),
    }


def _spread(measure: str, values: Sequence[float]) -> Row:
    """给出中位数和四分位数，没有数据时都为 None。"""
    if not values:
        middle = low = high = None
    elif len(values) == 1:
        middle = low = high = values[0]
    else:
        middle = median(values)
        low, _, high = quantiles(values, n=4, method="inclusive")
    return {
        measure: middle,
        f"{measure}_low": low,
        f"{measure}_high": high,
    }


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """计算成功比例的 95% Wilson 置信区间。

    比例接近 0 或 1、样本又少时，常用的正态近似会给出宽度为 0 的
    区间，Wilson 区间没有这个问题。

    Args:
        successes: 成功次数。
        total: 总次数，必须大于 0。

    Returns:
        区间的下限和上限，在 [0, 1] 内。
    """
    z = 1.96
    rate = successes / total
    scale = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / scale
    half = (
        z
        * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2))
        / scale
    )
    # 舍入误差可能让全部成功或全部失败时的端点略微越界。
    return max(0.0, center - half), min(1.0, center + half)


def _write_table(rows: Iterable[Row], path: Path) -> None:
    """写出汇总表，小数保留 6 位有效数字，没有的值留空。"""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(SUMMARY_COLUMNS)
        for row in rows:
            values = (row[column] for column in SUMMARY_COLUMNS)
            writer.writerow(
                [f"{v:.6g}" if isinstance(v, float) else v for v in values]
            )


def _draw(
    name: str, rows: Sequence[Row], runs: Sequence[Run]
) -> dict[str, Figure]:
    """画出一个实验的全部图，键是文件名的后缀。"""
    limit = runs[0].time_limit_s
    if name == "density":
        # 只有一种地图，三个指标并排。
        measures = ("success_pct", "extra_cost_pct", "time_s")
        panels = [("", rows, measure) for measure in measures]
        return {"": _draw_figure([panels], "density", limit)}

    maps = dict.fromkeys(row["map_name"] for row in rows)

    def panels_of(measure: str) -> list[tuple[str, list[Row], str]]:
        return [
            (
                _MAP_LABELS[map_name],
                [row for row in rows if row["map_name"] == map_name],
                measure,
            )
            for map_name in maps
        ]

    if name == "ablation":
        # 只比较三种顺序，独立 A* 仅用来计算下界。
        rows = [row for row in rows if _method_of(row) != INDEPENDENT]
        grid = [panels_of("success_pct"), panels_of("extra_cost_pct")]
        return {"": _draw_figure(grid, "num_agents", limit)}
    return {
        f"_{suffix}": _draw_figure([panels_of(measure)], "num_agents", limit)
        for suffix, measure in (
            ("success", "success_pct"),
            ("extra_cost", "extra_cost_pct"),
            ("time", "time_s"),
            ("conflicts", "conflicts"),
        )
    }


def _draw_figure(
    grid: Sequence[Sequence[tuple[str, Sequence[Row], str]]],
    x: str,
    time_limit_s: float,
) -> Figure:
    """按行列排好各小图，加上图例和说明。

    Args:
        grid: 每个小图的 (标题, 数据, 指标)。
        x: 横轴对应的列。
        time_limit_s: 时限，画在规划时间的图上。
    """
    figure = Figure(figsize=(7.2, 0.7 + 2.1 * len(grid)), layout="constrained")
    all_axes = figure.subplots(len(grid), len(grid[0]), squeeze=False)
    handles: dict[str, object] = {}
    for axes, panels in zip(all_axes, grid, strict=True):
        measures = [measure for _, _, measure in panels]
        for ax, (title, rows, measure) in zip(axes, panels, strict=True):
            _draw_panel(ax, rows, measure, x, time_limit_s)
            ax.set_title(title, fontsize=9, color=_INK)
            for handle, label in zip(
                *ax.get_legend_handles_labels(), strict=True
            ):
                handles.setdefault(label, handle)
        if len(set(measures)) == 1:
            # 同一指标用同一纵轴，各地图才能直接比较。
            low = min(ax.get_ylim()[0] for ax in axes)
            high = max(ax.get_ylim()[1] for ax in axes)
            for ax in axes:
                ax.set_ylim(low, high)
            for ax in axes[1:]:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
    figure.legend(
        handles.values(),
        handles.keys(),
        loc="outside upper center",
        ncols=len(handles),
        frameon=False,
        fontsize=8,
        labelcolor=_INK,
    )
    shown = dict.fromkeys(m for panels in grid for _, _, m in panels)
    num_runs = grid[0][0][1][0]["runs"]
    notes = [f"每种条件 {num_runs} 个实例", *(_NOTES[m] for m in shown)]
    figure.supxlabel("\n".join(notes), fontsize=6.5, color=_MUTED)
    return figure


def _draw_panel(
    ax: Axes,
    rows: Sequence[Row],
    measure: str,
    x: str,
    time_limit_s: float,
) -> None:
    """画出一个指标随横轴的变化，每种方法一条线。"""
    ticks = sorted({row[x] for row in rows})
    lines: dict[Method, list[Row]] = defaultdict(list)
    for row in rows:
        lines[_method_of(row)].append(row)
    if measure == "extra_cost_pct":
        # 独立 A* 就是下界，画出来恒为 0。
        lines.pop(INDEPENDENT, None)
    elif measure == "conflicts":
        # 其他方法成功时冲突数必定为 0。
        lines = {INDEPENDENT: lines[INDEPENDENT]}

    span = ticks[-1] - ticks[0] or 1
    for index, (method, points) in enumerate(lines.items()):
        label, color, marker = _STYLES[method]
        points = sorted(points, key=lambda row: row[x])
        points = [row for row in points if row[measure] is not None]
        middle = [row[measure] for row in points]
        # 各条线左右错开一点，数值相同时误差线不会互相盖住。
        shift = (index - (len(lines) - 1) / 2) * 0.022 * span
        ax.errorbar(
            [row[x] + shift for row in points],
            middle,
            yerr=[
                [row[measure] - row[f"{measure}_low"] for row in points],
                [row[f"{measure}_high"] - row[measure] for row in points],
            ],
            label=label,
            color=color,
            marker=marker,
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linewidth=1.5,
            elinewidth=0.9,
        )

    if measure == "success_pct":
        ax.set_ylim(-4, 104)
    elif measure == "time_s":
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter("{x:g}")
        ax.minorticks_off()
        ax.axhline(
            time_limit_s,
            color=_MUTED,
            linewidth=1,
            linestyle=(0, (6, 4)),
            zorder=1,
        )
        ax.annotate(
            f"时限 {time_limit_s:g} 秒",
            (0.02, time_limit_s),
            xycoords=("axes fraction", "data"),
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=7,
            color=_MUTED,
        )
        ax.set_ylim(top=time_limit_s * 3)
    else:
        # 留出一点空间，值为 0 的标记才不会被切掉一半。
        ax.set_ylim(bottom=-0.03 * ax.get_ylim()[1])

    labels = [f"{tick:g}" for tick in ticks]
    if measure == "extra_cost_pct":
        compared = {row[x]: row["compared"] for row in rows}
        labels = [
            f"{label}\nn={compared[tick]}"
            for tick, label in zip(ticks, labels, strict=True)
        ]
    ax.set_xticks(ticks, labels)
    ax.set_xlabel(_AXIS_LABELS[x], fontsize=8, color=_INK)
    ax.set_ylabel(_AXIS_LABELS[measure], fontsize=8, color=_INK)
    ax.tick_params(labelsize=7, labelcolor=_MUTED, color=_GRID_LINE)
    ax.grid(axis="y", color=_GRID_LINE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")


def _method_of(row: Row) -> Method:
    """取出一行对应的方法和顺序。"""
    return row["method"], row["order"]


def _font_settings() -> dict[str, object]:
    """选用系统里已有的中文字体，一个都没有时给出警告。"""
    installed = set(get_font_names())
    fonts = [font for font in _FONTS if font in installed]
    if not fonts:
        logger.warning(
            "No Chinese font found, labels will be unreadable; install one "
            "of: %s",
            ", ".join(_FONTS),
        )
    # 中文字体可能缺少某些符号，用 matplotlib 自带的字体补上。
    return {
        "font.family": [*fonts, "DejaVu Sans"],
        "axes.unicode_minus": False,
    }
