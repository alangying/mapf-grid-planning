"""CBS 超时案例：统计约束树节点和冲突的分布，解释超时的原因。

实例取自主实验：仓库地图、种子 111、8 个智能体，CBS 在 10 秒内没有
解出。这里放宽时限，跑到解出为止，因为解出时的节点数与电脑快慢无关，
可以复现。再逐个去掉一个智能体，并把智能体分成两组分别重跑，看是谁
让搜索变难。
"""

import argparse
import csv
import sys
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import replace
from itertools import combinations
from pathlib import Path as FilePath

import matplotlib
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from mapf_grid.conflicts import Conflict
from mapf_grid.grid import Cell, Grid, Path
from mapf_grid.instances import WAREHOUSE_MAP, make_instance
from mapf_grid.models import Instance, PlanResult
from mapf_grid.planners import cbs, independent
from mapf_grid.plotting import font_settings

NUM_AGENTS = 8
SEED = 111
TIME_LIMIT_S = 120.0
# 6 号停在通道里的终点，1 号和 4 号的最短路径要从那里经过。
SHOWN_AGENTS = (1, 4, 6)
# 两组分别求解时，最低总代价之和正好等于整个实例的最低总代价。
GROUPS = ((0, 1, 3, 4, 6), (2, 5, 7))

NODES_HEADER = ("cost", "agent_a", "agent_b", "time", "row", "col", "nodes")
RUNS_HEADER = (
    "agents",
    "status",
    "start_cost",
    "total_cost",
    "high_level_nodes",
)

Visit = tuple[int, Conflict | None]
"""取出的一个约束树节点：总代价，以及要拆分的冲突。"""

Row = dict[str, object]

_AGENT_COLORS = {1: "#257de0", 4: "#0f8a5f", 6: "#191919"}
_HEAT = LinearSegmentedColormap.from_list("heat", ["#ffffff", "#f47230"])
_BAR = "#257de0"
_INK = "#191919"
_MUTED = "#666666"
_WALL = "#b4b4b4"
_GRID_LINE = "#e7e7e7"
# 占比低于这个值的格子只上色，不写数字。
_MIN_LABEL_PCT = 2


def make_case() -> Instance:
    """生成案例所用的实例，与主实验中的完全相同。"""
    return make_instance(WAREHOUSE_MAP, NUM_AGENTS, SEED)


def keep_agents(instance: Instance, agents: Sequence[int]) -> Instance:
    """只留下部分智能体，它们的起终点不变，编号按给出的顺序重排。"""
    return replace(
        instance,
        starts=tuple(instance.starts[agent] for agent in agents),
        goals=tuple(instance.goals[agent] for agent in agents),
    )


def solve(instance: Instance) -> tuple[PlanResult, list[Visit]]:
    """用 CBS 求解，并按顺序记下取出的每个约束树节点。

    Raises:
        RuntimeError: 放宽时限后仍然没有解出。
    """
    visits: list[Visit] = []
    result = cbs.plan(
        instance,
        TIME_LIMIT_S,
        on_node=lambda cost, conflict: visits.append((cost, conflict)),
    )
    if result.status != "ok":
        raise RuntimeError(
            f"CBS returned {result.status!r} within {TIME_LIMIT_S} s, "
            "the case needs a complete search"
        )
    return result, visits


def count_nodes(visits: Sequence[Visit]) -> list[Row]:
    """按总代价、冲突双方、时刻和格子统计节点数。

    边冲突记在 agent_a 到达的格子。作为解的节点没有冲突，相应的列
    留空。
    """
    counts: Counter[tuple[int, ...]] = Counter()
    for cost, conflict in visits:
        if conflict is None:
            counts[(cost,)] += 1
        else:
            who_and_when = (conflict.agent_a, conflict.agent_b, conflict.time)
            counts[(cost, *who_and_when, *conflict.cell)] += 1
    rows = []
    for key, nodes in sorted(counts.items()):
        row: Row = dict.fromkeys(NODES_HEADER)
        row.update(zip(NODES_HEADER, key, strict=False))
        row["nodes"] = nodes
        rows.append(row)
    return rows


def summarize_run(
    agents: Sequence[int], result: PlanResult, visits: Sequence[Visit]
) -> Row:
    """把一次求解整理成对照表的一行，agents 是参与的智能体。"""
    return {
        "agents": " ".join(map(str, agents)),
        "status": result.status,
        "start_cost": visits[0][0],
        "total_cost": visits[-1][0],
        "high_level_nodes": result.high_level_nodes,
    }


def write_table(
    rows: Sequence[Row], header: Sequence[str], path: FilePath
) -> None:
    """写出表格，覆盖已有的文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw_figure(instance: Instance, visits: Sequence[Visit]) -> Figure:
    """画出冲突在地图上的分布，以及每一层代价的节点数。

    Args:
        instance: 案例的实例。
        visits: 求解这个实例时取出的全部节点。

    Returns:
        左右两部分组成的图。
    """
    figure = Figure(figsize=(7.2, 3.5), layout="constrained")
    left, right = figure.subplots(1, 2, width_ratios=(1.25, 1))
    paths = independent.plan(instance, TIME_LIMIT_S).paths or []
    shown = {agent: paths[agent] for agent in SHOWN_AGENTS}
    _draw_map(left, instance.grid, visits)
    _label_cells(left, visits, set().union(*shown.values()))
    for order, (agent, path) in enumerate(shown.items()):
        # 三条路径有重叠，错开一点才能分清。
        _draw_path(left, agent, path, (order - 1) * 0.26)
    left.plot([], [], "o", color=_MUTED, markersize=4, label="起点")
    left.plot([], [], "s", color=_MUTED, markersize=4, label="终点")
    left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncols=len(SHOWN_AGENTS) + 2,
        columnspacing=1.2,
        handlelength=1.4,
        frameon=False,
        fontsize=7,
        labelcolor=_INK,
    )
    _draw_costs(right, visits)
    return figure


def _draw_map(ax: Axes, grid: Grid, visits: Sequence[Visit]) -> None:
    """画出地图，冲突越集中的格子颜色越深。"""
    cells = Counter(c.cell for _, c in visits if c is not None)
    most = max(cells.values(), default=1)
    ax.set_title("被拆分的冲突在哪里（占比）", fontsize=9, color=_INK)
    ax.set_xlim(-0.55, grid.width - 0.45)
    ax.set_ylim(grid.height - 0.45, -0.55)
    ax.set_aspect("equal")
    ax.set_axis_off()
    for row in range(grid.height):
        for col in range(grid.width):
            cell = (row, col)
            color = _HEAT(cells[cell] / most) if grid.is_free(cell) else _WALL
            ax.add_patch(
                Rectangle(
                    (col - 0.5, row - 0.5),
                    1,
                    1,
                    facecolor=color,
                    edgecolor=_GRID_LINE,
                    linewidth=0.4,
                )
            )


def _label_cells(
    ax: Axes, visits: Sequence[Visit], covered: Collection[Cell]
) -> None:
    """标出冲突较多的格子占多少，会被路径挡住的写在上面一格。"""
    cells = Counter(c.cell for _, c in visits if c is not None)
    for cell, nodes in cells.items():
        percent = nodes / cells.total() * 100
        if percent < _MIN_LABEL_PCT:
            continue
        row, col = cell
        ax.text(
            col,
            row - 1 if cell in covered else row,
            f"{percent:.0f}%",
            ha="center",
            va="center",
            fontsize=5.5,
            color=_INK,
        )


def _draw_path(ax: Axes, agent: int, path: Path, offset: float) -> None:
    """画出一条最短路径，圆点是起点，方块是终点。"""
    color = _AGENT_COLORS[agent]
    rows = [row + offset for row, _ in path]
    cols = [col + offset for _, col in path]
    ax.plot(cols, rows, color=color, linewidth=1.2, label=f"{agent} 号")
    ax.plot(cols[0], rows[0], "o", color=color, markersize=4)
    ax.plot(cols[-1], rows[-1], "s", color=color, markersize=4)


def _draw_costs(ax: Axes, visits: Sequence[Visit]) -> None:
    """画出每一层代价取出的节点数。"""
    nodes = Counter(cost for cost, _ in visits)
    costs = sorted(nodes)
    bars = ax.barh(
        [str(cost) for cost in costs],
        [nodes[cost] for cost in costs],
        color=_BAR,
        height=0.7,
    )
    labels = [f"{nodes[cost]}" for cost in costs]
    labels[-1] += "（找到解）"
    ax.bar_label(bars, labels, padding=2, fontsize=7, color=_INK)
    ax.invert_yaxis()
    ax.margins(x=0.15)
    ax.set_title("每一层总代价的上层节点数", fontsize=9, color=_INK)
    ax.set_ylabel("节点的总代价", fontsize=8, color=_INK)
    ax.set_xticks([])
    ax.tick_params(labelsize=7, labelcolor=_MUTED, length=0)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(_GRID_LINE)


def main(argv: Sequence[str] | None = None) -> int:
    """运行案例，写出两张表和一张图。

    Args:
        argv: 命令行参数，默认取 sys.argv。

    Returns:
        退出码，0 表示成功。
    """
    parser = argparse.ArgumentParser(
        prog="python -m mapf_grid.cbs_timeout_case",
        description="分析一个 CBS 超时的实例，约需 1.5 分钟。",
    )
    parser.add_argument(
        "--results-dir",
        type=FilePath,
        default=FilePath("results"),
        metavar="DIR",
        help="结果目录，默认 results，表写入 raw/，图写入 summary/",
    )
    args = parser.parse_args(argv)
    nodes_path = args.results_dir / "raw" / "cbs_timeout_nodes.csv"
    runs_path = args.results_dir / "raw" / "cbs_timeout_runs.csv"
    figure_path = args.results_dir / "summary" / "cbs_timeout_case.png"

    instance = make_case()
    everyone = tuple(range(instance.num_agents))
    result, visits = solve(instance)
    runs = [summarize_run(everyone, result, visits)]
    # combinations 先去掉编号最大的，倒过来就从去掉 0 号开始。
    one_removed = reversed([*combinations(everyone, len(everyone) - 1)])
    for agents in (*one_removed, *GROUPS):
        runs.append(
            summarize_run(agents, *solve(keep_agents(instance, agents)))
        )

    write_table(count_nodes(visits), NODES_HEADER, nodes_path)
    write_table(runs, RUNS_HEADER, runs_path)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(font_settings()):
        draw_figure(instance, visits).savefig(figure_path, dpi=300)
    print(f"节点统计: {nodes_path}")
    print(f"对照表: {runs_path}")
    print(f"图: {figure_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
