"""窄通道案例：优先级规划失败而 CBS 能解，生成对照表和过程图。

智能体 A 从走廊左端走到右端，B 从右端走到左端，走廊下方只有一个凹处
能让路。表中的凹处位置取第 1、2、3 列，过程图只画正中的第 2 列。
"""

import argparse
import csv
import sys
from collections.abc import Collection, Sequence
from pathlib import Path as FilePath

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from mapf_grid.grid import Cell, Grid, Path
from mapf_grid.metrics import evaluate
from mapf_grid.models import Instance, PlanResult
from mapf_grid.planners import cbs, independent, prioritized

LENGTH = 5
MIDDLE = LENGTH // 2
# 凹处在两端时没有地方错车，实例本身无解，所以不比较。
ALCOVE_COLUMNS = (1, 2, 3)
TIME_LIMIT_S = 10.0

CSV_HEADER = (
    "alcove_col",
    "method",
    "first_agent",
    "status",
    "total_cost",
    "wait_steps",
    "expanded",
    "high_level_nodes",
    "path_a",
    "path_b",
)

_COLORS = {"A": "#257de0", "B": "#f47230"}
_INK = "#191919"
_WALL = "#666666"
_GRID_LINE = "#c8c8c8"


def make_corridor(alcove: int, agents: str = "AB") -> Instance:
    """建立一个 2 行的走廊，第 1 行只有凹处可以走。

    Args:
        alcove: 凹处所在的列。
        agents: 智能体的编号次序，"AB" 或 "BA"。两者的最短步数相同，
            优先级规划会先规划编号小的，所以写在前面的先规划。

    Returns:
        窄通道实例。
    """
    ends = {
        "A": ((0, 0), (0, LENGTH - 1)),
        "B": ((0, LENGTH - 1), (0, 0)),
    }
    blocked = frozenset((1, col) for col in range(LENGTH) if col != alcove)
    return Instance(
        grid=Grid(2, LENGTH, blocked),
        starts=tuple(ends[agent][0] for agent in agents),
        goals=tuple(ends[agent][1] for agent in agents),
        map_name="corridor",
        seed=0,
    )


def reachable_cells(grid: Grid, start: Cell, path: Path) -> list[set[Cell]]:
    """推算另一个智能体在每个时刻还能待在哪些格子。

    只按移动和冲突规则逐步推算，不调用规划方法，可以独立验证无解：
    某个时刻的集合为空，就说明怎么走都会撞上这条路径。

    Args:
        grid: 栅格地图。
        start: 另一个智能体的起点。
        path: 已经定下的路径。

    Returns:
        第 t 项是时刻 t 能待的格子，时刻范围与 path 相同。
    """
    cells = [{start} - {path[0]}]
    for now in range(1, len(path)):
        source, target = path[now - 1], path[now]
        cells.append(
            {
                after
                for before in cells[-1]
                for after in (before, *grid.neighbors(before))
                if after != target and (before, after) != (target, source)
            }
        )
    return cells


def collect_rows() -> list[dict[str, object]]:
    """对每个凹处位置运行两种方法，返回表格的各行。

    不记录用时，所以同样的代码每次得到的内容都相同。
    """
    rows = []
    for alcove in ALCOVE_COLUMNS:
        for agents in ("AB", "BA"):
            instance = make_corridor(alcove, agents)
            result = prioritized.plan(
                instance, TIME_LIMIT_S, order=prioritized.LONGEST_FIRST
            )
            rows.append(
                _make_row(alcove, "prioritized", agents, instance, result)
            )
        # CBS 不分先后，只需要运行一次。
        instance = make_corridor(alcove)
        result = cbs.plan(instance, TIME_LIMIT_S)
        rows.append(_make_row(alcove, "cbs", "AB", instance, result))
    return rows


def _make_row(
    alcove: int,
    method: str,
    agents: str,
    instance: Instance,
    result: PlanResult,
) -> dict[str, object]:
    """把一次规划的结果整理成表格的一行，没有的值留空。"""
    metrics = evaluate(instance, result, 0.0, TIME_LIMIT_S)
    paths = dict(zip(agents, result.paths or [], strict=False))
    return {
        "alcove_col": alcove,
        "method": method,
        "first_agent": agents[0] if method == "prioritized" else None,
        "status": result.status,
        "total_cost": metrics.total_cost,
        "wait_steps": metrics.wait_steps,
        "expanded": result.expanded,
        "high_level_nodes": result.high_level_nodes,
        "path_a": _format_path(paths.get("A", [])),
        "path_b": _format_path(paths.get("B", [])),
    }


def _format_path(path: Path) -> str:
    """把路径写成 "行:列 行:列 ..." 的形式。"""
    return " ".join(f"{row}:{col}" for row, col in path)


def write_table(rows: Sequence[dict[str, object]], path: FilePath) -> None:
    """写出对照表，覆盖已有的文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, CSV_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw_figure() -> Figure:
    """画出凹处在正中时，两种方法在每个时刻的位置。

    上排是优先级规划：A 先走最短路径，虚线圈是 B 还能待的格子。
    下排是 CBS 的解。

    Raises:
        RuntimeError: CBS 没有在时限内求出解。
    """
    instance = make_corridor(MIDDLE)
    grid = instance.grid
    # 第一个规划的智能体不受约束，它的路径就是独立 A* 的路径。
    first_path = independent.plan(instance, TIME_LIMIT_S).paths[0]
    options = reachable_cells(grid, instance.starts[1], first_path)
    solution = cbs.plan(instance, TIME_LIMIT_S).paths
    if solution is None:
        raise RuntimeError("CBS did not solve the corridor in time")
    num_steps = max(len(path) for path in solution)

    figure = Figure(figsize=(7.2, 1.9), layout="constrained")
    rows = figure.subfigures(2, 1)
    titles = ("Prioritized planning, A first", "CBS")
    for row, title in zip(rows, titles, strict=True):
        row.suptitle(
            title, x=0.005, ha="left", fontsize=8, weight="bold", color=_INK
        )
    axes = [row.subplots(1, num_steps) for row in rows]
    for ax in (*axes[0], *axes[1]):
        ax.set_axis_off()
    for now, cells in enumerate(options):
        ax = axes[0][now]
        _draw_grid(ax, grid, now)
        _draw_agent(ax, "A", first_path[now])
        _draw_options(ax, "B", cells)
    for now in range(num_steps):
        ax = axes[1][now]
        _draw_grid(ax, grid, now)
        for name, path in zip("AB", solution, strict=True):
            # 路径到终点就结束，之后一直停在终点。
            _draw_agent(ax, name, path[min(now, len(path) - 1)])
    return figure


def _draw_grid(ax: Axes, grid: Grid, now: int) -> None:
    """画出地图和时刻，障碍为深色。"""
    ax.set_xlim(-0.55, grid.width - 0.45)
    ax.set_ylim(grid.height - 0.45, -0.55)
    ax.set_aspect("equal")
    ax.set_title(f"t={now}", fontsize=7, color=_INK, pad=2)
    for row in range(grid.height):
        for col in range(grid.width):
            free = grid.is_free((row, col))
            ax.add_patch(
                Rectangle(
                    (col - 0.5, row - 0.5),
                    1,
                    1,
                    facecolor="white" if free else _WALL,
                    edgecolor=_GRID_LINE,
                    linewidth=0.6,
                )
            )


def _draw_agent(ax: Axes, name: str, cell: Cell) -> None:
    """用实心圆画出智能体的位置。"""
    row, col = cell
    ax.add_patch(Circle((col, row), 0.4, color=_COLORS[name], linewidth=0))
    _draw_name(ax, name, cell)


def _draw_options(ax: Axes, name: str, cells: Collection[Cell]) -> None:
    """用虚线圈画出还能待的格子，一个都没有时用文字注明。"""
    for row, col in sorted(cells):
        ax.add_patch(
            Circle(
                (col, row),
                0.4,
                facecolor="none",
                edgecolor=_COLORS[name],
                linestyle=(0, (2, 1)),
                linewidth=1,
            )
        )
        _draw_name(ax, name, (row, col))
    if not cells:
        ax.text(
            0.5,
            -0.08,
            f"no cell for {name}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7,
            color=_INK,
        )


def _draw_name(ax: Axes, name: str, cell: Cell) -> None:
    """在格子中央写出智能体的名称。"""
    row, col = cell
    ax.text(
        col,
        row,
        name,
        ha="center",
        va="center_baseline",
        fontsize=6.5,
        color=_INK,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """运行案例，写出对照表和过程图。

    Args:
        argv: 命令行参数，默认取 sys.argv。

    Returns:
        退出码，0 表示成功。
    """
    parser = argparse.ArgumentParser(
        prog="python -m mapf_grid.corridor_case",
        description="复现窄通道案例，生成对照表和过程图。",
    )
    parser.add_argument(
        "--results-dir",
        type=FilePath,
        default=FilePath("results"),
        metavar="DIR",
        help="结果目录，默认 results，表写入 raw/，图写入 summary/",
    )
    args = parser.parse_args(argv)

    table_path = args.results_dir / "raw" / "corridor_case.csv"
    figure_path = args.results_dir / "summary" / "corridor_case.png"
    write_table(collect_rows(), table_path)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    draw_figure().savefig(figure_path, dpi=300)
    print(f"对照表: {table_path}")
    print(f"过程图: {figure_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
