"""命令行入口：演示、批量实验和绘图。"""

import argparse
import logging
import sys
import time
from collections.abc import Sequence

from mapf_grid.config import ConfigError, load_config
from mapf_grid.conflicts import find_conflicts
from mapf_grid.grid import Grid
from mapf_grid.metrics import evaluate
from mapf_grid.models import Instance
from mapf_grid.planners import independent

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILURE = 1
# 与 argparse 处理参数错误时的退出码一致。
EXIT_USAGE = 2

_DEMO_TIME_LIMIT_S = 10.0
# 任务说明第 5 节的窄通道，两个智能体要交换两端的位置。
_CORRIDOR = Instance(
    grid=Grid(2, 5, frozenset({(1, 0), (1, 1), (1, 3), (1, 4)})),
    starts=((0, 0), (0, 4)),
    goals=((0, 4), (0, 0)),
    map_name="corridor",
    seed=0,
)


def main(argv: Sequence[str] | None = None) -> int:
    """解析参数并执行子命令。

    Args:
        argv: 命令行参数，默认取 sys.argv。

    Returns:
        退出码：0 表示成功，1 表示执行失败，2 表示参数或配置有误。
    """
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s: %(message)s"
    )
    args = _build_parser().parse_args(argv)
    return args.handler(args)


def _build_parser() -> argparse.ArgumentParser:
    """建立命令行解析器。"""
    parser = argparse.ArgumentParser(
        prog="python -m mapf_grid.cli",
        description="多智能体栅格路径规划：演示、批量实验和绘图。",
    )
    commands = parser.add_subparsers(
        title="子命令", metavar="COMMAND", required=True
    )

    demo = commands.add_parser(
        "demo", help="在窄通道例子上运行独立 A*，打印路径和指标"
    )
    demo.set_defaults(handler=_demo)

    run = commands.add_parser("run", help="按配置文件批量运行实验")
    run.add_argument(
        "--config",
        required=True,
        metavar="PATH",
        help="YAML 配置文件，例如 configs/smoke.yaml",
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查配置并显示运行次数，不实际运行",
    )
    run.set_defaults(handler=_run)

    plot = commands.add_parser("plot", help="从原始结果生成表和图")
    plot.set_defaults(handler=_plot)
    return parser


def _demo(args: argparse.Namespace) -> int:
    """在窄通道例子上运行独立 A*。"""
    grid = _CORRIDOR.grid
    print("地图（# 为障碍）：")
    for row in range(grid.height):
        cells = ((row, col) for col in range(grid.width))
        print("  " + " ".join("." if grid.is_free(c) else "#" for c in cells))

    started = time.perf_counter()
    result = independent.plan(_CORRIDOR, _DEMO_TIME_LIMIT_S)
    elapsed_s = time.perf_counter() - started
    metrics = evaluate(_CORRIDOR, result, elapsed_s, _DEMO_TIME_LIMIT_S)

    print(f"独立 A* 的结果：{result.status}")
    for agent, path in enumerate(result.paths or []):
        print(f"  智能体 {agent}: " + " -> ".join(map(str, path)))
    for conflict in find_conflicts(result.paths or []):
        print(
            f"  冲突: 时刻 {conflict.time}，"
            f"智能体 {conflict.agent_a} 和 {conflict.agent_b}，"
            f"格子 {conflict.cell}"
        )
    print(f"是否成功: {'是' if metrics.success else '否'}")
    print(f"总代价: {metrics.total_cost}")
    print(f"等待步数: {metrics.wait_steps}")
    print(f"冲突数: {metrics.num_conflicts}")
    return EXIT_OK


def _run(args: argparse.Namespace) -> int:
    """读取配置并批量运行，目前只支持 --dry-run。"""
    try:
        config = load_config(args.config)
    except (ConfigError, OSError) as error:
        logger.error("无法使用配置 %s：%s", args.config, error)
        return EXIT_USAGE

    print(f"实验: {config.experiment}")
    print(f"运行次数: {len(config.runs)}")
    print(f"单次时限: {config.time_limit_s:g} 秒")
    if args.dry_run:
        return EXIT_OK
    logger.error("批量运行尚未接入，目前只能使用 --dry-run")
    return EXIT_FAILURE


def _plot(args: argparse.Namespace) -> int:
    """生成表和图，尚未接入。"""
    logger.error("绘图尚未接入")
    return EXIT_FAILURE


if __name__ == "__main__":
    sys.exit(main())
