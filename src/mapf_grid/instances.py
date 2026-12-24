"""按随机种子生成三类地图和多智能体实例。"""

import random

from mapf_grid.grid import Cell, Grid, bfs_distances
from mapf_grid.models import Instance

RANDOM_MAP = "random"
WAREHOUSE_MAP = "warehouse"
ROOM_MAP = "room"
MAP_NAMES = (RANDOM_MAP, WAREHOUSE_MAP, ROOM_MAP)

_RANDOM_SIZE = 16

_WAREHOUSE_HEIGHT = 16
_WAREHOUSE_WIDTH = 21
_SHELF_HEIGHT = 2
_SHELF_WIDTH = 4

_ROOMS_PER_SIDE = 3
_ROOM_SIZE = 5


def make_random_grid(density: float, rng: random.Random) -> Grid:
    """生成 16x16 的随机障碍地图。

    障碍数固定为 round(density * 256)。先打乱全部格子，再取前面的
    若干个作为障碍，所以种子相同时，低密度的障碍是高密度的子集。

    Args:
        density: 障碍占全部格子的比例。
        rng: 随机数生成器。

    Returns:
        随机障碍地图，空闲格子不一定全部连通。

    Raises:
        ValueError: 密度不在 [0, 1) 内。
    """
    if not 0 <= density < 1:
        raise ValueError(f"Density must be in [0, 1), got {density}")
    cells = [(r, c) for r in range(_RANDOM_SIZE) for c in range(_RANDOM_SIZE)]
    rng.shuffle(cells)
    num_blocked = round(density * len(cells))
    return Grid(_RANDOM_SIZE, _RANDOM_SIZE, frozenset(cells[:num_blocked]))


def make_warehouse_grid() -> Grid:
    """生成固定的 16x21 仓库地图。

    货架大小为 2x4，排成 5 行 4 列，四周和货架之间都是 1 格宽的
    通道。
    """
    blocked = frozenset(
        (r, c)
        for r in range(_WAREHOUSE_HEIGHT)
        for c in range(_WAREHOUSE_WIDTH)
        if r % (_SHELF_HEIGHT + 1) != 0 and c % (_SHELF_WIDTH + 1) != 0
    )
    return Grid(_WAREHOUSE_HEIGHT, _WAREHOUSE_WIDTH, blocked)


def make_room_grid(rng: random.Random) -> Grid:
    """生成 17x17 的房间地图。

    共 3x3 个 5x5 的房间，墙厚 1 格。每两个相邻房间之间有一个 1 格
    宽的门，位置随机，所以全部房间都连通。
    """
    step = _ROOM_SIZE + 1
    size = _ROOMS_PER_SIDE * step - 1
    walls = range(_ROOM_SIZE, size, step)
    blocked = {
        (r, c)
        for r in range(size)
        for c in range(size)
        if r in walls or c in walls
    }
    for wall in walls:
        for room_start in range(0, size, step):
            # 竖墙和横墙各开一个门。
            blocked.remove((room_start + rng.randrange(_ROOM_SIZE), wall))
            blocked.remove((wall, room_start + rng.randrange(_ROOM_SIZE)))
    return Grid(size, size, frozenset(blocked))


def largest_component(grid: Grid) -> list[Cell]:
    """返回最大连通区域的格子，按行、列排序。

    大小相同时取最先遇到的区域。没有空闲格子时返回空列表。
    """
    largest: list[Cell] = []
    visited: set[Cell] = set()
    for row in range(grid.height):
        for col in range(grid.width):
            cell = (row, col)
            if cell in visited or not grid.is_free(cell):
                continue
            component = bfs_distances(grid, cell)
            visited.update(component)
            if len(component) > len(largest):
                largest = sorted(component)
    return largest


def _sample_agents(
    cells: list[Cell], num_agents: int, rng: random.Random
) -> tuple[tuple[Cell, ...], tuple[Cell, ...]]:
    """按编号依次抽取每个智能体的起点和终点。

    后面的智能体不影响前面的抽取结果，所以增加数量时，原有智能体
    保持不变。
    """
    # 至少留 1 个空位，才能保证最后一个智能体的终点不等于起点。
    if num_agents >= len(cells):
        raise ValueError(
            f"Cannot place {num_agents} agents in a connected area "
            f"of {len(cells)} cells"
        )
    starts: list[Cell] = []
    goals: list[Cell] = []
    for _ in range(num_agents):
        start = rng.choice([c for c in cells if c not in starts])
        goal = rng.choice([c for c in cells if c not in goals and c != start])
        starts.append(start)
        goals.append(goal)
    return tuple(starts), tuple(goals)


def make_instance(
    map_name: str,
    num_agents: int,
    seed: int,
    density: float | None = None,
) -> Instance:
    """按种子生成一个多智能体实例。

    同样的参数总是得到同样的实例。只增加 num_agents 时，地图和原有
    智能体的起终点都不变。

    Args:
        map_name: 地图类型，取值见 MAP_NAMES。
        num_agents: 智能体数量。
        seed: 随机种子，决定随机障碍、门的位置和起终点。
        density: 障碍比例，只有随机地图需要，其他地图必须为 None。

    Returns:
        起终点都在最大连通区域内的实例，且每个智能体的起点和终点
        不同。

    Raises:
        ValueError: 地图类型未知、密度不合要求，或放不下这么多
            智能体。
    """
    if map_name not in MAP_NAMES:
        raise ValueError(f"Unknown map {map_name!r}, choose from {MAP_NAMES}")
    if (map_name == RANDOM_MAP) != (density is not None):
        raise ValueError(
            f"Density is required for {RANDOM_MAP!r} maps only, "
            f"got map={map_name!r}, density={density}"
        )

    rng = random.Random(seed)
    if density is not None:
        grid = make_random_grid(density, rng)
    elif map_name == WAREHOUSE_MAP:
        grid = make_warehouse_grid()
    else:
        grid = make_room_grid(rng)
    starts, goals = _sample_agents(largest_component(grid), num_agents, rng)
    return Instance(grid, starts, goals, map_name=map_name, seed=seed)
