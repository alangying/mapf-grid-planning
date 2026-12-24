"""检查地图和实例生成。"""

import random

import pytest

from mapf_grid.grid import Grid, bfs_distances
from mapf_grid.instances import (
    MAP_NAMES,
    largest_component,
    make_instance,
    make_random_grid,
    make_room_grid,
    make_warehouse_grid,
)
from mapf_grid.models import Instance

DEV_SEEDS = range(10)


def make(map_name: str, num_agents: int, seed: int) -> Instance:
    """生成主实验用的实例，随机地图的障碍密度为 20%。"""
    density = 0.2 if map_name == "random" else None
    return make_instance(map_name, num_agents, seed, density)


@pytest.mark.parametrize("map_name", MAP_NAMES)
def test_make_instance_repeats_with_same_seed(map_name: str) -> None:
    assert make(map_name, 12, seed=3) == make(map_name, 12, seed=3)
    assert make(map_name, 12, seed=3) != make(map_name, 12, seed=4)


def test_make_instance_keeps_known_result() -> None:
    # 固定一份结果，防止改代码或换 Python 版本后实例悄悄变化。
    instance = make("random", 4, seed=0)
    assert instance.starts == ((14, 8), (8, 1), (8, 11), (1, 8))
    assert instance.goals == ((6, 9), (15, 6), (13, 3), (0, 0))


@pytest.mark.parametrize("map_name", MAP_NAMES)
def test_make_instance_keeps_agents_when_adding_more(map_name: str) -> None:
    for seed in DEV_SEEDS:
        small = make(map_name, 4, seed)
        large = make(map_name, 30, seed)
        assert large.grid == small.grid
        assert large.starts[:4] == small.starts
        assert large.goals[:4] == small.goals


@pytest.mark.parametrize("map_name", MAP_NAMES)
def test_make_instance_places_agents_in_largest_component(
    map_name: str,
) -> None:
    for seed in DEV_SEEDS:
        instance = make(map_name, 30, seed)
        component = set(largest_component(instance.grid))
        assert len(set(instance.starts)) == 30
        assert len(set(instance.goals)) == 30
        assert component.issuperset(instance.starts)
        assert component.issuperset(instance.goals)
        pairs = zip(instance.starts, instance.goals, strict=True)
        assert all(start != goal for start, goal in pairs)


@pytest.mark.parametrize(
    ("density", "num_blocked"), [(0, 0), (0.1, 26), (0.2, 51), (0.3, 77)]
)
def test_random_grid_has_exact_number_of_obstacles(
    density: float, num_blocked: int
) -> None:
    for seed in DEV_SEEDS:
        grid = make_random_grid(density, random.Random(seed))
        assert (grid.height, grid.width) == (16, 16)
        assert len(grid.blocked) == num_blocked


def test_random_grid_keeps_obstacles_when_density_grows() -> None:
    sparse = make_random_grid(0.1, random.Random(0))
    dense = make_random_grid(0.3, random.Random(0))
    assert sparse.blocked < dense.blocked


def test_warehouse_grid_has_shelves_and_connected_aisles() -> None:
    grid = make_warehouse_grid()
    assert (grid.height, grid.width) == (16, 21)
    # 5 行 4 列货架，每个占 2x4 格。
    assert len(grid.blocked) == 5 * 4 * 2 * 4
    assert len(largest_component(grid)) == 16 * 21 - 160


def test_room_grid_has_one_door_between_adjacent_rooms() -> None:
    for seed in DEV_SEEDS:
        grid = make_room_grid(random.Random(seed))
        assert (grid.height, grid.width) == (17, 17)
        for wall in (5, 11):
            for start in (0, 6, 12):
                segment = range(start, start + 5)
                assert sum(grid.is_free((i, wall)) for i in segment) == 1
                assert sum(grid.is_free((wall, i)) for i in segment) == 1
        # 9 个房间加 12 个门，全部连通。
        assert len(bfs_distances(grid, (0, 0))) == 9 * 25 + 12


def test_largest_component_ignores_smaller_areas() -> None:
    # 地图为 "..#..." 和 "..#..."，右边的区域更大。
    grid = Grid(2, 6, frozenset({(0, 2), (1, 2)}))
    assert largest_component(grid) == [
        (0, 3),
        (0, 4),
        (0, 5),
        (1, 3),
        (1, 4),
        (1, 5),
    ]


def test_largest_component_is_empty_without_free_cells() -> None:
    assert largest_component(Grid(1, 1, frozenset({(0, 0)}))) == []


def test_make_instance_fills_component_except_one_cell() -> None:
    assert make("warehouse", 175, seed=0).num_agents == 175
    with pytest.raises(ValueError, match="Cannot place 176 agents"):
        make("warehouse", 176, seed=0)


@pytest.mark.parametrize(
    ("map_name", "density", "message"),
    [
        ("maze", None, "Unknown map"),
        ("random", None, "Density is required"),
        ("room", 0.2, "Density is required"),
        ("random", -0.1, "Density must be in"),
        ("random", 1.0, "Density must be in"),
    ],
)
def test_make_instance_rejects_invalid_arguments(
    map_name: str, density: float | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        make_instance(map_name, 4, seed=0, density=density)
