"""检查包能否正确安装和导入。"""

from importlib.metadata import version

import mapf_grid


def test_version_matches_installed_metadata() -> None:
    assert mapf_grid.__version__ == version("mapf-grid-planning")
