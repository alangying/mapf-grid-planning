# 任务说明与分工

题目和实验设计见[开题表](proposal.md)。每人实现自己的模块，用自己的 GitHub 账号提交，并负责解释这部分代码。

## 1. 分工总览

| 成员 | 代码模块 | 负责的实验 | 报告部分 |
|---|---|---|---|
| **alangying**（负责人） | 仓库骨架、地图与实例生成、冲突检测、指标、命令行、CI | 障碍密度鲁棒性 | 摘要、引言、实验方案、统稿 |
| **AftKeria** | 独立 A\*、时空 A\*、优先级规划 | 优先级顺序消融；窄通道失败案例 | A\* 与优先级规划的原理、对应结果分析 |
| **Mo1d66** | CBS、批量运行、绘图 | 主实验；CBS 超时案例 | CBS 的原理、系统设计、对应结果分析 |

总结与展望三人一起写，个人反思各写各的。

## 2. 开工前要统一的约定

这些约定影响所有模块，改动时要三人都同意。

### 2.1 问题规则

- 位置写成 `(row, col)`，从 0 开始。时刻也从 0 开始，`path[t]` 是时刻 `t` 的位置。
- 每个时刻可以上、下、左、右移动一格，或原地等待，代价都是 1。
- **点冲突**：两个智能体在同一时刻位于同一格。
- **边冲突**：两个智能体在同一时刻对向交换位置。
- 跟随移动允许：前一个离开的同时，后一个可以进入该格。
- 到达终点后一直停在终点，仍会挡住别人。
- 起点互不相同，终点互不相同，且都在地图最大的连通区域内。

### 2.2 数据结构与接口

```python
Cell = tuple[int, int]
Path = list[Cell]


@dataclass(frozen=True)
class Grid:
    height: int
    width: int
    blocked: frozenset[Cell]


@dataclass(frozen=True)
class Instance:
    grid: Grid
    starts: tuple[Cell, ...]
    goals: tuple[Cell, ...]
    map_name: str
    seed: int


@dataclass(frozen=True)
class Constraints:
    vertex: frozenset[tuple[Cell, int]]  # (格子, 时刻) 禁止占用
    edge: frozenset[tuple[Cell, Cell, int]]  # (从, 到, 到达时刻) 禁止通过
    parked: Mapping[Cell, int]  # 格子从该时刻起一直被占用


@dataclass(frozen=True)
class PlanResult:
    status: str  # "ok"、"no_solution" 或 "timeout"
    paths: list[Path] | None  # 只有 status 为 "ok" 时才有
    expanded: int  # 时空 A* 或 A* 扩展节点总数
    high_level_nodes: int = 0  # 只有 CBS 使用
```

`Cell`、`Path`、`Grid` 和 `bfs_distances` 在 `grid.py`，其余类型和 `PlanningTimeout` 在 `models.py`。`Constraints` 的三个字段默认都为空。

| 函数 | 负责人 | 使用者 |
|---|---|---|
| `bfs_distances(grid, goal) -> dict[Cell, int]` | alangying | AftKeria、Mo1d66 |
| `find_conflicts(paths) -> list[Conflict]` | alangying | Mo1d66 |
| `space_time_astar(grid, start, goal, heuristic, constraints, deadline)`<br>返回 `(path 或 None, 扩展节点数)`，超时抛出 `PlanningTimeout` | AftKeria | Mo1d66 |
| `plan(instance, time_limit_s, **params) -> PlanResult`<br>三种方法都提供这个入口 | AftKeria、Mo1d66 | Mo1d66 的批量运行 |

### 2.3 指标定义

| 指标 | 定义 |
|---|---|
| 成功 | `status` 为 `"ok"`、冲突数为 0，且没有超过时限 |
| 总代价 | 各智能体最后一次到达终点的时刻之和，包含途中等待 |
| 冲突数 | 每个时刻、每对智能体的点冲突或边冲突各计 1 次 |
| 规划时间 | 从调用 `plan` 到返回的时间，含启发值计算，不含地图生成；超时记为时限 |

**比较总代价时，只用各方法都成功的实例，并写明实例数。** 否则方法在难题上失败，反而会显得总代价更低。

### 2.4 代码规范

- 两份规范的行宽要求不同（79 和 88），统一用 **79**，两边都满足。
- 用 Ruff 检查和格式化，公共函数写类型标注和 Google 风格文档字符串。
- 日志用 `logging`；参数写进 `configs/`，不散落在代码里。

## 3. 仓库结构

```text
├── .github/workflows/ci.yml, PULL_REQUEST_TEMPLATE.md
├── configs/            main.yaml, ablation.yaml, density.yaml, smoke.yaml
├── data/README.md      说明实例由脚本生成
├── docs/               开题表、分工、架构、实验记录、AI 使用声明
├── results/raw/        逐次运行结果，不手工修改
├── results/summary/    脚本生成的表和图
├── src/mapf_grid/
│   ├── grid.py  models.py  instances.py  conflicts.py  metrics.py  config.py  cli.py
│   ├── planners/       independent.py  space_time_astar.py  prioritized.py  cbs.py
│   └── runner.py  plotting.py
├── tests/unit/  tests/integration/
└── README.md  LICENSE  pyproject.toml  requirements.txt  .gitignore
```

## 4. 各人任务

每一行对应一个 Issue、一个分支和一个 PR。分支名用 `feature/<Issue 编号>-<简短英文>`。

### 4.1 alangying

| 编号 | 任务 | 完成标准 | 依赖 |
|---|---|---|---|
| A1 | 仓库骨架、CI、PR 模板 | 新环境中 `pip install -e ".[dev]"` 成功；CI 运行 Ruff 和 pytest 并通过 | 无 |
| A2 | 数据结构、`bfs_distances` | 第 2.2 节的类型全部可导入；手算小地图的距离正确 | A1 |
| A3 | 三类地图和实例生成 | 同一种子结果完全一致；起终点连通且不重复；智能体增加时保留原有智能体 | A2 |
| A4 | 冲突检测与指标 | 测试覆盖点冲突、边冲突、跟随移动、停在终点后被撞 | A2 |
| A5 | 配置读取和命令行 | `python -m mapf_grid.cli --help` 可用；有 `demo`、`run`、`plot` 三个子命令 | A2 |
| A6 | 障碍密度实验与分析 | 240 条原始记录、一张趋势图、分析文字 | K1、K3、M1、M2 |

### 4.2 AftKeria

| 编号 | 任务 | 完成标准 | 依赖 |
|---|---|---|---|
| K1 | 独立 A\* | 路径长度与 `bfs_distances` 一致；起点不可达时返回 `no_solution` | A2 |
| K2 | 时空 A\* | 遵守点、边、永久占用三类约束；无解时能终止；超时抛出异常 | A2 |
| K3 | 优先级规划，三种顺序 | 返回的解冲突数为 0；随机顺序由种子决定 | K2、A4 |
| K4 | 顺序消融实验与分析 | 每种顺序 360 条记录、对比图、分析文字 | K3、M2 |
| K5 | 窄通道失败案例 | 复现第 5 节的例子，画出过程并解释原因 | K3、M1 |

K2 容易出错的地方：

- 到达终点还不够，要确认之后没有别人再经过这个终点。
- 搜索时间必须有上界，否则无解时会一直等待。可用“最后一个约束的时刻（含永久占用开始的时刻）+ 空闲格数”。

主实验只用一种优先级顺序：在开发种子 0–9 上比较成功率后选定，冻结参数后不再更换。

### 4.3 Mo1d66

| 编号 | 任务 | 完成标准 | 依赖 |
|---|---|---|---|
| M1 | CBS | 第 5 节的例子总代价为 11；小实例总代价不高于任何一种优先级规划 | K2、A4 |
| M2 | 批量运行 | 每次运行写一行 CSV；异常也有记录；中断后可以继续 | A3、A4、A5 |
| M3 | 汇总与绘图 | 一条命令从 `results/raw/` 生成全部表和图 | M2 |
| M4 | 主实验与分析 | 1080 条原始记录、主表、趋势图、分析文字 | K1、K3、M1、M3 |
| M5 | CBS 超时案例 | 选一个超时实例，用上层节点数和冲突分布解释原因 | M4 |

- 等待 K2 时先做 M2 和 M3，用假数据测试。
- CSV 每行至少包含：实验名、地图、障碍密度、智能体数、种子、方法、顺序、状态、成功、总代价、等待步数、冲突数、扩展节点数、上层节点数、规划时间、Git 提交号。

## 5. 共用的手算例子

```text
行 0:  A . . . B      A 从 (0,0) 到 (0,4)
行 1:  # # . # #      B 从 (0,4) 到 (0,0)
```

| 方法 | 预期结果 | 原因 |
|---|---|---|
| 独立 A\* | 总代价 8，有 1 次冲突 | 两者在时刻 2 同时到达 (0,2) |
| 优先级规划 | 两种顺序都是 `no_solution` | 先规划的直接走到底，后规划的来不及到凹处避让 |
| CBS | 总代价 11，无冲突 | 一个进入凹处 (1,2)，另一个等 1 步后通过 |

三个方法都把它写成单元测试。它也是报告中的失败案例。

## 6. 推进顺序

截止时间还没确定，先按剩余时间的比例安排，确定后换成日期。

| 阶段 | 占比 | 内容 | 通过条件 |
|---|---|---|---|
| 一 接口 | 10% | A1、A2 | CI 通过，三人都能安装运行 |
| 二 实现 | 30% | A3–A5、K1–K3、M1–M3 | 第 5 节的测试全部通过，`smoke.yaml` 跑通 |
| 三 实验 | 20% | A6、K4、K5、M4、M5 | 原始结果齐全，图表由脚本生成 |
| 四 报告 | 30% | 各写各的部分，再统稿 | 5000–8000 字，至少 8 篇已核对的文献 |
| 五 收尾 | 10% | 新目录复跑、答辩演练、打标签 `v1.0.0` | 指导书附录 C 自查表全部通过 |

正式实验前冻结代码和参数，之后才运行测试种子 100–119。

## 7. 协作规则

1. **各用各的账号。** 不代替别人提交。共用一台电脑时，每人用单独的克隆目录，并在该目录内设置自己的 `user.name` 和 `user.email`。
2. **本人在场、本人确认。** 做到谁的模块，就由谁决定设计、阅读代码、运行测试。本人说可以提交后，才用其账号提交。提交时间保持真实。
3. **不直接改 `main`。** 从最新 `main` 建分支，通过 PR 合并。
4. **提交要小。** 格式为 `type(scope): summary`，例如 `feat(cbs): add conflict splitting`。
5. **互相审查。** AftKeria 审 alangying，Mo1d66 审 AftKeria，alangying 审 Mo1d66。审查人要运行代码，并至少提出一个具体问题或验证结果。审查意见由审查人自己给出，AI 只解释代码，不代写意见。
6. **不提交隐私。** 学号、密码、Token、个人绝对路径都不进仓库。姓名和学号只写在报告封面。

提交前运行：

```powershell
ruff format .
ruff check .
pytest -q
```

## 8. AI 使用

- 可以用 AI 解释概念、搭框架、建议测试、查错和审代码。
- 核心算法要自己写或逐行弄懂，答辩时能现场解释和修改。
- 报告正文自己写，不提交整篇 AI 生成的内容。
- 实验数字只能来自 `results/raw/`，文献要逐条打开原文核对。
- 按老师要求，AI 使用统一在实验报告中说明，不写在每个 PR 里。平时自己记下用了什么工具、用在哪里、采用了什么、如何核查，写报告时汇总。
- 本任务说明和开题表的初稿由 Claude Code 起草，也要写进声明。

## 9. 每人答辩前要能回答

- **所有人：** 研究问题是什么？比较为什么公平？主要结论和适用范围是什么？
- **alangying：** 冲突如何检测？为什么总代价只比较都成功的实例？
- **AftKeria：** 时空 A\* 与普通 A\* 的状态有什么不同？优先级规划为什么可能漏掉有解的实例？
- **Mo1d66：** CBS 为什么能得到最优解？为什么智能体多了会超时？

## 10. 待小组确认

- [ ] 任课教师同意三人组队
- [ ] 截止时间、提交平台、答辩时间
- [x] 仓库名称、所有者、公开或私有：`alangying/mapf-grid-planning`，公开
- [ ] 分工、假设、智能体数量和 10 秒时限
- [ ] 三人的提交邮箱都已绑定各自的 GitHub 账号
