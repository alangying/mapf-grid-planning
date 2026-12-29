# 多智能体栅格路径规划

比较独立 A\*、优先级规划和冲突搜索（CBS）在智能体数量增加时的成功率、总代价和规划时间。

> **当前状态：实验已完成。** 三种规划方法、批量运行、绘图和全部实验都已完成，正式结果出自提交 `7d067fb`。

## 问题定义

- **输入：** 四连通栅格地图，以及 k 个智能体的起点和终点。
- **输出：** 每个智能体的逐时刻路径，或“无解”“超时”。
- **约束：** 不能同时占用同一格，不能对向交换位置，到达终点后停在终点。

研究假设、变量和成功判据见[开题表](docs/proposal.md)。

## 方法

| 方法 | 思路 |
|---|---|
| 独立 A\* | 每个智能体单独规划，不考虑他人，作为基线 |
| 优先级规划 | 按顺序用时空 A\* 规划，避开已规划的路径 |
| CBS | 上层处理冲突，下层用时空 A\* 重新规划，得到总代价最优解 |

## 环境要求

Python 3.11 或 3.12，只用 CPU。

## 安装

Windows PowerShell：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

macOS 或 Linux：

```shell
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

`requirements.txt` 是验证过的依赖版本快照，`pyproject.toml` 声明直接依赖。

## 数据

地图和起终点由脚本按固定种子生成，不需要下载，见[数据说明](data/README.md)。

## 运行

```shell
python -m mapf_grid.cli --help
python -m mapf_grid.cli demo
python -m mapf_grid.cli run --config configs/smoke.yaml --dry-run
python -m mapf_grid.cli run --config configs/smoke.yaml --output-dir runs
python -m mapf_grid.cli plot
python -m mapf_grid.corridor_case
python -m mapf_grid.cbs_timeout_case
```

- `demo` 在窄通道例子上运行独立 A\*，打印路径、冲突和指标。
- `run` 按 `configs/` 中的配置逐次运行，每次写一行到 `<实验名>.csv`，默认放在 `results/raw/`。`--dry-run` 只检查配置并显示运行次数。
- 中断后重新执行同一条命令会接着跑。代码的提交号或时限变了就不能续写同一个文件，试跑请用 `--output-dir runs`，该目录不进入仓库。
- `plot` 读取 `results/raw/` 中的 `main.csv`、`ablation.csv` 和 `density.csv`，把汇总表和图写到 `results/summary/`，缺少的实验会跳过。结果不完整或自相矛盾时会报错，不写任何文件。图中文字是中文，系统里需要有中文字体。
- 总代价只在除独立 A\* 以外的方法都成功的实例上比较，并注明实例数。独立 A\* 不避让，它的总代价用作下界。
- `corridor_case` 复现窄通道案例，对照表写入 `results/raw/corridor_case.csv`，过程图写入 `results/summary/corridor_case.png`。
- `cbs_timeout_case` 分析一个 CBS 超时的实例，约需 1.5 分钟，两张表写入 `results/raw/`，图写入 `results/summary/cbs_timeout_case.png`。

配置缺字段、有多余字段或取值不合法时，命令会指出具体字段并以退出码 2 结束。

## 复现正式实验

三个正式实验都用测试种子 100–119，单次时限 10 秒，参数见 `configs/`：

| 实验 | 配置 | 运行次数 | 规划时间合计 |
|---|---|---|---|
| 主实验 | `configs/main.yaml` | 1080 | 约 31 分钟 |
| 优先级顺序消融 | `configs/ablation.yaml` | 720 | 不到 1 分钟 |
| 障碍密度 | `configs/density.yaml` | 240 | 约 3 分钟 |

```shell
python -m mapf_grid.cli run --config configs/main.yaml --output-dir runs/full
python -m mapf_grid.cli run --config configs/ablation.yaml --output-dir runs/full
python -m mapf_grid.cli run --config configs/density.yaml --output-dir runs/full
python -m mapf_grid.cli plot --input-dir runs/full --output-dir runs/full/summary
```

- 时间在 Windows 11、Python 3.12.8、Intel Core i7-13700K、32 GB 内存的电脑上测得，几乎都花在 CBS 超时上。
- 路径和总代价由种子决定，规划时间随电脑变化。接近时限的 CBS 实例在较慢的电脑上可能超时，成功数会略有不同。

## 测试与代码检查

```shell
ruff format --check .
ruff check .
pytest -q
```

## 主要结果

![主实验成功率](results/summary/main_success.png)

主实验在每种智能体数量下有 60 个实例（3 种地图，各 20 个），单次时限 10 秒，成功数如下：

| 智能体数 | 4 | 8 | 12 | 16 | 20 | 30 |
|---|---|---|---|---|---|---|
| 独立 A\* | 28 | 4 | 1 | 0 | 0 | 0 |
| 优先级规划（长路径优先） | 60 | 60 | 60 | 60 | 56 | 38 |
| CBS | 60 | 58 | 45 | 18 | 3 | 0 |

CBS 的总代价最低，但智能体变多后很快超时。优先级规划快得多，在两种方法都成功的 184 个实例上，总代价平均比 CBS 高 6.4%。

- [主实验分析](docs/main_analysis.md)
- [障碍密度实验分析](docs/density_analysis.md)
- [优先级顺序消融分析](docs/ablation_analysis.md)
- [窄通道失败案例分析](docs/corridor_analysis.md)
- [CBS 超时案例分析](docs/cbs_timeout_analysis.md)

## 目录结构

```text
├── .github/          CI 和 PR 模板
├── configs/          实验配置
├── data/             数据说明
├── docs/             开题表、任务说明、实验分析
├── results/          原始结果，以及脚本生成的表和图
├── src/mapf_grid/    核心代码
└── tests/            测试
```

## 团队分工

| 成员 | 负责内容 |
|---|---|
| alangying | 仓库、地图与实例、冲突检测、指标、命令行、障碍密度实验 |
| AftKeria | 独立 A\*、时空 A\*、优先级规划、顺序消融实验 |
| Mo1d66 | CBS、批量运行、绘图、主实验 |

## 已知限制

- 智能体较多时，各方法都成功的多是较容易的实例，总代价的差距可能被低估。
- CBS 在 16 个以上智能体时多数超时，这些数量下很少或没有可比较总代价的实例。
- 不使用外部服务和密钥，因此没有 `.env.example`。

## 许可证

[MIT](LICENSE)
