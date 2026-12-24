# 协作流程

完整规则见[任务说明第 7 节](docs/task_assignment.md#7-协作规则)。

1. 在 GitHub 上认领自己的 Issue。
2. 从最新的 `main` 建分支，例如 `feature/3-map-generation`。
3. 小步提交，格式为 `type(scope): summary`，例如 `feat(cbs): add conflict splitting`。
4. 提交前运行下面三条命令，全部通过后再推送。
5. 创建 PR，填写模板，请指定的审查人审查。
6. CI 通过且审查完成后合并，并删除分支。

```shell
ruff format .
ruff check .
pytest -q
```

审查关系：AftKeria 审 alangying，Mo1d66 审 AftKeria，alangying 审 Mo1d66。
