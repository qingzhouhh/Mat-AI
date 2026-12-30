# G8.0 Git 只读审计

- HEAD：`f2dc0b77d924e49d132d635d701bba7d9723b3c2`
- Branch：`main`
- 工作区状态行数：291
- Staged / Unstaged / Untracked：231 / 290 / 230

## 版本固化建议

本阶段只输出建议，未执行 `git add`、`commit`、`push`、`merge` 或 `tag`。建议在人工验收 WP9.2 报告和 Benchmark 冻结指纹后，再按明确白名单进行暂存；历史 Holdout、运行时数据库、日志、临时测试目录和未审核生成产物不应进入提交。

完整分组、关键资产指纹和建议步骤见 `G8_0_GIT_READONLY_AUDIT.json`。
