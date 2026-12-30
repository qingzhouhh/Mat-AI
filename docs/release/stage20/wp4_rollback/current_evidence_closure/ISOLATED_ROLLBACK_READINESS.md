# Stage 20 WP4：隔离环境真实回滚审计

- 状态：`wp4_real_rollback_blocked`。
- 审计完成：`true`。
- 实际回滚已验证：`false`。
- WP4 完成：`false`。
- 生产状态已修改：`false`。
- 隔离环境就绪：`false`。
- 审计时间：`2026-12-28T09:45:11+00:00`。

## 版本与指纹

- 当前候选：`rc-20261228T083429Z-f2dc0b77d924`；候选摘要：`3d75c9b14d55b8c248623648965b6094f6c8640cf93c7ebbe4cc76a92224aa14`。
- 当前 Git Commit：`f2dc0b77d924e49d132d635d701bba7d9723b3c2`；工作树干净：`false`。
- 当前正式 Release Manifest：`data/release_manifest.json`；有效：`false`。
- 上一稳定版本：`未提供`；有效：`false`。
- 隔离环境清单：`data/runtime/wp4/isolation_manifest.json`；就绪：`true`。
- 真实回滚执行报告：`docs/release/stage20/wp4_rollback/wp4_execution_evidence.json`；验证通过：`false`。

## 执行前检查

| 检查项 | 结果 |
| --- | --- |
| 当前候选快照指纹可用 | `true` |
| 当前正式版本资产指纹可用 | `false` |
| 上一稳定版本存在且可核验 | `false` |
| 两版本模型资产可核验 | `false` |
| 两版本配置可恢复 | `false` |
| 测试环境与生产隔离 | `true` |
| 测试数据不会覆盖生产数据 | `true` |
| 恢复失败处理方案已定义 | `true` |
| 全部前置条件满足 | `false` |

## 当前部署边界

- `scripts/local_stack.sh` 支持内置隔离：`true`。
- 固定运行路径：`无`。
- 固定服务端口：`无`。
- 独立回滚演练必须使用独立目录、独立端口和隔离数据目录；不得停止或改写当前生产服务来模拟测试。
- Stage 19 的临时 Git 夹具只证明回滚计划的逻辑，不算真实版本回滚。

## 结论

当前缺少安全隔离的真实回滚条件，WP4 保持阻断。本审计只读取版本、配置和证据文件，没有启动、停止或修改生产服务，也没有修改模型、数据或 MatCurvs 数据划分。

## 阻断项

- `candidate_workspace_dirty`：当前工作树不干净，不能作为可回滚版本的稳定指纹。
- `formal_release_manifest_missing`：当前版本的正式 Release Manifest 不存在。
- `previous_stable_release_missing`：没有可核验的上一稳定版本 Manifest。
- `execution_report_missing`：没有提供 V2 到 V1 的真实回滚执行报告。

## 要求的回滚顺序

```text
Version V2
    |
Health Check
    |
Rollback Trigger
    |
Version V1
    |
Health Check
    |
Artifact Verification
```

## 恢复失败处理

1. 停止隔离环境中的回滚动作，保持生产服务与生产数据不变。
2. 保存失败阶段日志、当前进程状态、版本摘要和 Trace，不删除原始证据。
3. 从隔离快照重新创建干净实例，确认端口、运行目录和数据目录仍与生产隔离。
4. 重新校验 V2 与 V1 的代码、模型、配置和数据摘要后再执行回滚。
5. 若隔离环境仍无法恢复，保持 WP4 阻断，禁止把失败演练改写为通过。

## 关闭条件

- 提交并冻结当前版本，形成正式 Release Manifest。
- 确定上一稳定版本，验证其 Git Commit、模型、配置和数据 Manifest。
- 准备与生产目录、端口、数据目录完全隔离的测试环境清单。
- 在隔离环境执行 V2→V1 回滚，保存部署、切换、回滚、健康检查和产物校验日志。
- 使用本脚本校验回滚证据；证据不完整时继续保持 release_ready=false。

## 交付物

- `readiness`：`docs/release/stage20/wp4_rollback/current_evidence_closure/ISOLATED_ROLLBACK_READINESS.md`
- `audit`：`docs/release/stage20/wp4_rollback/current_evidence_closure/wp4_isolation_readiness_audit.json`
- `execution_contract`：`docs/release/stage20/wp4_rollback/current_evidence_closure/EXECUTION_EVIDENCE_CONTRACT.json`
