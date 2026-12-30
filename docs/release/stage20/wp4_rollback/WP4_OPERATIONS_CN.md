# Stage 20 WP4：隔离环境回滚操作

WP4 验证 V2 到 V1 的真实回滚能力。执行过程只使用隔离目录、隔离端口和隔离运行数据，不切换生产 Git 工作区，不停止或重启生产服务，也不修改生产模型、配置和数据库。

本阶段只产生回滚验证证据。即使 WP4 后续通过，`release_ready` 仍由完整发布门禁和 WP7 最终评估决定。

## 1. 前置条件

真实回滚执行前必须同时满足：

1. 当前工作树干净，代码版本可由 Git Commit 固定。
2. 当前 V2 已有正式 `data/release_manifest.json`，配置、模型、数据和依赖均通过摘要校验。
3. 该 Manifest 指向一个真实存在、与 V2 不同且为其祖先提交的上一稳定版本 V1。
4. V2 与 V1 的代码、模型、配置和数据摘要均可核验。
5. 隔离根目录位于项目目录之外，端口不与生产端口重合，运行目录和数据目录均独立。
6. `scripts/local_stack.sh` 支持 `MATERIAL_AGENT_STACK_ROOT`、运行目录和端口覆盖。当前实现已通过该检查。

项目当前没有正式 `data/release_manifest.json`，也没有上一稳定版本，因此真实执行按设计保持阻断。

## 2. 隔离边界

| 内容 | 位置 | 权限 |
| --- | --- | --- |
| 生产工作区 | 项目根目录 | 只读检查，不执行 `git switch`、`git reset` 或服务启停 |
| V2/V1 代码快照 | `<isolation-root>/releases/<run-id>/v2`、`v1` | 从对应 Git Commit 物化，只写隔离目录 |
| 模型资产 | 隔离快照中的 `models/` | 只允许指向可信源目录同相对路径、且 SHA-256 匹配的只读符号链接 |
| 配置与数据 | 隔离快照中的 `config.json`、`data/` | 普通文件复制并逐项校验，不修改生产文件 |
| 运行目录 | `<isolation-root>/runtime/...` | 隔离运行缓存、输出、字节码和模型缓存 |
| 进程与日志 | `<isolation-root>/pids`、`logs`、`sockets` | 隔离 API、MCP 和数据库写出 |
| Job/Trace/Review/ELN | 隔离快照的 `data/` 目录 | 独立 SQLite 文件，不连接生产数据库 |
| API 与 MCP 端口 | `18000` 起的独立端口 | 仅绑定 `127.0.0.1`，与生产端口集合不相交 |

WP4.1 生成的本地隔离清单默认位于：

```text
data/runtime/wp4/isolation_manifest.json
```

该清单位于项目内，只描述隔离边界；实际运行数据在 `<isolation-root>` 中。

## 3. WP4.1：隔离环境预检与准备

只检查，不创建目录：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp4_isolation.py \
  --isolation-root /tmp/mat-ai-wp4-isolated \
  --output docs/release/stage20/wp4_rollback/wp4_isolation_preflight.json \
  --json
```

创建空隔离目录和隔离清单：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp4_isolation.py \
  --isolation-root /tmp/mat-ai-wp4-isolated \
  --prepare \
  --manifest-output data/runtime/wp4/isolation_manifest.json \
  --output docs/release/stage20/wp4_rollback/wp4_isolation_prepare.json \
  --json
```

`--isolation-root` 必须不存在或为空目录，且不能位于项目目录内。`--output` 不接受已存在文件；每次验收使用新的输出文件名。

当前仓库的实际结果是：

- `infrastructure_ready=true`；
- 已分配 API、公共 API、模型服务与 7 个 MCP 的独立端口；
- `production_state_modified=false`；
- 因工作树不干净、正式 Manifest 缺失和上一稳定版本缺失，状态为 `isolation_prepared_with_version_blockers`。

## 4. WP4.2：隔离环境 V2 → V1 回滚

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp4_execution.py \
  --isolation-manifest data/runtime/wp4/isolation_manifest.json \
  --result-output docs/release/stage20/wp4_rollback/wp4_execution_result.json \
  --json
```

真实执行成功时，执行器按以下顺序运行：

```text
物化 V2 与 V1 快照
  -> 校验代码、配置、模型和数据摘要
  -> 启动隔离 V2
  -> 检查 /health、/version、/ready 和 7 个 MCP 工具
  -> 停止隔离 V2 并确认端口释放
  -> 启动隔离 V1
  -> 重复健康检查
  -> 停止隔离 V1 并确认端口释放
  -> 复核 V1 产物摘要
  -> 写出 wp4_execution_evidence.json
```

默认原始证据路径为：

```text
docs/release/stage20/wp4_rollback/wp4_execution_evidence.json
```

前置条件不满足时，脚本只写出 `--result-output` 摘要，不生成原始执行证据，也不启动隔离或生产服务。当前结果是：

```text
status=blocked
executed=false
execution_report_written=false
actual_rollback_verified=false
production_state_modified=false
```

测试中注入模拟适配器时，报告固定带有 `fixture_only=true` 和 `mode=isolated_fixture`。这类证据只能验证编排逻辑，WP4.3 会拒绝其关闭门禁。

## 5. WP4.3：执行证据复核与 WP3 交接

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp4_evidence_closure.py \
  --execution-report docs/release/stage20/wp4_rollback/wp4_execution_evidence.json \
  --isolation-manifest data/runtime/wp4/isolation_manifest.json \
  --output-dir docs/release/stage20/wp4_rollback/current_evidence_closure \
  --run-wp3 \
  --json
```

`--output-dir` 也应指向一个尚未生成报告的新目录。WP4.3 复核以下条件：

- 原始执行报告存在，且不是测试夹具；
- 隔离边界、端口、运行目录与生产不相交；
- V2 与 V1 的代码、模型、配置、数据摘要均可追溯；
- 部署、切换、回滚、健康检查和产物校验日志完整；
- V2 与 V1 两次健康检查均覆盖 API 和全部 MCP；
- `production_state_modified=false`；
- 回滚后的版本指纹与 V1 一致。

只有 WP4.3 判定 `wp4_verified=true` 后，`--run-wp3` 才会把 WP4 证据交给 WP3。交接成功也不会直接产生正式发布结论。

当前结果是：

```text
status=wp4_evidence_blocked
wp4_verified=false
wp3_audited=false
release_ready=false
```

## 6. 失败处理与关闭条件

任一阶段失败时：

1. 停止隔离环境中的流程，保持生产服务和生产数据不变。
2. 保留失败阶段日志、进程状态、版本摘要和 Trace，不覆盖或删除证据。
3. 重建干净的隔离实例，再次确认目录、端口和数据边界。
4. 重新校验 V2 与 V1 的代码、模型、配置和数据后再执行。
5. 无法复核时继续保持 WP4 阻断，不把计划或夹具结果记为实际回滚。

关闭 WP4 需要另行完成以下工作：

1. 经授权提交并冻结 V2，创建正式 Release Manifest。
2. 固定并验证上一稳定版本 V1。
3. 在干净的本地环境中执行 WP4.1–WP4.3。
4. 复核完整证据后，由 WP3 和 WP7 分别判断 Stage 8 回滚门禁及最终发布状态。

## 7. 当前验收结果

当前 WP4 的正式审计文件：

- `docs/release/stage20/wp4_rollback/ISOLATED_ROLLBACK_READINESS.md`
- `docs/release/stage20/wp4_rollback/wp4_isolation_readiness_audit.json`
- `docs/release/stage20/wp4_rollback/EXECUTION_EVIDENCE_CONTRACT.json`
- `docs/release/stage20/wp4_rollback/wp4_isolation_preflight.json`
- `docs/release/stage20/wp4_rollback/wp4_isolation_prepare.json`
- `docs/release/stage20/wp4_rollback/wp4_execution_result.json`
- `docs/release/stage20/wp4_rollback/current_evidence_closure/`

当前阻断项为：

- `candidate_workspace_dirty`；
- `formal_release_manifest_missing`；
- `previous_stable_release_missing`；
- `execution_report_missing`。

因此当前状态保持为 `wp4_completed=false`、`actual_rollback_verified=false`、`release_ready=false`。

## 8. 自动化检查

```bash
"$MATERIAL_AGENT_PYTHON" -m pytest -q \
  agent/tests/test_stage20_wp4_execution.py \
  agent/tests/test_stage20_wp4_rollback.py

"$MATERIAL_AGENT_PYTHON" -m pytest -q \
  agent/tests/test_stage20_wp0_baseline_audit.py \
  agent/tests/test_stage20_wp1_git_change_audit.py \
  agent/tests/test_stage20_wp2_release_candidate.py \
  agent/tests/test_stage20_wp3_stage8_gate_closure.py \
  agent/tests/test_stage20_wp4_rollback.py \
  agent/tests/test_stage20_wp4_execution.py \
  agent/tests/test_stage19_release_and_rollback.py
```

测试覆盖真实隔离 API/MCP 启动、仓库路径不写入、端口清理、模型符号链接边界、夹具证据拒绝和正式 Manifest 强制校验。
