# Stage 20 WP6.6.1：Agent CUDA 环境偏差治理（只读审计）

- 审计时间：`2026-12-29T01:39:53+00:00`
- 审计状态：`audit_complete_environment_deviation_confirmed`；审计完成：`true`。
- 修复状态：`wp6_6_1_remediation_complete=false`；`verified_resolved=false`；`release_ready=false`。
- 本轮范围：只读检查当前 Agent CUDA 解释器、锁文件、包闭包、运行服务和项目代码；未创建或修改环境，未安装依赖，未停止或重启服务。
- 对应阻断：`WP6_5-BLK-011`（Agent CUDA 环境的 sse-starlette 版本与锁文件不一致），当前状态保持 `open`。

## 1. 结论摘要

当前环境存在真实的运行时依赖偏差，不能用“导入成功”掩盖：

| 项目 | 当前结果 |
| --- | --- |
| 锁文件要求 | `sse-starlette==3.0.2` |
| 实际生效版本 | `3.7.1`（来源：`system_or_external`） |
| 实际发行版路径 | `/root/miniconda3/lib/python3.12/site-packages/sse_starlette-3.7.1.dist-info` |
| 模块导入路径 | `/root/miniconda3/lib/python3.12/site-packages/sse_starlette/__init__.py` |
| 依赖类型 | `transitive`；由 `mcp` 引入 |
| `pip check` | 返回码 `1`；通过：`false` |
| 运行中服务使用当前环境 | `16/16` |
| 环境是否已修复 | `false`；WP6.6.1 只读审计不会修改共享环境 |

因此，WP6.6.1 的审计与修复方案已完成，但 `WP6_5-BLK-011` 仍未关闭，`wp6_6_2` 未启动，`release_ready` 保持 `false`。

## 2. 来源与环境快照

| 字段 | 实测值 |
| --- | --- |
| 解释器 | `/root/autodl-tmp/local-llama/venv/bin/python` |
| 解析后 Python | `/root/miniconda3/bin/python3.12` |
| Python / 实现 | `3.12.4` / `CPython` |
| pip | `26.3` |
| `sys.prefix` | `/root/autodl-tmp/local-llama/venv` |
| `sys.base_prefix` | `/root/miniconda3` |
| 环境是否在项目内 | `false` |
| `include-system-site-packages` | `true` |
| 用户站点启用 | `true` |
| `sys.path` 条目数 / 可见发行版数 | `7` / `326` |
| `pyvenv.cfg` SHA-256 | `edca45f961a9bfa7f8c76c8fcc5bc19e5ed3d139b2b81b6535a21085e4d0b220` |

`sys.path` 按实际搜索顺序记录：

| 顺序 | 路径 | 范围 |
| ---: | --- | --- |
| 1 | `<cwd>` | `project_cwd` |
| 2 | `/root/miniconda3/lib/python312.zip` | `base_python` |
| 3 | `/root/miniconda3/lib/python3.12` | `base_python` |
| 4 | `/root/miniconda3/lib/python3.12/lib-dynload` | `base_python` |
| 5 | `/root/autodl-tmp/local-llama/venv/lib/python3.12/site-packages` | `environment` |
| 6 | `/root/autodl-tmp/local-llama/venv/lib/python3.12/site-packages/_logfire_sdk` | `environment` |
| 7 | `/root/miniconda3/lib/python3.12/site-packages` | `base_python` |

`pyvenv.cfg` 关键值：

```text
home = /root/miniconda3/bin
include-system-site-packages = true
version = 3.12.4
executable = /root/miniconda3/bin/python3.12
command = /root/miniconda3/bin/python3 -m venv --system-site-packages /root/autodl-tmp/local-llama/venv
```

## 3. 依赖差异与兼容性

| 包 | 锁文件 | 当前生效 | 来源 | 直接/传递 | 导入 | 结论 |
| --- | ---: | ---: | --- | --- | :---: | --- |
| `sse-starlette` | `3.0.2` | `3.7.1` | `system_or_external` | `transitive` | `true` | `不一致` |
| `fastapi` | `0.115.14` | `0.115.14` | `environment` | `direct` | `true` | `匹配` |
| `starlette` | `0.46.2` | `0.46.2` | `environment` | `direct` | `true` | `匹配` |
| `anyio` | `4.16.0` | `4.16.0` | `environment` | `direct` | `true` | `匹配` |
| `mcp` | `2.3.0` | `2.3.0` | `system_or_external` | `direct` | `true` | `匹配` |
| `uvicorn` | `0.56.0` | `0.56.0` | `system_or_external` | `direct` | `true` | `匹配` |

- 依赖差异总数：`1` 项影响运行时闭包；锁文件 `139` 项中，`55` 项来自当前虚拟环境，`84` 项由系统/外部环境提供。
- 共享系统环境额外包有 `111` 项，已单列且不计入项目锁文件闭包。
- 当前冲突声明如下；`satisfied=false` 才会阻止依赖闭包验收：

| 父包 | 约束 | 子包当前版本 | 满足 |
| --- | --- | ---: | :---: |
| `fastapi 0.115.14` | `starlette <0.47.0,>=0.40.0` | `0.46.2` | `true` |
| `mcp 2.3.0` | `anyio >=4.9` | `4.16.0` | `true` |
| `mcp 2.3.0` | `sse-starlette >=3.0.0` | `3.7.1` | `true` |
| `mcp 2.3.0` | `starlette >=0.27` | `0.46.2` | `true` |
| `mcp 2.3.0` | `uvicorn >=0.31.1` | `0.56.0` | `true` |
| `sse-starlette 3.7.1` | `starlette >=0.49.1` | `0.46.2` | `false` |
| `sse-starlette 3.7.1` | `anyio >=4.7.0` | `4.16.0` | `true` |

`pip check` 原始输出：`sse-starlette 3.7.1 has requirement starlette>=0.49.1, but you have starlette 0.46.2.`。

项目直接导入扫描结果：

- `sse_starlette` 直接导入：`0` 处。
- Agent API 使用 `StreamingResponse`：`true`；使用 `text/event-stream`：`true`。
- 当前 `sse-starlette` 是 `mcp` 的传递依赖；项目没有直接导入它，也不能据此判定依赖闭包无问题。

## 4. 运行服务与影响边界

| 类别 | 数量 | 使用当前共享环境 |
| --- | ---: | ---: |
| `agent_api` | 2 | 2 |
| `agent_worker` | 6 | 6 |
| `llama_server_manager` | 1 | 1 |
| `mcp_server` | 7 | 7 |
| 合计 | 16 | 16 |

当前运行中的 Agent API、Agent service、MCP 服务和 llama-server 监督器共享该解释器。
本轮只读取它们的命令行与解释器路径，没有停止、重启或改写服务配置。
直接原地替换共享环境中的包会影响运行中服务，因此修复方案只建议新建隔离环境，服务切换另行审批。

## 5. 修复方案（尚未执行）

- 方案文件：`docs/release/stage20/wp6_model_dependencies/wp6_6_1_fix_plan.json`。
- 推荐路径：`isolated_agent_cu124_environment`，完整隔离，不使用 `system-site-packages`，按锁文件使用 `--require-hashes` 安装。
- 当前是否修改共享环境：`false`。
- 当前服务风险：当前识别到 16 个 Agent API、worker、MCP 或 llama-server 监督器进程，其中 16 个使用该共享解释器。原地降级/替换包会改变正在运行进程的依赖闭包，且无法保证回滚前后状态一致。
- 执行前授权：未授权；需用户明确批准后另行执行。
- 方案文件包含逐步操作、预期版本变化、验证命令、服务中断风险和停止条件；本轮没有执行其中的安装步骤。

## 6. 回滚方案

- 本轮没有修改任何环境，因此当前没有需要回滚的变更。
- 未来若获授权创建隔离环境，回滚只处理新建隔离环境，不触碰共享环境；若未来切换服务，再按批准的启动路径切回并复验。
- 回滚方案明确禁止删除或重装共享 Agent CUDA 环境，也禁止在未确认路径时执行递归删除。

## 7. 验收状态与下一步

| 检查 | 结果 |
| --- | :---: |
| 审计采集完整 | `true` |
| `sse-starlette` 与锁文件一致 | `false` |
| 运行时依赖闭包一致 | `false` |
| `pip check` 通过 | `false` |
| 当前共享环境已修改 | `false` |
| `WP6_5-BLK-011` 已解决 | `false` |
| `WP6.6.2` 已启动 | `false` |

下一步需要用户明确授权，才可创建隔离 Agent CUDA 环境并按锁文件安装。在隔离验收和人工复核完成前，不关闭 `WP6_5-BLK-011`，不进入 WP6.6.2，不创建正式 Release Manifest。

## 8. 证据文件

| 文件 | SHA-256 |
| --- | --- |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_1_environment_audit.json` | `36ee367a1c5cff4a458344ff6444a648820385a99efae22394f13426dba7662f` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_1_dependency_diff.json` | `3263b73d32e843d43d6d89d93cc7b51c657b9b105b057c522445784b57299b43` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_1_fix_plan.json` | `d60f7157023f5c9209b4bde610ea86652af3ba20b977654bbab9b0dd69d22a06` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_1_rollback_plan.json` | `1bad2205cc5197c92fd7559718211ad971475167dbd29f9cc21bb7786be7b5ed` |

本报告自身不写入自身摘要；正文中列出的四份 JSON 是本次审计的机器可读证据。
