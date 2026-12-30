# Stage 20 WP6.6.2：四 profile 干净环境重建验收

- 状态：`wp6_6_2_clean_rebuild_verified`
- 四个 profile 重建完成：`true`
- WP6.6.2 验收完成：`true`
- 阻断项：`WP6_5-BLK-012` / `verified_resolved`
- 发布就绪：`false`
- 本轮只在项目内临时目录重建并验证环境，完成后清理临时目录；不主动修改现有共享环境或启动服务。

## 结果总览

| Profile | Python | 锁包数 | 实际包数 | 锁与哈希 | 依赖闭包 | 导入 | 运行冒烟 | 隔离 | 结论 |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- |
| `agent_cpu` | `3.12.4` | 126 | 126 | `true` | `true` | `true` | `true` | `true` | `verified` |
| `agent_cu124` | `3.12.4` | 139 | 139 | `true` | `true` | `true` | `true` | `true` | `verified` |
| `paddleocr` | `3.12.4` | 72 | 72 | `true` | `true` | `true` | `true` | `true` | `verified` |
| `plottracer` | `3.14.10` | 22 | 23 | `true` | `true` | `true` | `true` | `true` | `verified` |

## Profile 明细

| Profile | 锁 SHA256 | 安装状态 | pip check | 用时（秒） | 未解决项 |
| --- | --- | --- | --- | ---: | --- |
| `agent_cpu` | `201d6ed636ad…` | `created_and_verified` | `true` | 371.252 | 无 |
| `agent_cu124` | `2d4f0d14fba8…` | `created_and_verified` | `true` | 978.116 | 无 |
| `paddleocr` | `5af6889742eb…` | `created_and_verified` | `true` | 162.714 | 无 |
| `plottracer` | `a6f1087d0df2…` | `created_and_verified` | `true` | 125.356 | 无 |

运行冒烟摘要：
- `agent_cpu`：torch=2.5.1+cpu, cuda_available=false, sse_stream=true, MCP=7/44
- `agent_cu124`：torch=2.5.1+cu124, cuda_available=true, sse_stream=true, MCP=7/44
- `paddleocr`：模型数=3, 推理完成=true, 结果数=1
- `plottracer`：RapidOCR=true, CLI help=0, 服务 ping=true

## 关键验收字段

| 检查项 | 结果 |
| --- | --- |
| `four_profiles_verified` | `true` |
| `four_locks_exact_and_hashed` | `true` |
| `existing_environments_unchanged` | `true` |
| `project_local_environments_absent_after` | `true` |
| `temporary_environments_removed` | `true` |
| `bootstrap_temp_buffers_removed` | `true` |
| `release_ready_remains_false` | `true` |

## 环境和指纹

- 已有环境快照前后一致：`true`
- 项目内 `.venv` / `.venv-paddle` / `.venv-plottracer` 重建后不存在：`true`
- 每个 profile 都从空的临时环境开始，使用 `--require-hashes` 按锁文件安装，并记录包清单和指纹；完整指纹在 `wp6_6_2_environment_fingerprints.json`。
- PaddleOCR 使用项目内已存在的三个本地模型权重完成加载与推理；Plottracer 使用安装包内的 RapidOCR ONNX 权重完成加载与推理，未下载模型。
- pip 下载/构建缓冲区使用独立临时存储（`agent_cpu`、`agent_cu124`、`paddleocr`、`plottracer`），虚拟环境仍创建在项目临时目录中；每个 profile 完成后均已清理。

## 边界和后续

- 本轮不改变共享 Agent CUDA 环境中的 `sse-starlette` 偏差，`WP6_5-BLK-011` 仍保持独立状态。
- 本轮不启动 WP6.6.3，不执行 GPU 压力测试或模型训练，不创建正式 Release Manifest，不执行 Git 操作。
- 当前 `release_ready=false`。只有人工复核完整重建证据后，才能决定是否进入下一个工作包。

## 证据文件

- `docs/release/stage20/wp6_model_dependencies/wp6_6_2_environment_fingerprints.json`：`53a9c7ed8975…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_2_logs/agent_cpu_install.log`：`d68fffb2ddca…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_2_logs/agent_cu124_install.log`：`597b34c9a114…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_2_logs/paddleocr_install.log`：`9e84bf8cd3e2…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_2_logs/plottracer_install.log`：`cfb2b96bca64…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_2_profile_agent_cpu.json`：`20629edd94c6…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_2_profile_agent_cu124.json`：`fb5994a258cf…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_2_profile_paddleocr.json`：`684d1f6181ff…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_2_profile_plottracer.json`：`231ebd7bd283…`
