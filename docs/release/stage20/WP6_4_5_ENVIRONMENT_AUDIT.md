# Stage 20 WP6.4.5：运行环境可复现性最终审计（只读）

- 审计时间：`2026-12-28T23:00:56+00:00`
- 状态：`partially_verified`
- 审计模式：只读检查现有环境、锁文件、组件和两轮清单；不创建或重建环境。
- WP6.4 整体完成：`false`；`release_ready=false`。
- 干净重建验收：`clean_rebuild_verified=false`；本轮没有执行新的干净重建。
- GPU 完整性复验：本轮到只读信息记录为止，不执行 CUDA 推理、压力测试或显存检查。

## 结论摘要

| 项目 | 结果 |
| --- | --- |
| 四份锁文件 | 4/4，359 个包，407 个 SHA-256 |
| 现成环境盘点 | 3/3（Agent CUDA、PaddleOCR、Plottracer）；Agent CPU 无独立现成环境 |
| 两轮只读清单 | `true`；差异 0 项 |
| 运行资产完整性 | `true`；固定组件 4/4 |
| Bootstrap 只读审计 | `true`；四个 profile 的锁选择和 dry-run 已检查 |
| 当前关键差异 | 1 项运行时版本/缺失差异 |

因此，本轮审计完成，当前结论为 `partially_verified`。现成 Agent CUDA 共享环境与当前最终锁文件存在运行时差异；审计没有修改该环境。

## 现有环境路径

| Profile | 解释器 | Python | pip | 范围 | system-site-packages |
| --- | --- | ---: | :---: | --- | --- |
| Agent CUDA | `/root/autodl-tmp/local-llama/venv/bin/python` | 3.12.4 | 26.3 | external | `true` |
| PaddleOCR | `/root/autodl-tmp/mat-ai/envs/paddleocr/bin/python` | 3.12.4 | 24.0 | external | `false` |
| Plottracer | `/root/autodl-tmp/mat-ai/envs/uv-tools/plottracer/bin/python` | 3.14.10 | — | external | `false` |
| Agent CPU | 未发现独立现成环境；本轮未创建 | 3.12.4 | — | — | — |

## 现有环境与锁文件比较

比较按 `sys.path` 实际生效的第一份发行元数据解析，不把 shadowed 重复发行误判为运行时版本；安装工具、系统依赖和可选依赖另行分类。

| Profile | Python | 实际包数 | 锁包数 | 缺失/版本差异 | 额外包 | 运行时闭包 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Agent CUDA 12.4 | 3.12.4 | 326 | 139 | 1 | 187 | `false` |
| PaddleOCR | 3.12.4 | 72 | 72 | 1 | 0 | `true` |
| Plottracer | 3.14.10 | 22 | 22 | 2 | 2 | `true` |
| Agent CPU（锁与 bootstrap 静态检查） | 3.12.4 | — | 126 | — | — | 未创建环境 |

- 关键模块只读导入：Agent CUDA `true`，PaddleOCR `true`，Plottracer `true`。

### 差异类别汇总

| Profile | expected_tooling | system_dependency | unexpected_extra | external_runtime | optional_dependency | version_mismatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent CUDA | 9 | 111 | 67 | 0 | 0 | 1 |
| PaddleOCR | 1 | 0 | 0 | 0 | 0 | 0 |
| Plottracer | 2 | 0 | 0 | 1 | 1 | 0 |

### 运行时差异

- **Agent CUDA**：`sse-starlette` 期望 `3.0.2`，实际 `3.7.1`；类别 `version_mismatch`。建议：在受控环境中使用锁定的精确版本；修正前不得宣称运行时闭包已验证。

- Agent CUDA 为外部共享环境，`include-system-site-packages=true`，可见 25 个被 `sys.path` 遮蔽的重复发行；这些重复项独立记录，不作为当前生效版本。

## 锁文件审计

| 锁文件 | 包数 | 哈希数 | 版本固定率 | 哈希覆盖率 | SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| `deploy/requirements-agent-cu124.lock.txt` | 139 | 153 | 100% | 100% | `2d4f0d14fba8f327ef51eb1d05cae213cf7ed3519a6bd4c05fe32f81abd6c9d9` |
| `deploy/requirements-agent-cpu.lock.txt` | 126 | 140 | 100% | 100% | `201d6ed636ad30de4d9e6ab7749e563b74a1779cdced2f766c538a35eaecd337` |
| `deploy/requirements-paddle.lock.txt` | 72 | 88 | 100% | 100% | `5af6889742ebd49a8b2d6b717ba9dae9462d53a697cf80b56aa0f430c6cc013b` |
| `deploy/requirements-plottracer.lock.txt` | 22 | 26 | 100% | 100% | `a6f1087d0df2e15565aae5196abc3f63d10dfa766c4e78ab53e74c0da26d8eab` |

- CPU 锁中没有 CUDA 运行时 wheel 或 `triton`；`nvidia-ml-py` 是纯 Python NVML 客户端，单独记录。CUDA 专属依赖数量：13。
- 历史环境报告仍保留原值：Agent CPU 125 包、总哈希 406；当前锁文件为 126 包、总哈希 407，因此旧报告晚于其生成时间的锁变更未被覆盖。

## 运行资产完整性

| 组件 | 版本/提交 | 主要校验 |
| --- | --- | --- |
| MatCurvs / MatDeplot | `0.1.0` / `ee46694a364c769cc604b2dfaf0858319d91dee0` | 上游归档、运行时 patch、训练/数据排除项 |
| PaddleOCR | `3.8.0` | 3 个权重与配置摘要，配置路径一致性 |
| Plottracer | `0.2.0` / `b46ba8fafae2d69252b7e82f535037cbd39675fc` | 源码树、RapidOCR 3 个 ONNX 权重、依赖锁 |
| llama-server | `1.1.1-dev` / build `13150` | 二进制、8 个共享库、构建选项与提交 |

运行配置中的 PaddleOCR/Plottracer/llama-server 路径与审计使用的实际路径一致；PaddleOCR 项目缓存副本与配置缓存副本的权重和配置摘要一致。Plottracer 本地源码快照没有 `.git` 元数据，其提交身份以 `runtime-targets.json` 记录并用稳定源码树摘要锚定，未进行联网复核。

## Bootstrap 安装计划审计

| 检查项 | 结果 |
| --- | --- |
| CPU/CUDA/Paddle/Plottracer 选择正确锁 | `true` |
| 精确锁和 `--require-hashes` | `true` |
| 环境路径限制在项目根内 | `true` |
| `--dry-run --recreate` 不删除现成环境 | `true` |
| 未发现依赖安装绕过锁文件 | `true` |

安装脚本没有创建、删除或安装任何环境。Plottracer 自身源码通过固定 Git commit 且 `--no-deps` 安装，属于外部运行时路径，不能由 pip 对源码包本体做 wheel 哈希锁定；其依赖仍由精确锁文件覆盖。

## 两轮只读清单与 GPU 边界

- 两轮快照内容是否一致：`true`；差异数：0。这只证明采集期间状态稳定，不证明干净重建。
- 当前只读 GPU 记录：型号 `NVIDIA GeForce RTX 3090`，驱动 `595.71.05`；CUDA 版本记录来自既有 `torch==2.5.1+cu124` 包元数据。
- 未执行显存分配、压力测试、CUDA 推理、llama-server 启动或 GPU 完整性复验；GPU 仍需在获得单独授权后验收。

## 限制、未完成项与下一步

- 本轮没有创建 `.venv`、`.venv-paddle`、`.venv-plottracer`，没有安装依赖、下载模型、启动服务或修改数据库。
- 当前未解决差异：agent_cu124 的 `sse-starlette` 期望 `3.0.2`、实际 `3.7.1`。因此 `wp6_4_complete=false`、`release_ready=false`。
- 本轮延期检查：gpu_memory_integrity_reverification；cuda_inference_reverification；llama_server_gpu_startup；clean_environment_rebuild。
- 获得后续实施授权后，应在隔离位置创建受控 Agent CUDA profile，重新比较包闭包，并另行安排干净重建与 GPU 完整性验收；本轮只读审计不自动执行。

## 证据文件

| 文件 | SHA-256 |
| --- | --- |
| `docs/release/stage20/wp6_model_dependencies/wp6_4_5_asset_integrity.json` | `57e26128a5758e558cd9b3473f3c0f053f28a486698010542bb9b7df173d9791` |
| `docs/release/stage20/wp6_model_dependencies/wp6_4_5_bootstrap_audit.json` | `e4b7cb357a68c090a99d0476726a15c0e966fd2ea36ad5a25130e2c5a9b8cafc` |
| `docs/release/stage20/wp6_model_dependencies/wp6_4_5_environment_inventory_round1.json` | `05eb74f6af9519e8c49526eb21dfb37e6519cd6cc4cc02254ad1acbc2e2e70ed` |
| `docs/release/stage20/wp6_model_dependencies/wp6_4_5_environment_inventory_round2.json` | `05eb74f6af9519e8c49526eb21dfb37e6519cd6cc4cc02254ad1acbc2e2e70ed` |
| `docs/release/stage20/wp6_model_dependencies/wp6_4_5_inventory_diff.json` | `3e3052eeee721a0555b40476998bb7ec272789960febddb85edf2472469e9cce` |
| `docs/release/stage20/wp6_model_dependencies/wp6_4_5_lockfile_audit.json` | `a1796309406a0f338b7d438346249497f4b1d4e5af63cd6bf1d031ba6c0cfe9c` |
