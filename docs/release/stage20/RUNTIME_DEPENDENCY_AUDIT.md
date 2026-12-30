# Stage 20 WP6.2：运行时依赖与可复现性审计

- 审计状态：`wp6_2_runtime_dependency_audit_complete_reproducibility_blocked`。
- 审计时间：`2026-12-28T10:31:30+00:00`。
- 依赖环境可直接复现：`false`。
- 发布就绪：`false`。
- 本轮未安装、卸载或升级依赖，未启动、停止或重启服务。

## 基础环境

| 项目 | 当前值 |
| --- | --- |
| 操作系统 | Ubuntu 22.04.4 LTS |
| 内核/平台 | `Linux-5.15.0-136-generic-x86_64-with-glibc2.35` |
| Python | `3.12.4` / `CPython` |
| Python 位置 | `external`，项目内虚拟环境存在：`否` |
| pip | `26.3` |
| PyTorch | `2.5.1+cu124` |
| PyTorch CUDA | `12.4`，可用：`true` |
| cuDNN | `90100` |
| nvcc | `未在 PATH 中` |
| GPU 0 | NVIDIA GeForce RTX 3090；驱动 595.71.05；显存 24576 MiB（空闲 14359 MiB）；compute capability 8.6 |

## 依赖声明与锁定

- 要求声明总数：33。
- 精确 `==` 锁定数：1。
- 范围或未锁定数：32。
- 找到的依赖锁文件：`无`。
- 依赖环境直接复现：`false`。

| 依赖文件 | 存在 | 声明数 | 精确锁定数 | SHA-256 |
| --- | --- | --- | --- | --- |
| `deploy/requirements-core.txt` | 是 | 20 | 0 | `9ae8cc0cc0cae61e45ab7d1429a1647e6cb506e4047844d4390507a6b332c5c8` |
| `deploy/requirements-api.txt` | 是 | 7 | 1 | `8d982ccdbb2252ac440ba381a03bc28ad312eab00a6841d8a6c760870e05b821` |
| `deploy/requirements-vision.txt` | 是 | 4 | 0 | `f7b7ba8b7f6b952222ca6f1ab5a004dd81e56483ab550676486b9d1621f963f3` |
| `deploy/requirements-agent.txt` | 是 | 0 | 0 | `d8617c7a56463b742d16829cafa840e5ee37d29d8c4100ba67b53ea2688ca385` |
| `deploy/requirements-model-download.txt` | 是 | 1 | 0 | `16456bd529d19576868f031e609b0860c46f95288f15859399a7ae8bcf404515` |
| `deploy/requirements-dev.txt` | 是 | 1 | 0 | `5834c6557cdcef322c6e1163dc888c9d5801d901f37a7f18d8f7e4c8f02bcfd8` |

## 运行时代码直接导入但未在 requirements 声明的包

| 模块 | 已安装版本 | 严重度 | 导入文件数 |
| --- | --- | --- | --- |
| `anyio` | `4.16.0` | `transitive_direct_import_not_declared` | 1 |
| `jsonschema` | `4.23.0` | `blocking_requirement_gap` | 1 |
| `polars` | `2.2.0` | `blocking_requirement_gap` | 1 |
| `starlette` | `0.46.2` | `transitive_direct_import_not_declared` | 1 |
| `ultralytics` | `8.4.231` | `blocking_requirement_gap` | 1 |

## 独立运行组件

| 组件 | 可用 | 版本/提交 | 位置范围 | 可复现状态 |
| --- | --- | --- | --- | --- |
| `llama-server` | 是 | `version: 1.1.1-dev (build 13150, commit 0bc838c75)` | `external` | `external_binary_not_repository_pinned` |
| `paddleocr` | 是 | `3.12.4` | `external` | `external_environment_not_repository_pinned` |
| `plottracer` | 是 | `3.14.10` | `external` | `external_environment_not_repository_pinned` |
| `matcurvs-source` | 是 | `ee46694a364c769cc604b2dfaf0858319d91dee0` | `external` | `external_or_dirty_source_checkout` |

## MatDeplot/MatCurvs 源依赖

- `matdeplot`：`available_external_source_dependency`；导入 33 次；提供方：external matcurvs checkout。

## 隐式运行依赖

- `accelerate`：TransformersAutoModelAdapter uses device_map='auto'；来源 `matcurvs_patch/runtime/model_runtime.py`；已安装 `1.10.1`；已声明：`否`。

## 阻断项

- `dependency_lockfile_missing`
- `requirements_not_exact_pinned`
- `python_interpreter_outside_project_environment`
- `project_local_venv_missing`
- `runtime_imports_transitive_undeclared:anyio`
- `runtime_imports_undeclared:jsonschema`
- `runtime_imports_undeclared:polars`
- `runtime_imports_transitive_undeclared:starlette`
- `runtime_imports_undeclared:ultralytics`
- `local_source_dependency_not_pinned:matdeplot`
- `implicit_runtime_requirement_undeclared:accelerate`
- `runtime_component_not_reproducibly_pinned:llama-server`
- `runtime_component_not_reproducibly_pinned:paddleocr`
- `runtime_component_not_reproducibly_pinned:plottracer`
- `runtime_component_not_reproducibly_pinned:matcurvs-source`

## 警告

- `gpu_memory_integrity_not_rechecked_during_read_only_wp6`
- `nvcc_not_on_path_torch_inference_can_still_use_bundled_cuda`

## 结论边界

当前有已安装依赖和可用 GPU，但这不等于可复现的发布环境。主解释器位于项目外，没有依赖锁文件，requirements 以范围约束为主，Ultralytics、jsonschema 与部分传递依赖未在 requirements 中直接声明，MatCurvs/MatDeplot 来自项目外工作区，PaddleOCR、Plottracer 和 llama-server 位于独立外部环境。发布前应按实际版本生成锁定文件并固定独立组件环境。

## 复现

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_audit.py --overwrite --json
"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests/test_stage20_wp6_model_dependencies.py
```

机器可读清单：`docs/release/stage20/runtime_dependency_inventory.json`。
