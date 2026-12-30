# Stage 20 WP6.4.1–WP6.4.3：运行环境复现进展

- 状态：`wp6_4_1_to_3_complete_clean_rebuild_pending`
- 范围：6.4.1 固定目标组合、6.4.2 依赖声明与锁定、6.4.3 受控运行环境。
- WP6.4 整体完成：`false`；后续步骤：6.4.4, 6.4.5。
- 发布就绪：`false`。

## 本轮结果

| 检查项 | 结果 |
| --- | --- |
| 固定目标组合 | true |
| 直接依赖已精确声明 | true |
| 运行时直接导入均有声明 | true |
| 锁文件覆盖精确版本与 SHA-256 | true |
| 项目内受控环境规则完整 | true |
| 观测环境与锁文件一致 | true |
| 不含个人绝对路径 | true |

- 锁文件 SHA-256 哈希总数：406。
- 已探测环境数：3；项目内受控环境数：0。

## 固定组合与锁文件

- 目标平台：Ubuntu 22.04.4 LTS / x86_64 / glibc 2.35。
- CUDA 目标：12.4，参考 GPU 为 NVIDIA GeForce RTX 3090 24 GiB；CUDA 是可选的，失败时进入 CPU profile。
- Plottracer：0.2.0，源码固定到 `b46ba8fafae2d69252b7e82f535037cbd39675fc`。

| 环境 | Python | 锁文件 | 包数量 | 用途 |
| --- | --- | --- | ---: | --- |
| `.venv` CUDA | 3.12.4 | `deploy/requirements-agent-cu124.lock.txt` | 139 | 主 Agent、API/MCP、视觉与模型服务；CUDA 12.4 可选 |
| `.venv` CPU | 3.12.4 | `deploy/requirements-agent-cpu.lock.txt` | 125 | 无 GPU 或 GPU 不可用时的主 Agent 回退 |
| `.venv-paddle` | 3.12.4 | `deploy/requirements-paddle.lock.txt` | 72 | PaddleOCR 3.8.0 / PaddlePaddle 3.2.1 |
| `.venv-plottracer` | 3.14.10 | `deploy/requirements-plottracer.lock.txt` | 22 | Plottracer 0.2.0 与 RapidOCR，源码固定到提交 |

目标清单在 `deploy/environments/runtime-targets.json`。所有锁文件都是 `name==version` 加 SHA-256；发布安装应使用锁文件而不是 `requirements-*.txt`。

## 环境闭包探测

| 环境 | 结果 | 锁中未观测 | 观测到但未锁定 | 版本差异 |
| --- | --- | --- | --- | --- |
| agent | passed | — | — | — |
| paddleocr | passed | — | — | — |
| plottracer | passed | — | — | — |

探测来源范围：agent=external, paddleocr=external, plottracer=external。

闭包比对不把安装器与构建期包当作运行时缺失：主 Agent 忽略 `pip`/`wheel`，PaddleOCR 忽略 `pip`，Plottracer 忽略 `pip`/`uv-build`。

## 使用方式

先准备目标版本解释器：主环境和 PaddleOCR 使用 Python 3.12.4，Plottracer 使用 Python 3.14.10。

```bash
# 先检查计划，不创建目录、不执行安装
"$MATERIAL_AGENT_PYTHON" scripts/bootstrap_runtime_env.py \
  --profile all-cu124 \
  --python312 /path/to/python3.12 \
  --python314 /path/to/python3.14 \
  --dry-run

# 创建受控环境并按哈希安装
"$MATERIAL_AGENT_PYTHON" scripts/bootstrap_runtime_env.py \
  --profile all-cu124 \
  --python312 /path/to/python3.12 \
  --python314 /path/to/python3.14
```

无 CUDA 的机器使用 `--profile all-cpu`。只安装一部分时用 `agent-cu124`、`agent-cpu`、`paddleocr` 或 `plottracer`。脚本默认创建项目根目录下的 `.venv`、`.venv-paddle` 和 `.venv-plottracer`；这些目录已被 Git 忽略。

启动前检查受控环境：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/bootstrap_runtime_env.py \
  --profile agent-cu124 --verify-only
```

外部组件没有安装时，启动脚本会保持其 `unavailable` 状态并进入已有降级链路；PaddleOCR 和 Plottracer 只使用显式配置或项目内默认路径，不会从随机 `PATH` 中选择解释器。

## 降级边界

- CUDA 不可用：使用 CPU profile，文本与确定性功能继续；需要 CUDA 的模型能力标记为不可用。
- PaddleOCR 缺失：坐标轴 OCR 和依赖它的字段返回不可用或 `needs_review`，确定性计算继续。
- Plottracer 缺失：曲线提取走已有轻量/OpenCV 降级，并同步标记能力状态。
- 对话模型不可用：页面、REST、MCP 与确定性工具继续可用，模型问答返回不可用。

## 尚未完成

- 6.4.4：固定 MatCurvs/MatDeplot、PaddleOCR、Plottracer 和 llama-server 的干净来源、构建参数与制品摘要。
- 6.4.5：从锁文件执行两次独立干净重建，对比环境清单，并在授权后复验 GPU 显存完整性。
- 本轮没有创建正式 Release Manifest；`release_ready` 仍为 `false`。
