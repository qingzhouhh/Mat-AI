# Stage 20 WP6.4.5：干净环境重建与验证

- 状态：`wp6_4_complete_cpu_only`
- WP6.4 整体完成：`true`
- 发布就绪：`false`
- GPU 口径：`explicit_cpu_only`（CUDA 未验证）

## 验证结果

| 检查项 | 结果 |
| --- | --- |
| WP6.4.1–WP6.4.3 报告有效 | `true` |
| WP6.4.4 组件固定有效 | `true` |
| 锁文件精确且含 SHA-256 | `true` |
| 两次独立重建完成 | `true` |
| 两次环境清单完全一致 | `true` |
| 基础运行时导入均有声明 | `true` |
| 重建后的组件导入与版本检查通过 | `true` |
| 明确声明 CPU-only 交付 | `true` |
| 报告不含个人绝对路径 | `true` |
| 发布门禁保持关闭 | `true` |

## 重建清单

- 目标 profile：`all-cpu`
- 重建轮次：2/2
- 环境数量：3
- 清单 SHA-256：`776fc2459e0e…, 776fc2459e0e…`
- 清单差异数：0
- 依赖缓存策略：`hash_verified_cache_allowed`

| 轮次 | Python 3.12.4 | Python 3.14.10 | 包数量 | 结果 |
| ---: | --- | --- | ---: | --- |
| 1 | 3.12.4 | 3.14.10 | 221 | `verified` |
| 2 | 3.12.4 | 3.14.10 | 221 | `verified` |

## 组件与输入

- MatCurvs 源码提交：`ee46694a364c769cc604b2dfaf0858319d91dee0`
- MatCurvs 运行时 patch：`8856f448f4fe…`
- Plottracer 源码提交：`b46ba8fafae2d69252b7e82f535037cbd39675fc`
- llama-server 源码提交：`0bc838c75ca2daedab8791077f954a0b8eff0c15`
- llama-server 二进制：`b50cccd4579c…`

## GPU 与边界

- 本阶段交付 CPU profile：主 Agent 使用 CPU PyTorch，PaddleOCR 默认 CPU，Plottracer 使用 CPU ONNX Runtime。
- 未对 CUDA profile 或当前 GPU 显存完整性做验收，因此不得把 GPU 标记为 ready。
- 重建按锁文件安装依赖，所有发行包都经过 SHA-256 校验；默认允许使用本机内容寻址缓存，`--no-cache` 可强制重新联网下载。结束后删除临时虚拟环境，不修改生产模型、配置、服务、数据或 Git。
- 本阶段不创建正式 Release Manifest，`release_ready` 仍为 `false`。

## 复验命令

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_clean_rebuild.py \
  --profile all-cpu --rounds 2 --execute \
  --python312 /path/to/python3.12 --python314 /path/to/python3.14 \
  --no-cache \
  --overwrite --json
```
