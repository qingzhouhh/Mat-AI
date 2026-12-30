# 参与开发 Mat-AI

参与 Mat-AI 开发的说明。提交前请记得：能算的用确定性工具，不把模型猜的结果当成计算值；
模型权重、训练数据、用户私有文件和密钥不能进 Git。

## 开发环境

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r deploy/requirements-dev.txt

cp config.example.json config.json
chmod 600 config.json
export MATERIAL_AGENT_PYTHON="$PWD/.venv/bin/python"
```

依赖按职责拆分：

| 文件 | 用途 |
| --- | --- |
| `deploy/requirements-api.txt` | API 最小依赖 |
| `deploy/requirements-core.txt` | 确定性分析、文档和材料科学依赖 |
| `deploy/requirements-vision.txt` | PyTorch、Transformers 等视觉依赖 |
| `deploy/requirements-agent.txt` | 组合 API、核心和视觉依赖，用于完整 Agent |
| `deploy/requirements-dev.txt` | 完整 Agent 加 `pytest` |
| `deploy/requirements-model-download.txt` | 可选的模型资产下载客户端 |

当前依赖使用主版本范围和上限，防止跨大版本漂移；如需部署级完全锁定，在目标
平台安装后生成并审计约束或 lock 文件，不提交包含本机绝对路径的 `pip freeze`。

## 提交前验证

```bash
"$MATERIAL_AGENT_PYTHON" -m compileall -q agent mcp_servers matcurvs_patch materials_data_service scripts
"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py
"$MATERIAL_AGENT_PYTHON" scripts/release_security_check.py
"$MATERIAL_AGENT_PYTHON" scripts/scan_secrets.py \
  README.md AGENTS.md SKILLS.md CONTRIBUTING.md CHANGELOG.md \
  agent mcp_servers matcurvs_patch materials_data_service scripts deploy docs web \
  --exclude 'agent/tests/*' --fail-on-findings
git diff --check
```

没有外部 `matcurvs_repo/` 时，依赖 `matdeplot` 的可选集成测试会直接 `skip`；这表示
外部上游未安装，不应改写成通过，也不应伪造模型或源码目录。

需要真实视觉与曲线回归时，再按
[操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md) 准备固定提交的
MatCurvs 源码、模型资产、OCR 和 Plottracer 隔离环境。

## 修改 Tool 的流程

1. 在对应的 `mcp_servers/` 或确定性入口中实现能力。
2. 保持统一的 `ToolEnvelope`、`status`、`coordinate_space`、`confidence`、
   `warnings`、`caveat`、`review_required` 和 provenance 字段。
3. 在 `deploy/mcp_registry.json` 中注册或更新工具、参数、只读属性和重试策略。
4. 增加正常路径、缺失依赖、降级路径和错误输入的测试。
5. 更新 `docs/AGENT_TOOL_REGISTRY.md`、`docs/MATERIALS_ANALYSIS_CONTRACT.md` 或对应
   专项文档；不能只改 README。
6. 工具数或 Server 数变化时，同步更新 README、架构图、文档和测试里的固定数字。

## 文档该放哪

完整索引见 [`docs/README.md`](docs/README.md)。按下面分工放内容：

- 部署和排障细节放 `docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md`；
- 架构说明放 `docs/ARCHITECTURE.md`；
- 降级、重试和通信放 `docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md`；
- MatCurvs 模块说明和评测放 `matcurvs_patch/README.md` 和 `matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md`；
- 任务到工具的对照放 `SKILLS.md`；
- 早期方案只能作为设计背景，并写清哪些已实现、哪些没实现。

## 安全和文件管理

- 不提交 `config.json`、`.env`、`security.env`、密钥、Token、私有论文、用户文件、SQLite
  运行库、训练数据、模型权重或 checkpoint。
- 不用 `git add -f` 绕过 `.gitignore`。
- 第三方权重、论文图片和数据库要单独核对许可证；项目的 Apache-2.0 不自动覆盖它们。
- 发现疑似凭据泄露时，先在实际平台吊销并轮换，再清理仓库历史。

## 提交 PR 前检查

- [ ] 变更范围与问题描述清楚；
- [ ] 新行为有测试，降级行为有明确的状态字段；
- [ ] 没有把 `pixel`/`x_real_y_pixel` 当成真实双物理轴；
- [ ] 没有新增样本名、文件名或哈希硬编码规则；
- [ ] 文档、注册表、架构图和测试数字一致；
- [ ] 完整测试、安全扫描和 `git diff --check` 通过。
