# 部署与启动

本文只列交付和演示所需的最短路径。完整安装、Codex 接入、端口、鉴权和排障步骤见 [部署与 Codex 接入指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

## 当前交付状态

WP7 的结论是 `demo_ready_with_restrictions`：核心平台和四类演示可以在本地受限使用，正式发布仍为 `blocked`，`release_ready=false`。仓库中不存在正式 `data/release_manifest.json`，详见 [WP7 最终报告](release/stage20/wp7/WP7_FINAL_RELEASE_READINESS_REPORT.md)。

因此部署时按以下边界执行：

- `local_audit` 只用于本地验证、演示和审计，不代表已获生产查询、训练、再分发或公网暴露授权。
- 不把 Studio、REST 或 MCP 端口直接映射到公网；带认证的公开入口仍须先完成权限、限流和发布评审。
- 不把演示输出、论文图片或模型权重提交到 Git。
- 不删除或改写已有 `data/`、`models/`、MatCurvs 数据和锁定 Holdout。

## 准备运行环境

1. 准备 Python 3.12 主环境、PaddleOCR 独立环境和 Plottracer 独立环境。依赖及锁文件见 `deploy/`，命令见 [部署与 Codex 接入指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)。
2. 按 [模型与运行组件](MODEL_ASSETS_CN.md) 准备 `models/`。文本 Agent 至少需要 chat 模型；视觉、OCR、Plottracer 和项目模型只在对应能力启用时需要。
3. 按 [数据治理说明](DATA_GOVERNANCE_CN.md) 准备本地数据。材料数据查询默认使用 `MATERIALS_DATA_ACCESS_MODE=production`，在授权完成前保持 fail-closed；只有需要本地审计的独立进程才显式设置 `local_audit`，本地服务栈默认不会自动开启它。
4. 复制 `config.example.json` 为本机 `config.json`，只填写本机路径和本地密钥，不要把 `config.json` 纳入版本控制。

## 启动与检查

完整本地服务入口：

```bash
./scripts/local_stack.sh start local
./scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready
```

常用页面：

| 入口 | 地址 |
| --- | --- |
| 总工作台 | `http://127.0.0.1:8090/studio` |
| 对话 | `http://127.0.0.1:8090/chat` |
| 工具实验室 | `http://127.0.0.1:8090/demo/tools` |
| OpenAPI | `http://127.0.0.1:8090/docs` |

检查 MCP 注册和 stdio 协议：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1
"$MATERIAL_AGENT_PYTHON" scripts/mcp_client_demo.py
```

当前基线是 7 个 MCP Server、44 个工具。任何显示 41 个工具的旧说明都不代表当前代码。

## 不启动服务时的本地验收

WP7 实时探针和完整回归不会启动生产服务，也不会写正式 Release Manifest：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp7_release_evaluation.py \
  --output-dir docs/release/stage20/wp7_verify --json
```

请使用新的输出目录，避免覆盖已有 WP7 验收报告。该命令会运行本地工具探针、测试、安全扫描和 MCP stdio 演示，耗时取决于测试数量。

## 停止与降级

```bash
./scripts/local_stack.sh stop
```

模型、OCR、Plottracer 或索引缺失时，服务可以以降级方式启动，但 `/ready` 必须如实显示缺失能力。只有 WP6 历史报告中受控验收通过的 GPU、依赖和模型推理记录，不代表本轮 WP7 又执行了一次 GPU 完整性测试。
