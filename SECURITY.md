# Security Policy

本项目会在本机保留模型服务、MCP 工具和运行期配置，因此安全基线以“凭据不进仓库、公开入口必须鉴权、异常状态显式暴露”为原则。

## 报告漏洞

不要通过公开 Issue 提交凭据、私有数据或可直接利用的漏洞细节。请使用 GitHub 仓库的 **Security → Report a vulnerability / Security Advisories** 私密报告，并附上复现步骤、影响范围和受影响的提交。

## 凭据管理

- 禁止提交 `config.json`、`security.env`、`.env`、私有历史记录、模型权重、数据集或 `data/` 下的运行产物。
- 运行期凭据只写入 `data/runtime/security.env`，文件权限必须为 `0600`。
- Materials Project、Hugging Face、模型下载 Token 和 Agent API Key 一旦出现在聊天记录、日志、截图或历史文件中，应按“已泄露”处理：立即在对应平台吊销并重新生成，不要只依赖 `.gitignore`。
- 仓库示例只使用占位符；不要把真实值写进 README、演示文档或测试。

## 部署边界

- `8090` 是本机免鉴权入口，只监听 `127.0.0.1`，不要直接暴露到公网。
- `8091` 是公网/远程入口，必须配置 `MATERIAL_AGENT_API_KEY` 或 `MATERIAL_AGENT_API_KEYS_JSON`。
- 公网 `/ready` 只返回最小能力状态；端口、工具数量和依赖细节通过鉴权接口 `/v1/diagnostics/readiness` 查看。
- 自动化验收不要把真实 API Key 放进命令行参数；可通过进程环境变量并传入 `--api-key-env`，避免出现在 shell 历史、进程列表和异常堆栈中。
- 免费隧道地址和生命周期由第三方服务决定；演示结束后应停止隧道，避免长期暴露。

## 发布前检查

```bash
"$MATERIAL_AGENT_PYTHON" scripts/release_security_check.py
"$MATERIAL_AGENT_PYTHON" scripts/scan_secrets.py \
  README.md AGENTS.md SKILLS.md CONTRIBUTING.md CHANGELOG.md agent mcp_servers matcurvs_patch scripts deploy docs web \
  --exclude 'agent/tests/*' \
  --fail-on-findings
```

检查结果不得输出真实凭据值。任何失败项都应在首次提交或推送前处理。
