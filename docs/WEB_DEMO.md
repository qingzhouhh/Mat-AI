# Web 页面与外部 API 使用说明

本文只说明当前 Web 页面和 REST API。完整部署、Codex、API Key 登录、
SSH tunnel、Docker 和多环境说明见：

[Materials Agent 本地部署、Codex、HTML 与各环境使用指南](AGENT_LOCAL_DEPLOYMENT_AND_CLIENTS.md)

## 1. 入口

启动服务后：

```bash
scripts/local_stack.sh start
scripts/local_stack.sh status
```

页面入口：

| 页面 | 地址 | 用途 |
| --- | --- | --- |
| Mat-AI Studio | `http://127.0.0.1:8090/studio` | Chat、批量文件、图谱、文献、曲线计算和 Tool Lab 分区工作台 |
| 自然语言 Chat | `http://127.0.0.1:8090/chat` | 图片、PDF、文字、多文件分析 |
| 任务控制台 | `http://127.0.0.1:8090/demo` | 直接提交 workflow 和查看任务 |
| Tool Registry | `http://127.0.0.1:8090/demo/tools` | 41 个工具、schema、policy |
| OpenAPI | `http://127.0.0.1:8090/docs` | REST 请求调试 |
| Readiness | `http://127.0.0.1:8090/ready` | Worker、MCP、checkpoint 状态 |

## 2. 当前登录方式

当前没有用户名/密码或 OIDC 登录页。

HTML 使用的是 API Key 输入框：

```text
API Key -> X-API-Key
```

本地 loopback 开发可留空。若希望本机访问免 Key，同时给外网一个必须带 Key 的
入口，使用 `dual` 模式：

```bash
/root/autodl-tmp/local-llama/venv/bin/python scripts/init_api_key.py
scripts/local_stack.sh restart dual
```

```text
本机：http://127.0.0.1:8090/studio        API Key 可留空
外部：隧道/反代 → 127.0.0.1:8091/studio   必须填写 API Key
```

外网只映射 8091，不能映射免认证的 8090。

只启用单入口 API 模式：

```bash
/root/autodl-tmp/local-llama/venv/bin/python scripts/init_api_key.py
scripts/local_stack.sh restart api
```

浏览器 API Key 填入同一 token。

Session ID 只用于会话关联，不是认证凭据。

## 3. `/studio` 工作台

Studio 将交互分析与数据生产分开：

- Chat：自由对话和按需知识扩展；
- 批量文件：多 PDF/图片/ZIP，生成逐文件结果、summary、training manifest 和 bundle；单批最多 20 个文件；
- 图谱分析：选择普通曲线、XRD、Rietveld 图模板、Raman、XPS、FTIR、UV-Vis 或显微图；Rietveld 不做 Rwp 或相含量定量精修；
- 文献检索：默认 BM25，配置可用时启用 embedding/rerank，并显示实际路径和降级原因；
- 曲线计算：上传已数字化的曲线 JSON/CSV 并执行确定性计算，不解析原始仪器文件；
- 工具实验室：从 41 个 MCP 工具 schema 动态生成表单；
- 批量任务完成后弹出交付窗口，展示摘要、指标和下载项；不存在独立 artifact 列表页。
- 任务阶段、进度和最终结果通过 SSE 实时推送，不再轮询 Job 状态。
- Qwen 调用封装在 `ChatProvider` 边界内，默认实现为 llama.cpp
  OpenAI-compatible API。

Studio 是浏览器工作台，通过 REST/SSE 访问后端；MCP 的 `stdio` 是 Codex/Claude/
本地 CLI 启动 MCP Server 的进程通信方式，不是网页入口。在线检索需要在 Tool Lab
显式调用 `search_online_literature`，不自动混入 Chat。

完整说明见 [STUDIO_WORKSPACE.md](STUDIO_WORKSPACE.md)。

## 4. `/chat` 页面

### 支持输入

- 文字问题；
- PNG/JPEG/WebP/TIFF；
- PDF；
- 一次最多 20 个附件。

### 操作流程

1. 输入 API Key，本地可留空。
2. 确认 Session ID。
3. 输入问题并选择附件。
4. 点击发送。
5. 页面显示等待秒数、进度条和取消按钮。
6. 完成后先显示图表卡片和答案。
7. 按需展开工具证据、持久化 trace 和 artifact。

### 页面行为

- 最多 3 个附件并行上传；
- 通过 SSE 接收状态、阶段和最终结果，不再轮询；
- PDF 点击“预览 PDF”后才加载；
- artifact 超过 4 个时折叠；
- 图片 artifact 进入视口后才加载；
- trace 展开后才请求；
- 移动端分析表格在卡片内部滚动；
- 单文件失败不会清空其他 batch 结果。

## 5. `/demo` 页面

任务控制台用于直接提交结构化 workflow。

### PDF 图表 workflow

```text
operation: pdf.chart.workflow
```

可设置：

- PDF；
- 查询词；
- Figure 和页码；
- 曲线数 K；
- 材料任务；
- analysis JSON。

### 图片 workflow

```text
operation: vision.image.analyze
```

模式：

- `extract`：MatCurvs 曲线提取；
- `xrd`：像素域 XRD 峰位；
- `micrograph`：显微图颗粒/晶界统计。

### 可靠性页面

- Jobs；
- MCP Registry；
- operation timeout/Max Try；
- Cluster Health。

## 6. `/demo/tools`

展示：

- 7 个 MCP server；
- 41 个工具；
- input/output JSON Schema；
- category；
- read-only/state-changing；
- timeout；
- Max Try；
- 工具描述。

这不是静态截图，页面查询：

```text
GET /v1/mcp/registry
```

## 7. REST 调用顺序

```text
POST /v1/uploads
-> POST /v1/chat 或 POST /v1/jobs
-> GET /v1/jobs/{job_id}/events (SSE)
-> GET /v1/artifacts/{artifact_id}/download
```

### 6.1 上传

```bash
curl -X POST http://127.0.0.1:8090/v1/uploads \
  -H 'X-User-Id: demo-user' \
  -F 'file=@data/demo_samples/03_al2p_xps.jpg'
```

返回中的 `path` 用于后续 chat 或 job。

### 6.2 自然语言

```bash
curl -X POST http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: demo-user' \
  -H 'X-Session-Id: demo-session' \
  -H 'X-Request-ID: web-demo-001' \
  -d '{
    "message": "分析这张图，说明材料、峰位、坐标和可靠性",
    "attachment_path": "upload_xxx.jpg",
    "conversation": [],
    "session_id": "demo-session"
  }'
```

### 6.3 SSE 实时事件

```bash
curl -N -H 'X-User-Id: demo-user' \
  'http://127.0.0.1:8090/v1/jobs/<job_id>/events'
```

### 6.4 取结果

```bash
curl -H 'X-User-Id: demo-user' \
  http://127.0.0.1:8090/v1/jobs/<job_id>/result
```

### 6.5 取消

```bash
curl -X POST \
  -H 'X-User-Id: demo-user' \
  http://127.0.0.1:8090/v1/jobs/<job_id>/cancel
```

### 6.6 Trace

```bash
curl -H 'X-User-Id: demo-user' \
  http://127.0.0.1:8090/v1/traces/<trace_id>
```

## 8. 当前稳定样例

文件位于：

```text
data/demo_samples/
```

| 文件 | 推荐问题 |
| --- | --- |
| `01_micrograph.png` | 分析这张显微图 |
| `02_xrd_pattern.png` | 提取这张 XRD 图的曲线和峰位 |
| `03_al2p_xps.jpg` | 分析 Al 2p XPS |
| `04_si2p_xps.jpg` | 分析 Si 2p 并导出坐标 |
| `05_p06_wang_li_ion.pdf` | 提取 PDF 中的候选曲线图 |
| `06_li_s_bht_curves.pdf` | 提取 Figure 3 的曲线 |
| `07_vs4_raman.jpg` | 分析 Raman 峰和 ID/IG |

详见 [Demo Samples](DEMO_SAMPLES.md)。

## 9. 外部访问

当前 API 和 MCP 只绑定 loopback。

只使用 Web/API：

```bash
ssh -N -p <autoDL-port> \
  -L 8090:127.0.0.1:8090 \
  root@<autoDL-host>
```

本地访问：

```text
http://127.0.0.1:8090/chat
```

只有本机 Codex/MCP client 直连远端 MCP 时，才需要额外转发
`8103-8109`。

不要把未认证的 `8090` 或 MCP 端口直接暴露到公网。

## 10. 错误处理

### 401

- API Key 与服务端配置不一致；
- 服务端启用了认证但请求没有 token。

### 429

- 请求限流；
- active job 配额已满。

### 503

- SQLite 暂时不可用；
- 返回 `database_temporarily_unavailable`；
- GET 可以有限重试。

### 500

- 响应包含 `request_id` 和 `error_code`；
- 用 request_id 查 `data/logs/agent-api.log`。

### Job 长时间 running

检查：

```text
heartbeat_age_seconds
stale
deadline_remaining_seconds
attempt_count
```

## 11. 性能说明

- 首次图片分析包含 Plottracer、OCR 和模型加载；
- 同图 trajectory cache 可显著加速；
- Agent 使用常驻服务后，热请求通常约 0.4–0.8 秒；
- 具体目录和指标见 [Performance Cache](PERFORMANCE_CACHE.md)。

## 12. 面试演示

```text
1. /ready 展示 CPU/GPU worker 和 7/7 MCP
2. /chat 问 LiCoO2 摩尔质量
3. 上传 03_al2p_xps.jpg
4. 展示峰表、置信度、坐标和 artifact
5. 展开 trace
6. 上传 05_p06_wang_li_ion.pdf
7. 展示结构图排除和候选 Figure
8. /demo/tools 展示 42 工具和 policy
9. /v1/operations 展示 timeout、Max Try、stale window
```

## 13. 当前边界

- HTML 没有用户名/密码登录，只有 API Key；
- Docker Compose 是部署骨架，当前主机未完成容器化验证；
- SQLite、本地 artifact 和进程内 rate limit 是单机实现；
- MatCurvs fallback 不是官方 checkpoint 完整复现；
- pixel/normalized 数据不能直接当物理量使用。
