# Mat-AI Agent 演示手册（HTML / CLI / Codex / REST+SSE / 代码走读）

更新时间：2026-12-22
适用状态：MatCurvs Hold90 v93 自动 K 结果、v95 oracle-K 结果、P0/P1/P2 最终验收、Test100 v97，7 个 MCP / 41 个工具，4 个资源 Worker，双入口 8090/8091
目标：用 5 到 15 分钟讲清楚三件事：系统链路怎么跑、确定性和模型怎么分工、MatCurvs 优化为什么有效以及边界在哪里。

> 一句话原则：先快后慢，先确定性后 Agent，先成功再降级。不要隐藏 degraded 和 needs_review，它们是系统设计的一部分，不是演示失败。
>
> 当前特别提醒：RTX 3090 显存完整性检查失败，Qwen-VL 在加载前安全降级为 `gpu_memory_integrity_failed`。当前主机不要演示“完整 VLM 成功”，只演示确定性路径和显式降级。
>
> 当前最新明确全量回归：仓库根目录 `755 passed, 5 warnings, 21 subtests passed`，`agent/tests` 为 `624 passed, 4 warnings`。548、563、533、708、727、738 都是更早快照，不要混成一个当前数字。

---

## 0. 演示主线

### 0.1 开场话术

这个系统不是让 LLM 直接算科学数字，而是把材料工具、MCP、异步任务、证据和人工复核串起来。LLM 负责意图理解、工具规划和解释；确定性工具负责计算；Worker 负责可靠执行；trace 负责追溯；artifact 负责保存大结果；review 队列负责人工兜底。MatCurvs 是这条系统里的重型视觉子链路，不是整个 Agent 的全部。

### 0.2 五个展示入口

| 入口 | 展示重点 | 地址或命令 |
| --- | --- | --- |
| 架构 HTML | 整体链路、通信、队列、降级、MatCurvs 官方差异 | `docs/interview/mat_ai_agent_architecture.html` |
| HTML / Studio | 工作台、trace、文件下载、工具契约、任务状态 | `127.0.0.1:8090/studio` 和 `/chat` |
| CLI | 一问一答、图片、PDF、trace、MCP smoke | `scripts/demo_cli.py` 和 `scripts/agent_smoke_matrix.py` |
| Codex + MCP | 外部 Agent 复用同一套工具和契约 | 7 个 MCP 的 8103 到 8109，或 stdio |
| REST + SSE | 长任务异步、事件流、artifact 下载 | `/v1/chat`、`/v1/jobs`、`/v1/tools/run` |

### 0.3 时间版本

| 版本 | 演示内容 |
| --- | --- |
| 5 分钟 | `/ready` 真实探活 → NaCl 确定性路径 → Al 2p XPS 图片 → trace → `/demo/tools` 与 `/v1/operations` |
| 10 分钟 | 5 分钟内容 + PDF 边界 + Codex MCP 调用 + 一次 degraded 说明 + 从 API 到 Worker 的代码走读 |
| 15 分钟 | 10 分钟内容 + MatCurvs 官方差异、指标定义、v93/v95/P0/P1/P2/Test100 v97、训练数据、负结果和边界 |

---

## 1. 演示前检查

### 1.1 启动与健康检查

~~~bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python
scripts/local_stack.sh status
# 当前故障 RTX 3090 的 CPU 安全演示：禁止触碰 GPU
CUDA_VISIBLE_DEVICES='' scripts/local_stack.sh restart dual
~~~

如果只在已运行的健康栈上检查状态，执行第一条 `status` 即可。不要在不带
`CUDA_VISIBLE_DEVICES=''` 的情况下重启当前故障节点，也不要使用默认的
`scripts/local_stack.sh restart`（它默认是 local，而不是 dual）。CPU 安全模式
只演示确定性图谱/曲线、材料解析和 Materials Project；开放 Qwen 问答与
Qwen-VL 完成健康 GPU 的 Gate A～D 后再演示。当前实测最佳 5 分钟顺序和状态/耗时见
[评测样例与演示手册](../EVALUATION_DEMO_SAMPLES_CN.md) 第 0 节。

检查核心端点：

~~~bash
curl -sS http://127.0.0.1:8090/health
curl -sS http://127.0.0.1:8090/ready | $PY -m json.tool
curl -sS http://127.0.0.1:8090/version | $PY -m json.tool
curl -sS http://127.0.0.1:8090/metrics | $PY -m json.tool
curl -sS -H "X-User-Id: demo-user" http://127.0.0.1:8090/v1/operations | $PY -m json.tool
curl -sS -H "X-User-Id: demo-user" http://127.0.0.1:8090/v1/mcp/registry | $PY -m json.tool
~~~

预期 `/ready`：

- `ready=true`
- 7/7 MCP Server ready
- 41 个工具可发现
- cpu、model、vision、gpu 四个 Worker 全部 alive
- `materials-literature` 和 `matcurvs` 以共享常驻服务运行，不在 Worker 内重复加载重模型
- 模型文件存在，但 `vision_model=true` 只表示文件存在，不表示 GPU 显存可靠

### 1.2 GPU 与 MCP 检查

~~~bash
$PY scripts/check_gpu_memory_integrity.py --json
$PY scripts/check_mcp_stack.py
$PY scripts/verify_single_host_runtime.py
~~~

当前 RTX 3090 冷重启后空载 256 MiB 回环 5/5 通过，但加载 `llama-server` 与 GPU MCP、占用 `12832 MiB` 后立即出现 171 个字节从 `0x00` 变成 `0x55`；停止全部 GPU 服务后的单进程 16 GiB 测试，也在全局偏移约 11.68 GiB 处出现 `0x00 → 0x04`。演示时直接讲“当前节点已停止待迁移、VLM 安全降级”，不要硬开 Qwen-VL。完整三步测试见 [GPU 显存完整性与新节点验收](../GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md)。

### 1.3 可选回归

~~~bash
$PY -m pytest -q agent/tests/test_curve_tracking_p0_p1_p2.py
$PY -m pytest -q agent/tests
$PY -m pytest -q
$PY scripts/agent_smoke_matrix.py
~~~

重工具 smoke：

~~~bash
$PY scripts/agent_smoke_matrix.py --include-heavy --tools extract_curves extract_curves_precision count_chart_curves count_chart_curves_consensus classify_chart_panel
~~~

当前故障 GPU 上，`extract_curves` 可以走确定性路径，4 个 Qwen-VL 工具会在加载前以 `gpu_memory_integrity_failed` 安全降级。完整 VLM `status=ok` 只能在健康 GPU 上验收。

### 1.4 演示样例

确认 `data/demo_samples/` 下这些文件存在：

| 文件 | 展示用途 |
| --- | --- |
| `01_micrograph.png` | 显微图颗粒或晶粒轮廓，注意没有可靠比例尺时不换算真实单位 |
| `02_xrd_pattern.png` | XRD 谱图、峰位和坐标 |
| `03_al2p_xps.jpg` | Al 2p XPS，主演示图 |
| `04_si2p_xps.jpg` | Si 2p XPS，双峰和 envelope |
| `05_p06_wang_li_ion.pdf` | PDF 找图和边界 |
| `06_li_s_bht_curves.pdf` | PDF 曲线候选 |
| `07_vs4_raman.jpg` | Raman 多曲线 |

### 1.5 运行边界

- `config.json` 中 `official_hybrid_enabled=false`，官方 hybrid checkpoint 未启用，不要声称复现官方模型。
- 当前是单机形态：FastAPI 8090 本机无 Key，8091 对外强制 API Key，MCP 在 8103 到 8109，SQLite 和本地 artifact。PostgreSQL、Redis、MinIO、OIDC 是迁移骨架，尚未替换运行时。
- 演示使用本机或 SSH tunnel，不要把无认证端口暴露到公网。跨机访问走 HTTPS 反向代理到 8091，并带 API Key。
- 严格冷测使用独立 `MATCURVS_CACHE_ROOT`，不要在演示前清理生产缓存。
- 当前 41 个工具里没有 `plan_defect_study`，它已在 2026-12-20 撤回。

---

## 2. 当前数字和口径

### 2.1 Hold90 最新结果

| 报告 | 条件 | 关键结果 |
| --- | --- | --- |
| v93 自动 K 最终 | 2026-12-20，L1 hold90，90/90 valid，0 errors，203 GT，严格冷缓存，完整坐标链路 | auto-K exact 55/90 = 61.11%，MAE 0.60。oracle-K 90/90。panel LR0.5/0.6/0.7 = 70.00% / 49.43% / 25.85%。curve LR = 71.43% / 52.71% / 30.54%。mean IoU 0.562402。x 轴 90/90，y 轴 18/90 |
| v95 合并 | 2026-12-21，`--no-auto-k`，只用 oracle-K，严格冷缓存，4 个并行 shard，90/90 valid，0 errors，203 GT | native panel LR0.5/0.6/0.7 = 69.72% / 49.57% / 24.52%。curve LR = 71.92% / 52.22% / 29.06%。mean IoU 0.562073。range panel = 58.59% / 35.44% / 9.26%。range mean IoU 0.507459。x 轴 90/90，y 轴 26/90 |
| P0/P1/P2 最终 | 2026-12-21，oracle-K，每 panel 独立冷缓存，trajectory cache hits 0，90/90 valid，0 errors | native 和 range 与 v95 持平，无净回归。首轮唯一回退 panel 由独立 instance router K 冲突升级 trained foreground 恢复 |

v94 到 v95 的净提升：

- native panel LR0.5/0.6/0.7：68.52/48.65/24.52 → 69.72/49.57/24.52，变化 +1.20 / +0.93 / 0 pp
- native curve LR0.5/0.6/0.7：70.44/51.23/29.06 → 71.92/52.22/29.06，变化 +1.48 / +0.99 / 0 pp
- native mean IoU：0.5582 → 0.5621，+0.0039
- range panel LR0.5/0.6/0.7：58.04/34.89/9.26 → 58.59/35.44/9.26
- range mean IoU：0.5037 → 0.5075，+0.0037

注意：v95 不是 auto-K，不能说 v95 在所有指标上都超过 v93。v93 的 panel LR0.5 和 LR0.7 更高。P0/P1/P2 的真实收益是 PDF 6-panel 切分、端点恢复、交叉身份和模型 fallback，不是 Hold90 分数上涨。

### 2.2 Test100 v97

报告：`eval/matcurvs_test100_v97_20261220.json`

- 100/100 valid，0 errors，ok=66，degraded=34
- curve_count_match = 95/100
- family_match = 94/100
- real_x_ready = 98/100
- verification_present = 100/100，verification_passed = 100/100，verification_failed = 0
- trajectory_cache_hits = 0，5 个 batch，最多 4 并发
- 总耗时 602.576 秒，平均 6.026 秒每图
- tool latency median 0.737 秒，P90 5.573 秒
- source 分布：matcurvs_lite 65，plottracer 30，matcurvs_trained_foreground 4，rietveld_semantic_hybrid 1
- coordinate space：x_real_y_pixel 74，real 24，pixel 2
- problem samples = 10
- 没有像素轨迹 GT，pixel_ground_truth=false，LR 和 IoU unavailable

不要说 Test100 有 LR 或 IoU，也不要说 v97 比历史 v70 单调提升。v70 当时 curve_count_match 是 100/100，v97 在当前条件下是 95/100，必须说明条件、GPU 故障和评测口径。

### 2.3 指标大白话

- K：一张 panel 里有多少条曲线。exact K 表示预测条数刚好等于人工标注条数。
- 前景 union IoU：把所有曲线合成一张二值 mask 后算像素交并比，不看谁是谁，容易掩盖曲线粘连。
- 曲线级 IoU：每条 GT 和每条预测曲线分别栅格化成 5px 宽 polyline，再算 `IoU = 交集像素 / 并集像素`。
- Hungarian 匹配：让 GT 和预测曲线一对一配对，使总 IoU 最大。
- LR0.5 / LR0.6 / LR0.7：匹配 IoU 达到 0.5 / 0.6 / 0.7 的 GT 曲线占比。LR 是 Line Recall，不是学习率。
- panel LR：每个 panel 先算命中率再平均，缺失或报错按 0。
- curve-weighted LR：总命中曲线数除以总 GT 曲线数。
- native 保留原图绝对位置和边距。range-aligned 把公共 plot frame 映射到 512×512，只看绘图区内部结构一致性，不等于物理坐标精度。
- 96% 是 Qwen2.5-VL 的历史计数测试 exact K，不是当前端到端准确率，也不是曲线 LR。
- Lite auto K 很弱的历史口径是 100 图 exact K 约 21%、MAE 1.73 条曲线。当前 Hold90 v93 端到端自动 K 是 55/90 = 61.11%、MAE 0.60。

---

## 3. HTML 演示流程

### 3.1 先打开架构 HTML

打开 `docs/interview/mat_ai_agent_architecture.html`。

先讲 3 张图：

1. 主架构图：客户端 → FastAPI → SQLite Job Store → 4 Worker → Agent 和 7 个 MCP → artifact、trace、review → SSE。
2. 通信图：同机 HTTP、Unix socket、loopback MCP、SQLite 和共享服务 slot；跨机走 HTTPS 反向代理和 API Key。
3. 降级图：输入检查 → 语义预判 → K → 缓存 → lite → Plottracer → foreground → lite → OpenCV → degraded 或 review。

讲法：这不是一个单模型应用，是一个有持久化队列、资源隔离、统一工具契约和人工复核的 Agent 系统。

### 3.2 `/ready`：证明系统真可用

打开 `http://127.0.0.1:8090/ready`。

讲法：这里不是只看 PID。系统真实连接 7 个 HTTP MCP，执行 initialize 和 tools/list，再检查四个 Worker。这样避免“进程活着但工具不可用”的假健康。`vision_model=true` 只表示模型文件存在，当前 GPU 完整性失败，不能当作 VLM 可用证明。

### 3.3 `/studio` 或 `/chat`：确定性快路径

在页面提问：

~~~text
NaCl是什么
~~~

或：

~~~text
LiCoO2 的摩尔质量是多少？
~~~

或：

~~~text
LiFePO4 的组成电荷中性吗？
~~~

预期：

- 不调用 Planner LLM 猜摩尔质量，走确定性材料解析
- 返回组成、别名、摩尔质量、电荷判断或本地候选
- 页面展示工具证据和 trace

讲法：能确定性算的，不让模型猜。Qwen 只组织解释，数值必须来自工具。

### 3.4 图片主演示：Al 2p XPS

上传 `data/demo_samples/03_al2p_xps.jpg`，提问：

~~~text
分析这个图，说明材料、峰位、坐标和可靠性
~~~

预期链路：

~~~text
上传文件
→ /v1/uploads
→ 建任务
→ SQLite 排队
→ Vision Worker
→ MaterialsAgent
→ detect_image_type
→ matcurvs.extract_curves
→ 坐标轴与图例绑定
→ chart_analyzer 和 analyzers/xps.py
→ 证据汇总
→ trace / artifact / review / 答案
~~~

重点展示：

- 曲线提取、图例绑定、坐标空间、confidence、caveat
- JSON、CSV、XLSX、overlay 等 artifact
- 若走降级或缺 official checkpoint，会显式显示 degraded 或 review_required
- 当前 GPU 故障时，4 个 Qwen-VL 工具安全降级，不崩溃

讲法：第一，曲线提取不是 LLM 猜，是 Plottracer、MatCurvs 和确定性工具链。第二，结果带坐标空间和来源，不能把像素当真实单位。第三，降级是显式状态，不是演示失败。

### 3.5 展开 trace

在结果卡片展开 trace，或打开 `/v1/traces/{trace_id}`。

重点看：

- 调用了哪些工具
- 每次 attempt 的耗时、状态和错误分类
- 是否触发 fallback
- status、outcome_class、confidence、review_required
- degraded 原因是模型不可用、资源不足、缺字段，还是没有匹配图表

讲法：trace 记录每次工具尝试，输入只存哈希，大结果在 artifact。排障先看 trace，再看日志。

### 3.6 PDF 边界演示

上传 `data/demo_samples/05_p06_wang_li_ion.pdf`，提问：

~~~text
提取上传 PDF 中的候选曲线图
~~~

预期：

- 解析 PDF 文本和页面对象
- 找 caption、Figure 和 panel
- `axis_instance_graph_v1` 识别独立坐标框，排除容器框和网格框
- 结构示意图会被定量轴门禁过滤，返回 `not_chart`，不生成 CSV、XLSX、overlay，原始候选保留在 `gate_raw_curves`
- 没有匹配图表家族时返回 `needs_selection`、`no_matching_figure` 或 `no_matching_panel_after_extraction`

讲法：PDF 找图不是“有 PDF 就必须出曲线”。系统宁可明确说没有匹配图表，也不编结果。

### 3.7 谱图补充：XRD、Si 2p、Raman

可选上传 `data/demo_samples/02_xrd_pattern.png`、`04_si2p_xps.jpg` 或 `07_vs4_raman.jpg`，提问：

~~~text
分析这张谱图，给出峰位、坐标来源和可靠性
~~~

重点展示：

- 峰分析、双峰距、坐标空间和来源
- 多曲线同色、堆叠、交叉时的降级或复核提示
- JSON、CSV、XLSX、overlay
- Si 2p 同图复跑可能命中缓存。历史同图端到端首次 32.222 秒，缓存后 0.056 秒和 0.054 秒。不要说这是所有冷图性能

### 3.8 `/demo/tools` 和 `/v1/operations`

打开 `http://127.0.0.1:8090/demo/tools`，展示：

- 41 个工具按 7 个 MCP Server 分组
- input schema、output schema
- timeout、MaxTry、read-only、idempotent 标记
- 可现场运行 `resolve_material` 或 `parse_composition`

打开 `/v1/operations`，展示：

- operation policy 和队列状态
- 哪些操作允许重试
- 写操作为什么不自动重放

讲法：工具不是散落的 Python 函数。每个工具都有 schema、超时、重试策略、读写标记和统一 envelope。Agent、CLI 和 Codex 看到的是同一套契约。

---

## 4. CLI 演示流程

### 4.1 确定性问答

~~~bash
$PY scripts/demo_cli.py --question "NaCl是什么" --answer-mode deterministic
$PY scripts/demo_cli.py --question "LiCoO2 的摩尔质量是多少" --answer-mode auto --json
~~~

展示输出中的 answer、evidence、verification。`--json` 方便看结构化返回。

### 4.2 图片分析

~~~bash
$PY scripts/demo_cli.py --question "分析这个图，说明材料、峰位、坐标和可靠性" --image data/demo_samples/03_al2p_xps.jpg --answer-mode auto --show-trace
~~~

### 4.3 knowledge 模式

~~~bash
$PY scripts/demo_cli.py --question "LiCoO2 有哪些常见合成路线" --answer-mode knowledge --show-trace
~~~

三种模式：

- `deterministic`：只用结构化确定性工具，不做开放 RAG
- `auto`：由路由判断是否进入知识检索或工具链路
- `knowledge`：允许本地文献检索和证据综合

不管哪种模式，数值都要过 verifier，检索不能替代计算。

### 4.4 PDF 找图

~~~bash
$PY scripts/demo_cli.py --question "提取上传 PDF 中的候选曲线图" --pdf data/demo_samples/05_p06_wang_li_ion.pdf --show-trace
~~~

预期：展示候选 Figure、排除结构图、无匹配时返回明确状态。

### 4.5 MCP 与 smoke

~~~bash
$PY scripts/mcp_client_demo.py
$PY scripts/agent_smoke_matrix.py
~~~

重工具：

~~~bash
$PY scripts/agent_smoke_matrix.py --include-heavy --tools extract_curves extract_curves_precision count_chart_curves count_chart_curves_consensus classify_chart_panel
~~~

---

## 5. REST + SSE 演示

### 5.1 上传

~~~bash
curl -sS -X POST http://127.0.0.1:8090/v1/uploads -H "X-User-Id: demo-user" -F file=@data/demo_samples/03_al2p_xps.jpg
~~~

返回 `upload_xxx.jpg`。

对外入口 8091 需要 `X-API-Key`，例如在请求头加 `-H "X-API-Key: YOUR_KEY"`。不要把真实 Key 写进文档或演示截图。

### 5.2 提交异步聊天任务

`payload.json` 示例：

~~~json
{
  "message": "分析这张图，说明材料、峰位、坐标和可靠性",
  "attachment_path": "upload_xxx.jpg",
  "conversation": [],
  "session_id": "demo-session",
  "answer_mode": "auto"
}
~~~

提交：

~~~bash
curl -sS -X POST http://127.0.0.1:8090/v1/chat -H "Content-Type: application/json" -H "X-User-Id: demo-user" -H "X-Session-Id: demo-session" -H "X-Request-ID: web-demo-001" -d @payload.json
~~~

返回 `job_id` 和 `X-Request-ID`。

### 5.3 SSE 看过程

~~~bash
curl -N -H "X-User-Id: demo-user" http://127.0.0.1:8090/v1/jobs/{job_id}/events
~~~

事件类型：

- `status`：queued、running、succeeded、failed、cancelled
- `job_event`：节点和工具过程事件
- `result`：最终结果摘要
- `done`：流结束

支持 `after_event_id` 断点续传，刷新页面不会丢过程。

### 5.4 取结果与 artifact

~~~bash
curl -sS -H "X-User-Id: demo-user" http://127.0.0.1:8090/v1/jobs/{job_id}/result
curl -sS -H "X-User-Id: demo-user" http://127.0.0.1:8090/v1/artifacts/{artifact_id}/download
~~~

### 5.5 直接跑单个工具

`tool_payload.json`：

~~~json
{
  "tool_name": "resolve_material",
  "arguments": {
    "query": "NaCl"
  },
  "session_id": "tool-demo"
}
~~~

提交：

~~~bash
curl -sS -X POST http://127.0.0.1:8090/v1/tools/run -H "Content-Type: application/json" -H "X-User-Id: demo-user" -d @tool_payload.json
~~~

然后同样用 `/v1/jobs/{job_id}/events` 看 SSE。

---

## 6. Codex + MCP 演示

### 6.1 HTTP MCP

7 个 MCP Server 默认在 loopback：

| Server | 端口 | 工具数 |
| --- | --- | --- |
| materials-calc | 8103 | 13 |
| materials-document | 8104 | 10 |
| matcurvs | 8105 | 6 |
| materials-literature | 8106 | 2 |
| materials-property | 8107 | 3 |
| materials-structure | 8108 | 3 |
| materials-eln | 8109 | 4 |

### 6.2 Codex 演示 prompt

~~~text
用 materials-calc 计算 LiCoO2 的摩尔质量
~~~

~~~text
用 materials-document 找这篇 PDF 的 Figure 3 并提取曲线
~~~

~~~text
用 matcurvs 分析 data/demo_samples/03_al2p_xps.jpg，并说明坐标空间、置信度和是否降级
~~~

~~~text
用 materials-eln 查询最近实验，不要自动写入
~~~

重点：

- Codex 能发现 7 个 MCP 和 41 个工具 schema
- 返回统一 envelope
- 写工具无幂等键不自动重试
- trace、degraded 和 review 不因换客户端而消失

---

## 7. 代码走读顺序

详细逐脚本说明见 `docs/interview/08_AGENT_FOLDER_AND_CALL_CHAIN_CN.md`。现场按以下顺序读：

~~~text
1. deploy/mcp_registry.json        单一工具来源、端口、策略
2. agent/api.py                    入口、鉴权、上传、/v1/chat、SSE、artifact
3. agent/request_router.py         只做资源分类，不打开附件、不调模型
4. agent/job_store.py              SQLite 状态机、幂等、claim、retry、stale 恢复
5. agent/worker.py                 子进程、心跳、取消、超时、artifact、结果压缩
6. agent/agent_service.py          常驻 MaterialsAgent 和 Unix socket 生命周期
7. agent/core.py                   确定性早退、planner、ReAct 工具循环、verifier
8. agent/tool_registry.py          LazyTool、InProcess / MCP HTTP / auto
9. agent/tool_contracts.py         ToolResultEnvelope、policy、错误分类、读写标记
10. mcp_servers/                   7 个 MCP Server 适配器和工具注册
11. mcp_servers/matcurvs_tool.py   MatCurvs 总编排、缓存、K、标定、fallback、导出
12. matcurvs_patch/                算法替代、Plottracer、foreground、GPU 门禁
13. agent/analyzers/               8 类图型分析器和科研契约
14. trace_store.py / artifacts.py / review_store.py / review_revision.py
~~~

主线：

~~~text
浏览器或 CLI
→ FastAPI /v1/chat
→ request_router 判断 cpu / model / vision / gpu
→ SQLite jobs 入队并返回 job_id
→ Worker claim_next_job，BEGIN IMMEDIATE 原子领取
→ 常驻 agent-service 或一次性子进程
→ MaterialsAgent：确定性早退 / Planner / tool loop
→ ToolRegistry → MCP HTTP 或只读工具进程内
→ 确定性工具 / MatCurvs / pymatgen / SMACT / PyMuPDF / OpenCV / VLM
→ ToolResultEnvelope
→ verifier 校验数字和证据
→ trace_store、artifact、review_store
→ SSE 推送进度，/result 取答案
~~~

### 7.1 重点函数

- `agent/api.py`：认证、用户隔离、request_id 幂等、任务接口、SSE 断点续传。
- `agent/request_router.py`：只根据输入类型和模式分到 cpu、model、vision、gpu，不打开附件，不调模型。
- `agent/job_store.py`：`BEGIN IMMEDIATE` 事务、状态机、心跳、retry_at、stale 恢复、取消。
- `agent/worker.py`：父 Worker 持续 heartbeat，检查取消和 deadline。任务子进程使用独立进程组，超时或取消时杀整个进程组。大结果放 artifact，job 表只保存轻量引用。
- `agent/agent_service.py`：常驻进程复用重模块和缓存。父 PID 防孤儿常驻，最大请求数默认 100，异常时杀整个进程组。
- `agent/core.py`：先确定性路由，再考虑 Planner LLM。工具循环最多 3 轮，最终答案过 verifier，数字必须有工具证据。
- `agent/tool_registry.py` 和 `agent/tool_contracts.py`：所有工具从一个 registry 注册，懒加载。每个工具带 schema、read-only、idempotent、timeout、MaxTry。读工具可有限重试，写工具在 auto transport 下绝不自动重放。
- `mcp_servers/matcurvs_tool.py`：MatCurvs 总编排，包含缓存、K、OCR、标定、fallback、融合、峰分析、导出和审计。

---

## 8. 关键机制怎么讲

### 8.1 规则、LLM、VLM、专用模型怎么分层

| 类型 | 负责 | 不负责 |
| --- | --- | --- |
| 确定性规则 | 路由、排队、校验、计算、降级、质量门禁 | 开放式语言发挥 |
| 文本 LLM Qwen3-14B | 模糊意图规划、工具选择、文献归纳、答案组织、知识解释 | 摩尔质量、峰位、坐标、物相、容量等数值计算 |
| 视觉 VLM Qwen2.5-VL 和 Qwen3-VL | 曲线计数、图型分类、双模型共识 | 物理坐标、逐像素轨迹、科研结论 |
| 专用小模型 | foreground、instance router、connection scorer | 科学结论，未过 gate 不默认上线 |
| 科学计算库 | pymatgen、ASE、SMACT、Pint、OpenCV、NumPy、SciPy、PyMuPDF | 主观解释，缺输入时拒绝编造 |

### 8.2 通讯方式

- 浏览器或 CLI 到 API：HTTP，同机 8090 local，对外 8091 加 API Key。长任务用 SSE。
- API 或 Worker 到队列：SQLite 文件事务，当前单机，不跨机。
- Worker 到常驻 Agent：Unix domain socket，`data/runtime/agent-service.sock`，不走 TCP，不跨机。
- Worker 到 MCP：Streamable HTTP，127.0.0.1 的 8103 到 8109。
- Worker 到共享服务：OCR、Plottracer、retrieval、VLM 用 `fcntl.flock` slot，默认每服务 1 个 slot，超时抛 `ServiceQueueTimeout`。
- 跨机：客户端经 HTTPS 反向代理到 8091，必须 API Key。跨机 MCP 必须 HTTPS 加鉴权。不能裸 HTTP 暴露 8091 或 MCP。

### 8.3 SQLite 排队原理

- 入队写一行 job，唯一键包含 `user_id` 和 `request_id` 做幂等。
- Worker 用 `BEGIN IMMEDIATE` 拿写锁，选出最高优先级、最早的 queued 或 `retry_at` 到期任务，改成 running，提交事务。
- 其他 Worker 等写锁释放，所以同一任务不会重复领取。
- 执行中每 2 秒心跳，每 250 毫秒查取消。stale recovery 每 60 秒扫描过期 running 并重新入队。
- 失败后写 `retry_at` 和 `attempt_count`，Worker 继续处理其他任务，不阻塞 sleep。
- 不适合多机高并发，所以 PostgreSQL 和 Redis 只是迁移骨架，不能说已经上线。

### 8.4 MaxTry 五层

| 层级 | 位置 | 作用 |
| --- | --- | --- |
| 工具契约重试 | `tool_contracts.py` | 只读模型类默认最多 2 次。写工具 1 次，除非 idempotent=true。分类错误不重试，低置信不盲重试 |
| MCP 客户端 | `tool_registry.py::LazyTool` | auto 只让轻量只读回退进程内。共享重模型和写工具不静默回退 |
| Worker job | `job_store.py` 和 `worker.py` | `max_attempts`、`retryable_classes`、`retry_at`、总 deadline、stale 恢复 |
| Agent 工具循环 | `core.py` | `max_iterations=3`，防止无限调工具 |
| 共享服务队列 | `service_queue.py` | 拿不到 slot 时有限等待，超时抛 `ServiceQueueTimeout`，不无限堆积 |

降级不等于重试。degraded 表示主路径不可用或质量下降但仍有可用结果，failed 表示没有可用结果，needs_review 表示结果可用但不能当高置信结论，insufficient_input 表示缺必要物理输入。

### 8.5 MatCurvs 降级阶梯

~~~text
输入检查
→ 语义预判：图型、图例、OCR 刻度、Rietveld 模板
→ K 解析：显式 K / 缓存 / Qwen2.5-VL / Qwen3-VL / CV / consensus
→ 轨迹缓存查询
→ lite 快路径
→ Plottracer 自动轴和 plot-area rescue
→ trained foreground
→ lite 兜底
→ OpenCV 像素峰，仅 XRD 或无法判断时
→ degraded 或 review_required
~~~

关键修复线：

- v41 到 v73：去掉图框残影和结构示意组件污染，粘连、堆叠、交叉曲线用动态规划和候选融合，陡峰保护，多引擎证据融合，去重阈值 0.42，统一坐标，过滤后 K 回滚。
- v70：连通域宽或高超过 ROI 50% 时不整组删除，近并列候选最多加 0.004 完整性加分。
- v73：修早退结构门死分支，hollow marker 只在 `sample_mode=hollow_markers` 且证据非空时判真，移除 `column_density` 单独否决。
- 2026-12-20/21：PDF `axis_instance_graph_v1` 切 panel，端点恢复，Hungarian 匹配，交叉共享簇，8 维连接打分器，v95 图框和端点修整。
- 当前 GPU：加载 Qwen-VL 前做 256 MiB 完整性门禁，失败安全降级，不污染 CUDA context。

### 8.6 缓存与验证

- 缓存 key 绑定图片 SHA、K、checkpoint、提取配置、`SEMANTIC_VERSION`、`CALIBRATION_VERSION` 和源码指纹，不能只按文件名缓存。
- 命中缓存后仍用当前代码重算语义绑定、峰分析、契约和 overlay。
- verifier 检查数字是否能在工具输出中找到、单位是否正确、坐标空间是 pixel 还是 calibrated，防止 LLM 改数。
- 标签绑定用图例 key、曲线颜色和位置联合判断，不按文件名单点特判。

---

## 9. MatCurvs 五分钟讲法

1. **问题**：官方只公开代码，没有完整 checkpoint 和 raw40k。Lite 自动 K 很弱，100 图 project test exact K 21%、MAE 1.73。图例 key 会污染轨迹，同色、堆叠、交叉曲线难分，坐标轴经常只有 x 轴。
2. **官方基线**：Axis、Legend、Subfigure 都是 YOLO11x，Ultralytics 检测损失 7.5 CIoU + 0.5 BCE_cls + 1.5 DFL。Foreground 是 Mask2Former-style MiT-B3，hidden 256，12 queries，3 decoder layers，只监督 union mask 的加权 soft binary IoU，real_weight=3.0，synthetic_weight=1.0。12 个 query 两两 IoU 约 0.9984，不是独立曲线。计数用 Gemini API，分离用 LAB-XY KMeans v4。
3. **数据**：L0 是 137 万 subfigure、55,763 篇论文、657,428 张 line chart 的元数据。L1 是 204 panel、455 条人工曲线、25,012 点，114 calibration 进 train 和 val，90 hold 只评测。L2 是 3,817 panel、8,026 条曲线的摘要元数据，不直接混训。合成数据来自 L1 polyline 重渲染，只进训练，要过审计和防泄漏。
4. **模型**：foreground 冻结 ImageNet MiT-B3 encoder，训练 FPN、decoder、query、mask head。默认每 head 0.5 BCE + 0.3 Dice + 0.2 SoftIoU，总损失 1.0 aux + 0.2 query + 0.05 objectness，保留 official_iou 对照。Qwen2.5-VL 和 Qwen3-VL 只做计数和分类。连接打分器是 8 维 LogisticRegression，GroupKFold accuracy 0.894066，ROC-AUC 0.917943。所有模型都有 fallback，模型缺失或非法时回退确定性规则并标记。
5. **链路**：图型检测 → Axis / Legend / OCR → K → 缓存 → lite → Plottracer → foreground → lite → OpenCV → 实例分离和融合 → 端点恢复和追踪 → 图例和坐标绑定 → 峰分析 → 8 类 analyzer → artifact / trace / review。
6. **收益**：v41 到 v93，panel LR0.5 53.11% → 70.00%，mean IoU 0.4619 → 0.562402。v95 相对 v94，native LR0.5 +1.20pp、LR0.6 +0.93pp、mean IoU +0.0039。P0/P1/P2 在 Hold90 上与 v95 持平，没有回归。
7. **边界**：不是官方 checkpoint 复现，不能和官方 45.8% 直接比。v95 不是 auto-K，且不是所有指标都超过 v93。Test100 v97 95/100 K，94/100 family，98/100 real_x，100/100 verification，但没有像素轨迹 GT，不报 LR 和 IoU。当前 GPU 不能宣称完整 VLM 成功。负结果也保留，例如 Hungarian query 微调、centerline、embedding、v82 峰值连续性。

---

## 10. Q&A 速查

**问：LR0.5、LR0.6、LR0.7 是什么？**
答：Line Recall。GT 和预测曲线一对一匹配后，IoU 达到阈值就算命中，命中 GT 数除以 GT 总数。0.5、0.6、0.7 是三个不同严格度，不是学习率。

**问：v93 和 v95 怎么讲？**
答：v93 是最新明确 auto-K 结果，55/90 = 61.11%，MAE 0.60，oracle-K panel LR0.5/0.6/0.7 = 70.00% / 49.43% / 25.85%，mean IoU 0.562402。v95 是 `--no-auto-k` 的 oracle-K，strict cold cache，native panel LR0.5/0.6/0.7 = 69.72% / 49.57% / 24.52%，range = 58.59% / 35.44% / 9.26%。v95 不是 auto-K，也不是所有指标都超过 v93。

**问：Test100 v97 能报 LR 或 IoU 吗？**
答：不能。Test100 没有像素轨迹 GT，`pixel_ground_truth=false`，只能报 valid、errors、curve_count_match、family_match、real_x_ready、verification 和 source 分布。

**问：为什么说 96% 不是端到端准确率？**
答：96% 是 Qwen2.5-VL 在历史 100 图计数测试上的 exact K，不是完整曲线提取的 LR 或保真度。当前 Hold90 v93 端到端自动 K 是 61.11%。

**问：为什么 v95 的 panel LR0.5 比 v93 低？**
答：v95 是 oracle-K 且改了图框和端点修整，v93 是 auto-K 条件下的另一版结果，两者的 K 策略和运行条件不同，不能把分数简单当同一实验的变化。v95 相对 v94 是同条件净提升，v93 的 panel LR0.5 和 LR0.7 更高。

**问：官方 MatCurvs 损失是什么？**
答：Axis、Legend、Subfigure 三个 YOLO11x 用 Ultralytics 标准检测损失，核心是 7.5 CIoU + 0.5 BCE 分类 + 1.5 DFL。官方 foreground 是 Mask2Former-style MiT-B3，只监督 union mask 的加权 soft binary IoU，没有 BCE、Dice、Hungarian 匹配或 query identity 监督。官方曲线分离是 LAB-XY KMeans v4，没有训练权重。

**问：项目 foreground 怎么训？**
答：冻结 ImageNet MiT-B3 encoder，训练 FPN、decoder、query、mask head。输入 640，batch 2，real repeat 8，lr 5e-5，AdamW，wd 0.05，warmup 加 cosine。默认每 head 0.5 BCE + 0.3 Dice + 0.2 SoftIoU，总损失 1.0 aux + 0.2 query + 0.05 objectness，保留 official_iou 模式做对照。权重在 `training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt`。

**问：合成数据是不是造假？**
答：合成数据只进训练，增加风格、遮挡、线型和背景多样性，真实 L1 是 appearance anchor。评测 hold90 全是人工 GT，合成数据不泄漏到 hold 或 test。审计 500 张 exact mask 和 ink support 98.1%。早期 RNG collision 已用 `sha256(sample:index:seed)` 修复。

**问：为什么 Lite 自动 K 弱还要保留它？**
答：它是低成本快路径和候选来源。主链路使用多引擎融合、结构门、坐标和图例绑定，Lite 不单独决定最终结果。没有模型时链路仍能降级出可用结果并显式标记。

**问：MCP 为什么是 7 个而不是 1 个？**
答：按职责和能力边界拆分：计算、文档、曲线、文献、属性、结构、ELN。每个 Server 独立端口、超时和权限边界，方便单独测试、灰度、隔离重模型。

**问：写工具为什么不能自动重试？**
答：网络超时可能只是响应丢了，服务端可能已经执行。没有幂等键时重放会重复写入。所以写工具只执行一次，返回明确状态，必要时查询确认。

**问：SSE 和 WebSocket 怎么选？**
答：进度是服务端单向推送，SSE 足够，走普通 HTTP，支持断点续传和代理友好。双向交互才需要 WebSocket。

**问：SQLite 能做队列吗？**
答：单机场景可以，配合 BEGIN IMMEDIATE、状态机、retry_at、stale lease 和心跳。它不适合多机高并发，所以 PostgreSQL 和 Redis 是迁移骨架，不能说已经上线。

**问：当前 GPU 是什么状态？**
答：冷重启后空载 256 MiB H2D/D2H 回环 5/5 通过，但加载文本模型加 GPU MCP、占用约 12832 MiB 后立即失败，171 个字节从 `0x00` 变成 `0x55`；停止全部 GPU 服务后，单进程 16 GiB 测试在第 1 轮约 11.68 GiB 偏移处出现 `0x00 → 0x04`。这说明重启不能修复高段显存故障，也排除了多进程竞争。当前节点已停止待迁移，VLM 在加载前安全降级为 `gpu_memory_integrity_failed`。`/ready` 的 `vision_model=true` 只表示文件存在，不代表 GPU 健康。

**问：测试到底多少？**
答：最新明确全量回归是仓库根目录 755 passed、5 warnings、21 subtests passed；`agent/tests` 是 624 passed、4 warnings。548、563、533、708、727、738 都是更早快照，演示时以现场命令输出为准。

---

## 11. 故障排查表

| 现象 | 先看什么 | 处理 |
| --- | --- | --- |
| `/ready` 不是 7/7 | `/ready` 明细、`check_mcp_stack.py` | 重启对应 MCP，检查端口和 token |
| Worker 不在线 | `/ready`、`/metrics`、日志 | `local_stack.sh restart`，检查磁盘和显存 |
| GPU 完整性失败 | `check_gpu_memory_integrity.py --json`、trace | 不要硬开 VLM，展示 `gpu_memory_integrity_failed` 和确定性降级 |
| 图片任务超时 | trace 的 attempt、耗时和 service queue | 确认走 vision 队列，检查主机负载和共享服务 slot |
| PDF 无结果 | trace 的 Figure 和 panel gate | 正常边界，展示 `needs_selection` 或 `no_matching_figure` |
| 曲线条数不对 | `curve_count_match`、K 证据 | 区分 auto-K 和 oracle-K，说明当前自动 K 61.11% 的限制 |
| 写工具超时 | job 状态和幂等键 | 不要自动重放，先查询确认是否已执行 |
| 页面进度没更新 | SSE 连接、`after_event_id` | 检查代理缓冲和事件 ID，刷新后续传 |
| 测试数与文档不同 | 当前命令输出 | README 和旧版文档快照可能滞后，以现场 pytest 输出为准 |

---

## 12. 一页速查卡

~~~text
系统：7 个 MCP / 41 个工具 / 4 个 Worker / FastAPI 8090 local / 8091 auth / SSE
原则：确定性优先，LLM 规划和解释，工具计算，verifier 校验，trace 可追溯
长任务：FastAPI → SQLite job → Worker → MCP → artifact / trace / review → SSE

当前最新明确全量回归：仓库根目录 755 passed、5 warnings、21 subtests passed；agent/tests 624 passed

Hold90 v93（最新明确 auto-K）：
条件：L1 hold90、203 GT、严格冷缓存、完整坐标链路
auto-K exact 55/90 = 61.11%，MAE 0.60
oracle-K 90/90，panel LR 70.00% / 49.43% / 25.85%
curve LR 71.43% / 52.71% / 30.54%
mean IoU 0.562402

Hold90 v95（oracle-K only，strict cold）：
native panel LR 69.72% / 49.57% / 24.52%
native curve LR 71.92% / 52.22% / 29.06%
range panel LR 58.59% / 35.44% / 9.26%
mean IoU native 0.562073 / range 0.507459

P0/P1/P2 最终：与 v95 持平，无净回归，90/90 valid，0 errors
Test100 v97：100/100 valid，0 errors，ok=66，degraded=34，
curve_count_match=95/100，family=94/100，real_x_ready=98/100，
verification=100/100，无 LR 和 IoU

GPU：当前 3090 完整性失败，VLM 安全降级为 gpu_memory_integrity_failed
边界：不是官方 checkpoint 复现，v95 不是 auto-K，Test100 没有 LR/IoU，
96% 是历史计数测试，不是当前端到端准确率

代码入口：api.py → request_router.py → job_store.py → worker.py
→ agent_service.py → core.py → tool_registry.py → mcp_servers/
→ matcurvs_tool.py → matcurvs_patch/ → trace_store / artifacts / review_store

配套文档：
docs/interview/mat_ai_agent_architecture.html
docs/interview/08_AGENT_FOLDER_AND_CALL_CHAIN_CN.md
docs/interview/06_MATCURVS_OPTIMIZATION_CN.md
~~~

把这份手册和 `06_MATCURVS_OPTIMIZATION_CN.md`、`08_AGENT_FOLDER_AND_CALL_CHAIN_CN.md`、`mat_ai_agent_architecture.html` 一起使用，就能按同一口径讲清系统、MatCurvs、代码和演示。
