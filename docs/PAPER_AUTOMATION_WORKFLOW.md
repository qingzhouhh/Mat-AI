# 论文自动化处理工作流

更新日期：2026-12-16

## 1. 一句话定位

`process_paper` 是放在 Mat-AI 里的**论文级统一入口**。它把原来分散的 PDF 正文解析、
Figure 定位、panel 切分、曲线提取、坐标可靠性和配方草稿串成一次任务，输出一个轻量的
`paper.json` / `paper.md`，再打成一个 `paper_bundle.zip`。

它不是新的 OCR 或曲线模型。底层仍然复用现有确定性工具：

```text
PyMuPDF / Docling
-> caption + Figure 定位
-> panel 切分与图型分类
-> MatCurvs / Plottracer / Axis OCR
-> 坐标空间与可靠性判定
-> 配方规则抽取与 ELN preview
```

新增的是**编排、统一数据对象、产物边界和可追溯性**。

## 2. 支持的输入模式

| 模式 | 用途 | 是否提取曲线 | 是否抽配方 |
| --- | --- | --- | --- |
| `summary` | 标题、摘要、要点、章节、Figure 目录 | 否 | 否 |
| `figures` | 定位全部候选曲线图并提取曲线 | 是 | 否 |
| `figure` | 只处理指定 Figure 或页码 | 是 | 否 |
| `recipe` | 从 Methods/实验文本抽配方与工艺草稿 | 否 | 是 |
| `full` | 摘要 + 图表曲线 + 配方草稿 | 是 | 是 |
| `auto` | 指定 Figure/页时等价 `figure`，否则 `full` | 按判断 | 按判断 |

对话入口会先做确定性意图路由，不把“要不要抽整篇曲线”交给小模型猜：

```text
概述这篇 PDF，并提取有价值的图表与曲线
-> process_paper(mode="full")

提取上传 PDF 中的 XRD 曲线、峰位和可靠性
-> process_paper(mode="figures", requested_family="XRD")

提取 Figure 3 的峰值曲线
-> process_paper(mode="figure", figure_label="3", material_task="peaks")

提取这篇 PDF 的配方和工艺参数
-> process_paper(mode="recipe")

第 4 页的作者是谁？
-> 不进入论文全量提取，继续走 PDF 页面问答
```

## 3. 输出目录与文件

默认目录：

```text
data/papers/<pdf_sha256前16位>/
```

异步 API/worker 调用时，目录位于当前任务的 `data/outputs/<user>/<task>/<job>/` 下。

核心文件：

```text
paper.json           # 统一论文对象，给 Agent / 下游程序读
paper.md             # 给人看的精简摘要，含 Figure 表
figure_catalog.json  # 所有带图注 Figure 的目录
review_queue.json    # 低置信度、坐标不完整和待复核项
paper_bundle.zip     # 一个下载包，含正文、图片、曲线、CSV/XLSX/JSON
```

`paper.json` 的主要字段：

```text
paper_id / status / mode / source
metadata     标题、作者、年份、DOI、关键词、页数
summary      abstract、key_points、section_outline、text_excerpt
document     文本密度、OCR 建议、章节
figures      已分析的 Figure、panel、曲线数、坐标空间、标定状态
figure_catalog  全部带图注 Figure 的轻量目录
recipe       配方和工艺草稿，始终 review_required=true
reliability  各阶段状态、可用范围、不可用范围、复核原因
review_items 逐项复核条目
artifacts    核心文件索引与 bundle 路径
```

为了界面简洁，PDF 批处理只注册三类顶层下载：

```text
paper_batch_bundle.zip
batch_summary.json
training_manifest.jsonl
```

单篇异步任务优先返回 `paper_bundle.zip`、`paper.json`、`paper.md`。聊天任务只把统一
ZIP 注册成下载 artifact，具体曲线 CSV/XLSX 在 ZIP 内。

## 4. 可靠性规则

论文级流程不会把“提取成功”说成“物理量准确”：

```text
real
-> 可做曲线形状、相对趋势和 x/y 物理量计算

x_real_y_pixel
-> 可做曲线形状、相对趋势和物理 x 峰位
-> 不能做绝对 y、容量、电流密度等物理量计算

pixel / normalized_manual / unknown
-> 只能看形状和相对趋势
```

其他固定边界：

- 摘要目前是**规则抽取式**（`extractive_rules_v1`），不是论文级 LLM 综述；
- 配方是草稿，`review_required=true`，不会自动写入 ELN；
- 扫描件文本密度过低时标记 `ocr_recommended=true`，不会假装已完成全文 OCR；
- Figure 找到但本题型未请求曲线时，目录状态是 `cataloged`，不是曲线失败；
- 没有匹配图型时保留 `requested_family`，不会把 GCD/Raman 曲线改名为 XRD。

## 5. 调用方式

### 5.1 Agent 对话

```bash
export PY=/root/autodl-tmp/local-llama/venv/bin/python

$PY scripts/demo_cli.py \
  --question "概述这篇 PDF，并提取有价值的图表与曲线" \
  --pdf data/papers/P06_Wang2017_STAM_Li-ion结构性能关系.pdf \
  --answer-mode deterministic
```

### 5.2 异步 REST

单篇：

```bash
curl -sS -X POST http://127.0.0.1:8090/v1/papers/process \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: local-user' \
  -d '{
    "pdf_path": "data/uploads/local-user/figure8_demo.pdf",
    "mode": "summary",
    "session_id": "paper-demo"
  }' | $PY -m json.tool
```

批量：

```bash
curl -sS -X POST http://127.0.0.1:8090/v1/papers/batch \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: local-user' \
  -d '{
    "message": "批量处理论文",
    "items": [
      {"attachment_path": "paper1.pdf", "display_name": "paper1.pdf"},
      {"attachment_path": "paper2.pdf", "display_name": "paper2.pdf"}
    ],
    "mode": "full",
    "session_id": "paper-batch"
  }' | $PY -m json.tool
```

两个接口都只负责创建 job，立即返回 `job_id`。进度通过 SSE 推送：

```bash
curl -N http://127.0.0.1:8090/v1/jobs/JOB_ID/events
```

### 5.3 直接调用 MCP 工具

```python
from mcp_servers.document_tool import process_paper

result = process_paper(
    "data/papers/example.pdf",
    output_dir="/tmp/paper_bundle",
    mode="full",
    max_figures=8,
    max_workers=2,
    panel_workers=2,
)
print(result["status"], result["bundle_file"])
```

## 6. 前端入口约定

Mat-AI Studio 的“批量文件”页会检查展开后的附件：

- **全部是 PDF**：调用 `/v1/papers/batch`，可选 `full / summary / figures / recipe / auto`；
- **图片、PDF 混合**：继续调用 `/v1/chat/batch`，走原有逐文件通用路由；
- 批量结束只弹出结果与下载窗口，展示每篇论文页数、Figure 数、曲线数和状态，不展开
  几十个 JSON/CSV 卡片。

聊天页上传单个 PDF 后，仍通过 `/v1/chat`，由 `agent/core.py` 的确定性路由调用
`process_paper` 或页面检索工具。

## 7. 代码位置

| 路径 | 职责 |
| --- | --- |
| `agent/paper_processor.py` | 论文统一工作流、摘要、目录、可靠性、Markdown 和 ZIP |
| `mcp_servers/document_tool.py` | MCP `process_paper` 工具适配 |
| `agent/core.py` | 对话 PDF 意图路由与 `process_paper` 证据回答 |
| `agent/api.py` | `/v1/papers/process`、`/v1/papers/batch` |
| `agent/worker.py` | `paper.process`、`paper.batch` 异步执行与结果压缩 |
| `agent/job_store.py` | 论文任务资源分类、超时、Max Try |
| `web/studio.html` | 批量 PDF 入口与精简交付窗口 |
| `agent/tests/test_paper_processor.py` | 模式、产物、可靠性、API、worker 回归 |

## 8. 本轮验证

真实 PDF 验证：

```text
P06_Wang2017_STAM_Li-ion结构性能关系.pdf
mode=summary
13 pages, 7 captioned figures, 3 line-chart figures
paper.json / paper.md / paper_bundle.zip 均已生成
```

自动化测试覆盖：缺失 PDF、摘要模式、图表模式、配方模式、确定性意图路由、论文证据回答、
API job 创建、批处理 `training_manifest.jsonl` 和 ZIP 精简规则。
