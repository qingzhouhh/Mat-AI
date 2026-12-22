# Mat-AI 材料 Agent 能力盘点与完善建议

更新日期：2026-12-15

## 1. 当前定位

当前系统不是“一个大模型聊天框”，而是一个以确定性材料工具为核心、以
LLM 负责意图理解和知识解释的材料 AI Agent：

```text
REST / CLI / Codex / Studio
-> FastAPI + SQLite durable jobs
-> CPU / GPU-Vision-Model workers
-> MaterialsAgent 路由与快速路径
-> Tool Registry (7 MCP servers / 41 tools)
-> MatCurvs / PDF / XRD / Raman / XPS / EIS / ELN / Literature / Structure
-> compact job result + content-addressed artifacts + trace
```

核心原则保持不变：

- 坐标、峰位、摩尔质量、晶胞参数、单位换算、留出集评测等数值由确定性工具产生；
- LLM 负责开放问答、意图不明确的任务、图谱知识解释和组合表达；
- 图谱结果保留 `status / source / coordinate_space / confidence / caveat / review_required`；
- 不可用或降级路径必须显式暴露，不把替代链路描述成官方 checkpoint 复现。

## 2. 已有能力

### 2.1 入口与运行层

| 能力 | 当前实现 |
| --- | --- |
| 对话入口 | `POST /v1/chat`，支持 auto / deterministic / knowledge 模式 |
| 批量入口 | `POST /v1/chat/batch`、Studio 批量文件页、ZIP 展开、批量摘要与训练 manifest |
| 单图/单工具 | `POST /v1/tools/run`、图谱分析页、XRD 模拟页、曲线计算页、Tool Lab |
| 长任务 | SQLite job 状态机、心跳、超时、取消、重试、stale lease 恢复 |
| 实时进度 | `/v1/jobs/{job_id}/events` SSE，阶段来自真实执行点而不是伪造百分比 |
| 持久化 | `data/jobs/agent_jobs.db`、`data/runtime/job-results`、`data/artifacts`、trace store |
| 前端 | `/studio`、`/chat`、Mat-AI 主题、结果卡片、artifact 下载与预览 |

### 2.2 工具与领域能力

当前 7 个 MCP Server、41 个工具，按领域分为：

1. **PDF 与多模态图表**
   - PDF 文本/图片提取、MinerU/Docling 可选解析、PDF 内 BM25 检索；
   - 图注定位、Figure/panel 切分、曲线计数、图表分类；
   - `process_pdf_chart_workflow` 与 `process_pdf_document_figures` 端到端批处理；
   - 明确请求图型时按图注/panel 过滤，无匹配返回 `needs_selection`，不把 DOS/GCD/EIS 误标成 XRD；
   - `extract_pdf_recipe` 从实验段落生成带页码证据的配方/工艺 draft 和 ELN preview；
   - CSV/XLSX/JSON、overlay、panel 原图、review queue 和 ZIP 打包。
2. **MatCurvs 曲线提取**
   - Plottracer、Axis YOLO、Legend YOLO、PaddleOCR/RapidOCR、实例路由与前景分割；
   - `x_real_y_pixel` / `real` / `normalized_manual` 等坐标空间显式标记；
   - 轨迹缓存、标定缓存、语义缓存按图像 SHA 和配置指纹隔离；
   - hold-90 评测脚本和 Agent 侧 hold-90 闭环脚本。
3. **材料结构与物性**
   - 化学式解析、摩尔质量、元素/质量分数、电荷校验、单位校验；
   - 本地 CIF 物相库 + pymatgen XRD 峰位计算；Materials Project 作为
     `materials-property:8107` 的内部底层 Provider，提供档案/筛选和确定性对比，
     不单独开放 8110；
   - 简单晶体构建、性质模型预测（未训练时明确返回 `not_trained`）。
4. **谱图与实验数据分析**
   - XRD、Raman、XPS、EIS、GCD、Cycling 等图型识别与专用后处理；
   - `analyze_curve_file` 支持峰位、FWHM、Raman D/G、y-at-x、EIS 截距等确定性计算；
   - 显微图按 OpenCV 做轮廓/颗粒统计，未标定尺度时不冒充 μm 结果。
5. **文献、实验记录与 QA**
   - 本地文献默认 BM25；配置可用时启用 Qwen3-Embedding + RRF + BGE reranker，并在结果中报告实际路径与降级原因；
   - `search_online_literature` 显式接入 OpenAlex / Crossref / arXiv / Europe PMC；
   - ELN 实验记录、查询与人工审批；
   - L2 QA 可转换为可执行 question spec；L2 数据已完成泄漏隔离审计。

## 3. 本轮 worker / artifact 去重优化

### 3.1 已修改

1. **先压缩，后 JSON 归一化**
   - `agent/worker.py` 中工具结果与 Agent 结果先删除重复的
     `pixel_points / real_points / x_real_y_pixel_points / points`，
     再做 `_json_safe`；
   - 不再先把上百 KB 点集完整编码/解码一遍再丢弃。
2. **压缩曲线对象只删点集，不白名单丢字段**
   - 保留 `panel / label / series / confidence / stats / csv_file / excel_file`
     等全部语义字段；
   - 同时支持 `curves`、`panels`、`extraction.panels`、`figures.panels` 四种嵌套结构。
3. **job result 只保存 artifact 轻量引用**
   - `agent/worker.py` 返回 `artifact_id / artifact_type / producer / status /
     sha256 / metadata.filename` 等交付字段；
   - `path / source / task / 完整 metadata` 仍完整保存在 `data/artifacts`，
     可通过 `GET /v1/artifacts/{artifact_id}` 获取。
4. **消除成功任务结束后的二次大 JSON 解码**
   - `agent/job_store.py` 的 `update_job(..., include_result=False)` 可以只返回
     状态元数据；
   - worker 完成写库后不再 SELECT `result_json` 并重新 `json.loads`。
5. **artifact 计数不再截断于 500**
   - `LocalArtifactStore.count()` 无过滤时只统计文件，不解析每个 JSON；
   - `/metrics` 与用户 artifact 配额使用精确计数，修复原先
     `list(limit=500)` 导致计数和配额上限失真的问题。

### 3.2 本地验证结果

```text
全量 pytest（代理工作区 + matcurvs_repo）：306 passed, 21 subtests passed
真实 EIS 双曲线 /v1/tools/run：
  曲线点数不进入 job result
  artifact 返回轻量引用
  完整 metadata 与 CSV 下载仍正常
  任务结果约 12.9 KB / 6 个 artifact
历史 40-artifact 任务重放压缩：
  59,567 -> 31,511 bytes (-47.1%)
大结果序列化微基准：
  旧顺序 4.575 ms -> 新顺序 0.556 ms
/metrics artifact 计数：
  修复前上限 500 -> 修复后精确 1,147
```

## 4. 仍然存在的关键缺口

> 2026-12-15 更新：P0 的图例绑定、图型冲突、批次恢复、复核队列，P1 的专业
> 计算契约、SEM 比例尺、CIF 审核物相库、PDF 配方/ELN draft，以及 P2 的在线
> 开源文献与 PostgreSQL 存储契约均已落地。当前精确状态见
> [P0_P1_P2_ROADMAP_20261215.md](P0_P1_P2_ROADMAP_20261215.md)。下面保留原始
> 审计清单，方便面试时说明“为什么这样排优先级”；未完成的生产运行时迁移仍在
> 其中。

### P0：优先修正确性与运行稳定性

1. **速度优化后的正式冷测回归**
   - 每次修改缓存、OCR、Plottracer 或后处理后，应在空 `MATCURVS_CACHE_ROOT`
     下重跑 hold-90，并记录 panel-mean LR0.5、curve-weighted LR0.5 和 Exact K。
2. **图例/样品名绑定**
   - 目前 EIS/XRD 等图仍可能返回 `curve_1 / curve_2` 或 `1 / 2`；
     需要把颜色、图例位置、曲线中位高度和单位注释合并成统一绑定置信度。
3. **未知图型与显微图二次判别**
   - 现有规则能处理明确 SEM 冲突，但低置信度未知图仍可能误入曲线工具；
   - 建议增加轻量第二视觉分类器，并把“图型冲突”作为独立评测集。
4. **独立 worker 的显存准入**
   - 目前 GPU worker 同时消费 `gpu / vision / model`；
     真正拆成独立 worker 前，需要显存准入和模型驻留策略，避免 Qwen、VLM、
     Axis/Legend 同时抢显存后互相降级。
5. **批量任务的可恢复性**
   - 当前一个 batch 是一个大 job；建议支持 item 级重试、跳过和断点续跑，
     并把每个文件的 status 写回 batch manifest。

### P1：最有价值的材料领域功能

1. **谱图专业拟合**
   - XPS：基线扣除、Shirley/Tougaard、双峰面积比、价态约束；
   - EIS：等效电路模型与拟合误差，而不是只做 Nyquist 曲线截距；
   - GCD：比容量、库仑效率、能量/功率密度和倍率性能；
   - Raman/FTIR：峰位区间与常见振动模式提示，明确区分“检索建议”和“已确认归属”。
2. **SEM/TEM 专用分析器**
   - 比例尺检测与像素/μm 换算、颗粒/纤维分割、粒径分布、取向统计；
   - 没有比例尺时只给像素域结果，禁止输出物理尺寸。
3. **本地物相库管理与外部数据库连接**
   - 允许上传/审核 CIF，记录来源和 SHA；
   - Materials Project/OQMD/ICSD 作为显式可选数据源，保留缓存、许可证和引用约束。
4. **结构化实验与配方抽取**
   - 从 PDF/ELN 抽取材料、前驱体、配比、温度、时间、气氛、表征方法；
   - 抽取结果先进入待审核记录，不直接覆盖 ELN。
5. **人工复核闭环**
   - 把 `review_queue.json` 接到 API/UI；
   - 支持接受、拒绝、修正曲线数、修正图例绑定和修正坐标轴，并把人工修正
     作为带来源的版本化训练数据。

### P2：平台化与可运维能力

1. **知识新鲜度**
   - 当前检索仅覆盖本地静态文献；需要显式提示“非最新在线检索”，
     后续再接带引用和日期过滤的外部检索。
2. **存储与队列演进**
   - PostgreSQL / 分布式队列 / MinIO 或 S3 / 备份与保留策略；
   - artifact 当前会保留多副本元数据与原文件，需要按项目配置保留期限。
3. **认证与配额**
   - OIDC/RBAC、每用户并发/存储/工具配额、审计日志和反向代理 TLS。
4. **可观测性**
   - 按工具统计 p50/p95、缓存命中率、降级率、人工复核率和 artifact 体积；
   - 把 `/metrics` 扩展为 Prometheus 可采集格式。

## 5. 建议的下一步顺序

```text
1. 完成本轮 hold-90 严格冷测，并把指标写回评测记录
2. 把 SQLite job/ELN/review 抽象成 repository，切 PostgreSQL + 对象存储
3. XPS 基线/双峰拟合与 EIS 频率轴/等效电路拟合（接真实频域数据）
4. 扫描版 PDF OCR、表格抽取与配方字段扩展（填充率、升温速率、球料比等）
5. OIDC/RBAC、Prometheus exporter 和多 worker 显存准入
6. 用人工复核数据回流训练/微调，而不是先盲目上专有模型
```

## 6. 面试表述建议

可以这样概括当前项目：

> 我们做了一个面向材料论文和图谱数据的多模态 Agent。底层不是让大模型直接猜，
> 而是把曲线提取、坐标标定、XRD 计算、化学式校验、ELN 和文献检索做成可审计的
> MCP 工具；Agent 负责路由、组合工具、流式反馈和解释结果。长任务通过 SQLite
> job、worker、heartbeat、重试和 SSE 解耦；结果用内容寻址 artifact 保存，
> degraded / confidence / caveat 全程保留。当前重点解决的是图谱准确率、图例绑定、
> 专业图型计算和人机复核闭环，而不是把聊天框做得更像通用聊天机器人。
