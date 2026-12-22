# MatCurvs + Materials Agent 项目报告

> Historical project report. Current capability status and the P0/P1/P2
> implementation record are in [CURRENT_DOCUMENTATION_INDEX.md](CURRENT_DOCUMENTATION_INDEX.md)
> and [P0_P1_P2_ROADMAP_20261215.md](P0_P1_P2_ROADMAP_20261215.md).

## 1. 项目目标

项目分两阶段：

1. 复现 MatCurvs/MatDeplot 的曲线数据抽取流程和评测协议，定位轴检测、
   曲线计数、前景分割、曲线分离和坐标标定中的实际失败点。
2. 将曲线抽取、材料计算和文献检索封装为可审计的本地 Agent，为论文图表
   提供可计算、可追溯的数值证据。

项目不是用通用 VLM 做一个一次性演示，也不是用一个轻量 CV 模型永久替代
MatCurvs。

## 2. 上游基线与本地区分

### 官方 MatCurvs

- Repository: `https://github.com/yinliang420/matcurvs`
- Local checkout: `/root/for_SICCAS/Mat-AI/matcurvs`
- Inspected commit: `ee46694`
- Official runtime scripts:
  - `run_chart.py`
  - `run_document.py`
  - `predict_qwen25_counts.py`
  - `judge_extraction.py`

官方代码在没有 checkpoint 的情况下保持不变，作为可比基线。

### 项目新增

- `material-agent`: 外部上传的独立 Agent/MCP 项目。
- `matcurvs_patch`: 项目专用轻量引擎和后处理。
- Qwen3-VL count cache。
- MCP 适配、配置、运行环境和评测脚本。
- 实验记录和不可复现边界说明。

## 3. 数据选择

| 数据 | 用途 | 选择原因 |
| --- | --- | --- |
| L0，56 个 JSON | 文献规模发现、子图路由 | 数据量大，但不适合作为像素级监督 GT |
| L1，204 图 + 204 点级标注 | 前景训练、像素评测 | 每曲线有人工像素 polyline、真实坐标和轴校准 |
| L1 leakage-clean hold，90 图 | 最终评测 | 与 L0/L2 训练文章 hash-disjoint，避免泄漏 |
| L1 calibration，114 图 | 训练和验证 | 不接触 90 图 hold |
| L2，3817 图 + reasoning | 外部测试、伪标签、数值推理 | 规模大，但 metadata 只有曲线摘要，没有完整点序列 |
| project test，100 图 | 泛化测试 | 含 205 条曲线 GT 摘要和 385 个确定性 QA |

关键原则：

- 90-panel hold 不参与训练、超参数选择或伪标签生成。
- L1 完整点序列用于有监督训练。
- L2 主要用于 weak supervision、伪标签和下游数值任务。
- test 标签只有摘要，不足以做像素级训练，只适合曲线数量和下游 QA 评测。

## 4. 模型和工具选择

| 模型/工具 | 角色 | 选择理由 | 限制 |
| --- | --- | --- | --- |
| Qwen3-14B GGUF | Agent 规划 | 本地可用、工具调用稳定、显存可控 | 只处理文本 |
| Qwen2.5-VL-7B | 官方本地计数基线 | 与官方 `predict_qwen25_counts.py` 兼容 | 大模型，计数样例曾多报 |
| Qwen3-VL-4B | 曲线计数、视觉交叉检查 | 100 图计数正确率 94% | 不负责像素轨迹 |
| MatCurvs axis/legend YOLO | 轴、图例检测 | 官方权重，哈希已验证 | 前景/子图权重缺失 |
| Plottracer | 像素曲线数字化 | 多色、回环、PDF/SVG、可复现强 | 依赖颜色；无 y 数值刻度时需参考点 |
| matcurvs_lite | 无权重 fallback | CPU、快速、不依赖网络 | LAB-XY 聚类和过滤能力有限 |
| SAM2 | 计划中的精修器 | 点/框提示适合处理交叉和同色 | 不适合直接全图自动提取 |
| ChartParser | 计划中的图表专用对照 | 公开曲线/关键点/元素检测模型 | 代码较旧，需要环境适配 |
| pymatgen/ASE | 确定性材料计算 | 可审计、非 LLM 编造 | 不直接抽取图像 |

## 5. Agent 架构

```text
Qwen3-14B llama-server
        |
MaterialsAgent JSON ReAct loop
        |
        +-- literature MCP: BM25 retrieval
        +-- property MCP: local material property model
        +-- structure MCP: composition and molar mass
        +-- materials-calc MCP: pymatgen/ASE/XRD/OpenCV
        +-- matcurvs MCP: extraction + explicit degradation
        +-- document MCP: page retrieval + caption/panel + curves
        |
grounded answer with source, confidence, caveat
```

工具结果统一保留：

- status: ok/degraded/error;
- source;
- params;
- caveat;
- attempts;
- confidence;
- calibration status。

## 6. 已完成修改及原因

| 修改 | 原因 | 收益 |
| --- | --- | --- |
| `postprocess.py` 支持 `pixel_points/real_points` | 原版不兼容官方 extraction schema | 防止官方曲线被误判为空并删除 |
| merge 同步保留 real points | 避免只保留像素轨迹而丢失真实坐标 | 保持官方输出语义 |
| 默认关闭单调性过滤 | EIS/CV 合法曲线可能回环 | 防止把真实曲线当碎片 |
| 官方基线默认关闭 postprocess | 后处理会改变所评数据 | 保证 baseline 可比 |
| MCP 入口修复为 stdio | 原 `python -m` 只打印用法 | 五类 server 都能被 Codex 发现 |
| MatCurvs 子进程自动加入 `src/` PYTHONPATH | 原调用无法 import `matdeplot` | 直接路径能正确进入正式 pipeline |
| Qwen3 计数缓存接入 lite fallback | 轻量自动 K 只有 21% | 最终输出计数提升到 76% |
| 新增 L1 像素评测器 | 需要一个固定、可重复的 LR 指标 | 建立从官方协议出发的替代基线 |
| 新增 Plottracer 评测器 | 与轻量 CV 做独立对照 | 成功子集达到 LR0.5 46.3% |
| 修复 Plottracer 轴标题列解析 | CSV 列名不是固定的 `x/y` | 成功轨迹不再被误报为零曲线 |
| MCP 输出保留完整坐标点 | 原实现只回传统计摘要 | 可直接进入峰值、峰比、Scherrer、EIS 计算 |
| 新增 PDF 页码/图注/面板工作流 | 打通论文到可计算数据 | 页码、图注、panel、来源和降级状态全保留 |
| 新增材料曲线计算工具 | 避免 LLM 自行“看曲线编数值” | 峰位、峰比、晶粒尺寸等由确定性代码计算 |
| 新增人工复核队列 | 像素坐标或降级结果不能静默进入结论 | 低置信/K无标定的输出显式阻塞 |
| 新增自适应图/KMeans 曲线分离 | KMeans 会把同色多曲线混在一起 | LR0.5 混合结果从 38.6% 提升到 39.8% |
| axis YOLO 接管复合图 panel 路由 | 官方子图权重缺失，空白切分不稳 | Figure 8 检出 3/3 面板 |

## 7. 已验证收益

### 曲线计数

100 张 project test：

| 方法 | exact count | MAE |
| --- | ---: | ---: |
| lite auto K | 21.0% | 1.73 |
| Qwen3-VL | 94.0% | 0.14 |
| Qwen3 K + lite separation | 76.0% | 0.33 |

结论：计数模型不是瓶颈后，瓶颈转移到了聚类和 component filtering。

### L1 leakage-clean hold

90 图，5px raster，Hungarian IoU：

| 方法 | 覆盖 | 总体 LR0.5 | LR0.6 | LR0.7 | Mean matched IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| lite oracle K | 90/90 | 16.6% | 8.6% | 3.1% | 0.253 |
| Plottracer | 59/90 | 30.4% | - | - | 0.441 |
| Plottracer-first + lite fallback | 90/90 | 37.4% | 23.7% | 7.3% | 0.377 |
| 自训练前景，独立使用 | 90/90 | 26.7% | 18.7% | 5.6% | 0.307 |
| Plottracer-first + 自训练前景 + KMeans fallback | 90/90 | 38.6% | 25.8% | 9.9% | - |
| Plottracer-first + 自训练前景 + 自适应轨迹 fallback | 90/90 | **39.8%** | **26.3%** | 9.2% | - |
| 再加 plot-area 归一化 Plottracer rescue | 90/90 | **41.2%** | **26.7%** | **9.9%** | - |
| Axis YOLO rescue + raster index correction | 90/90 | **48.17%** | **31.78%** | **15.41%** | **0.4367** |

Plottracer 有效子集 LR0.5 为 46.3%，但 29 个 L1 annotation 没有
`axis_detection`，另有 2 个图被识别为 grid-like。因此不能把 46.3% 直接与
论文 45.8% 比较。

### 当前结论

无训练情况下，最有效的组合是：

```text
Qwen3-VL count
-> Plottracer extraction when axis geometry is available
-> matcurvs_lite fallback
```

它把 L1 总体 LR0.5 从 16.6% 提升到 37.4%。
将 Plottracer 失败样本的 lite 回退替换为 L1 自训练前景模型后，LR0.5
进一步达到 38.6%。单独使用自训练模型只有 26.7%，说明模型自身的实例
分割仍不够强，当前收益来自“强路径优先 + 针对性回退”。

新增的无训练自适应轨迹器把整体 LR0.5 提升到 39.8%：当 K≥3 且
连通分量能恢复至少 `ceil(0.75K)` 条实例时，直接追踪图结构路径；否则保留
KMeans。90 张 hold 中 21 张走图轨迹、69 张走 KMeans。

进一步增加 plot-area 三点归一化 fallback 后，原先因缺少 axis geometry
被 Plottracer 跳过的 29 张图中有 25 张恢复并保持正确曲线数；整体 LR0.5
达到 41.2%。这些恢复图只返回 normalized pixel 坐标，并强制进入复核队列。

最终将 rescue 替换为 released Axis YOLO，并修正 Plottracer raster 的
bottom-left → top-left 像素索引后，panel-mean LR0.5 达到 **48.17%**，
curve-weighted 达到 **53.69%**。坐标修正参数在 validation 上选择、在独立
hold 上验收；physical/real coordinates 不做平移。

## 8. 官方 checkpoint 缺失边界

缺失：

- `mask2foremer_q12_d3_h256_best.pt`
- `subfigure_yolo11x_best.pt`

因此：

- 不能宣称复现官方 45.8%;
- 不能计算官方 checkpoint 的前景 IoU;
- 官方方法复现与替代模型优化必须分开报告；
- 所有 lite/Plottracer/自训练结果必须标记为 alternative。

## 9. 已完成的 PDF Agent 闭环

```text
PDF
-> PyMuPDF 页码文本/嵌入图
-> BM25 页码检索
-> 图注与图片/矢量区域绑定
-> 复合图面板切分
-> OpenCV 线图路由
-> 本地 Qwen-VL K
-> Plottracer-first
-> matcurvs_lite 回退
-> 像素/真实坐标曲线
-> 确定性材料计算
-> 复核队列
```

MCP 暴露：

- `extract_pdf_document`
- `search_pdf_document`
- `find_pdf_figures`
- `extract_pdf_figure_curves`
- `process_pdf_chart_workflow`
- `count_chart_curves`
- `analyze_curve_file`

真实样例已经定位到论文第 6 页 Figure 6，正确绑定 Co3O4/CoO XRD 图注，
切出一个线图面板并提取两条曲线。由于该内嵌图没有可读数值刻度，Plottracer 自动轴
失败，系统明确回退到 lite，并只返回 pixel peaks，同时写
`review_queue.json`。这个“允许降级但不允许伪造物理量”的行为是 Agent 的
关键验收点。

同页 Figure 8 的充放电面板具有完整数值轴。官方 axis YOLO 找到轴框，
RapidOCR/PP-OCR ONNX 读出 0–1000 mAh g-1 和 2.0–5.0 V，官方标定函数
进行线性拟合后把曲线标成 `coordinate_space=real`。该面板可直接进入峰值、
面积或后续 EIS/GCD 描述符计算。

Figure 8 三个面板最终都导出真实坐标。Plottracer 在面板 (a)/(c) 各恢复
8/10 条曲线，适配器自动降 K 重试并保留这 8 条，而不是因为少两条丢弃全部
结果；两个面板因此进入复核队列。每个面板都有 JSON、CSV 和 XLSX，
材料计算得到示例容量范围和电压范围，证据链完整。

自动 Qwen-VL 计数在高度重叠的“1–10 cycles”面板上只数到 6 条，说明计数
模型 94% 的总体结果不能替代逐图可靠性判断。Agent 现在把所有自动 K 结果
标为 `automatic_curve_count_unconfirmed` 并强制进入复核队列；即使曲线已
有真实坐标，也不会把“条数完整”当成已确认事实。

## 10. 下一阶段

1. 保留已完成 RapidOCR/PP-OCR ONNX 标定，并补充可选 PaddleOCR 第二后端。
2. 对 29 个缺少 axis geometry 的 L1 图使用自动轴检测或 OCR。
3. 完成 114 张 L1 calibration 上的前景模型训练和 90 张 hold 评测。
4. 根据 90 张 hold 结果决定是否训练全量 114 图版本。
5. 测试 SAM2 的点/框提示精修。
6. 测试 ChartParser 作为专用曲线分割对照。
7. 有权限时补齐 MinerU 与官方 subfigure checkpoint，跑官方高保真 PDF 链路。

Hungarian query-instance 微调已做 3 轮早停实验：query 两两 IoU 从 0.998
降到 0.967，但 hold 实例 LR0.5 仅从 12.2% 到 13.3%，暂不接入生产路径。
下一轮应同时加入 centerline/embedding 约束和更多实例级真实样本，而不是
只增加 Hungarian 训练时长。

Centerline 也已按“有序 polyline 直接生成 heatmap”的方案做了 E2：
冻结基础模型只训 head 时验证中心线 F1 最高 3.98%；低学习率联合微调
decoder 后只有 4.89%。没有达到门禁，因此未评测 hold、未接入运行时。
这说明 centerline 方向本身合理，但当前 94 张数据和冻结特征不足，不能把
“增加一个 head”直接当成性能提升。

L2 伪标签链路已完成像素级归一化门禁：首批 32 张得到 22 A、10 B、0 C，
按论文 hash 划分。将训练侧 20 个 A 级样本加入 Centerline 后，验证 F1 反而
从 4.89% 降到 3.82%，因此 E2c 也未接入。结论是 20 个额外实例样本远远
不够，后续必须先扩到更大规模 A 级集合，再继续 embedding/联合训练。

### 合成数据复盘与 embedding 原型

后期对合成 foreground 数据做了逐线审计，发现旧数据存在三个语义问题：

- 真实训练/推理使用 axes plot crop，旧合成数据却使用整张 figure；
- 旧标注把 marker-only 和虚线曲线连成连续实线，产生大量不可见前景标签；
- 部分 marker-only 曲线可能同时没有线型和 marker。

修复版生成器现在输出 axes crop、逐曲线 render metadata 和精确 style mask。
500 张修复图审计中，精确 mask 与图像 ink 对齐率为 98.1%，前景占比
0.0415，接近真实 L1 的 0.0463。

相同 1,000 张 synthetic、相同 seed 和 real repeat 的 A/B 中，旧集合与修复
集合验证 LR0.5 都是 32.17%；修复集合 hold standalone 为 25.13%，旧集合
为 24.67%，但仍低于生产 checkpoint 的 26.67%。提高真实样本比例也没有
进一步提升。因此数据修复消除了负迁移，但没有改变 union foreground
目标已经饱和这一结论。

新增 `EmbeddingCenterlineMask2Former` 原型，尝试 8 维 L2 embedding、
pull/push、中心线 heatmap 和 union 联合训练。联合 decoder 版本在第二轮
union loss 从 0.27 上升到 0.65；冻结 base 只训练两个新 head 时 loss 稳定，
但真实验证 embedding LR0.5 仍为 0。两个版本都保留为负结果，不接入生产。
下一步需要独立 embedding decoder 或更强的监督数据，而不是继续在同一
冻结 mask feature 上叠加小 head。

另一个更高收益的修复来自标定链路。原 Plottracer 评测因 L1 标注缺少轴
几何直接跳过 29 张图；新增“检测 plot area + 三个归一化参考点”的 pixel-only
fallback 后恢复 25/29。随后在同一 8 图 pilot 上加入 Plottracer
`--remove-grid`，LR0.5 从 8.33% 提升到 20.83%，因此只在 detected-plot-area
fallback 启用去网格。重新跑全部 29 图后，29/29 均产生轨迹，单图平均
LR0.5 为 34.02%，LR0.7 为 14.66%。与 59 张原 Plottracer 和剩余 adaptive
fallback 合并后，90 图 hybrid LR0.5 为 **41.33%**，LR0.6 为 27.17%，
LR0.7 为 11.30%。恢复曲线仍明确标记为 normalized pixel/degraded，不能进入
需要真实单位的材料计算。

运行链现已调整为 official-first：有官方 foreground checkpoint 时直接跑
官方 `run_chart.py`；缺失时先跑官方 axis/legend/v4 separation/calibration/
output，仅 foreground 使用本地权重。5 图 smoke 中官方 axis 和 K 均正确，但
本地 foreground 在官方 valid-region/TTA 契约下前景占比约 0.11，导致 v4
separation 选错区域、LR0.5 为 0。因此加了质量门禁，失败时明确回退
Plottracer，不把低质量本地结果伪装成官方复现。

## 11. 面试汇报主线

1. 问题：VLM 能描述图表，但不能提供可靠像素和真实坐标。
2. 数据：L0 发现、L1 点级评测、L2 下游数值任务。
3. 复现：固定官方 commit、数据划分和 5px IoU 评测协议。
4. 诊断：计数、轴几何、聚类和 filtering 是独立瓶颈。
5. 优化：Qwen3 计数、Plottracer 主提取、lite fallback。
6. 收益：计数 21% -> 76%，LR0.5 16.6% -> 37.4% -> 自适应轨迹回退
   39.81% -> 缺轴 rescue/remove-grid 41.33%。
7. 工程：MCP 工具、PDF 页码/图注/面板、来源追踪、失败降级、复核队列。
8. 计算：只有 real-coordinate 曲线才允许进入物理量计算，pixel-only 明确阻塞。
9. 边界：官方 checkpoint 未开源，不把替代结果包装成论文复现。

## 12. 已记录的后续部署方向

部署方向确定为单机 Docker Compose：Agent API、远程 MCP、独立 LLM/VLM
服务、异步任务 worker、Redis、PostgreSQL 和 MinIO/S3。普通用户走 REST
API，Codex/Claude 等客户端走带认证的 Streamable HTTP MCP。

当前已实现可运行的单机开发栈，Docker 镜像尚未在本机构建。详见
[`DEPLOYMENT_PLAN.md`](DEPLOYMENT_PLAN.md) 和
[`AGENT_DEPLOYMENT_STATUS.md`](AGENT_DEPLOYMENT_STATUS.md)。

Agent 第一阶段已落地统一 `TaskContext`、`ArtifactEnvelope`、安全路径解析、
ELN 初始化和 `scripts/check_agent_readiness.py` 就绪检查。后续任务状态机、
异步 API、远程 MCP、worker 和 Docker Compose 的实施顺序记录在
[`AGENT_IMPLEMENTATION_ROADMAP.md`](AGENT_IMPLEMENTATION_ROADMAP.md)。

任务状态机第二阶段也已落地：`agent/job_store.py` 提供 SQLite 持久化、
`(user_id, request_id)` 幂等、合法状态迁移、阶段 checkpoint、结果/错误字段
和 append-only 事件审计。

FastAPI 本地入口 `agent/api.py` 已接入该状态机，提供 `/health`、`/ready`、
`/version`、job 提交/查询/结果/取消接口；同一 request 重试保持幂等。

artifact 层已增加本地 content-addressed store：文件按 SHA-256 存储，API
支持 artifact 注册/查询，worker 支持 `artifact.register`。后续替换 MinIO/S3
时保持 envelope 不变。

远程接口层也已推进：`scripts/run_mcp_http.py` 启动 7 个 allowlist MCP
server，`scripts/check_mcp_stack.py` 已完成全部 MCP `initialize` 和
`list_tools` 验证；Agent REST API 支持可选
`MATERIAL_AGENT_API_KEY`/`X-API-Key`。`scripts/local_stack.sh` 可统一管理
API、CPU/GPU worker、7 个 MCP 和 PID/日志。worker 已支持
`document.extract`、`matcurvs.extract`、`pdf.chart.workflow`、
`pdf.document.figures` 等异步操作，完成时自动登记输出 artifact。
Docker Compose、PostgreSQL/MinIO、Redis 队列和公网认证代理仍未完成。

任务可靠性已经补上 heartbeat、attempt counter、运行中取消、handler 子进程
隔离、operation timeout、结构化 error class/retryable 和 stale-job 恢复。
API 与 MCP 支持 bearer/API key、用户身份绑定、请求/上传/artifact/活跃任务
配额；MCP 另有 body size、session、rate 和 tool timeout。artifact ID 使用
内容哈希与 task 身份复合 ID，同一 blob 可去重但不会混淆用户所有权。详见
[`RELIABILITY_AND_SECURITY.md`](RELIABILITY_AND_SECURITY.md)。

文献检索升级为：

```text
BM25 top30
-> Qwen3-Embedding dense top30
-> reciprocal rank fusion
-> BGE reranker top20
-> final evidence
```

新增 `Qwen3-Embedding-0.6B` 和 `BAAI/bge-reranker-v2-m3` 本地模型；
14,866 个 chunk 的 1024 维 dense index 已生成。`agent/worker.py` 已能原子
领取 queued job，并完成一次真实的 `literature.search` 端到端执行。

新上传的 Mn 批次包含 234 个 PDF、Word/DOT、TIF/JPG/PNG 和管理文件。
`batch_manifest.json` 完成哈希、解析、异常和路由；230 篇 PDF 已进入独立
检索批次，1 篇低文本 PDF 需要 OCR，29 个 Office/图片/管理/重复文件延后到
对应处理器。13 张图片全部解码正常，可作为图像异常检测的 clean controls；
打车行程单、cover letter、template 等作为非论文负样本。

## 13. 模型优化阶段状态

已经落地：

- Docling 2.157 独立环境和 `docling_native` PDF backend；
- 本地 `classify_chart_panel`，与 `count_chart_curves` 分离；
- 1,000 张 Matplotlib 论文风格合成图及精确 pixel polyline；
- 266 页、434 框的 subfigure YOLO 弱标注 bootstrap 数据集；
- yolo11x 基础权重和 1 epoch 训练 smoke；
- 官方 foreground engine 的数据、mask、checkpoint 契约。

官方 engine 适配 run 因缺少官方 foreground upstream/base weights，在 1 轮后
仍预测全前景，已停止；不能把该结果当官方复现。详细方案和阻塞边界见
[`MODEL_OPTIMIZATION_PLAN.md`](MODEL_OPTIMIZATION_PLAN.md)。

## 14. Centerline、数据全量与 final evaluation（2026-12-12）

本轮先修正了三个数据问题：

1. 项目 100 图测试集与 L2 直接重合 100/100，L2 paper closure 为 258 张；
   L2 已明确排除出训练。
2. Mn 旧门禁把文字/箭头误连轨迹判成 A。加入 jump、abrupt-jump 和 path
   ratio 后，首批 30 个旧 A 降为 14 个 A、52 条曲线。
3. 旧 synthetic v1/v2 使用整 figure 坐标，与推理 plot crop 不同构；centerline
   训练改用 corrected 数据。

新增可复现 exact synthetic：

```text
foreground_v4_exact_5000_seed2026_v2
5,000 panels / 14,920 curves / 557,989 points
all exact masks present, zero non-finite coordinates
```

高分辨率 centerline decoder、distance-aware loss、centerline-first tracer 和
foreground+centerline fusion 均已完成实现与 validation/hold 评估。fusion 在
20 图 validation 达到 LR0.5 36.5%，但 89 图 hold standalone 只有 23.31%；
替换生产 rescue 后整链 37.50%，低于生产 41.33%，因此未上线。

全量 foreground 数据对照也未超过生产：

| 实验 | Val LR0.5 | Val IoU |
| --- | ---: | ---: |
| v4 1,000 图 query-first | 28.00% | 47.68% |
| 再续训 1 epoch | 27.83% | 47.83% |
| 全部 7,799 corrected synthetic | 23.83% | 42.53% |

生产权重维持不变。Agent 新增 `model.centerline.train` 和
`model.centerline.evaluate`，服务已重启，七个 MCP endpoint 和 12 项
self-test 全部通过。详细记录见
[`CENTERLINE_LR_PLAN.md`](CENTERLINE_LR_PLAN.md) 和
[`EXPERIMENTS.md`](EXPERIMENTS.md)。

## 15. Instance correction、辅助监督和候选路由

已生成 overlap-ignore instance 数据集：

```text
l1_instance_v3_overlap_ignore
train 94 panels / 207 curves / 16,257 ignored crossing pixels
val   20 panels /  45 curves /  5,089 ignored crossing pixels
hold  89 panels / 201 curves / 18,935 ignored crossing pixels
```

同时生成 50 个高交叉 panel 的实例修正工作台：

```text
data/annotation_queues/l1_instance_review_v1/queue.json
```

训练拆分为两个阶段：

| Stage | Val LR0.5 | Union IoU | Centerline F1 | Chamfer |
| --- | ---: | ---: | ---: | ---: |
| centerline auxiliary only | 10.0% | 23.4% | **76.5%** | **3.30 px** |
| query Hungarian only | 15.0% | 23.2% | 79.0% | 2.54 px |

辅助 centerline 分支过质量门禁；query Hungarian 仍会破坏 foreground mask，
因此未上线。候选路由使用 label-free 的预测数量、error、axis source 和
centerline 质量特征，在 hold 上复现生产路由，LR0.5 仍为 41.33%，gain=0，
未通过 promotion gate。

随后修复了 router 的 `predict_proba` 行选择 bug，并将 Plottracer / Axis YOLO
统一映射为 baseline role。即使完成这两项修复，panel router 在 hold 上仍把
fallback LR0.5 从 36.18% 降到 33.82%，因此没有上线。

Agent 新增：

```text
model.instance.review_queue.build
model.instance.auxiliary.train
model.candidate.router.train
```

### Official Axis YOLO rescue

29 张缺少 annotation axis 的 hold panel 改用 released Axis YOLO：

| Rescue candidate | LR0.5 | Mean matched IoU |
| --- | ---: | ---: |
| plot-area + remove-grid | 34.02% | 0.3594 |
| Axis YOLO, keep grid, before index correction | 38.68% | 0.3970 |
| Axis YOLO + raster index correction | **50.06%** | **0.4294** |
| Axis YOLO + remove-grid | 36.03% | 0.3864 |

坐标修正参数只在 validation 上选择：5×5 平移网格唯一选出 `(-1,-1)`，
validation LR0.5 从 38.50% 升至 45.75%。同一修正在独立 hold 上继续有效。

最终 90 图：

```text
panel-mean LR0.5 = 48.17%
curve-weighted LR0.5 = 53.69%
```

两个口径均超过 45.8%。官方 README 没有公开聚合实现，因此仍同时报告，且
不能将该 alternative hybrid 宣称为官方 checkpoint evaluator 复现。生产
adapter 已接入：

```text
Plottracer auto-axis
-> Axis YOLO normalized rescue
-> local plot-area + remove-grid
-> raster (-1,-1) pixel-index correction
```

### 自动计数与质量门禁

为避免把 oracle K 误当成产品能力，新增完整自动 K 评测：

| 策略 | exact K | 保守 LR0.5 | 按预测 K 实际提取 |
| --- | ---: | ---: | ---: |
| Qwen3 初版 prompt | 73.3% | 39.50% | - |
| Qwen2.5 初版 prompt | 81.1% | 44.00% | - |
| Qwen2.5/Qwen3 consensus v1 | 82.2% | 44.37% | 47.89% |
| consensus + 去分峰 prompt | **85.6%** | 43.48% | **47.89%** |

计数失败不再默认 `K=4`。计数缓存支持 image SHA-256；低置信 panel 才调用
Qwen3-VL；Plottracer 自动轴结果必须满足曲线数、点数及 x 覆盖质量门禁，
否则继续尝试 Axis YOLO。

### P1 链路增强

- 单 panel 矢量 PDF 直接把 PDF/page/bbox 交给 Plottracer，减少一次 PNG
  渲染，并保留真实矢量坐标。
- calibration 输出 tick 数、单调性、线性化残差和
  `calibration_confidence`；低于 0.60 自动进入 review queue。
- plot-area fallback 根据内部规则线自动决定是否 remove-grid。
- `analyze_curve_file` 新增 Gaussian/Lorentzian/Pseudo-Voigt 峰拟合；
  Scherrer 优先使用拟合 FWHM，并记录 `fwhm_source`。
- 新增第三路独立 CV K 信号：legend key、长跨度轨迹和颜色簇。validation
  exact-K 55%，hold 50%，因此只作为 VLM 分歧仲裁和双 VLM 失败兜底，不覆盖
  可靠的 VLM 结果。
- 计数链路增加 `interactive / lr / exact / analysis` 策略。实测 `lr`
  使用 Qwen3+CV 达到49.19% LR，高于取最大K的48.26%和保守min-K的47.89%；
  `exact` 保持双 VLM + CV 保守 consensus。统一 K−1 的 validation LR
  从45.75%降到40.26%，已拒绝。

### 真实坐标审计

严格门禁要求每轴至少3个单调数字 tick、confidence ≥0.60，且不得使用
synthetic tick。validation20 中 RapidOCR x轴16/20可用；PaddleOCR切换为
PP-OCRv5 server后达到17/20。增加“鲁棒单调 tick 共识”后，官方宽 ROI 中
误入的峰位标注和另一坐标轴刻度会被剔除，x轴达到20/20，完整real为3/20。
L1 中其余17张图多数没有可见的 y 数值刻度，因此不能再构造物理 y 轴；
有可见 y 刻度的3张全部通过严格门禁。x归一化MAE均值0.00268，接近
RapidOCR的0.00306，且覆盖更高。

CSV/XLSX 已拆分为 pixel、normalized 和 physical x/y，归一化坐标不再写入
真实x/y列。物理计算只允许使用 `real` 或任务允许的 `x_real_y_pixel`。

Plottracer 降级链保留其轨迹恢复能力，但随后调用官方 Axis YOLO +
PaddleOCR 对同一条像素轨迹重新标定；Paddle 与 Rapid 两路 OCR 按严格
可靠性、x/y置信度择优。HTTP MCP 实图回归已返回 `coordinate_space=real`，
而不再把 Plottracer 的 `normalized_manual` 当作物理坐标。

模块 A/B 结果表明：

- Paddle PP-OCRv5 + Rapid 双后端 selector 在 validation20 达到 x轴
  20/20，双轴real 3/3（有 y 刻度的样本），x归一化MAE 0.00265。
- PyMuPDF 五篇PDF平均1.96s，Docling 91.76s，MinerU basic 28.83s；
  MinerU文本结构更丰富但Markdown无图片bbox。因此PyMuPDF仍用于图表裁切，
  MinerU作为可选的结构化文本后端。
- 子图YOLO弱标签smoke的mAP50仅0.00044，长训在当前CUDA/Torch组合中触发
  device-side assert，不替换现有caption + Axis YOLO路由。
- L2安全池全量伪标签得到2,015 A / 1,368 B / 115 C。1,706张A级按
  plot-crop修正后训练1 epoch，instance LR0.5为21.67%，与baseline
  20.00%相比仅小幅变化；union IoU从0.4749降到0.4716，未达到
  +5点推广门槛。3 epoch最高仍为21.67%，union IoU 0.4727，均未超过
  L1-only对照，生产checkpoint保持不变。

详细证据见 `docs/MODULE_AB_EVALUATION.md`。

## 16. 单机可靠性闭环（2026-12-13）

本轮把演示版的通讯、降级和 Max Try 从“接口存在”推进为可验证的状态机：

- 每个 operation 同时配置单次 timeout、Max Try、退避时间、总 deadline
  和 stale heartbeat 窗口；
- 重试不再让 worker 原地 sleep，而是持久化 SQLite `retry_at`，退避期间
  worker 仍可领取其他任务并处理取消；
- 总 deadline 会限制每次 handler 子进程的实际运行时间；剩余时间不足时
  不再安排下一次重试；
- worker 崩溃后的 stale job 按 operation 恢复；若最后一次尝试已用尽，
  直接进入 failed，避免超过 Max Try 无限重入；
- `/v1/operations` 暴露完整策略，job detail 暴露 heartbeat 年龄、stale
  阈值、deadline 时间和剩余时间，网页控制台增加“可靠性约束”视图；
- 退避带有不超过基础时间 25% 的抖动，避免多个失败任务在同一时刻重入。

单机 smoke 实测结果：

```text
ready=true
MCP=7, tools=33
transient retry recovered at attempt 2
max-attempt test failed at attempt 3 after 2 retry events
cancellation=cancelled
image degradation=local_engine:opencv
registry/operation/upload invalid requests rejected
```

Agent 契约测试为 `23 passed`。这仍是一套单机队列：SQLite、upload 和
artifact 盘不能由多主机同时写；生产化时仍需 PostgreSQL/Redis、对象存储和
distributed lease。降级也不能替代重试：重试保持原精度契约，降级必须记录
实际工具、来源、原因、caveat 和坐标空间。

详细运维约束见 `docs/SINGLE_HOST_RELIABILITY.md`。

## 17. 工具契约、副作用安全与调用追踪（2026-12-13）

上一轮解决了 operation 级任务可靠性；本轮继续补齐工具级通讯契约：

- 33 个 MCP 工具统一发布严格 `ToolResultEnvelope` 输出 Schema，顶层字段
  固定，域数据放在 `result`；
- 每个工具都有 timeout、Max Try、退避、可重试 outcome、read-only 和
  idempotent 策略，`GET /v1/mcp/registry` 返回 live input/output schema；
- MCP HTTP server 根据工具名执行对应 timeout，不再只有一个 server 级超时；
- 副作用工具默认只调用一次；ELN 实验和审批写入增加幂等键，支持安全重放，
  同键不同内容返回 `idempotency_conflict`；
- 工具结果明确区分 `success/degraded/model_failure/recognition_failure/
  low_confidence/no_match/validation_failure/internal_failure`；
- 自然语言 Agent 的每次工具尝试写入 `tool_invocations`，保存工具版本、
  attempt、耗时、错误、重试原因、fallback、confidence、输入/输出 hash 和
  最终结果；通过 `/v1/traces/{trace_id}` 查询；
- `/ready` 对 7 个 MCP endpoint 执行真实初始化与 `tools/list`，而不是只检查
  端口、PID 或静态注册表。

实测：

```text
53 tests passed
34/34 typed output contracts
34/34 explicit policies
7/7 live MCP handshakes
natural-language trace persisted and retrieved
single-host runtime smoke status=ok
```

详细设计见 `docs/TOOL_CONTRACTS_AND_TRACING.md`。

## 18. 自然语言网页 Agent（2026-12-13）

新增独立 `/chat` 页面和异步 `agent.chat` operation：

- 文字输入支持多轮有限上下文；
- 可附带 PNG/JPG/PDF，上传后由 Agent 确定性路由到图片或 PDF 工具；
- 请求进入 model worker，不在 HTTP 连接内长时间阻塞；
- 页面展示异步状态、最终答案、工具证据、耗时和持久化 trace；
- 支持 API Key，会话 ID 和快捷问题，适合外部演示。

实测：

```text
LiCoO2 的摩尔质量是多少？
answer: 97.873 g/mol
tools: analyze_structure + search_literature
trace steps: 2
```

上传显微图后自然语言请求成功路由到：

```text
analyze_image -> OpenCV 12 contours
+ optional literature evidence
```

随后修复了真实谱线图被误判为显微图的问题：

- `detect_image_type` 增加坐标框折线图类别 `line_chart`；
- 自然语言附件路径解析支持带连字符的用户目录，修复此前
  `web-chat-user` 被截断后未进入确定性路由的问题；
- MatCurvs 曲线计数缓存函数不再把 JPG 当 UTF-8 CSV 读取；
- 成功的图片确定性路径直接结束，不再让 LLM 重复调用显微图统计和文献检索；
- x 轴已真实标定、y 轴仍为像素时，答案明确输出
  `x_real_y_pixel`，不再统一写成“无真实单位”。

Al 2p 上传图最终结果为：

```text
tools: detect_image_type -> extract_curves
status: degraded
source: plottracer
n_curves: 3
coordinate_space: x_real_y_pixel
calibration_confidence: 0.5529
```

PDF 路由和附件体验进一步修正：

- 结构图 caption 会在 panel 分割前被门禁拒绝，例如
  `top and side views of final structure`、`structural relaxation`；
- 会话历史里的旧 Figure 2 不再污染当前请求图号；
- 未指定图号时约 10 秒返回候选曲线图，并明确排除结构图；
- `/chat` 用户消息显示原始文件名、大小、图片缩略图或 PDF 内嵌预览；
- PDF 参数分析确认慢点主要是 Plottracer 单 panel 约 150 秒，而不是
  PyMuPDF 解析。

实测同一 PDF：

```text
generic "pdf提取曲线": 9.7s
candidates: Figure 3 / Figure 4 / Figure 5
explicit "提取 Figure 3 的曲线": ~188s
result: 2 chart panels, Plottracer, degraded
```

Si 2p XPS 图片还暴露并修复了坐标与导出问题：

- `x_real_y_pixel` 不再把内部用于信号方向的 `-pixel_y` 当作物理 y；
- 曲线统计现在使用真实 x 和正向像素 y；
- 答案补充谱型、轨道、图例文字、每条曲线范围；
- 生成 `extraction.json`、逐曲线 CSV 和 XLSX；
- artifact 注册支持 `*_files` 列表及相对输出路径；
- 聊天页可直接下载 CSV/XLSX/JSON artifact；
- 大 trace 改为合法 JSON 包装截断，旧截断记录也能容错读取。

Si 2p 实测：

```text
technique: XPS Si 2p
labels: Si 2p, nano-Si, Si/C
coordinate_space: x_real_y_pixel
curve 1: x=93.19~105.9 eV, y_pixel=26.0~181.0
curve 2: x=93.19~105.9 eV, y_pixel=208.5~264.5
```

Si 2p 单图耗时拆解（explicit K=2）：

```text
Plottracer extraction: 15.731s
Axis YOLO + Paddle/Rapid OCR calibration: 13.233s
RapidOCR semantic labels: 2.662s
CSV/XLSX/JSON export: 0.119s
degrade pipeline total: 38.542s
```

聊天任务还包含 K 视觉计数、进程启动和 artifact 注册，因此完整 job 约
45～50 秒。

“官方前景 checkpoint 未发布”表示官方完整 Mask2Former-style foreground
权重不可获得，导致 official hybrid 无法执行，不是本机模型掉线。当前链路
是 Axis YOLO + Legend YOLO + Plottracer + OCR 的 alternative/degraded
路径，不能标记为官方完整复现。

Si 2p 峰位解释继续升级为按图例矩阵匹配：

```text
nano-Si：主峰 99.008 eV；肩峰 102.936 eV
Si/C：主峰 99.525 eV；肩峰 103.177 eV
```

相对强度按每条曲线自身 min-max 到 0～1。由于 y 轴没有数值刻度，不报告
绝对强度，也不跨曲线比较峰高。聊天答案不再铺开两条曲线的 pixel y 范围，
只保留峰位、坐标刻度、可靠性和 artifact 下载。

Al 2p 图例随后也修复为自动合并多行标签：

```text
LIA：主峰 75.4 eV
Delithiated LIA：主峰 75.487 eV
Al2O3：主峰 73.967 eV
```

新增 exact trajectory cache：仅当图片 SHA、K、checkpoint 和提取配置一致时，
复用已验证轨迹和导出文件。Al 2p 首次完整聊天约 43 秒，同图第二次完整
聊天约 2.04 秒。

Raman survey 图进一步暴露并修复图型误判：

- 根据 `Raman Shift` 和 `cm^-1` 自动识别为 Raman，而不是 XPS；
- 峰字段改为通用 `peak_position/peak_unit`，XPS 才附加
  `binding_energy_eV`；
- Raman 使用独立平滑窗口和更低但受控的 prominence 门禁；
- 保留每条曲线的全部显著峰，而不是只保留两个肩峰；
- 网页将结果渲染成材料、峰位、相对强度和质量说明的表格。

VS4 样例实测：

```text
Urchin-VS4: 283.703 / 399.939 / 684.072 / 988.868 cm^-1
Octopus-VS4: 283.703 / 402.522 / 516.175 / 681.488 / 986.285 cm^-1
Flower-VS: 283.703 / 402.522 / 678.905 / 988.868 cm^-1
```

## 19. 批量分析与测试样例（2026-12-13）

新增异步 `agent.batch`：

- 网页附件框支持多选，最多 20 个图片/PDF；
- 每个文件单独运行自然语言路由，一个文件失败不会中断后续文件；
- 同一批次复用同一个 Agent 和已加载视觉模型缓存；
- 返回逐文件 answer、tools、trace_id、成功/失败汇总和 artifact；
- 单 PDF 的整篇全图分析继续使用 `pdf.document.figures`。

稳定测试样例位于 `data/demo_samples/`：

```text
01_micrograph.png
02_xrd_pattern.png
03_al2p_xps.jpg
04_si2p_xps.jpg
05_p06_wang_li_ion.pdf
06_li_s_bht_curves.pdf
```

样例说明见 `docs/DEMO_SAMPLES.md`。批量接口：

```text
POST /v1/chat/batch
```

### 加速与结果收取

- 曲线数 K、坐标标定和图例 OCR 使用图片 SHA-256 文件缓存；
- 同一张 Si 2p 图首次提取 46.3 秒，第二次降到约 20～25 秒；
- 坐标标定从 12.7 秒降到 0.001 秒，OCR 从 2.7 秒降到 0；
- job 结果只保存曲线统计，完整点集放在 JSON/CSV/XLSX artifact；
- 单图响应由约 74KB 压缩到 13KB；
- 网页轮询使用 `include_result=false`，完成后再单独拉取一次结果。

详细记录见 `docs/PERFORMANCE_CACHE.md`。

P06_Wang 论文复测进一步确认了 Figure 2 误判：

```text
Figure 2
Li+ transport trajectory in various antisite structures
```

该图包含 6 个晶格结构和迁移轨迹示意图，没有任何坐标曲线。新增
`transport trajectory`、`antisite structures`、`schematic drawing`、
`flow chart` 等 caption 门禁后：

```text
elapsed: 10.1s
Figure 2: excluded as structure_model
available curves:
  Figure 3, page 4, 1 line panel
  Figure 5, page 7, 4 line panels
```

混合图仍可通过 `as a function of`、`curve`、`voltage profile` 等图型短语
保留，例如“diffusivity as a function of voltage + schematic”。

PDF 整篇请求进一步改为自动选图：

- caption 查询词、BM25 page relevance、chart intent 和 panel 成本共同评分；
- 最高分曲线图自动处理，其他图作为备选；
- 返回 PDF metadata 真实标题、作者、图注和坐标可靠性；
- P06_Wang 自动选择第 4 页 Figure 3，Figure 5 作为备选；
- 实测 48.6 秒完成，Figure 3 提取 3 条曲线；
- 网页 PDF 结果增加自动选图、图注和 panel 状态卡片。

新增 ChartAnalyzer、QuestionPlanner 和图型独立结果面板：

- 自动区分 XPS、Raman、XRD、EIS、CV、GCD、Cycling、UV-Vis；
- XPS/Raman/XRD 输出峰特征，XRD 可计算 d-spacing；
- EIS 输出高频截距和实部范围；
- CV/GCD/Cycling 输出曲线范围及极值位置；
- QuestionPlanner 支持 `y_at_x`、FWHM、峰位、振幅、argmax、EIS
  高频截距和 Raman ID/IG；
- `x_real_y_pixel` 下 `y_at_x` 分开报告 pixel-y 与曲线内相对强度；
- 网页按图型显示峰表、EIS/电化学指标或 PDF panel 卡片。

PDF panel 也已自动接后续分析：

- Figure 定位和曲线提取后，自动执行 ChartAnalyzer；
- Figure 3 根据 caption 自动识别为 GCD；
- 输出每条曲线的 x/y 范围、极值位置和坐标可靠性；
- 标定失败时明确说明 x/y tick 数和“不能用于物理计算”；
- 多行图例合并仅用于真正的续行，`2.5 nm / 30nm / 100 nm`
  保持三个独立 series。

PDF 图像交付补齐：

- 保存并注册 Figure 原图；
- 保存并注册每个 panel 原图；
- 在 panel 图上绘制逐曲线 overlay；
- 生成 `workflow_summary.json`；
- 将 Figure/panel/overlay/CSV/XLSX/JSON 打成
  `pdf_chart_bundle.zip`；
- 聊天 artifact 白名单增加 `data/documents`；
- 网页对 PNG/JPEG artifact 自动加载缩略图并提供下载按钮。

Raman 专用模板继续补齐：

- 支持左上角图例，不再只识别右侧图例；
- 图例 OCR 先修复化学式下标再判断续行，得到
  `HSB / Fe3C-HSB / Fe3C-HSB@S`；
- Raman 自动输出 D峰、G峰和 ID/IG；
- 峰检测漏掉某个 D/G 峰时，从指定波段内的最大值兜底；
- 网页增加 Raman D/G 指标行，区别于 XPS/XRD 峰表。

PDF 结果展示进一步精简：

- 主答案只保留文档、自动选图、图注和可靠性结论；
- 长 caption 和技术指标放入折叠区域；
- PDF 卡片增加“可计算/仅相对趋势”的质量提示；
- artifact 按钮显示真实文件名；
- Figure、panel、overlay 图像 artifact 自动显示缩略图。

聊天消息顺序也改为“图表卡片在上、文字结论在下”。对于 XPS/Raman/XRD，
正文不再重复全部峰位和 D/G 数值，只保留图型结论、坐标范围和可靠性；
详细峰表由上方交互卡片呈现。

