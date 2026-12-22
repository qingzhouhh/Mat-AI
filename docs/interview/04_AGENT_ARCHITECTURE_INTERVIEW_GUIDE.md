# Mat-AI Agent 架构与面试速览（2026-12-22 更新）

> 定位：面向面试的快速回忆版。先讲清系统怎么搭、请求怎么走、规则和模型怎么分工，再补充 MatCurvs 优化与演示入口。
> 当前口径：7 个 MCP Server、41 个工具、4 个资源 Worker（cpu、model、vision、gpu）、双入口部署（8090 本机无 Key，8091 强制 API Key）、仓库全量回归 755 passed、5 warnings、21 subtests passed，`agent/tests` 为 624 passed、4 warnings。
> 当前硬件边界：RTX 3090 的 256 MiB 显存完整性检查仍呈间歇性失败，Qwen-VL 在加载前安全降级为 `gpu_memory_integrity_failed`，当前主机不能宣称完整 VLM 成功。
> 配套深入文档：`06_MATCURVS_OPTIMIZATION_CN.md`、`07_INTERVIEW_DEMO_PLAYBOOK_CN.md`、`08_AGENT_FOLDER_AND_CALL_CHAIN_CN.md`、`mat_ai_agent_architecture.html`。

---

## 1. 一句话与 30 秒版本

Mat-AI 是一个面向材料科研的本地多模态 Agent 平台。它把自然语言、论文 PDF、图表、谱图和显微图转成可追溯的结构化数据。LLM 负责意图理解、工具规划和自然语言解释，确定性工具负责计算，专用模型只负责视觉候选，Worker 负责可靠执行，trace 负责追溯，artifact 保存大结果，review 队列负责人工兜底。

长任务主线：

```text
HTTP / SSE
-> FastAPI
-> SQLite job
-> cpu / model / vision / gpu Worker
-> MaterialsAgent
-> LazyTool
-> 7 个 MCP Server / 41 个工具
-> ToolResultEnvelope
-> artifact / trace / review
-> SSE，最终结果和下载链接
```

面试中要强调的取舍：能确定性算的，绝不让小模型猜。材料公式、摩尔质量、电荷、晶胞、XRD 峰、图像类型、坐标标定、曲线轨迹和物理公式都走确定性路径。LLM 最多做 3 轮有界 ReAct，不能替工具算数。

---

## 2. 当前运行快照

```text
文本模型：Qwen3-14B-Q4_K_M.gguf
模型服务：llama-server，OpenAI 兼容接口，127.0.0.1:8080
接口抽象：ChatProvider -> QwenProvider
检索：BM25 + Qwen3-Embedding-0.6B + RRF + BAAI/bge-reranker-v2-m3
检索降级：dense 或 reranker 不可用时退回 BM25，实际路径写入 meta
MCP：7 个 Server，端口 8103 到 8109，共 41 个工具
Worker：4 个独立资源队列，cpu / model / vision / gpu
异步：SQLite job + heartbeat + retry_at + stale 恢复 + 总 deadline
进度：SSE，100ms 增量读，15s keep-alive，支持 after_event_id 续传
存储：SQLite + 本地文件 artifact，内容寻址，SHA-256 去重
部署：8090 local 无 Key，8091 api 强制 API Key，当前激活 dual
GPU：当前 3090 完整性检查失败，VLM 安全降级
测试：仓库全量 755 passed、5 warnings、21 subtests passed；agent/tests 624 passed
```

当前主路径不把 Docker Compose、PostgreSQL、Redis、MinIO、OIDC 说成已经上线。它们是迁移骨架和契约，运行时仍是单机 SQLite 加本地文件。

---

## 3. 7 个 MCP Server 与 41 个工具

| MCP Server | 端口 | 工具数 | 职责 |
| --- | --- | --- | --- |
| `materials-calc` | 8103 | 13 | 组成、单位、电荷、晶胞、XRD 预测与匹配、曲线文件分析、仿真接口模板 |
| `materials-document` | 8104 | 10 | PDF 文本、图表定位、panel 切分、曲线提取、论文 workflow、配方草稿 |
| `matcurvs` | 8105 | 6 | 图片类型、图谱分析、曲线提取、曲线计数、图型分类、双模型共识 |
| `materials-literature` | 8106 | 2 | 本地 BM25/dense/rerank 检索，显式在线开放源检索 |
| `materials-property` | 8107 | 3 | 本地属性预测、Materials Project 查询与筛选、确定性对比 |
| `materials-structure` | 8108 | 3 | 化学式解析、材料解析、组成可行性筛查 |
| `materials-eln` | 8109 | 4 | 实验记录、查询、搜索、人工审批 |

为什么要拆成 7 个：

- 共享重模型集中在常驻 MCP，避免每个 Worker 重复加载，打爆显存。
- 每个 Server 独立进程、端口、超时和权限边界，单个工具崩溃不会拖垮 API。
- 所有工具从 `deploy/mcp_registry.json` 单一来源注册，Agent、工具实验室和 Codex 复用同一套 schema 与 policy。
- 写工具与只读工具分开标记，写操作支持幂等键，不自动盲重试。

补充：`plan_defect_study` 已于 2026-12-20 撤回，不在当前 41 个工具中。Materials Project 是 `materials-property:8107` 的内部 Provider，没有单独的 8110 端口。

---

## 4. 从输入到输出的真实链路

1. 客户端通过 Studio、Chat、CLI、Codex 或 REST 提交请求。图片和 PDF 先上传，文本直接提交。
2. `POST /v1/uploads` 接收文件，按用户隔离并随机命名，默认上限 256 MiB。
3. `agent/api.py` 做认证、限流、request ID、结构化错误边界和幂等检查。
4. `agent/request_router.py` 只按输入类型和模式做资源提示，不打开附件，不调模型。
5. `agent/job_store.py` 写 SQLite queued 行，带 operation、input、resource_class、priority、max_attempts、deadline。
6. 四个 Worker 调 `claim_next_job`，用 `BEGIN IMMEDIATE` 原子领取，按 priority 和创建时间排序。
7. `agent/worker.py` 启动或调用执行路径。`agent.chat`、`agent.batch`、`tool.run` 优先走 Unix socket 常驻 `agent-service`，失败回退隔离子进程。
8. `agent/core.py` 的 MaterialsAgent 先走确定性早退。例如 NaCl 查询直接材料解析，不走 Planner。
9. 意图模糊时才调 Qwen3-14B Planner，输出 JSON 的 tool 和 args，最多 3 轮，禁止重复调用同一工具和参数。
10. `agent/tool_registry.py` 的 LazyTool 首次调用才 import，默认走 Streamable HTTP MCP，轻量只读可在 auto 下回退进程内。
11. 工具返回统一 `ToolResultEnvelope`：status、outcome_class、result、source、caveat、error、confidence、review_required、fallback、attempts、duration_ms。
12. `chart_analyzer` 和 `agent/analyzers/` 做图型专用分析。点集、overlay、CSV、XLSX 写 artifact，每次尝试写 trace，低置信写 review。最终答案再过 verifier，数字必须能在工具证据里找到。

---

## 5. 通信与排队原理

### 5.1 各段通信

| 链路 | 方式 | 是否跨机 |
| --- | --- | --- |
| 浏览器或 CLI 到 API | HTTP，长任务用 SSE | 同机 8090，对外 8091 |
| API 或 Worker 到队列 | SQLite 文件事务 | 当前单机，不跨机 |
| Worker 到常驻 Agent | Unix domain socket `data/runtime/agent-service.sock` | 不跨机，不走 TCP |
| Worker 到 MCP | Streamable HTTP，127.0.0.1:8103 到 8109 | 同机 |
| 共享重模型并发 | `fcntl.flock` service slot | 同机常驻服务 |
| 跨机访问 | HTTPS 反向代理到 8091，必须 API Key | 需要 HTTPS 和鉴权 |

### 5.2 SQLite 排队

- 入队写一行 job，`(user_id, request_id)` 做幂等，同请求同 payload 返回原 job，不同 payload 返回冲突。
- Worker 用 `BEGIN IMMEDIATE` 拿写锁，选出最高优先级、最早的 queued 或 retry_at 到期任务，改成 running 后提交。
- 其他 Worker 等写锁释放，所以不会重复领取。
- 父 Worker 每约 2 秒写 heartbeat，每 250ms 查取消，超时或取消时杀整个进程组。
- 失败写 retry_at 和 attempt_count，不 sleep 阻塞队列。
- stale recovery 每 60 秒扫描过期 running 任务，按策略重入队或失败。
- 单机场景成立，不适合多机高并发。PostgreSQL 和 Redis 是迁移骨架，不能说已经上线。

### 5.3 为什么 SSE

进度是服务端单向推送，SSE 走普通 HTTP，支持自动重连、after_event_id 断点续传和代理友好。事件包括 status、job_event、result、done。每 100ms 读一次小索引，每 15 秒 keep-alive，不伪造百分比。

---

## 6. 规则、LLM、VLM、专用模型怎么分工

| 层级 | 负责 | 不负责 |
| --- | --- | --- |
| 确定性规则与工具 | 路由、排队、校验、计算、坐标、峰位、单位、降级、质量门禁 | 开放式语言发挥 |
| 文本 LLM Qwen3-14B | 模糊意图规划、工具选择、文献归纳、答案组织、按需知识解释 | 摩尔质量、峰位、坐标、物相、容量等数值 |
| 视觉 VLM Qwen2.5-VL 和 Qwen3-VL | 曲线计数、图型分类、双模型共识 | 物理坐标、逐像素轨迹、科学结论 |
| 专用小模型 | foreground 分割、instance router、connection scorer | 未过 gate 不默认上线，不做科学结论 |
| 科学计算库 | pymatgen、ASE、SMACT、Pint、OpenCV、NumPy、SciPy、PyMuPDF | 不编造缺失输入 |

回答原则：LLM 只做规划和解释，数值必须来自工具。最终 verifier 会检查数字能否在证据里找到，忽略 Sn 3d5/2、C 1s、年份等语境数字。校验失败时回退确定性答案。

---

## 7. MaxTry 五层与降级阶梯

### 7.1 MaxTry 五层

| 层级 | 策略 |
| --- | --- |
| 工具契约 | 只读模型类默认最多 2 次，写工具 1 次，除非 idempotent=true |
| MCP 客户端 | auto 只允许轻量只读回退进程内，共享重模型和写工具不静默回退 |
| Worker job | `max_attempts`、`retryable_classes`、`retry_at`、总 deadline、stale 恢复 |
| Agent 工具循环 | `max_iterations=3`，防止无限调工具 |
| 共享服务队列 | 拿不到 slot 时有限等待，超时抛 `ServiceQueueTimeout` |

不重试：输入非法、缺文件、低置信、语义识别失败。只重试瞬时错误：timeout、connection、model unavailable、resource unavailable。不做无界乘法重试。

### 7.2 降级阶梯

| 场景 | 主路径 | 降级 |
| --- | --- | --- |
| PDF 解析 | PyMuPDF 或显式 Docling | Docling 失败回退 PyMuPDF，写 fallback |
| RAG | BM25 + dense + RRF + rerank | dense 或 rerank 不可用退回 BM25，meta 写实际路径 |
| 坐标轴 | PaddleOCR | RapidOCR、Axis/plot-area rescue、pixel 或 normalized |
| MatCurvs | 默认 Plottracer 主链路 | Axis/YOLO、foreground/adaptive、lite、OpenCV 峰，全部保留来源和 caveat |
| VLM | GPU Qwen-VL | GPU 完整性失败或显存不足转确定性路径，标记 degraded |
| 属性模型 | 本地模型 | 无模型返回 not_trained，不编数值 |

注意：当前 `official_hybrid_enabled=false`，官方 checkpoint 和 raw40k 没有公开。MatCurvs 当前默认不进入 official route，不能把降级结果冒充 official，也不能和官方 45.8% 直接比。

---

## 8. 长任务、Evidence 与人工复核

- 结果大对象：点集、overlay、CSV、XLSX、ZIP 写 artifact，job 只存轻量引用。
- Trace：每次工具尝试记录 trace_id、attempt、max_attempts、duration、status、error、retry_reason、fallback、confidence、review_required、input hash 和 output hash。
- Review：`pending`、`accepted`、`rejected`、`changes_requested`。人工修正生成不可变 revision，不覆盖原 artifact，保留 parent SHA、correction SHA 和训练清单。
- 状态语义：`ok` 正常，`degraded` 有结果但降级，`partial` 部分可用，`needs_review` 需要人工点头，`error` 无可用结果，`insufficient_input` 缺必要物理输入。
- Research readiness：`usable_with_limits`、`needs_review`、`trend_only`、`insufficient_input`，是确定性分级，不是概率分数。

---

## 9. MatCurvs 当前链路与训练要点

### 9.1 为什么改

官方 MatCurvs 只公开代码，完整 checkpoint 和 raw40k 数据不可得。Lite 自动 K 很弱，100 图 project test exact K 21%，MAE 1.73。图例 key 会污染轨迹，同色、堆叠、交叉曲线难分，坐标轴经常只有 x 轴。

### 9.2 官方基线

- Axis、Legend、Subfigure：YOLO11x，检测损失为 7.5 CIoU + 0.5 BCE_cls + 1.5 DFL。
- Foreground：Mask2Former-style MiT-B3，12 queries，3 decoder layers，只监督 union mask 的加权 soft binary IoU，没有 BCE、Dice、Hungarian 或 query identity 监督。12 个 query 两两 IoU 约 0.9984，不是独立曲线。
- 曲线计数：Gemini API。
- 曲线分离：LAB-XY KMeans v4，没有训练权重。

### 9.3 项目替换与数据

- 运行链路：图型预判、Axis/Legend/OCR、K 解析、缓存、lite、Plottracer、foreground、融合、端点恢复、追踪、图例和坐标绑定、峰分析、8 类 analyzer。
- L0：137 万 subfigure、55,763 篇论文、657,428 张 line chart 元数据。
- L1：204 个 panel、455 条人工曲线、25,012 个点。114 个 calibration 进 train 和 val，90 个 hold 只评测。
- L2：3,817 个 panel、8,026 条曲线的摘要元数据，不直接混训。
- 合成数据：来自 L1 polyline 重渲染，只进训练，不进 hold 或 test。500 张审计 exact mask 和 ink support 98.1%。早期 RNG collision 用 `sha256(sample:index:seed)` 修复。
- Foreground 训练：冻结 ImageNet MiT-B3 encoder，训练 FPN、decoder、query、mask head。输入 640，batch 2，real repeat 8，lr 5e-5，AdamW，wd 0.05，warmup 加 cosine。每个 head 默认 0.5 BCE + 0.3 Dice + 0.2 SoftIoU，总损失 1.0 aux + 0.2 query + 0.05 objectness，保留 official_iou 作对照。权重在 `training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt`。
- 没有模型时：链路用确定性规则、Plottracer、lite 和 OpenCV 降级，显式标记 degraded 和 fallback，不假装模型成功。

### 9.4 指标和当前结果

- K：panel 曲线条数。exact K：预测条数刚好等于人工真值。
- auto-K：系统自动估计 K。oracle-K：评测时直接给真实 K，只测后续轨迹，不代表自动 K 已解决。
- IoU：预测和 GT 曲线分别栅格化成 5px 宽的线，重叠像素除以并集像素。
- LR0.5、LR0.6、LR0.7：Line Recall，不是学习率。匹配 IoU 达到 0.5、0.6、0.7 的 GT 曲线比例。
- Hold90 v93 最新明确 auto-K：55/90 = 61.11%，MAE 0.60。oracle-K 90/90，panel LR 70.00% / 49.43% / 25.85%，curve LR 71.43% / 52.71% / 30.54%，mean IoU 0.562402。
- Hold90 v95：只在 oracle-K 和 strict cold cache 下评测，native panel LR 69.72% / 49.57% / 24.52%，mean IoU 0.562073。range panel LR 58.59% / 35.44% / 9.26%，mean IoU 0.507459。v95 不是 auto-K，也不是所有指标都超过 v93。
- P0/P1/P2 最终：与 v95 持平，无净回归，90/90 valid，0 errors。
- Test100 v97：100/100 valid，0 errors，ok=66，degraded=34，curve_count_match=95/100，family_match=94/100，real_x_ready=98/100，verification=100/100。没有像素轨迹 GT，所以不报 LR 和 IoU。

---

## 10. 推荐代码走读顺序

```text
1. deploy/mcp_registry.json      工具单一来源和 policy
2. agent/api.py                  入口、鉴权、上传、SSE、artifact、review
3. agent/request_router.py       资源分类
4. agent/job_store.py            SQLite 状态机、幂等、claim、retry、stale
5. agent/worker.py               子进程、心跳、取消、超时、结果压缩
6. agent/agent_service.py        常驻 Unix socket 服务
7. agent/core.py                 确定性早退、Planner、工具循环、verifier
8. agent/tool_registry.py        LazyTool、MCP HTTP、auto 回退
9. agent/tool_contracts.py       ToolResultEnvelope、policy、错误分类
10. mcp_servers/                 7 个 Server 与 matcurvs_tool 总编排
11. matcurvs_patch/              算法替代、Plottracer、foreground、GPU 门禁
12. agent/analyzers/             8 类图型分析器
13. trace_store.py / artifacts.py / review_store.py / review_revision.py
```

---

## 11. 演示与排障入口

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python

bash scripts/local_stack.sh status
$PY scripts/check_gpu_memory_integrity.py --json
$PY scripts/check_mcp_stack.py
$PY scripts/verify_single_host_runtime.py
$PY scripts/agent_smoke_matrix.py
$PY -m pytest -q
```

演示顺序：

1. 打开可视化 HTML 讲整体链路和通信。
2. 用 NaCl 走确定性路径，展示 trace 和 artifact。
3. 用 Al 2p XPS 图片展示 OCR、曲线、峰分析和降级。
4. 展示 PDF 的无匹配边界和 `needs_selection`。
5. 展示 7 个 MCP、41 个工具、4 个 Worker 和 `/v1/operations`。
6. 展示 MatCurvs 的 v93、v95、Test100 v97 和负结果。
7. 当前 GPU 主机演示 `gpu_memory_integrity_failed`，不要宣称完整 VLM 成功。

更细的演示话术见 `07_INTERVIEW_DEMO_PLAYBOOK_CN.md`，逐文件夹代码链路见 `08_AGENT_FOLDER_AND_CALL_CHAIN_CN.md`，MatCurvs 深入版见 `06_MATCURVS_OPTIMIZATION_CN.md`。
