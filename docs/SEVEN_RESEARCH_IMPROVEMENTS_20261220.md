# 2026-12-20 七项科研视角改善落地记录

本轮工作把上一轮提出的七条科研视角建议落成了可运行代码、自动测试和评测
报告。目标是让系统更接近科研人员的实际工作方式：先说明结果能做什么、不能
做什么，再给出可复核的证据、定量方法和训练数据闭环；不把规则分流、自动提取
或降级路径包装成完整实验结论。

相关文档：

- [MATERIALS_ANALYSIS_CONTRACT.md](MATERIALS_ANALYSIS_CONTRACT.md)：八类分析器的
  专业输入、指标和拒绝条件。
- [STUDIO_WORKSPACE.md](STUDIO_WORKSPACE.md)：Mat-AI Studio 的页面入口与人工
  复核交互。
- [RELIABILITY_AND_SECURITY.md](RELIABILITY_AND_SECURITY.md)：共享服务准入、指标、
  保留策略和凭据脱敏。
- [KNOWN_ISSUES_AND_FIX_REGISTER.md](KNOWN_ISSUES_AND_FIX_REGISTER.md)：问题根因、
  修复和回归记录。
- [CODEBASE_SIMPLIFICATION_AND_MARKERS.md](CODEBASE_SIMPLIFICATION_AND_MARKERS.md)：
  模块拆分、官方差异标记和后续重构顺序。

## 1. 五段式评测与严格冷启动口径

### 1.1 五段式报告

评测不再只报一个混合总分，而是拆成五段：

1. **自动 K**：不传入人工曲线数，单独评估曲线数量与数量误差。
2. **坐标轴**：x/y 是否标定、标定方法、置信度、刻度 GT 误差。
3. **图例绑定**：图例识别覆盖率和绑定置信度；没有 GT 时明确写
   `not_applicable`，不伪造准确率。
4. **曲线结构**：保留历史 oracle-K 的像素轨迹 LR0.5/0.6/0.7、曲线加权 LR、
   Mean IoU 和任务延迟。
5. **峰位/QA**：有可对齐 GT 时报告峰位或 QA 通过率；没有 GT 时只报告峰输出
   是否存在及数量，不算“峰位准确率”。

实现位置：

```text
scripts/evaluate_agent_hybrid_hold90.py
scripts/evaluate_matcurvs_test100.py
```

两份脚本都保留旧字段，因此历史报告仍可对比。Hold90 继续输出旧的 oracle-K
总指标，同时在 `five_segment_summary.auto_k` 中单独输出真实自动 K。

### 1.2 冷缓存到底验证了什么

严格冷评测为每个 panel、自动 K 和 oracle-K 分别创建全新的
`MATCURVS_CACHE_ROOT`。评测会检查调用前目录是否为空、隔离目录中的语义缓存
是否确实写入、是否命中旧轨迹缓存。

`semantic_cache_hit=true` 需要区分两种情况：

- **历史暖缓存命中**：调用前隔离目录里已有文件；属于评测污染，计入
  `preexisting_cache_panels` 和 `cache_hit_panels`。
- **请求内复用**：一次 `extract_curves` 先做语义预检并写入当前空目录，后面的
  步骤读回这次刚生成的结果；计入 `request_local_semantic_reuses`，不冒充历史
  缓存。

因此，冷启动是否可信看三个字段：`preexisting_cache_panels=0`、
`trajectory_cache_hits=0`、`isolated_cache_namespaces_verified` 等于评测面板数。
只有这些条件同时成立，`cold_cache_verified` 才为 `true`。

### 1.3 本轮正式评测

#### Hold90 严格冷测

正式报告：
`eval/agent_hybrid_hold90_20261217/v93_hold90_final_20261220.json`。
该报告由本轮分片、串行恢复、marker 门禁、通用图路由恢复和 EIS 门禁结果合并；
旧历史报告没有被覆盖。

| 维度 | 本轮结果 | 口径 |
| --- | ---: | --- |
| 面板有效 / 错误 | `90/90` / `0` | 90 个面板均完成 |
| 自动 K exact | `55/90`（61.11%），MAE `0.60` | 不传人工曲线数，与 oracle-K 分命名空间 |
| oracle-K exact | `90/90`（100%） | 像素轨迹对照使用人工曲线数上限 |
| oracle-K panel LR0.5/0.6/0.7 | `70.00% / 49.43% / 25.85%` | 这是轨迹结构指标，不是自动 K 指标 |
| oracle-K 曲线加权 LR0.5/0.6/0.7 | `71.43% / 52.71% / 30.54%` | 203 条 GT 曲线 |
| Mean matched IoU | `0.562402` | oracle-K 像素轨迹 |
| x / y 轴标定 | `90/90` / `18/90` | x 轴有真实物理标定，不把 y 像素冒充物理量 |
| 有 tick GT 的 x 轴误差 | 均值 `0.006016`、中位数 `0.002546` | 61 个带人工 tick GT 的面板，归一化误差 |
| 图例绑定 | 46/90 面板有绑定，平均覆盖率 `0.371481` | 无图例人工 GT，状态为 `not_applicable`，不算标签准确率 |
| 峰输出 | 83/90 面板有输出，共 1080 个候选峰 | 无峰位数值 GT，状态为 `not_applicable`，不算峰位准确率 |
| 严格冷缓存 | `cold_cache_verified=true` | `preexisting_cache_panels=0`、`trajectory_cache_hits=0`、隔离命名空间 `90/90` |
| 端到端耗时 | 中位数 `12.0065 s`，均值 `14.6857 s` | 严格冷隔离 panel 运行 |

`request_local_semantic_reuses=90` 表示同一次 `extract_curves` 请求内复用刚写入空
隔离目录的语义结果，不是跨请求历史暖缓存；自动 K 与 oracle-K 两段均按此口径
计数。自动 K 的曲线数和 oracle-K 的像素轨迹必须分开引用，不能把 `LR0.5=70%`
说成自动提取准确率。

与 v92 基线
`eval/agent_hybrid_hold90_20261217/v92_hold90_merged_20261219.json`
按同 90 个面板逐项比较：`source`、`tool_status`、`coordinate_space`、x/y 标定
状态均为 90/90 一致，panel LR0.5 与 LR0.7 均为 90/90 一致；84/90 面板的匹配
IoU 完全一致，剩余 6 个面板有轻微 Plottracer 追踪非确定性，Mean IoU 因此从
`0.564482` 变为 `0.562402`（-0.21 pp）。LR0.6 在 88/90 面板不变，2 个面板
跨过阈值，使聚合 panel LR0.6 从 `50.35%` 变为 `49.43%`（-0.93 pp）。没有
路由或来源回归，但不隐藏这两项非确定性指标差异。

#### Test100 真实 HTTP/批量链路

当前正式报告：`eval/matcurvs_test100_v97_20261220.json`。本次通过运行中的
`http://127.0.0.1:8090` 提交 5 个批次（最多 4 个活动 job）并走 worker、MCP、
SSE/结果和 artifact 链路；全程未向工具传入人工曲线数。

| 维度 | 本轮结果 | 口径 |
| --- | ---: | --- |
| 有效 / 错误 | `100/100` / `0` | `ok=66`、`degraded=34` |
| 图型匹配 | `94/100` | 与 Test100 标注族比较 |
| 曲线数匹配 | `95/100`，MAE `0.06` | 全自动计数；v96 为 93/100、v94 为 92/100 |
| 自动计数来源 | `independent_lite_tracks=99`、`ocr_rietveld_roles=1` | 无人工 K |
| 坐标空间 | `x_real_y_pixel=74`、`real=24`、`pixel=2` | 保留真实坐标边界 |
| x / y 轴标定 | `98/100` / `24/100` | x 轴 98 个 ready；y 轴 24 个 ready |
| x 范围误差 | 可评估 98 个，中位数 `0.0113`，≤10% 为 90 个 | 用官方曲线范围两端近似，不是逐 tick GT |
| 图例文字集合召回 / 绑定覆盖率 | `0.0833` / `0.3825` | 无逐曲线“标签-像素”GT，不报绑定准确率 |
| 峰输出 / 对齐 x-QA | 86 个面板有峰输出；x-QA `11/12` | 只比较可对齐 x 任务，`y_at_x` 因坐标体系不同不计分 |
| 来源分布 | lite 65、Plottracer 30、trained foreground 4、Rietveld hybrid 1 | 最终 evidence source |
| trajectory cache 命中 | `0` | 结果行均为 `trajectory_cache_hit=false` |
| 总耗时 / 有效吞吐 | `602.576 s` / `6.026 s/张` | 5 批、最多 4 并发；不是单请求延迟 |
| 工具耗时 | 中位数 `0.737 s`，P90 `5.573 s` | `extract_curves` 单次调用 |

本次运行使用了 `--reuse-uploads`：复用服务器上已有的图片副本以缩短评测提交
时间，不是把整套缓存层都声明为严格冷启动；可以确认的是报告中的轨迹缓存命中
为 0，且自动计数模式为 100/100。Test100 当前仍有 10 个被标注的差异样本：
其中包含若干评测标签与图面语义不一致的样本、无数值刻度坐标轴的合理限制，
以及少量真实曲线数/图型残余问题（如 noisy XRD 部分轨迹和 CV 图型识别）。
Test100 没有逐曲线像素轨迹 GT 和逐
刻度 GT，因此不能从该报告计算 LR/IoU 或真实 tick 误差，也不应把它外推成
Hold90 的轨迹精度。

v97 相对 v96 新增两条通用后处理规则：相同占位图例身份的近同一轨迹去重，
以及 XRD 稀疏峰点碎片并入密集基线的单曲线合成；同时让 trained-foreground
分支与 Plottracer 共用同一质量过滤器。v97 没有新增曲线数误伤，保持
`family_match=94/100`、`real_x_ready=98/100`，平均延迟与 v96 基本一致。

## 2. 八类独立专业分析器

`agent/analyzers/` 把原先集中在大函数中的图型差异拆成独立模块。旧
`analyze_curve_file` / `analyze_image` 扁平字段保持兼容，
`chart_analyzer` 在结果中追加统一的 `family_analysis` 契约。

统一契约字段：

```text
schema_version
family / analyzer_id / analyzer_version
input_requirements   # 每项写明是否必需、是否满足、证据
measured_metrics     # 该类图真正有物理意义或可审计的指标
refusals             # 缺条件时明确拒绝什么，不用默认值硬凑
limitations          # 行业边界与当前实现的限制
research_readiness   # 规则分流的科研可用性摘要
```

模块映射：

| 图型 | 模块 | 关键输入与输出 | 缺条件/边界 |
| --- | --- | --- | --- |
| XRD | `agent/analyzers/xrd.py` | 真实 2θ、候选峰、Bragg d 间距、Scherrer | 未标定不报物理角度；只从渲染图给峰位，不等于 Rietveld |
| Raman | `agent/analyzers/raman.py` | 峰位、D/G、height/area、基线方法 | 无机材料低波数峰不自动解释为 D/G |
| XPS | `agent/analyzers/xps.py` | 结合能、候选峰、峰高、可选分峰结果 | 峰高不是积分面积；价态比例需分峰、灵敏度因子和化学约束 |
| EIS | `agent/analyzers/eis.py` | Nyquist 几何指标、可选 Randles-CPE | 无真实 Z'/Z'' 时拒绝 Rs/Rct；无频率时拒绝电路拟合 |
| GCD | `agent/analyzers/gcd.py` | 曲线几何、显式充放电支路容量与效率 | 缺真实时间轴、电流、质量或单位时拒绝容量换算 |
| CV | `agent/analyzers/cv.py` | 电势窗口、电流与曲线几何 | 可逆性需峰对拟合和扫速序列，不能凭单曲线声称 |
| UV-Vis | `agent/analyzers/uvvis.py` | 波长范围、吸收/透过/反射特征 | Tauc 带隙需模式转换、线性区和拟合检查，不由单图自动替代 |
| SEM/TEM | `agent/analyzers/micrograph.py` | 颗粒/边缘/纤维统计、比例尺状态 | 无可靠比例尺时只给像素统计，不报 μm 粒径 |

未知图型回退到 `FamilyAnalyzer`，同时保留原始 `source_family`，不会把通用
结果伪装成某个专业图型。专业分析器的 `degraded`、`needs_review`、
`insufficient_input`、`error` 会传递到 `analysis_contract`，不会出现“工具成功
但数据不可用于定量、外层却标成 ok”的静默升级。

## 3. 人工复核 → 不可变修正版本 → 训练数据

人工复核不再只记录“接受/修改/拒绝”的状态；当复核者提交结构化修正时，
系统生成不可变的新版本 artifact，并写入训练清单。

### 3.1 支持的结构化修正

```text
axis_mapping      # linear / log10；可给两轴刻度或斜率截距
legend_bindings   # 1-based curve_index → 样品/曲线名称
enabled_curves    # 保留哪些曲线，1-based
peaks             # 逐曲线的峰位、相对强度、检测置信度
family            # 人工确认的图型
material_context  # 样品、化学式、说明等上下文
notes             # 复核备注
```

接口保持原有入口：

```text
GET  /v1/reviews/{review_id}
POST /v1/reviews/{review_id}/decision
```

`POST` 的 `corrections` 会先经过 schema、索引、坐标和路径边界校验，再写入
审核决策。校验失败时不会留下“决策已写、修正没落盘”的半状态。

### 3.2 不可变版本与培训记录

实现位置：`agent/review_revision.py`。

输出目录：

```text
data/reviews/corrected/<review_id>/<revision_id>/
├── extraction.corrected.json
├── training_record.json
└── revision.json
```

关键约束：

- 父 artifact 只读，记录父文件 SHA-256；修正完成后再次核对父文件未变；
- 相同 `review_id`、父文件哈希和修正内容重复提交时返回同一个 revision，
  不重复造训练样本；
- 修正版本登记到项目 artifact store，并附加父 artifact、父哈希、复核人和
  revision 元数据；
- 每条修正追加到 `data/reviews/training_manifest.jsonl`，标记
  `split=human_reviewed`、`use_for_training=true` 和
  `original_evidence_preserved=true`；
- 该训练记录是“人工确认过的证据”，不会把自动降级结果直接升级为无审查训练
  样本。

前端由 `web/assets/mat-ai-research-readiness.js` 和
`web/assets/mat-ai-theme.css` 提供结构化修正编辑器。页面显示回复后生成的新
revision、父文件 SHA-256 前 12 位和 artifact 链接；动态内容均通过
`textContent` 写入，不使用 `innerHTML`。

## 4. 高价值定量分析

### 4.1 XPS：背景与多峰拟合

实现位置：`agent/xps_analysis.py`，MCP 入口为
`analyze_curve_file(task="xps_deconvolution")`。

能力：

- 背景：`none`、`linear_endpoints`、Shirley-like、`tougaard` 近似、
  `percentile_10`；
- 峰形：Gaussian、Lorentzian、pseudo-Voigt；
- 约束多峰最小二乘拟合，输出每个峰的峰位、FWHM、面积、面积占比、残差、
  R² 和分量范围；
- 可给 `x_ranges` 为每个分量指定初始窗口，避免自由拟合把噪声拆成假峰。

边界：

- 面积占比是所选模型和基线下拟合得到的面积分数，不是自动的原子百分比，
  也不自动等于价态比例；要换算原子比仍需灵敏度因子、仪器传输函数和化学约束；
- 如果输入是 `x_real_y_pixel`，pixel y 只做方向反转用于峰形拟合，结果保持
  `degraded`、`review_required=true`，不会把像素强度升级成可定量峰面积；
- 没有真实结合能横轴、峰数不足或拟合不收敛时拒绝或降级，不输出伪峰面积。

### 4.2 EIS：Randles-CPE 等效电路候选

实现位置：`agent/electrochem_metrics.py` 的 `fit_randles_cpe`，可在
`analyze_curve_file` 中通过 `task="eis_metrics"` 和 `frequency_hz` 启用。

模型：

```text
Z = Rs + 1 / (1/Rct + Q * (j * omega)^n)
```

当每个点都有正频率、至少 7 个有限点且真实 Z'/Z'' 坐标存在时，输出
`Rs / Rct / Q / n`、复阻抗拟合残差、R²、参数边界和 `ok`/`needs_review`。
频率不足、频点长度不一致、无真实坐标或拟合不可靠时明确拒绝或标记复核。
Randles-CPE 是候选模型，不代表唯一电化学机理。

### 4.3 GCD：支路容量与效率

实现位置：`agent/electrochem_metrics.py` 的 `calculate_gcd_branches`，由
`analyze_curve_file` 的 `current_a`、`sample_mass_g`、`time_unit`、
`voltage_unit`、`voltage_range`、`x_ranges` 和 `branch` 控制。

- `branch=both` 要求 `x_ranges` 明确给出充电区间和放电区间；
- 比容量按 `C = |I| * Δt / (3.6 * m)` 计算，单位 mAh/g；
- 有真实电压轴时给出能量密度和能量效率；库仑效率按选定的放电容量 / 充电
  容量计算；
- 缺电流、质量、时间单位或支路区间时返回 `insufficient_input`，不再把整条
  充放电曲线的总积分冒充可逆容量。

### 4.4 SEM/TEM：纤维统计与比例尺

实现位置：`agent/micrograph_fibers.py`，入口
`analyze_image(mode="fibers")`。

流程：

1. 灰度归一化与高斯平滑（`sigma=0.8`，避免粗亮纤维双边缘被重复计数）；
2. 多尺度 Frangi ridge 响应；
3. Otsu 阈值、连通域和细长目标筛选；
4. 输出纤维数、被边界截断数、长度/宽度像素统计（D10/D50/D90/mean）、
   长宽比和 0–180° 取向直方图/对齐度。

有可靠比例尺时，长度和宽度换算到 μm/nm；没有比例尺、空图、全黑图或尺寸
小于 16×16 时，分别给出 `degraded` / `insufficient_input` 和
`review_required=true`，不会输出假物理长度。

### 4.5 本地 CIF XRD 物相匹配

实现位置：`agent/xrd_phase_match.py` 和 MCP 工具
`materials-calc:match_xrd_phases`。

输入观测峰位（可带相对强度）、可选的候选化学式和峰位容差；工具用
`pymatgen` 计算本地已审核 CIF 的理想 Cu Kα 粉末谱，根据区间内
observed→reference 命中、强参考峰覆盖和位置残差排序候选，并返回
`phase_id / formula / phase / space_group`、匹配明细、分数、top1-top2
margin、歧义原因和扩展误差。

明确边界：

- 当前项目本地静态库只有 **3 个可用真 CIF**：`NaCl`（rock-salt）、
  `Si`（diamond）、`SiO2`（alpha-quartz）；另有通过审核 API 上传的 CIF 可合并
  到本地检索。库规模有限，零候选不代表样品没有晶体相；
- 低分或候选接近时返回 `needs_review`，不煽动式地“唯一鉴定物相”；
- 匹配只对理想峰位，未包含固溶体、择优取向、仪器展宽、应变和实验条件；
- 不默认查询 Materials Project。Materials Project 仍须显式指定数据源和
  `material_id`，并单独承担 key 配置与联网边界。

## 5. 共享并发准入、可观测性和安全保留策略

### 5.1 共享服务队列

实现位置：`agent/service_queue.py`。

OCR、Plottracer 和本地 VLM 使用跨进程文件锁槽位，默认每个服务 1 个 slot，
可通过环境变量调整。等待超时返回可重试的 `ServiceQueueTimeout`，记录
wait/run 时间、`queue_timeout_rate` 和错误数；`/metrics` 与
`/metrics/prometheus` 暴露最近 24 小时的 P50/P95、超时率和队列槽位。

入口接入：

```text
mcp_servers/matcurvs_tool.py       # OCR 与 VLM
matcurvs_patch/plottracer_adapter.py  # Plottracer
```

模型常驻在持久服务中属于运行时预热，不等于曲线结果缓存；严格冷评测仍要求
每个 panel 使用空缓存命名空间。

### 5.2 缓存、artifact、伪标签保留策略

实现位置：`agent/retention.py`、`scripts/maintenance_cleanup.py`。

- 默认动作是 dry-run，只规划不删除；
- 最小年龄 7 天，支持按字节上限从最旧文件开始选择；
- 仅允许 `matcurvs_outputs`、`pseudo_labels` 和显式确认的 `artifacts`；
- 上传、文档、作业、复核、ELN、papers 和 training_runs 均在保护根目录；
- symlink 不跟随、不删除；路径必须位于项目根目录内；
- 真正删除 artifact 需要同时传 `--artifact-days` 和
  `--allow-artifact-delete`，防止缓存清理误伤科研资产。

本轮 dry-run 可回收约 0.01 GiB，主要是 `.pytest_cache`、`__pycache__` 和超过
7 天的 job-result 状态文件；没有删除任何 artifact、上传、文档或训练数据。

## 6. 代码解耦与官方差异标记

本轮将八类分析器从通用图表契约中拆到 `agent/analyzers/`：

```text
agent/analyzers/base.py
agent/analyzers/registry.py
agent/analyzers/xrd.py / raman.py / xps.py / eis.py / gcd.py / cv.py / uvvis.py / micrograph.py
```

`agent/chart_analyzer.py` 保留旧返回字段，同时追加 `family_analysis`，旧调用方
无需改参数。新增模块均带
`##20261220 qing.zhou [PROJECT-ONLY]` / `[SCIENTIFIC-ANALYSIS]` 等标记，和
官方 MatCurvs 源码的边界清晰。

`mcp_servers/matcurvs_tool.py` 是本项目最大的高风险单体文件（约 1.86 万行），
包含曲线计数、OCR、语义绑定、Plottracer、缓存、导出和多种兜底。直接在
一次改动中机械搬运会扩大回归面，因此本轮只做低风险解耦、性能/安全接入和
评测口径修正，不进行粗暴重构；后续拆分顺序记录在
[CODEBASE_SIMPLIFICATION_AND_MARKERS.md](CODEBASE_SIMPLIFICATION_AND_MARKERS.md)。

## 7. 凭据脱敏、扫描和安全清理

实现位置：`agent/secret_safety.py`、`scripts/scan_secrets.py`、
`scripts/maintenance_cleanup.py`。

### 7.1 脱敏

在 trace、错误、job payload、artifact metadata 持久化前统一脱敏：

- 当前环境里的非占位 secret 值；
- `Bearer ...`、`X-API-Key`、`api_key=...` 等 credential 形态；
- URL 中的 `user:password@host`；
- 字典里 key 为 token/password/secret/authorization 的值；
- 脱敏是字符串边界处理，不改变非敏感数值和来源字段。

### 7.2 扫描结果

扫描脚本只输出路径、行号、命中类型和长度，不打印值。本轮扫描 6 条命中：

- 3 条是 `agent/tests/test_platform_reliability.py` 的刻意假值测试夹具；
- 2 条是 `deploy/docker-compose.yml` 的 `${...}` 环境变量引用；
- 1 条是 `data/runtime/security.env` 的真实运行时 secret，文件权限为 `600`。

**必须由用户手动处理**：该运行时环境里的 Materials Project API Key 已在历史
对话中出现过，本项目不能吊销或验证它是否仍有效；请登录 Materials Project
控制台轮换旧 key，更新本机 `data/runtime/security.env`，不要把新 key 发到
聊天或提交到代码仓库。扫描报告不包含 key 值。

### 7.3 安全清理脚本修复

`scripts/maintenance_cleanup.py` 独立执行时曾缺少项目根目录的 `sys.path`
注入，导致 `ModuleNotFoundError: agent`。本轮已补上与其他脚本一致的根目录
导入和 `# noqa: E402` 标记；当前 dry-run 正常，下一步只有在确认目录范围和
保留策略后才手动执行 `--apply`。

## 8. 验证命令与当前结果

### 8.1 自动测试与语法检查

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
PY=/root/autodl-tmp/local-llama/venv/bin/python

$PY -m py_compile agent/analyzers/*.py \
  agent/chart_analyzer.py agent/xrd_phase_match.py agent/xps_analysis.py \
  agent/electrochem_metrics.py agent/micrograph_fibers.py \
  agent/review_revision.py agent/materials_metrics.py agent/api.py \
  agent/trace_store.py agent/secret_safety.py agent/service_queue.py \
  agent/retention.py mcp_servers/materials_calc.py \
  mcp_servers/matcurvs_tool.py scripts/evaluate_matcurvs_test100.py \
  scripts/evaluate_agent_hybrid_hold90.py scripts/scan_secrets.py \
  scripts/maintenance_cleanup.py

$PY -m pytest -q agent/tests
node --check web/assets/mat-ai-research-readiness.js
node --check web/assets/mat-ai-rich-text.js
```

本轮最终全量回归结果：`512 passed`（4 个第三方/warning 提示，无失败）。本轮额外
修复了测试队列隔离：`agent/tests/conftest.py` 为所有单测设置临时
`MATERIAL_AGENT_SERVICE_QUEUE_ROOT` / `MATERIAL_AGENT_SERVICE_QUEUE_DB`，避免
VLM 降级单测向真实 `service_queue.db` 写合成错误事件。

### 8.2 本地栈和 MCP 协议

```bash
bash scripts/local_stack.sh restart local
$PY scripts/check_mcp_stack.py
```

当前 7/7 MCP Server 健康，共 **41 个工具**；`materials-calc` 为 13 个工具，已
包含 `match_xrd_phases`。最终 `scripts/agent_smoke_matrix.py` 结果为
`registry_tools=41`、`cases=41`、`passed=23`、`failed=0`、`skipped=18`；
跳过项是网络、重任务、写操作或需要预置实验记录的用例，按设计不强行执行。

### 8.3 本轮补充的路由与 marker 回归修复

真实图回归暴露的三个边界问题已在本轮收尾修复，并进入定向回归测试：

1. `mcp_servers/matcurvs_tool.py` 从 `_LITE_FIRST_FIGURE_KINDS` 移除
   `generic_curve`。通用连续图不再无条件走 lite 快路径先返回，而是先走完整
   Plottracer/证据融合；lite 仍作为融合候选保留。
2. 新增 `_lite_marker_early_route_allowed()`：只有明确散点图
   （`scatter_plot`、`scatter`、`generic_scatter`）允许 marker-only lite
   早退；EIS、谱图和通用图等歧义图型若 lite 返回 marker-like 结果，必须继续
   走完整证据链，并记录 `marker_requires_evidence_fusion`。
3. `matcurvs_patch/lite_engine.py` 的 `_is_discrete_marker_profile()` 增加
   中心间距约束 `median_gap >= max(2.0, diameter * 0.8)`，防止密集竖线/参考棒
   被当成分散 marker 而产生上下边界锯齿轨迹。

新增测试覆盖：
`test_dense_vertical_strokes_do_not_pass_as_discrete_markers`、
`test_generic_curve_keeps_strong_route_before_lite_fast_path` 和
`test_ambiguous_marker_charts_require_full_evidence_chain`。

### 8.4 仍需人工复核的边界

- 自动 K 与曲线追踪仍会受低对比度、虚线、重合峰、图例遮挡影响；自动 K 结果
  和像素域 LR 必须如实报告，不能用 oracle-K 冒充自动能力；
- Hold90 没有图例人工 GT 和峰位数值 GT，因此只报告覆盖率与峰输出存在性，
  不计算标签/峰位准确率；
- XPS 定量需要真实能量轴、背景、峰形、灵敏度因子和化学约束；EIS 需要频率轴
  与明确的电路假设；GCD 需要电流、质量和支路定义；SEM 需要可靠比例尺；
- 本地 CIF 库当前只有 3 个真 CIF，物相匹配是“本地库证据排序”，不是全球物相
  鉴定；
- 规则可用性等级用于工程分流，不是概率校准模型，也不替代原始谱图、仪器校准
  和材料专家判断。

## 9. 2026-12-21 补充：图谱正确性回归、PDF 门禁与 range-aligned 评测

### 9.1 确定的问题与通用修复

本轮针对“样例画得不如之前准”的反馈做了链路排查，发现的问题都不是单图特判，
而是通用规则：

1. **XRD 参考卡误绑定**：`_bind_series_labels()` 的 `image_width` 缺省时触发
   `TypeError`，且 PDF#/JCPDS 参考卡参与图例颜色绑定。已统一使用
   `canvas_width`，并在绑定前排除参考卡（只保留
   `xrd_reference_comparison.reference_cards`）。样例 `fb1e..._4.jpg` 现在输出
   `BCCR / Commercial FeO / BCCR@Fe`，不再用参考卡命名 CSV。
2. **PDF 无轴示意图门禁**：`extract_pdf_figure_curves()` 增加定量轴证据门禁；
   无数值轴刻度的 panel 输出 `status=not_chart`、`n_curves=0`，清空曲线且不
   生成 CSV/XLSX/overlay，原始候选保留在 `gate_raw_curves` 审计。示例论文
   15 个 panel 中 12 个示意图被拦截，3 个真实定量 panel 保留。
3. **range-aligned 公共图框解析**：`_frame_from_annotation()` 优先使用人工
   `x_axis_line` / `y_axis_line`，检查方向与长度，tick 位置只沿自身轴回退，
   避免 y=0 标签或 OCR 短片段撑大图框；评测输出按
   `annotation_axis_frame` / `prediction_frame_fallback` / `image_fallback`
   分层汇总。
4. **端点裁剪重复执行**：`_normalize_curve_pixel_fields()` 在标定入口与坐标
   映射被调用两次且非幂等，导致曲线起点先裁 4 点再裁 4 点；同时 burst 的
   “平滑窗口”阈值 `0.28*span` 过宽，把真实平段+陡升阶梯当成坐标轴残留。
   已改为幂等（`pixel_fields_normalized`），并收紧为 `0.08*span` /
   `0.02*span` 的平滑判定，保留 `endpoint_artifacts_trimmed` 审计。

### 9.2 Hold90 双口径量化结果

评测条件：90/90 面板有效、0 错误、203 条 GT；`--no-auto-k`（oracle-K）；
每面板独立空 `MATCURVS_CACHE_ROOT` 冷启动；同时报告 native 与 range-aligned。

| 指标 | v94（修复前，当前代码冷启动） | v95（修复后冷启动） | 变化 |
| --- | ---: | ---: | ---: |
| native panel LR0.5 / LR0.6 / LR0.7 | 68.52% / 48.65% / 24.52% | 69.72% / 49.57% / 24.52% | +1.20 / +0.93 / 0 pp |
| native 曲线加权 LR0.5 / 0.6 / 0.7 | 70.44% / 51.23% / 29.06% | 71.92% / 52.22% / 29.06% | +1.48 / +0.99 / 0 pp |
| native Mean matched IoU | 0.5582 | 0.5621 | +0.0039 |
| range-aligned panel LR0.5 / 0.6 / 0.7 | 58.04% / 34.89% / 9.26% | 58.59% / 35.44% / 9.26% | +0.56 / +0.56 / 0 pp |
| range-aligned 曲线加权 LR0.5 / 0.6 / 0.7 | 58.62% / 36.95% / 9.85% | 59.11% / 37.44% / 9.85% | +0.49 / +0.49 / 0 pp |
| range-aligned Mean matched IoU | 0.5037 | 0.5075 | +0.0037 |

v95 相对 v94：native LR0.5 提升 3 个 panel、下降 0 个；range LR0.5 提升
1 个、下降 0 个；平均 IoU 10 个提升、3 个轻微下降（最大 -0.0066，不跨 LR
阈值，符合既往记录的 Plottracer 轻量非确定性）。分层结果：人工轴线框
61 panel / 119 条 GT（range LR0.5 59.84%，IoU 0.5285）；预测图框回退
29 panel / 84 条 GT（range LR0.5 55.98%，IoU 0.4632）；整图回退 0。

口径说明：

- `native` 保留原图绝对位置与边距，是历史主指标；
- `range-aligned` 通过统一 plot frame 映射到 512×512，只衡量绘图区内部结构
  一致性，不等于物理坐标精度；
- v93 的 70.00% 属于旧代码/旧缓存基线；v95 是当前代码冷启动结果，较 v94
  提升，但不应宣称超过所有历史版本；
- 本次 4 个 shard 并行运行，单面板耗时中位数 7.31 s、均值 11.22 s 受并发
  影响，不与顺序运行的 v94 耗时直接比较；自动 K 指标未在本次 `--no-auto-k`
  中评估。

### 9.3 验证记录

- 全量测试：`563 passed, 4 warnings`（含新增端点裁剪幂等、阶梯起点保留、
  审计保留、PDF 门禁与 range-aligned 图框解析测试）；
- 样例复跑：`fb1e..._4.jpg` 曲线/CSV 名称正确；PDF 论文 15 panel 中 12 个
  `not_chart`、3 个定量 panel 保留；
- 正式报告：`eval/agent_hybrid_hold90_20261217/v95_hold90_merged_20261221.json`。
- 运行环境提示：PDF 重跑时 GPU 显存完整性门禁报 `gpu_memory_integrity_failed`，
  视觉分类/计数按既有设计降级到确定性 CV；这是已登记的 GPU 硬件/显存故障
  （见 `KNOWN_ISSUES_AND_FIX_REGISTER.md` 第 28 节），不是本次代码回归。
