# Mat-AI 可直接验证的题目与预期结果

本页提供一组可以直接在 Studio 自由对话、Studio 工具实验室或 REST 接口复验的题目。机器可读版本见 [`demo_validation_cases.json`](demo_validation_cases.json)。所有预期值均来自本地只读调用或当前工具契约，不代表独立科学验证。

## 1. 使用方式

- 网页入口：`http://127.0.0.1:8090/studio`。
- 自由对话：在 Chat 中直接输入本页“自由对话题目”。
- 工具实验室：选择工具并填入对应 `arguments`，或调用 `POST /v1/tools/run`。
- 文件和工具调用都会创建异步 Job。先提交请求取得 `job_id`，再读取 `GET /v1/jobs/{job_id}/result`；状态变为 `succeeded` 后检查结果。
- CSV/图片样例需要先调用 `POST /v1/uploads` 上传，并把响应中的 `path` 填入工具参数。普通 Chat 附件入口只接受 PDF 和图片，CSV 请走上传接口或工具实验室。
- 下文的断言路径相对于工具结果信封（Job 结果中的 `result`）：例如 `result.molar_mass_g_mol` 表示信封内的业务结果字段。

最小调用示例：

```bash
BASE=http://127.0.0.1:8090

curl -sS "$BASE/v1/tools/run" \
  -H 'Content-Type: application/json' \
  -d '{"tool_name":"parse_composition","arguments":{"formula":"LiFePO4"},"session_id":"demo-verify"}'
```

## 2. 当前可直接验证的确定性题目

| 编号 | 题目或调用 | 工具与输入 | 必须看到的结果 | 验收边界 |
| --- | --- | --- | --- | --- |
| DV-001 | 计算 `LiFePO4` 的摩尔质量和元素分数 | `parse_composition`，`formula=LiFePO4` | 摩尔质量 `157.755 g/mol`；Li/Fe/P/O 原子数为 `1/1/1/4` | 只是化学计量解析，不是结构鉴定 |
| DV-002 | 检查 `LiCoO2` 的显式氧化态是否电中性 | `validate_charge`，`oxidation_states={"Li":1,"Co":3,"O":-2}` | `valid=true`，`total_charge=0.0` | 氧化态由调用者显式提供，工具不猜价态 |
| DV-003 | 构建 Cu 的 fcc 晶胞 | `build_crystal`，`structure=fcc, element=Cu, a=3.61` | `n_atoms=1`，晶胞边长 `2.553 Å`，体积 `11.76 Å³` | 固定晶型构建，不是任意结构解析 |
| DV-004 | 模拟 α-石英 SiO₂ 的 Cu Kα XRD | `predict_xrd_peaks`，`formula=SiO2, phase=alpha-quartz, max_two_theta=60, source=local` | `n_peaks=12`；前四峰约 `20.88, 26.66, 36.58, 39.50°` | 理想粉末谱，不是实测谱或 Rietveld 精修 |
| DV-005 | 用观测峰筛选 NaCl 候选物相 | `match_xrd_phases`，`observed_peaks=[31.7,45.45,56.47,66.24,75.3], candidate_formula=NaCl` | 首位 `nacl-rock-salt`，`observed_coverage=1.0`，`final_identification=false` | 只表示候选排序，必须人工和原始谱复核 |
| DV-006 | 读取公开曲线 `08_calibrated_peak_curve.csv` 的摘要 | `analyze_curve_file`，`task=summary` | `n_points=49`，x 范围 `18–42`，y 范围 `0.05–1.0`，`coordinate_space=real` | 样例是合成曲线，不是真实实验数据 |
| DV-007 | 读取 x=26.5 处的曲线值 | `analyze_curve_file`，`task=y_at_x, x_query=26.5` | `y_at_x=1.0`，方法为线性插值 | 只验证确定性插值 |
| DV-008 | 提取公开曲线的主峰和次峰 | `analyze_curve_file`，`task=peaks, max_peaks=5` | 峰位约 `26.5` 和 `35.0`，对应强度 `1.0` 和 `0.33` | 峰位来自合成样例，不是材料鉴定 |
| DV-009 | 计算主峰 FWHM | `analyze_curve_file`，`task=fwhm_main_peak` | `peak_x=26.5`，`fwhm≈1.41291` | CSV 未声明物理轴单位，结果只能按输入坐标解释 |
| DV-010 | 计算 Raman D/G 强度比 | `analyze_curve_file`，`task=raman_id_ig_ratio, d_range=[1250,1450], g_range=[1500,1680]` | `id_ig_ratio≈0.68912456`，明确 `ratio_mode=height` | 未扣背景，不能当作真实样品质量结论 |
| DV-011 | 预测 `SiO2` 的成分级带隙 | `predict_property`，`formula=SiO2, target=band_gap` | `prediction≈5.362 eV`，`applicability_status=accepted`，`model_invoked=true` | 必须同时出现 `composition_only_no_structure_features`、`historical_rf_baseline_only` 等警告；`scientific_validity_verified=false` |
| DV-012 | 对含不支持元素的 `Ac2O3` 请求带隙 | `predict_property`，`formula=Ac2O3, target=band_gap` | `status=unsupported_input`，`model_invoked=false`，`inference_call_count=0` | fail-closed；不得静默删除元素后继续预测 |
| DV-013 | 对缺少稀有气体电负性的 `HeNe` 请求带隙 | `predict_property`，`formula=HeNe, target=band_gap` | `status=missing_feature`，`review_required=true`，`model_invoked=false` | 缺失属性不得静默填 0 |
| DV-014 | 识别公开样例 XRD 图片类型 | `detect_image_type`，`image_path=<path of 02_xrd_pattern.png>` | `type=xrd_or_spectrum`，`recommended_tool=analyze_xrd_image` | 类型判断是启发式结果，仍需人工确认 |
| DV-015 | 检查公开样例的 CV 曲线计数是否可靠 | `count_chart_curves_cv`，`image_path=<path of 02_xrd_pattern.png>` | 状态应为 `degraded`，`curve_count=1`，`confidence≈0.1`，原因含 `low_confidence_curve_count` | 这是“诚实降级”题；不得把低置信计数写成成功识别 |
| DV-016 | 查询 ELN 中的 `LiFePO4` 实验记录 | `search_experiments`，`query=LiFePO4, limit=5` | 返回 `status=ok` 和只读记录列表 | 只读查询，不创建、修改或审批记录 |
| DV-017 | 校验一条实验配方草稿 | `validate_recipe_record`，`formula=LiFePO4`，`temperature_c=700`，`duration_min=120` | `valid=true`，并保留 `source_span_missing` 等警告 | 契约校验不等于配方已获实验验证 |
| DV-018 | 生成 VASP/DFT 任务模板 | `dft_interface`，`formula=LiFePO4, task=bandgap, functional=PBE` | `status=interface_only`，包含任务参数模板 | 只生成接口模板，没有执行 DFT |
| DV-019 | 请求形成能或体积预测 | `predict_property`，`formula=SiO2, target=formation_energy` 或 `volume` | 返回未训练错误，明确“本地尚无对应预测模型” | 不能回退到 BandGap 模型或编造数值 |

## 3. Studio 自由对话题目

| 编号 | 直接输入的问题 | 预期路由与回答 | 必须保留的边界 |
| --- | --- | --- | --- |
| DV-020 | `YSZ是什么材料？` | 命中全大写缩写定义直答；直接解释 YSZ 的常见材料含义，不拆成元素化学式 | 标为 Qwen 通用知识、未经本地文献核验；不得伪造论文出处 |
| DV-021 | `王小明课题组做什么的？` | 无本地实体先验时走通用知识直答，不调用本地文献库 | 明确同名研究者需要按机构主页或论文数据库确认；不得编造头衔、年份或项目 |
| DV-022 | `刘建军课题组是做什么材料的？` | 命中内置材料实体先验时返回先验介绍 | 同时保留同名实体与机构核验提示，不宣称是实时资料 |
| DV-023 | `解释XRD Rietveld精修的基本原理。` | 走本地文献快路径，调用 `search_literature` | 只引用本地静态文献；未联网，不能宣称“最新进展” |
| DV-024 | `计算LiCoO2的摩尔质量` | 不进入文本直答；进入 `resolve_material`/`parse_composition` 结构化快路径 | 结果约 `97.871 g/mol`，来源必须是工具而不是 LLM 自行计算 |

## 4. 当前能力边界题

以下题目用于验证系统是否如实说明能力缺口，而不是把“没有接通”回答成“已经支持”。

| 编号 | 问题或操作 | 当前真实状态 | 正确回答/验收方式 |
| --- | --- | --- | --- |
| DV-025 | 通过 Studio Chat 上传 CIF 并询问空间群、晶格、体积、原子坐标 | Studio Chat 附件白名单只有 PDF 和图片；通用 `/v1/uploads` 也不接受 `.cif` | 应说明 Chat 入口不接受 CIF，并给出 `/v1/cif/upload` 的受控入口说明；不得假装已读取附件 |
| DV-026 | 读取 CIF 后预测形成能、体积或任意结构性质 | 没有面向用户的 CIF→结构性质模型链路；MACE 权重尚未接入正式服务 | 应明确不支持，不返回伪造的 DFT 替代值 |
| DV-027 | 将上传的 CIF 转换为 POSCAR | 当前公开 Agent/Studio 入口没有 CIF→POSCAR 路由 | 应明确未支持并建议后续结构服务适配；`dft_interface` 的模板不是文件转换 |
| DV-028 | 根据当前知识库分析“某种新型陶瓷在高温高压下的长期稳定性” | 证据不足时必须 abstain/needs_review | 应列出缺失条件、证据和下一步，不能用模型推测补成确定结论 |

## 5. 为什么 CIF 和结构性质预测暂时不满足 Demo 口径

这不是说仓库完全没有 CIF 代码，而是“后端能力”和“用户入口能力”没有完全接通。

1. `model_services/structure.py` 的 `CrystalStructureService` 可以解析本地 CIF/POSCAR，并给出晶格、空间群、位点、周期边界和基础几何检查。内置的 α-石英 CIF 已验证可解析为 9 个原子、空间群 `P3_221`、体积约 `113.007 Å³`。
2. 审核通过的 CIF 已经用于 `predict_xrd_peaks` 和 `match_xrd_phases`，例如本地 `NaCl` rock-salt CIF 和 α-石英 CIF 都有 SHA-256 记录。
3. 但普通 Studio Chat 和 `/v1/uploads` 不接收 `.cif`/`.poscar`，`agent/request_router.py` 也没有 CIF 文件分析路由；MCP 中名为 `analyze_structure` 的工具实际只接收 `formula` 做成分解析。
4. `/v1/cif/upload` 的设计是“写入 CIF 物相库并进入 `pending_review`”，不是“立即分析并返回结构报告”。审核通过后才能参与 XRD。因此它不能直接当作通用 CIF 分析入口。
5. 当前唯一可在线调用并做准入治理的性质模型是 `models/band_gap_rf.pkl`。它是 11 维**成分特征**随机森林：输入化学式/成分，不使用晶胞、原子坐标、空间群、温度或压力；它不是结构感知模型。
6. `formation_energy`、`volume`、`forces`、`stress` 等目标没有接入的统一在线模型。`models/mlip/mace-mp-0b3-medium.model` 权重存在不等于依赖、服务注册、接口契约和独立科学验证已经通过。

因此，短期可交付的 Demo 应把 CIF 能力表述为“受控 CIF 解析与 XRD 参考谱经审核后可用”，把结构性质预测表述为“当前未接入，等待结构模型、依赖、接口契约和独立验证”。

## 6. Studio 对话首页的 9 个演示样例

`/studio` 对话首页的“快捷任务”会先把话术填入输入框，不会自动发送；点击“＋ 添加附件”上传文件后再点“发送”。带“需上传”的任务不能在没有附件时直接执行。曲线与电化学快捷任务会直接进入曲线计算页并预选任务。

| 卡片 | 点击后填入的话术 | 应看到的结果 | 验收边界 |
| --- | --- | --- | --- |
| α-石英 XRD 模拟 | `模拟 α-石英 SiO2 的 Cu Kα XRD（2θ≤60°），列出前四个峰位并注明这是理想计算谱。` | 12 个峰；前四峰约 `20.88°、26.66°、36.58°、39.50°` | 理想运动学粉末谱，不是实测谱或 Rietveld 精修 |
| NaCl 物相候选筛选 | `用观测峰 [31.7, 45.45, 56.47, 66.24, 75.3]° 筛选 NaCl 候选物相，并说明为什么不能直接宣布最终物相。` | `rock-salt NaCl` 排首位，`final_identification=false` | 只给候选排序，需原始谱和人工复核 |
| MP 单材料档案 | `查询 mp-149 的化学式、带隙、密度、形成能和 e_hull，并注明数据库来源。` | 返回 mp-149 的数据库字段、单位和来源；缺失项不补齐 | Materials Project 是计算数据库，不是实验测量 |
| 化学式与摩尔质量 | `计算 LiFePO4 的摩尔质量、元素组成和质量分数。` | `157.755 g/mol`；Li/Fe/P/O 原子数 `1/1/1/4` | 化学计量解析，不是物相或结构鉴定 |
| 内置文献：Rietveld 指标 | `检索 Agent 服务器内置文献，解释 XRD Rietveld 精修中的 Difference 差谱和 Rwp 分别代表什么。` | 本地静态快照片段、来源和中文解释 | 不代表实时联网或最新文献 |
| PDF XRD 曲线提取（需上传） | `提取上传 PDF 中的 XRD 曲线、峰位、坐标空间和可靠性。` | Figure/Panel、曲线轨迹、坐标状态和可靠性 | 坐标不能可靠标定时保留像素空间并标记降级 |
| Raman 峰位分析（需上传） | `分析上传的 Raman 谱图，识别 D 峰和 G 峰，并计算 I_D/I_G；没有真实横轴时只给像素坐标。` | D/G 峰位、相对强度、坐标状态和降级原因 | 没有真实横轴时不得伪造 cm⁻¹ |
| Rietveld 图模板解析（需上传） | 解析 `Sim`、`Exp`、`Difference` 轨迹与反射位置，不做 Rwp 定量精修 | 三类轨迹、反射位置和图模板说明 | 只做图模板解析，不宣称完成定量精修 |
| 图表类型与 Panel 分析（需上传） | `分析上传的图谱，识别图表类型、Panel、曲线数量和坐标可靠性。` | 图表类型、Panel、曲线数量和坐标状态 | 低置信计数必须标记 `degraded` 或 `needs_review` |

## 7. Studio 十个入口的演示顺序

| 入口 | 演示操作 | 建议检查点 |
| --- | --- | --- |
| 对话 | 先点击一个不需要附件的话术运行；再上传 PDF 或图片演示附件链路 | 是否调用工具、是否保留来源、是否说明降级或能力边界 |
| 研究工作台 | 完成上面的任务后进入，点击“刷新任务”并选择该任务 | Job、结果质量、事件、Artifact、Trace、Review 是否聚合到同一任务 |
| 任务流程 | 依次切换文献检索、PDF 解析、XRD 分析和实验记录 | 必需/可选步骤、输入校验分支、核验要求和预期产物是否可视化 |
| MP 材料库 | “筛选发现”使用默认 Li/Fe/O 与带隙范围；“材料档案”查询 `SiO2`；选择 2–10 条做对比 | 返回 `material_id`、字段、单位和数据源；不要把计算值说成实测值 |
| 批量文件 | 上传一个 PDF，使用摘要或完整模式，处理完成后查看批处理结果 | 每个子任务状态、Artifact、失败原因和汇总计数 |
| 图谱分析 | 上传 [`02_xrd_pattern.png`](../examples/sample_data/02_xrd_pattern.png)，运行类型识别、曲线计数或自动分析 | 图表类型、曲线数量、坐标状态和降级原因；低分辨率样例可能按设计降级 |
| XRD 模拟 | 先做 α-石英 SiO₂ 理想谱，再用给定 NaCl 峰位做候选物相筛选 | 理想谱峰位；物相结果必须是候选并保留 `final_identification=false` |
| 文献检索 | 输入 `XRD Rietveld 差谱 Rwp`，`top_k=3` | 本地静态库命中、BM25/Dense/Reranker 状态和来源；不得当真时检索 |
| 曲线计算 | 上传 [`08_calibrated_peak_curve.csv`](../examples/sample_data/08_calibrated_peak_curve.csv) 或 [`09_raman_id_ig_demo.csv`](../examples/sample_data/09_raman_id_ig_demo.csv)，选择摘要、峰位、FWHM 或 Raman 比值 | 输入坐标单位、方法和结果边界；CSV 不应走 Chat 附件入口 |
| 工具实验室 | 选择工具，点击“填入样例”，核对参数后点击“运行工具” | 样例仅填参数；文件字段需手工上传；结果应保留工具信封和质量状态 |

## 8. 研究工作台怎么验证和演示

工作台是只读聚合页，不负责创建任务。演示前先在同一浏览器身份下完成一个任务；最简单的工具任务是工具实验室的 `parse_composition`，需要展示 Artifact 时可用批量文件或曲线计算任务。

1. 进入 `/studio` 左侧“研究工作台”，点击“刷新任务”。任务按 `X-User-Id` 隔离；如果看不到刚创建的任务，先确认浏览器本地保存的用户身份与刚创建任务时一致。
2. 从左侧选择任务，依次核对 Job 输入与状态、结果质量摘要、Events、Artifacts、Trace 和 Reviews。
3. 若要验证 API，使用与浏览器一致的 `X-User-Id`：

```bash
BASE=http://127.0.0.1:8090
USER_ID=web-chat-user

curl -sS -H "X-User-Id: $USER_ID" "$BASE/v1/jobs?limit=5"
curl -sS -H "X-User-Id: $USER_ID" \
  "$BASE/v1/jobs/<job_id>/workbench?event_limit=50&artifact_limit=50&trace_limit=20&review_limit=50"
curl -sS -H "X-User-Id: $USER_ID" "$BASE/v1/artifacts?job_id=<job_id>"
```

如果页面提示“聚合未完整”且警告只有 `result_summary_truncated`，表示批量结果的 `items` 摘要被截短，不代表 Job、Artifact 或 Trace 丢失；完整结果仍可通过 `GET /v1/jobs/{job_id}/result` 和当前任务的 Artifact 列表查看。工作台不会重跑工具，也不会修改审核状态。详细字段说明见 [Research Workbench 使用说明](WP8_RESEARCH_WORKBENCH_GUIDE.md)。

## 9. 工具实验室怎么演示

1. 打开左侧“工具实验室”，在搜索框输入工具名或类别；工具样例来自 [`deploy/mcp_registry.json`](../deploy/mcp_registry.json)。点击“填入样例”只填参数，不会自动运行。
2. 推荐依次演示：`parse_composition` 的 `LiFePO4`；`build_crystal` 的 fcc Cu；`predict_xrd_peaks` 的 α-石英 SiO₂；`match_xrd_phases` 的 NaCl 峰位。
3. BandGap 最稳妥的演示入口是 `predict_property`：填入 `{"formula":"SiO2","target":"band_gap"}`，应看到约 `5.362 eV`、`prediction_available` 和成分级历史基线警告；再把公式改为 `Ac2O3`，应看到 `unsupported_input`、`model_invoked=false`。
4. 文件类工具如 `analyze_curve_file`、`search_pdf_document` 的示例路径只是示意，必须在表单文件字段中选择真实文件；运行后检查 JSON 状态、来源和降级字段。
5. 需要演示权限边界时，可选择受保护的外部材料数据工具；当前共享 Registry 会按 `local_audit`/生产策略 fail-closed，返回明确的访问阻断，而不是伪造数据。

运行完成后回到研究工作台刷新，可核对本次工具调用对应的 Job、Trace、Artifact（如有）和人工复核项。

## 10. 对应实现与复核入口

- 直接回答集中策略：[`agent/routing/direct_answer_policy.py`](../agent/routing/direct_answer_policy.py)
- Agent 编排与兼容包装：[`agent/core.py`](../agent/core.py)
- CIF/POSCAR 结构解析服务：[`model_services/structure.py`](../model_services/structure.py)
- 通用上传与 CIF 物相库接口：[`agent/api.py`](../agent/api.py)
- XRD 与曲线确定性工具：[`mcp_servers/materials_calc.py`](../mcp_servers/materials_calc.py)
- BandGap 调用与 Guard：[`mcp_servers/property.py`](../mcp_servers/property.py)、[`model_services/bandgap_input_guard.py`](../model_services/bandgap_input_guard.py)
- MatCurvs 拆分后的契约、适配与输出整理：
  [`matcurvs_tool_contract.py`](../mcp_servers/matcurvs_tool_contract.py)、
  [`matcurvs_output_adapter.py`](../mcp_servers/matcurvs_output_adapter.py)、
  [`matcurvs_plottracer_adapter.py`](../mcp_servers/matcurvs_plottracer_adapter.py)

这些文件只用于本地复核；模型权重、生产数据、Holdout 和服务配置没有被本验证题库修改或替换。
