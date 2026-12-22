# Mat-AI / MatCurvs 全功能测试计划（2026-12-20）

本文是当前运行版本的完整验收测试计划。范围包括：本地部署、Agent 对话、REST/SSE、7 个 MCP Server 的 41 个工具、Mat-AI Studio 的 8 个业务入口、PDF/图片批处理、Materials Project 内部 Provider、CIF/ELN、人工复核、缓存、重试、鉴权和数据资产。

本计划只描述测试方法和验收标准；执行真实任务时使用隔离的 `user_id`、临时输出目录和一次性幂等键，不覆盖用户已有 artifact、ELN 记录或原始数据。

## 1. 测试原则与结果判定

### 1.1 五种结果状态

| 状态 | 含义 | 测试判定 |
| --- | --- | --- |
| `ok` | 主路径正常完成，结果可追溯 | 必须核对输出字段、来源、单位和 artifact |
| `degraded` | 使用了明确声明的降级路径或缺少部分能力 | 不直接判失败；必须核对降级原因、坐标空间、限制和复核标记 |
| `needs_review` / `review_required=true` | 结果可展示，但使用前必须人工检查 | 必须出现复核入口或明确原因 |
| `insufficient_input` | 缺少计算结果所必需的坐标、参数或文件 | 必须拒绝给物理数值，而不是补猜 |
| `error` / `needs_selection` / `no_matching_*` | 无法完成任务或需要用户进一步选择 | 必须给出可理解的错误或候选项，不能返回伪造结果 |

### 1.2 每个测试用例必须记录的证据

```text
test_id
用户/会话/请求 ID
job_id（异步任务）
trace_id（如产生 trace）
HTTP 状态码或 CLI 退出码
工具名、参数和耗时
status / source / fallback / confidence
coordinate_space / units / caveat
review_required / review_reasons / degradation_reasons
artifact 文件名和 SHA-256（如产生文件）
人工观察结果（页面、overlay、图表、下载内容）
结论：pass / fail / blocked，以及失败原因
```

### 1.3 测试数据原则

1. 除专门的异常用例，不修改 `data/datasets`、`data/literature` 和用户上传的原文件。
2. 写入型工具使用唯一幂等键，如 `test-20261220-<uuid>`；测试完成后只清理明确的测试记录。
3. 图像/PDF 样本只根据确定性字段和可见内容判断，不允许用文件名、样本 hash 或固定坐标做单样本特判。
4. 任何“没有真实刻度”“没安装模型”“MCP 不可用”“网络失败”场景都必须显式降级或报错。

## 2. 测试分层与执行顺序

| 层级 | 内容 | 何时运行 | 阻断发布条件 |
| --- | --- | --- | --- |
| T0 基础健康检查 | 进程、端口、worker、7 MCP / 41 工具、页面可达 | 每次启动/重启后 | 任一必需服务未 ready |
| T1 核心确定性回归 | `agent/tests`、工具契约、结构/曲线/ELN/API 回归 | 每次代码修改后 | 任一断言失败 |
| T2 41 工具冒烟 | `agent_smoke_matrix.py` 的 41 个工具 | 每次合并前 | quick 工具失败；heavy/network/write 按发布范围执行 |
| T3 Studio 手工验收 | 8 个一级入口、MP 内部两页签、上传、SSE、可视化、下载、复核 | 每次前端或接口改动后 | 关键页面不能提交、无法下载、状态错误或输入未清空 |
| T4 端到端场景 | PDF、批量、ZIP、图像路由、Materials Project、CIF/ELN | 每次发布候选版 | 主流程失败或产生不可追溯 artifact |
| T5 性能/稳定性/安全 | 冷缓存、并发、超时、Max Try、鉴权、脱敏、恢复 | 发布前/夜间 | 无法恢复、泄露凭据、超过既定容量或无降级说明 |
| T6 数据资产审计 | COD 资产、许可证记录、索引边界 | 数据变更后 | 伪造 2θ、静默导入未审核 CIF/语料、删除原始资产 |

## 3. 测试环境与标准样本

### 3.1 环境变量与启动检查

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python

bash scripts/local_stack.sh status
$PY scripts/verify_single_host_runtime.py
curl -sS http://127.0.0.1:8090/ready | $PY -m json.tool
```

通过标准：

```text
ready=true
7/7 MCP servers ready
41 tools discoverable
worker_cpu / worker_model / worker_vision / worker_gpu alive
llama-server 和所需共享服务可访问
```

如果服务未启动，先执行 `bash scripts/local_stack.sh restart`，再重复上述检查；不要只看端口监听，要完成 MCP initialization 和 tools/list。

### 3.2 固定演示样本

优先使用 `data/demo_samples/`，它们已经带有来源说明 `data/demo_samples/SOURCES.md`：

| 样本变量 | 路径 | 用途 |
| --- | --- | --- |
| `IMG_MICRO` | `data/demo_samples/01_micrograph.png` | 显微图分流、颗粒/晶粒分析 |
| `IMG_XRD` | `data/demo_samples/02_xrd_pattern.png` | XRD 图型识别、曲线/峰位像素域提取 |
| `IMG_XPS_AL` | `data/demo_samples/03_al2p_xps.jpg` | XPS Al 2p 单/多峰、峰位与可靠性 |
| `IMG_XPS_SI` | `data/demo_samples/04_si2p_xps.jpg` | XPS Si 2p 双曲线、图例绑定、反向结合能轴 |
| `PDF_P06` | `data/demo_samples/05_p06_wang_li_ion.pdf` | 论文摘要、Figure 定位、曲线工作流、配方抽取 |
| `PDF_LIS` | `data/demo_samples/06_li_s_bht_curves.pdf` | PDF 文本/图片、图表工作流 |
| `IMG_RAMAN` | `data/demo_samples/07_vs4_raman.jpg` | Raman 多曲线、样品名绑定、D/G 指标边界 |
| `CURVE_XRD` | `data/demo_samples/08_calibrated_peak_curve.csv` | 确定性 XRD 曲线计算 |
| `CURVE_RAMAN` | `data/demo_samples/09_raman_id_ig_demo.csv` | Raman I_D/I_G 计算 |
| `IMG_SNO2_XRD` | `data/demo_samples/10_sno2_xrd.jpg` | SnO₂ 复合 XRD 三曲线与图例颜色绑定 |
| `IMG_RIETVELD` | `data/demo_samples/11_rietveld_template.jpg` | Rietveld Sim/Exp/Difference/Bragg 模板 |
| `CIF_NACL` | `data/structures/cif/nacl_rock_salt.cif` | 本地 CIF 物相导入、XRD 计算 |
| `CIF_SI` | `data/structures/cif/si_diamond.cif` | 本地 CIF 物相计算 |
| `CIF_SIO2` | `data/structures/cif/sio2_alpha_quartz.cif` | SiO₂ 晶型计算和多晶型边界 |

还需要构造以下小夹具：

- 一个只有纯色背景的空白 PNG/JPG，用于“无曲线/无颗粒”用例；
- 一个包含非 PDF/非图片成员的 ZIP，用于 ZIP 过滤用例；
- 一个超过页面边界的图号查询，例如 `figure_label=999`；
- 一个不存在的 `experiment_id`、`job_id`、`artifact_id` 和 `phase_id`；
- 一个公式错误，例如 `Li(("`，以及一个缺少相位信息的 `SiO2` XRD 请求。

## 4. 第一阶段：部署、MCP 通信与基础 API

### 4.1 启动与部署

| 用例 | 操作 | 预期与通过标准 |
| --- | --- | --- |
| ENV-01 | 执行 `bash scripts/local_stack.sh status` | API、4 个 worker、llama-server、PaddleOCR、Plottracer、7 个 MCP 均显示状态；异常进程有非零状态。 |
| ENV-02 | 重启本地栈后请求 `GET /health` | HTTP 200，`status=ok`，响应带 `X-Request-ID`。 |
| ENV-03 | 请求 `GET /ready` | `ready=true`；7 个 MCP 的 `ready=true`；各 server 工具数合计 42；关键模型/worker 检查为 true。 |
| ENV-04 | 请求 `GET /version` | 返回当前版本、registry 或配置摘要，不含 API Key、token 和本地 secret。 |
| ENV-05 | 检查 7 个端口：8103–8109 | 每个端口只对应一个 MCP Server；不存在 8110 的 Materials Project MCP 服务。 |
| ENV-06 | 用 `bash scripts/local_stack.sh check-stdio` 和 `check-http` | stdio 与 Streamable HTTP 两种传输都能完成 initialize、tools/list 和至少一个只读工具调用。 |
| ENV-07 | 执行 `scripts/check_mcp_stack.py` | 7 个 MCP 协议级检查通过，工具总数和 registry 一致。 |
| ENV-08 | 停掉一个 MCP 后刷新 `/ready` | 对应 server 明确显示 `ready=false` 和错误；其他服务不受影响；Agent 遇到依赖工具时显式报错/降级。 |

### 4.2 MCP 通信、工具契约与策略

| 用例 | 操作 | 预期与通过标准 |
| --- | --- | --- |
| MCP-01 | 调用 `scripts/mcp_client_demo.py` | stdio 客户端成功初始化并列出工具；名称与 `deploy/mcp_registry.json` 一致。 |
| MCP-02 | `GET /v1/mcp/registry` | 返回 7 个 server、41 个工具、输入/输出 schema、`read_only`、timeout、max_attempts 等 policy；无 secret 字段。 |
| MCP-03 | `GET /v1/operations` | 每个长任务/工具映射到资源类、timeout、max_attempts、总 deadline、stale window 和 retryable classes。 |
| MCP-04 | 用非法 JSON 或缺必填字段调用 `/v1/tools/run` | 返回 4xx 或结构化 error；不创建成功 artifact，不把参数错误变成 500。 |
| MCP-05 | 请求不存在的工具名 | 返回明确的 `tool_not_found`/等价错误；不创建可执行任务。 |
| MCP-06 | 通过 HTTP 调用 MCP，校验每次请求的 `X-User-Id` | 普通用户只能看到自己的 job、upload、artifact；不能读取其他用户任务或文件。 |
| MCP-07 | 在 `api` 模式带错误/缺失 token | 业务 API 和 7 个 HTTP MCP 返回 401；本地 `local` 模式按配置允许本地用户。 |
| MCP-08 | 连续超过速率限制的请求 | 返回 429、`retryable=true` 和 `Retry-After`；不悄悄忽略限流。 |
| MCP-09 | 触发可重试临时错误 | 按 policy 重试；记录每次 attempt；达到 `max_attempts` 后停止，不无限重试。 |
| MCP-10 | 任务执行中调用取消接口 | job 状态转为 cancelled；worker 后续结果不覆盖 cancelled 状态；事件流给出终止状态。 |

## 5. 第二阶段：41 个 MCP 工具逐项测试

每个工具先跑正向用例，再至少跑一个边界/异常用例。通用通过标准：返回 `ToolResultEnvelope`，有 `status/source/params/result/caveat`（按工具契约）；错误可机读；数值有单位；依赖缺失时显式降级。

### 5.1 materials-literature（2 个工具，端口 8106）

| 工具 | 正向测试 | 边界/异常测试 | 通过标准 |
| --- | --- | --- | --- |
| `search_literature` | `{"query":"NaCl 岩盐结构","top_k":2}`；再测已知作者实体`孙炳恒是做什么材料的`。 | 查询不存在的`刘建军课题组做什么的`；空 query；模拟 dense/reranker 不可用。 | 命中片段带 `text/source/score`；`meta` 如实报告 `hybrid_full` 或 `bm25_only`；缺失实体返回空结果和 `entity_not_in_local_corpus`，不拿相邻论文硬答。 |
| `search_online_literature` | `{"query":"LiCoO2 high voltage cathode","top_k":2,"since_year":2023,"timeout_seconds":5}`，显式指定 providers。 | 单个 provider 超时；全部 provider 失败；`providers` 非法；断网。 | 只有显式调用才联网；结果带 DOI/URL/年份/抓取时间/来源；部分失败为 `degraded` 并列出 provider 状态；全失败明确 `error`。 |

### 5.2 materials-property（3 个工具，端口 8107）

| 工具 | 正向测试 | 边界/异常测试 | 通过标准 |
| --- | --- | --- | --- |
| `predict_property` | `{"formula":"SiO2","target":"band_gap"}`；如有可用模型再测已训练目标。 | 非法化学式、未支持 target、无模型权重。 | 有模型时返回数值、单位、模型来源、误差/免责声明；无模型时明确 `not_trained`，绝不生成假数值。 |
| `discover_materials` | ① `material_id=mp-1020122` 单档案；② elements=`Li,Fe,O`、带隙 1–2.5 eV、e_hull≤0.05、limit=10 筛选。 | 同时没有 selector、互斥条件冲突、API Key 缺失、网络超时。 | 档案/筛选条件、排序规则、单位、provenance、retrieval_time、cache_state 完整；约束条件原样回显；失败不返回空候选冒充成功。 |
| `compare_materials` | 比较 `["mp-1020122","mp-149"]` 和属性 `formula/band_gap_eV/energy_above_hull_eV_per_atom`。 | 1 个或 11 个标识；重复标识；某属性缺失；网络失败。 | 2–10 项形成确定性矩阵；缺失值写 null 并带 provenance；给出数值/布尔 tradeoff，不把缺失写成 0。 |
| 已撤回能力 | 确认 registry、MCP tools/list、`/v1/tools/run` 与 Studio 均不存在 `plan_defect_study` 或空位/缺陷入口；旧请求不得被确定性路由到 Materials Project。 | 旧客户端仍传 `experiment_context` 或旧工具名。 | 旧上下文字段被忽略且不进入结果；旧工具返回 `tool_not_found`；不保留改名入口。 |

### 5.3 materials-structure（3 个工具，端口 8108）

| 工具 | 正向测试 | 边界/异常测试 | 通过标准 |
| --- | --- | --- | --- |
| `parse_composition` | `{"formula":"NaCL"}`、`LiCoO2`、带小数的 `LiMn0.5Fe0.375Mg0.125BO3`。 | 空字符串、括号不闭合、非法元素、负数计量比。 | 返回规范化化学式、元素、原子分数、质量分数和摩尔质量；NaCl 质量分数与摩尔质量约 58.44 g/mol；非法输入显式报错。 |
| `resolve_material` | `{"query":"氯化钠","max_candidates":3}`、`NaCl`、`钴酸锂`。 | 未知材料名、歧义名称、`max_candidates` 越界。 | 返回 aliases、组成、电荷可行性、本地精确物相候选；未知实体返回空候选和说明，不强行匹配相近物相。 |
| `check_composition_feasibility` | `LiFePO4`；再测显式 `oxidation_states_set=wiki`。 | `Li2O3`；非法公式；`oxidation_states_set` 不支持；`max_solutions` 边界。 | 返回候选价态、是否中性、返回数量/总数和来源；声明它是 SMACT 规则筛查，不是热力学稳定性或可合成证明；`wiki` 结果带 `low_trust` 和复核提示。 |

### 5.4 materials-calc（13 个工具，端口 8103）

| 工具 | 正向测试 | 边界/异常测试 | 通过标准 |
| --- | --- | --- | --- |
| `analyze_structure` | `{"formula":"LiCoO2"}` | 非法公式、空字符串。 | pymatgen 返回元素、原子/质量分数、摩尔质量；LiCoO₂ 为 97.873 g/mol；与 `parse_composition` 不矛盾。 |
| `validate_units` | `1 eV`，expected dimension=`energy`；再加 `target_unit=J`。 | `1 eV` 配 `length`；未知单位和非法数值。 | 正确判断维度；转换值可核对（1 eV ≈ 1.602176634e-19 J）；维度不匹配明确返回 invalid。 |
| `validate_charge` | `NaCl`，`Na:+1, Cl:-1`。 | `Na:+2, Cl:-1`；缺少某元素价态；非法公式。 | 返回总电荷、是否电中性、缺失/冲突字段；错误价态不能判为 neutral。 |
| `validate_recipe_record` | 传合法 `materials-agent/recipe-draft/v1` 或 smoke recipe。 | 负质量、负温度、缺 duration、非法步骤、错误单位。 | 合法记录无 error；非法记录给结构化 error/warning；验证本身不写 ELN。 |
| `build_crystal` | `{"structure":"fcc","element":"Cu","a":3.61}`。 | 未知 structure/element、`a<=0`、缺参数。 | 返回真实晶胞/原子数/体积和 ASE 来源；非法晶格参数拒绝计算。 |
| `predict_xrd_peaks` | `{"formula":"NaCl","phase":"rock-salt","max_two_theta":80}` | `SiO2` 不指定 phase；错误 phase、错误晶型、形式错误。 | 返回 Cu Kα、晶胞参数、2θ 峰表和来源；多晶型必须显式指定 phase；不能无数据编造峰位。 |
| `match_xrd_phases` | `observed_peaks=[31.7,45.45,56.48,66.23]`，candidate_formula=`NaCl`。 | 无候选、完全不匹配峰位、空峰列表、非法 tolerance。 | 只比较已审核本地 CIF，返回候选排序、残差、匹配比例、歧义和 provenance；低匹配明确不确认物相。 |
| `analyze_image` | `IMG_MICRO`，分别 `mode=grain/particles/fibers`；有可靠比例尺时传 `scale_bar_*`。 | 无图片、未知 mode、空白图、比例尺不可靠、纤维图传错误 polarity。 | 返回轮廓/颗粒或纤维统计；无可靠比例尺时物理指标为 null/仅像素域，并在 caveat 说明；不输出假 μm。 |
| `detect_image_type` | 分别传曲线图、XRD 图和显微图；同时测 path 与 base64。 | 空文件、损坏图片、两种输入都缺。 | 确定性返回 `line_chart/spectrum/micrograph` 或等价类型与置信度；path/base64 结果一致；异常有 error。 |
| `analyze_xrd_image` | 传 `IMG_XRD`，`top_n=5`。 | 非 XRD 图、空白图、损坏图片。 | 返回像素域候选峰和 `top_n`；不把像素坐标冒充真实 2θ；无峰时明确说明。 |
| `dft_interface` | `formula=LiFePO4, task=band_structure, functional=PBE`。 | 未知 task、空 formula、非法 functional。 | 返回 VASP/DFT 任务模板、假设和未执行声明；不能声称已真正运行 DFT。 |
| `md_interface` | `formula=Cu, ensemble=NVT, temperature_k=300`。 | 非法 ensemble、负温度、空 formula。 | 返回 XMD/ASE-MD 参数模板、温度/ensemble 和未执行声明；非法物理参数拒绝。 |
| `analyze_curve_file` | 使用 `CURVE_XRD`、`CURVE_RAMAN` 执行下表所有 task。 | 缺文件、坏 JSON/CSV、越界 series_index、未标定坐标、缺必需物理参数。 | 每个 task 都返回 `analysis_contract`、单位、公式、假设和 readiness；缺关键输入必须 `insufficient_input`，不能补猜。 |

`analyze_curve_file` 的 task 子测试：

| task | 输入重点 | 通过标准 |
| --- | --- | --- |
| `summary` | 任选已标定曲线，默认 series_index=0 | 返回点数、x/y 范围、面积/摘要；坐标空间原样保留。 |
| `y_at_x` | 指定 `x_query` | 对有序 x 插值；缺 x_query 或非数值时明确报错。 |
| `argmax_in_range` | 指定 `range_a/range_b` | 返回区间最大 y 对应 x；空区间或边界倒置报错。 |
| `peaks` / `fit_peaks` | `prominence_fraction`、`max_peaks`、`peak_model` | 返回峰位/强度或拟合参数；记录峰模型和采样限制。 |
| `peak_ratio` | 指定两个区间或 `x_ranges` | 返回强度比及区间定义；区间无信号时给 insufficient/error。 |
| `fwhm_main_peak` | `resident` 曲线和主峰范围 | 返回 FWHM 和采样限制；不能因数据太少伪造宽度。 |
| `raman_top3_peaks` / `raman_id_ig_ratio` | `CURVE_RAMAN`，给 `d_range/g_range`、`ratio_mode`、`baseline_method` | 返回 D/G 峰位、height/area 模式、基线和比值；非 Raman 区间或未检测到 G 峰时返回 not_applicable/insufficient。 |
| `scherrer_size` | XRD 曲线 + 明确 `wavelength_A/shape_factor_k/instrument_fwhm_deg` | 按 Kλ/(β cosθ) 计算并声明仪器展宽修正；缺任一参数拒绝。 |
| `stacked_intensity_offset` | 两条堆叠曲线 | 返回偏移/基线信息；不把堆叠绝对高度当物理强度。 |
| `eis_high_freq_intercept` / `eis_intercept` / `eis_metrics` | Nyquist 曲线，给出 frequency 时验证对齐 | 区分离散几何估计与等效电路拟合；无实轴交点或无频率时明确拒绝不可计算的量。 |
| `gcd_metrics` | `current_a/sample_mass_g/time_unit/voltage_unit/voltage_range` 完整 | 使用明确单位计算容量/能量等指标；缺电流、质量、时间单位时返回 insufficient_input。 |
| `xps_deconvolution` | 分峰曲线文件和峰参数 | 返回峰面积/峰高分离的角色边界和警告；没有基线与峰形拟合时不得声称价态比例。 |

### 5.5 materials-document（10 个工具，端口 8104）

| 工具 | 正向测试 | 边界/异常测试 | 通过标准 |
| --- | --- | --- | --- |
| `extract_pdf_document` | `PDF_P06` 或 `PDF_LIS`，`max_images=20`。 | 文件不存在、扩展名错误、损坏 PDF、加密 PDF。 | 返回页文本、页数、图片、标题/作者等元数据、document manifest；每页有明确 provenance；不把扫描页当文本页成功解析。 |
| `extract_pdf_recipe` | 对含实验段的 `PDF_P06` 调用，`max_pages=8`，检查 ELN preview。 | 无实验段 PDF、非法温度/负用量、缺 source evidence。 | 返回 `recipe-draft`、页码 evidence、前驱体/溶剂/工艺步骤和 ELN preview；状态始终 `draft`；绝不自动写 ELN。 |
| `extract_pdf_document_mineru` | 小页范围 `pages="1-2"`，`wait_seconds=30`。 | MinerU 服务未启动、页范围非法、空 PDF。 | 返回结构化 Markdown/图片/页码和 backend；依赖不可用时明确 degraded/error，不假装 MinerU 成功。 |
| `extract_pdf_document_docling` | `docling_native` + `page_range="1-2"`。 | Docling 不可用、页码越界、损坏 PDF。 | 返回 Docling 文本/布局/图片和 page provenance；后端不可用时有明确状态。 |
| `search_pdf_document` | 传 document.json，query=`voltage profile`，`top_k=3`。 | 缺少 document_json、空 query、不存在页文本、损坏 document.json。 | 返回按 BM25 排序的页命中、snippet、page number 和分数；无命中返回空结果，不伪造页码。 |
| `find_pdf_figures` | `PDF_P06`，`page` 或 `query` 可筛选，`render_dpi=120`。 | 无图 PDF、页码越界、query 无匹配。 | 返回图注、Figure label、页、panel 候选、渲染图/坐标；不把正文图片强行标为 captioned figure。 |
| `extract_pdf_figure_curves` | `PDF_P06` 指定 Figure 3 或 page 4，`curve_count=3`。 | 图表不存在、图是结构示意图、curve_count 非法、面板切分失败。 | 返回 panel 图片、chart_type、曲线坐标、overlay、CSV/XLSX/JSON；非曲线图返回跳过/needs_selection 原因。 |
| `process_pdf_chart_workflow` | query=`Figure 3 voltage profiles`，指定 figure_label/page（可选）。 | 自动选图歧义、请求图型不存在、PDF 无 captioned charts。 | 输出 Figure caption、所选页/图、panel、曲线、坐标空间、可靠性、review queue、artifact ZIP；选择理由可追溯。 |
| `process_pdf_document_figures` | `PDF_P06`，`max_figures=2`，`max_workers=1,panel_workers=1`。 | 没有带图注 Figure、单 panel 失败、进度文件中途写入。 | 逐 Figure 返回状态和汇总；一个 panel 失败不阻断其他 panel，进度/错误有明确记录。 |
| `process_paper` | `PDF_P06`，`mode=summary`；再测 `mode=full`、`extract_recipe=true`。 | mode 非法、PDF 无图、配方不存在、指定 Figure 不存在。 | 一次解析后输出摘要、Figure 目录、所选曲线、参与配方草稿和 `paper_bundle.zip`；解析失败时不生成假摘要。 |

### 5.6 matcurvs（6 个工具，端口 8105）

| 工具 | 正向测试 | 边界/异常测试 | 通过标准 |
| --- | --- | --- | --- |
| `extract_curves` | ① `d7b126169..._2.jpg`；② `8175bfa3..._2.jpg`；③ `IMG_RIETVELD`；④ 冷缓存重新跑。 | 不存在图片、损坏图片、显微图误路由、无刻度图、缓存关闭。 | 返回曲线数、坐标空间、真实/像素范围、峰位、可靠性、overlay 和 CSV/XLSX/JSON；有 OCR 标签瞬移时写 `teleport_repair`；无刻度时 `pixel`/`degraded` 且不编造物理值。 |
| `extract_curves_precision` | 传已知曲线图，必须明确 `curve_count`；与普通 `extract_curves` 同图对比。 | 缺 `curve_count`、checkpoint 缺失、阈值越界、图片损坏。 | 返回 precision profile 的曲线、点数、置信度和引擎信息；缺权重时明确降级，不冒充官方 checkpoint。 |
| `count_chart_curves` | `IMG_SNO2_XRD` 或 XPS 图，指定支持模型。 | 模型服务不可用、空白图、非法 `max_new_tokens`。 | 返回模型名、计数、置信度/原响应或明确错误；计数未确认时带 review 标记。 |
| `count_chart_curves_consensus` | 同一图用 primary/verifier 双模型，`selection_policy=balanced`。 | 两模型不一致、某一模型失败、模型名非法。 | 返回 primary/verifier 各自计数、共识/分歧和策略；分歧不能静默选一个数当确定真值。 |
| `count_chart_curves_cv` | 对带图例/长线段的图提取独立 CV 信号。 | 无图例、纯空白图、损坏图片。 | 返回颜色簇/长跨度/图例证据和独立计数；说明它是启发式信号，不等同人工真值。 |
| `classify_chart_panel` | 分别测 XRD、Raman、XPS、EIS、Rietveld 模板和显微图。 | 未知图、空白图、模型不可用、损坏图。 | 返回 `chart_type`、材料数据 taxonomy、置信度；未知为 Generic/低置信，不把 SEM 误判为曲线图。 |

### 5.7 materials-eln（4 个工具，端口 8109）

写入测试必须使用独立测试数据库或唯一幂等键，不污染用户正式记录。

| 工具 | 正向测试 | 边界/异常测试 | 通过标准 |
| --- | --- | --- | --- |
| `record_experiment` | 用唯一 `idempotency_key` 写入一条带 project/sample/formula/process/result 的记录。 | 重复同一幂等键、非法公式、负温度、缺少 title、并发重复写入。 | 首次返回新 experiment ID；重复键返回同一记录且不重复插入；非法记录被拒绝；原始输入与 approval 不互相覆盖。 |
| `get_experiment` | 用上一步返回的 `experiment_id` 查询。 | 不存在 ID、越权用户、损坏记录 ID。 | 返回实验、measurements、approvals 和 source；不存在返回明确 not_found；不能读到其他用户记录。 |
| `search_experiments` | 按公式 `LiFePO4`、sample_id、title 片段和 `limit=3` 查询。 | 无匹配、空 query、limit 越界。 | 返回匹配记录和匹配字段；无结果返回空数组；结果不带未脱敏凭据。 |
| `record_approval` | 对测试 experiment 记录 approved/rejected/request_changes，重复同一幂等键一次。 | 不存在 experiment、非法 decision、重启后重复提交。 | 返回审批 ID 和状态；同一幂等键不重复追加；`get_experiment` 能看到最新审批；拒绝不删除原实验。 |

## 6. 第三阶段：Agent 对话与 REST/SSE 功能

### 6.1 Agent 路由与回答行为

| 用例 | 输入 | 预期与通过标准 |
| --- | --- | --- |
| AGENT-01 | `NaCl是什么`，`answer_mode=auto` | 路由到组成/结构证据，不靠 LLM 猜摩尔质量；回答有来源和必要限制。 |
| AGENT-02 | `NaCL的组成和价态`，`answer_mode=deterministic` | 走确定性 composition/charge 工具；trace 不含无意义重复 skip；非法价态会明确说明。 |
| AGENT-03 | 催化体系/电池体系/最新方法等开放问题 | 明确区分本地检索证据与 Qwen 通用知识；“最新”没有在线证据时不能声称已核验。 |
| AGENT-04 | `刘建军，中科院硅酸盐所的`、`张微光` | 实体 grounding 生效；不把相近作者写成目标人物；返回缺失证据或明确未知。 |
| AGENT-05 | 图片 + `分析上传的图谱` | 先走图型识别；显微图走 `analyze_image`，曲线/谱图走 MatCurvs；不得把 SEM 当曲线提取。 |
| AGENT-06 | 图片 + `结合知识库解释差谱和 Rwp`，`knowledge` | 先做图分析，再按需调用文献检索；结果包含 `extract_curves`/文档证据和限制，不把模板图说成真实 Rwp。 |
| AGENT-07 | PDF + `概述论文并提取曲线` | 自动定位 Figure、生成摘要/图目录/曲线/下载；无合适曲线图时明确说明并仍保留论文摘要。 |
| AGENT-08 | 工具服务不可用/超时 | Agent 返回显式降级或错误原因，并给出可用下一数据；不得伪造工具成功。 |

### 6.2 REST、SSE、上传、下载和复核

| 端点/功能 | 操作 | 通过标准 |
| --- | --- | --- |
| `POST /v1/chat` | 提交普通文本、带附件文本、auto/deterministic/knowledge 三种模式。 | 创建 durable job；返回 job ID；参数校验错误为 4xx；同一用户可追踪。 |
| `POST /v1/chat/batch` | 提交 1–20 个 PDF/图片，另测超过 20、非法文件、断点恢复。 | 任务排队到 model/vision 资源类；每个 item 有独立状态；支持 `resume_from_job_id` 且只复用匹配的成功项。 |
| `POST /v1/papers/process` | 提交单个 PDF 的 auto/summary/figures/full/figure/recipe 模式。 | 生成 paper result 和 bundle；figure/page/family 条件生效；不存在图号应明确 no_matching/needs_selection。 |
| `POST /v1/papers/batch` | 提交多个 PDF 和 `extract_recipe=true`。 | 每个论文独立结果与摘要；配方为 draft；不写 ELN；失败项不阻断其他文件。 |
| `POST /v1/tools/run` | 调用只读工具和写入工具；传 `output_dir` 试图逃逸。 | 只允许注册工具；调用方 `output_dir` 被丢弃/拒绝；结果入 artifact/trace；写入工具要求明确身份。 |
| `GET /v1/jobs`、`GET /v1/jobs/{id}` | 按状态/limit 列出，查询自己和不存在的 job。 | 只返回当前用户；不存在的 job 为 404；状态机字段一致。 |
| `GET /v1/jobs/{id}/result` | 任务完成后取结果。 | 结果与事件流最终状态一致；失败任务带 error/degradation_reasons；不泄漏其他用户结果。 |
| `GET /v1/jobs/{id}/events` | 用浏览器 fetch/ReadableStream 订阅 SSE。 | 事件按序到达，包含阶段/状态/结果/结束；不依赖前端轮询；断连或取消后状态可恢复；不重复执行 job。 |
| `POST /v1/jobs/{id}/cancel` | 对 queued 和 running 任务取消。 | 两种状态都转为 cancelled；已取消任务不可再被 worker 覆盖。 |
| `POST /v1/uploads` | 上传 PDF、PNG、JPG、WEBP、TIFF；上传文本、超大文件、路径穿越名。 | 仅保存允许类型；返回不可变 upload 路径；非法类型/大小拒绝；文件名不决定执行策略。 |
| `POST /v1/uploads/archive` | 上传合法 ZIP、含目录穿越条目 ZIP、>50 成员 ZIP、含不支持成员 ZIP。 | 只接受 `.zip`；成员 basename 化；最多 50 个成员；只展开支持类型；总大小有上限；拒绝 traversal。 |
| `POST /v1/artifacts`、`GET /v1/artifacts`、`GET /v1/artifacts/{id}` | 登记文件、列出、读取一个 artifact。 | 内容寻址 SHA-256；元数据保留 coordinate_space/units/confidence/caveats；按用户隔离；不把临时路径直接暴露给他人。 |
| `GET /v1/artifacts/{id}/download` | 下载 JSON/CSV/XLSX/ZIP。 | HTTP 200，Content-Type/文件名正确；内容 SHA 与登记一致；未授权资源 401/404。 |
| `GET /v1/reviews`、`GET /v1/reviews/{id}` | 列出并打开待复核项。 | 仅可见当前用户可访问项；返回 scope、reasons、artifact、payload、决定历史。 |
| `POST /v1/reviews/{id}/decision` | accept/reject/request_changes；带 corrections 再提交一次相同 corrections。 | 原始 artifact 不修改；decision 追加保存；有 corrections 时生成新 revision/正确 artifact；重复提交幂等；`review_required` 状态按规则变化。 |
| `GET /v1/cif/library`、`POST /v1/cif/upload`、`POST /v1/cif/{phase_id}/review` | 上传 `CIF_NACL`，不填 source/license 再填一次；管理员/普通用户分别审核。 | 上传默认 `pending_review`；未审核不入 XRD 默认目录；普通用户不能审核；批准后 `GET /v1/xrd/phases` 能看到，SHA 去重；原始文件不可变。 |
| `GET /v1/xrd/phases` | 查看当前本地物相目录。 | 只列 approved 或明确可见状态，包含 formula、phase、CIF 来源和 license/来源字段；未批准上传不出现。 |
| `GET /v1/traces/{trace_id}` | 读取一次成功/降级/失败 trace。 | 工具调用、耗时、错误类、降级原因存在；secret 已脱敏；不暴露本地路径中的敏感内容。 |
| `GET /metrics`、`GET /metrics/prometheus` | 开启鉴权访问。 | 统计 job 数、错误类、worker/queue 状态；auth 开启时未授权返回 401；Prometheus 文本格式可解析。 |

## 7. 第四阶段：Mat-AI Studio 页面验收

Studio 地址：`http://127.0.0.1:8090/studio`；兼容入口：`/chat`、`/demo/tools`。浏览器验收要同时检查视觉、交互和数据正确性。

### 7.1 全局布局和状态

| 用例 | 操作 | 通过标准 |
| --- | --- | --- |
| UI-GLOBAL-01 | 打开 `/studio`，切换桌面 1440px 和窄屏 390px。 | 左侧侧边栏为紧凑导航；8 个一级入口和 MP 内部两页签可点击；主工作区不被挤压；无横向溢出。 |
| UI-GLOBAL-02 | 查看顶部工具网络区。 | 显示 7 个 MCP server 及 ready/工具数；不再把绿点药丸当主导航；悬浮/折叠不遮挡操作。 |
| UI-GLOBAL-03 | 查看底部状态栏。 | 显示 Planner 模型、RAG 状态、MCP 工具数、当前用户；加载失败时有明确断线/不可用状态。 |
| UI-GLOBAL-04 | 打开设置/API Key，输入错误 key、输入合法 key。 | 本地模式可留空；远程/API 模式无权限请求返回 401 并有提示；页面不把 key 回显在 URL、日志或 artifact。 |
| UI-GLOBAL-05 | 检查字体、颜色、引用渲染和富文本输入。 | 中文正文使用现代无衬线字体；重点文字加粗；`[来源: ...]` 转为来源标签；HTML/脚本片段按文本转义。 |
| UI-GLOBAL-06 | 刷新页面、切换入口、点击浏览器后退。 | 页面不丢失已显示的下载按钮/结果摘要，或明确提示需要重新加载；不会重复提交任务。 |

### 7.2 8 个 Studio 业务入口

| 入口 | 操作 | 通过标准 |
| --- | --- | --- |
| 对话 `Chat` | 输入问题；上传 JPG/PDF，查看预览/文件名；切换 auto/deterministic/knowledge；点击发送；检查输入框、消息、流式状态、工具卡片、下载按钮。 | 上传图片显示缩略图、PDF 显示文件卡片；发送后输入框清空且附件选择清空；用户消息和 Agent 回复可见；工具调用卡片可折叠并有时长；完成结果有可视化/下载；错误/降级有原因。 |
| MP 材料库 | **筛选发现**：填 Li/Fe/O、带隙 1–2.5、e_hull≤0.05、limit=10，运行并选择 2–10 条对比；**材料档案**：查询 `mp-1020122`、formula=`SiO2`、不存在 ID。 | 只有“筛选发现 / 材料档案”两页签；筛选/档案字段、排序规则、单位、来源、缓存状态完整；对比按钮只在 2–10 项可用；不存在 ID 明确报错；无空位/缺陷页签或工具。 |
| 批量文件 `Batch` | 上传 2 个 PDF + 2 张图片 + 合法 ZIP，选择 PDF 模式和回答模式，运行并观察 SSE；再上传 >20 文件/ZIP 非法成员。 | 文件列表和类型正确；批量 job 有进度；完成后出现交付窗口；可下载 summary/training manifest/bundle；每个文件独立状态；失败项有原因；不显示大量零散 artifact。 |
| 图谱分析 `Image` | 分别用 auto/curve/xrd/rietveld/raman/xps/ftir/uvvis/uvvis_transmittance/uvvis_reflectance/micrograph 选择上传对应样本；分别选 deterministic/auto/knowledge。 | 图型选择被送入分析；输出卡片有家系、曲线数、峰位、坐标空间、置信度、可靠性和 artifact；SEM 不出曲线；Rietveld 只做模板解析并说明不能算 Rwp；手动刷新不改变结果。 |
| XRD 模拟 `XRD` | 选 local source，输入 NaCl、选择 rock-salt、max 2θ=80；再选 SiO2 多晶型和 Materials Project 源测试。 | 显示模拟 SVG、峰表、晶胞/波长/假设和 CSV 下载；多晶型不允许无选择；MP 不可用时明确禁用/提示，不返回假数据。 |
| 文献检索 `Literature` | 输入 NaCl 岩盐结构，top_k=5；再输入不存在的实体；点击“转到 Chat 综合解释”。 | 显示片段、来源、分数、检索模式/dense/rerank 状态；不存在实体显示实体 grounding 原因；转 Chat 后携带问题和来源。 |
| 曲线计算 `Experiment` | 上传 `CURVE_XRD`，依次测试 summary/peaks/y_at_x/argmax/fwhm；上传 `CURVE_RAMAN` 测试 I_D/I_G；缺字段提交。 | 动态参数字段随 task 出现；结果有数值、单位、公式、假设和 readiness；缺文件/缺少区间/不适用时显示拒绝而不是 0。 |
| 工具实验室 `Tools` | 搜索工具名；打开只读工具和写入工具；上传文件字段；调用 `search_literature`、`discover_materials`、`record_experiment` 的小用例。 | 41 工具按 server 分组并可筛选；schema 生成表单与 registry 一致；文件字段自动上传到当前用户目录；显示 read/write 标识；调用输出 JSON 和状态；不能通过 `output_dir` 逃逸。 |

### 7.3 复核、下载和兼容页面

| 用例 | 操作 | 通过标准 |
| --- | --- | --- |
| UI-REVIEW-01 | 打开含 review 的结果，修改 enabled curves/legend/x 轴 ticks/peaks，提交 accept；刷新再查。 | 复核面板显示原因和新增 revision；原 artifact 不变；新 revision 有 SHA/父 SHA；刷新后仍能查看决策记录。 |
| UI-REVIEW-02 | 提交 reject 和 request_changes。 | 状态变更为对应值；原始文件保留；不会自动把 rejected 结果标为 usable。 |
| UI-DOWNLOAD-01 | 在 Chat、Image、Batch、PDF 结果中各下载一类 JSON/CSV/XLSX/overlay/ZIP。 | 下载按钮存在且可点击；文件非空、内容结构合法；ZIP 能解开；下载名不包含路径穿越字符。 |
| UI-COMPAT-01 | 打开 `/chat`、`/demo/tools`、`/docs`。 | 页面正常加载，classic chat 仍能提交，tools registry 显示当前 42 工具；不会因 Studio 更新变成白屏。 |

## 8. 第五阶段：端到端业务场景

### 8.1 PDF 论文场景

1. 上传 `PDF_P06`，问：“概述这篇 PDF，并提取有价值的曲线”。
2. 验证页面/任务：
   - 是否产生 paper summary；
   - 是否定位 Page 4 Figure 3 和候选 Figure 5；
   - 是否生成 panel、overlay、CSV/XLSX/JSON、bundle；
   - 是否明确区分 Rietveld 模板解析和真实 Rwp 定量精修；
   - 是否把“没有曲线”的结构图排除。
3. 失败场景：
   - 指定 `figure_label=999` 或不存在 family；
   - 上传损坏 PDF；
   - 请求提取 Figure 3 时只传 `curve_count=0` 或非法模型；
   - 断掉 Plottracer/OCR 后重试，检查 degraded 原因和可用替代路径。

通过标准：主流程不丢页/图/坐标来源；每个数值有来源；任何不可用能力都明确降级或报错；最终只暴露少量清晰下载文件，原始 CSV/XLSX/JSON 仍可在 bundle 中找到。

### 8.2 批量文件与恢复

1. 用独立 user 上传 2 个 PDF、2 张图片和一个含 PDF/图片/不支持文件的 ZIP。
2. 提交 `/v1/chat/batch`，确认：
   - 每个 item 有 `display_name`、`attachment_path`、状态、错误/降级原因；
   - model/vision worker 的资源类与请求路由一致；
   - 完成事件只发一次，结果与下载 artifact 一致。
3. 制造一个失败项后带 `resume_from_job_id` 重跑：成功项复用，失败项重跑，用户不能复用其他用户旧 job。
4. 并发 2–4 个任务，核对结果不串文件、不超队列容量、无临时目录冲突。

### 8.3 CIF → XRD → 物相匹配闭环

```text
上传 NaCl CIF（pending）
  -> 管理员审核 accept
  -> /v1/xrd/phases 出现 NaCl
  -> predict_xrd_peaks 生成峰位
  -> 用这些峰作为 observed_peaks 调 match_xrd_phases
  -> 结果命中已审核 NaCl，带残差和来源
```

同时验证：

- 未审核 CIF 不能进入默认 XRD 目录；
- 普通用户不能审批；
- 上传相同 CIF 内容得到 SHA 去重/已存在状态；
- 上传非法扩展名、超过大小限制、伪造 CIF 文本被拒绝；
- 修改审核文件后再次使用会触发校验失败，不绕过 SHA。

### 8.4 Materials Project 内部 Provider 闭环

1. 在本地环境未配置 key 时调用 `discover_materials`/`compare_materials`：必须明确提示未配置，不创建 8110 服务、不返回假候选。
2. 配置 key 后（测试过程不打印 key）：
   - `mp-1020122` 档案；
   - `Li,Fe,O` 筛选；
   - 两项对比；
   - 确认已撤回的空位/缺陷计划不在工具列表，也不会被路由调用。
3. 关闭网络/模拟超时：返回明确错误或缓存命中状态，不能返回过期的未知值冒充实时数据。

### 8.5 ELN 与人工审批

1. 记录实验 → 查询 → 记 approval → 再次查询。
2. 对同一幂等键重复提交，确认只有一条实验/审批。
3. 拒绝/请求修改后，原实验和原 approval 仍保留可追溯。
4. 测试结束只删除明确的测试记录，不删除用户已有实验。

## 9. 第六阶段：可靠性、安全、缓存与性能

### 9.1 降级与 Max Try

| 用例 | 操作 | 通过标准 |
| --- | --- | --- |
| REL-01 | 模拟模型服务暂时不可用，再恢复。 | 只在 retryable class 匹配时重试；指数/固定 backoff 符合 `/v1/operations`；恢复后成功。 |
| REL-02 | 持续故障触发 Max Try。 | 重试次数等于 policy `max_attempts` 后停止；结果含最终错误和 attempts；不无限循环。 |
| REL-03 | 单次工具超时但总 deadline 未到。 | 下一次 attempt 有独立 attempt timeout；总耗时不超过 total deadline；超时后取消执行。 |
| REL-04 | 提交 queued/running 任务后取消。 | 状态和 SSE 均结束为 cancelled；worker 不把后到结果写回。 |
| REL-05 | 杀死 worker 后重启。 | stale lease 按窗口回收；任务恢复或标记可重试；不把半成品当成功 artifact。 |
| REL-06 | 7 个 MCP 中停掉一个非核心服务。 | `/ready` 显示该服务失败；其余服务仍可用；依赖它的任务显式失败/降级，不伪装 ready。 |

### 9.2 缓存与冷启动

| 用例 | 操作 | 通过标准 |
| --- | --- | --- |
| CACHE-01 | 对同一图片连续跑两次普通请求，再改 `SEMANTIC_VERSION` 或清理 cache。 | 第二次命中缓存时记录 cache key/hit；版本变化后不复用旧语义结果。 |
| CACHE-02 | 设 `MATCURVS_DISABLE_TRAJECTORY_CACHE=1` 和独立 `MATCURVS_CACHE_ROOT` 重跑真实图。 | trajectory cache hits=0；输出、坐标空间和修复审计仍可重复；不能把缓存命中误记为冷启动。 |
| CACHE-03 | 相同内容不同文件名上传两次；记录重复 artifact。 | 内容寻址 SHA 相同，复用或明确去重；不因文件名变化改变结论。 |
| CACHE-04 | 两用户分别在隔离目录上传同一文件并查询。 | 不泄漏彼此 upload/job/artifact；缓存隔离不跨身份暴露内容；公共只读模型缓存可复用但必须返还相同契约。 |

### 9.3 安全与隐私

| 用例 | 操作 | 通过标准 |
| --- | --- | --- |
| SEC-01 | 检查 config/env/trace/artifact/job/error 中是否有 API Key、token、Authorization、URL userinfo。 | 不输出凭据明文；trace/错误经过 redaction；API Key 只在服务端读取。 |
| SEC-02 | 通过 `/v1/uploads`/ZIP 尝试 `../`、绝对路径、符号链接、超深目录。 | 只保留安全 basename；越界路径拒绝/忽略；不能在项目外写文件。 |
| SEC-03 | 通过 `/v1/tools/run` 传 `output_dir=/tmp/或/etc`、读取其他用户文件。 | 调用方不能控制输出目录；文件参数只能解析到当前用户 uploads/document manifest；越权拒绝。 |
| SEC-04 | 构造 HTML/Markdown/脚本注入回答和文件名。 | 前端按文本渲染，不执行 `<script>`/事件属性；文件名和错误消息安全显示。 |
| SEC-05 | API 模式下把一个普通用户 token 用于 admin CIF review、读取他人 job/artifact。 | 返回 401/403/404；不能通过猜 ID 访问。 |

### 9.4 性能与容量

1. 用固定 10 张图、2 个 PDF、1 个 4 文件 batch，记录每个阶段耗时：upload、queue、tool、worker、SSE 首事件、最终结果。
2. 记录同一请求的 p50/p90，和上次批准基线比较；性能回退需说明原因。
3. 分别跑 1/2/4 并发和 `scripts/studio_entry_loadtest.py --cache-bust`，确认没有重复工作、超队列上限或结果串线。
4. 对长 PDF/大批量任务确认事件持续更新、超时有取消路径、artifact 数量受控。
5. 不用固定旧机器的绝对耗时当唯一门槛；门槛应基于同机同模型、同缓存状态和同输入集的相对回归。

## 10. 第七阶段：数据资产与训练数据治理

| 用例 | 操作 | 通过标准 |
| --- | --- | --- |
| DATA-01 | 运行 `docs/COD_RAW_ASSET_AUDIT_20261220.md` 中审计命令，检查两个 COD 文件大小/SHA/形状/行数。 | SHA 与文档一致；`.pt` 为 `1000×4500`，无 NaN/Inf、无 2θ 元数据、9 条全零行；JSONL 44,580 行且不全被当作术语。 |
| DATA-02 | 检查 `data/SOURCES.md`、`XRD_README.md`、`prepare_cod.py`。 | 不再声称“本机无 torch”；明确无许可证正文、无 2θ 网格；源 URL/镜像名可追溯。 |
| DATA-03 | 用 `test_paper_grouped_cv_audit.py` 检查训练/验证/测试 split。 | 同一论文不跨训练/验证/测试；holdout 不为拟合或伪标签生成提供输入。 |
| DATA-04 | 导出一次 batch training manifest。 | 每行含 source、display_name、job/trace、chart family、readiness、artifact/坐标来源；不把降级像素数据静默当真实物理数据。 |
| DATA-05 | 检查产物目录并执行 retention 规则。 | retention 仅清理白名单、超过年龄且不超字节上限的测试/临时文件；不删除原始 `data/datasets`、用户 uploads、ELN。 |

## 11. 自动化命令清单

### 11.1 必跑

```bash
export PY=/root/autodl-tmp/local-llama/venv/bin/python

$PY -m pytest -q agent/tests
$PY scripts/verify_single_host_runtime.py
curl -sS http://127.0.0.1:8090/ready | $PY -m json.tool
$PY scripts/agent_smoke_matrix.py
```

当前基线以最新全量测试为准；验收时 `/ready` 应为 7 MCP / 41 tools。

### 11.2 按改动范围补跑

```bash
# 重依赖曲线/视觉工具
$PY scripts/agent_smoke_matrix.py --include-heavy --tools \
  extract_curves extract_curves_precision \
  count_chart_curves count_chart_curves_consensus \
  classify_chart_panel

# PDF 重工作流
$PY scripts/agent_smoke_matrix.py --include-heavy --tools \
  extract_pdf_document_mineru extract_pdf_document_docling \
  extract_pdf_figure_curves process_pdf_chart_workflow \
  process_pdf_document_figures process_paper

# Materials Project 网络能力
$PY scripts/agent_smoke_matrix.py --include-network --tools \
  discover_materials compare_materials

# 写入型 ELN，只能在隔离/测试库执行
$PY scripts/agent_smoke_matrix.py --include-writes --tools \
  record_experiment get_experiment record_approval
```

### 11.3 发布前深度验收

```bash
# 真实 HTTP 批量 Test100；耗时较长，只在发布候选版运行
$PY scripts/evaluate_matcurvs_test100.py \
  --base-url http://127.0.0.1:8090 \
  --user-id matcurvs-qa-test100 \
  --reuse-uploads \
  --run-id test100_release_$(date +%Y%m%d) \
  --output eval/matcurvs_test100_release_$(date +%Y%m%d).json
```

发布门槛：

```text
完整 agent/tests：0 failed
/ready：7 MCP ready、41 tools、4 workers alive
quick smoke：0 failed
真实曲线人工抽检：坐标空间、overlay、图例颜色、曲线数、降级原因均一致
PDF/batch：可完成、可下载、可恢复、失败项不阻断其他项
安全：无 secret 明文、无越权下载、无路径穿越
性能：与上次基线相比无未解释的显著回退
```

## 12. 自动化已有覆盖与人工必测项

已有自动化测试主要覆盖：

```text
agent/tests/test_tool_contracts.py                 42 工具 envelope/schema/policy
agent/tests/test_mcp_http_middleware.py            HTTP MCP 与鉴权边界
agent/tests/test_sse_events.py                     SSE 事件与终止状态
agent/tests/test_platform_reliability.py            secret redaction、retention、queue、metrics
agent/tests/test_research_readiness.py             readiness 分级与 review 联动
agent/tests/test_review_revision.py                人工修正不覆盖原始 artifact
agent/tests/test_matcurvs_*                        MatCurvs 契约/回归/真实图
agent/tests/test_professional_analyzers.py          XRD/Raman/XPS/EIS/GCD/UV-Vis/SEM 契约
agent/tests/test_paper_processor.py                PDF 工作流与配方
agent/tests/test_materials_project_integration.py  内部 Provider 路由与契约
agent/tests/test_p0_p1_p2_materials_extensions.py   CIF、在线文献、曲线扩展
agent/tests/test_api_error_handling.py             HTTP 错误码与安全边界
agent/tests/test_ui_theme.py                       页面/主题静态契约
```

仍必须人工检查的项目：

```text
浏览器上传预览、发送后清空、滚动和折叠交互
SSE 打字机/阶段进度在真实网络下的视觉表现
overlay 与原图是否视觉一致、图例是否遮挡
PDF 选图、panel/曲线数是否符合图面
批量交付窗口是否只展示必要文件且可下载
降级结果的文案是否明确、不会误导成真实物理量
```

