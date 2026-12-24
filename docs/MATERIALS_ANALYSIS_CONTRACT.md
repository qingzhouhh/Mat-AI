# 图谱和曲线的计算规则

更新日期：2026-12-20

## 1. 这份文档解决什么问题

MatCurvs/OpenCV 负责把图变成曲线或轮廓；计算层负责回答“这些数字能不能
当成材料物理量使用”。如果直接给出没有单位、没有公式、没有假设的峰位或容量，
结果看起来像专业数据，但说明不了怎么来的。

因此结果里会附带一份统一的说明：

```text
schema_version = "materials-analysis/v1"
```

它不替换旧字段，而是在 `analyze_curve_file` 和 `analyze_image` 的结果里附加
`analysis_contract`。旧调用方仍可读 `peaks / metrics / particle_count` 等字段；
新调用方和 UI 应优先读 `analysis_contract`。

核心原则只有四条：

1. **先看坐标空间，再决定能不能算物理量**：`pixel`、`normalized_manual` 不能
   当作真实的 eV、degree、cm⁻¹、Ω 或 μm。
2. **每个指标都要带单位、公式、方法和置信度**：不能只给一个裸数字。
3. **缺必要条件就不算**：返回 `status=insufficient_input`，不用默认值拼出看似专业的数值。
4. **行业常用做法和当前工具能做的分开写**：例如 EIS 只有在提供频率轴和阻抗
   数据时才做 Randles-CPE 候选拟合；没有频率轴时只输出 Nyquist 几何近似，
   不能说成正式拟合。

## 2. 通用输出结构

```json
{
  "schema_version": "materials-analysis/v1",
  "analysis_type": "XRD|Raman|XPS|EIS|GCD|CV|UV-Vis|SEM|General",
  "status": "ok|degraded|insufficient_input|error",
  "inputs": {},
  "units": {"x": "degree", "y": "counts"},
  "metrics": [
    {
      "name": "peak_position",
      "value": 25.67,
      "unit": "degree",
      "formula": null,
      "method": "local_maximum_with_prominence",
      "confidence": 0.6,
      "details": {}
    }
  ],
  "assumptions": [],
  "warnings": [],
  "provenance": {
    "source": "local_engine:numpy/scipy",
    "source_file": "...",
    "coordinate_space": "x_real_y_pixel",
    "x_calibrated": true,
    "y_calibrated": false,
    "calibration_confidence": 0.91
  },
  "research_readiness": {
    "schema_version": "materials-research-readiness/v1",
    "level": "usable_with_limits|needs_review|trend_only|insufficient_input",
    "label": "可辅助分析（需遵守边界）",
    "confidence_model": "rule_based_triage_not_calibrated_probability",
    "can_use_for": [],
    "do_not_use_for": [],
    "next_actions": [],
    "issues": []
  },
  "review_required": true
}
```

状态语义：

| 状态 | 含义 | 使用方式 |
| --- | --- | --- |
| `ok` | 关键输入完整，计算正常完成 | 可作为工具结果使用，仍保留来源信息 |
| `degraded` | 有结果，但坐标、标定或算法走了降级路径 | 按提示使用，通常需要人工复核 |
| `insufficient_input` | 缺少必要参数，继续算会误导 | 不能当作有效结果，应补输入 |
| `error` | 文件、解析或算法错误 | 不作为有效指标展示 |

工具外层 `ToolResultEnvelope` 仍使用统一状态映射：

```text
analysis_contract.status = insufficient_input
-> envelope.status = needs_review
-> result.status = insufficient_input
```

这样既保留 Agent 统一的结果格式，也不会丢掉具体原因。

## 3. `analyze_curve_file` 输入规范

基础输入：

```text
curve_file             MatCurvs JSON 或 calibrated CSV 路径
task                   summary / peaks / fit_peaks / fwhm_main_peak / ...
series_index           选择的曲线索引
curve_label            可选系列名，优先于索引歧义
analysis_type          XRD / Raman / XPS / EIS / GCD / CV / UV-Vis / SEM / General
```

专业参数：

```text
wavelength_A           X 射线波长，默认 Cu Kα 1.5406 Å，但报告时必须写明
shape_factor_k         Scherrer 形状因子，默认 0.9，建议明确传入
instrument_fwhm_deg    仪器展宽 FWHM，单位 degree
ratio_mode             Raman D/G 比值模式：height 或 area
baseline_method        none / linear_endpoints / shirley / tougaard / percentile_10
d_range                 Raman D 峰窗口，例如 [1250, 1450]
g_range                 Raman G 峰窗口，例如 [1500, 1650]
current_a              GCD 电流，单位 A
sample_mass_g          GCD 活性物质质量，单位 g
time_unit              GCD 时间单位：s / min / h
voltage_unit           GCD 电压单位：V / mV
voltage_range          GCD 截止电压窗口，例如 [2.5, 4.2]
x_ranges               多峰/支路/双峰窗口；GCD 的 both 需两个区间
frequency_hz           EIS 逐点频率（Hz），与阻抗点顺序必须一致
branch                 GCD full / charge / discharge / both
```

通用扫描/峰值参数：

```text
prominence_fraction    峰显著度阈值，按曲线 y 跨度比例计算，默认 0.08
peak_model             pseudo_voigt（默认）/ 其他已实现拟合模型
max_peaks              最多输出峰数
top_n                  Raman top 峰数量
```

## 3.1 八类独立分析器

`agent/analyzers/` 把不同图型的计算拆成独立模块，并在 `chart_analyzer` 的
`family_analysis` 里返回同一套结构。`input_requirements` 逐项说明必需条件、
是否满足和证据；`refusals` 说明缺什么条件、哪些结论不能下；`limitations`
说明行业限制。它只读取现有曲线和用户传入的参数，不替换原来的扁平字段。

## 4. 各图型能算什么、不能算什么

### 4.1 XRD

当前可确定性输出：

- 峰位 `2θ`（需要真实 degree 坐标）；
- Bragg d-spacing：`d = λ / (2 sin θ)`，其中计算前必须把 `2θ` 除以 2；
- 峰拟合中心、FWHM、峰高、积分面积和拟合 R²；
- Scherrer 晶粒尺寸：

```text
beta = sqrt(beta_obs^2 - beta_inst^2)     # 若给出仪器展宽
D_nm = K * λ / (beta_rad * cos(theta))
```

行业上至少要写清：波长、K 值、FWHM 是实测还是拟合、是否做仪器展宽修正、
是否扣背景，以及是否存在微应变/尺寸分布。当前默认 `λ=1.5406 Å`、
`K=0.9`；没有传 `instrument_fwhm_deg` 时会明确警告尺寸偏小。若仪器展宽
大于等于实测 FWHM，工具拒绝计算，不产生负宽度或虚数尺寸。

限制：Scherrer 只给“相干衍射畴/晶粒”的下限近似，不是 SEM 粒径，也不是
全谱 Rietveld 精修。需要定量相含量、晶胞、微应变时必须使用完整谱图和
Rietveld/Le Bail/Williamson-Hall 流程。

### 4.2 Raman

当前可确定性输出：

- 指定窗口内的峰位和峰高；
- D/G 比值，明确区分 `height` 与 `area`；
- 基线方法：`none`、`linear_endpoints`、`percentile_10`；
- 峰高、峰面积以及使用的 D/G 窗口。

行业上报告 `I_D/I_G` 必须同时申明是峰高比还是积分面积比，是否扣基线、
基线类型、D/G 区间和激光波长。当前默认 D/G 区间为约 `1300±...` 与
`1580±...` 的碳材料工作窗口，适用于碳材料；不能把 200–1200 cm⁻¹ 的
无机材料 Raman 峰自动解释为 D/G 或石墨化程度。

限制：当前不做振动模式数据库的自动归属。若给出“283 cm⁻¹ 可能是什么键”，
只能算检索建议或模型解释，不能算成由曲线算法确认的物相鉴定。

### 4.3 XPS

当前可确定性输出：

- 峰位（eV）和相对峰高；
- 明确 caveat：峰高不是积分峰面积。

`task="xps_deconvolution"` 进一步支持：

- 背景：`none / linear_endpoints / shirley / tougaard / percentile_10`；
- 峰形：Gaussian、Lorentzian、pseudo-Voigt；
- 约束多峰最小二乘拟合，输出峰中心、FWHM、积分面积、面积占比、R²、残差和
  分量窗口（可由 `x_ranges` 指定初始范围）。

行业上做 XPS 价态比例/原子百分比需要：

1. 能量轴标定和电荷校正（常见 C 1s 284.8 eV，但必须结合样品实际）；
2. Shirley/Tougaard/线性扣背景；
3. 自旋轨道双峰约束、峰形、FWHM 与面积约束；
4. 灵敏度因子和拟合残差、置信区间；
5. 明确拟合模型和参数边界。

当前工具不会只凭峰高输出“Co²⁺/Co³⁺ = 3:2”这类结论。分峰面积占比是在所选
峰形、背景和窗口下的拟合结果，不等于自动得到的原子百分比或价态比例。若输入是
`x_real_y_pixel`，pixel y 只做方向反转换算用于形状拟合，结果仍是 `degraded` 和
`review_required=true`，不能当作可定量峰面积。

### 4.4 EIS

当前可确定性输出：

- 真实 `Z'/Z''` 坐标下的 `eis_metrics`；
- Nyquist 图实轴交点、最小实轴截距、几何近似的 `Rs` 与
  `Rct_geometric_estimate`；
- 明确标记 `nyquist_geometry_only=true`。

实际分析 EIS 需要频率轴、等效电路模型（如 R(RQ)(RQ)）、参数范围和
RMSE/χ² 拟合误差。提供与阻抗点等长、顺序一致的 `frequency_hz` 后，工具可用
Randles-CPE 候选模型：

```text
Z = Rs + 1 / (1/Rct + Q*(j*omega)^n)
```

输出 `Rs / Rct / Q / n`、复阻抗残差、R² 和 `ok / needs_review`。至少需要 7 个
有限点、正频率和真实 Z'/Z''；候选模型不等于唯一机理。没有频率轴时只能做
几何近似，Randles-CPE 返回 `insufficient_input`；没有真实阻抗轴时，不会把像素
坐标当作 Ω，也不会报告物理 Rs/Rct。

### 4.5 GCD

当前可确定性输出：

- 必须提供真实时间轴、`current_a`、`sample_mass_g`、`time_unit`；
- 比容量：`C = I · Δt / (3.6 · m)`，单位 `mAh/g`；
- 若同时提供真实电压轴和 `voltage_unit`，输出能量密度：
  `E = ∫ I·V dt / (3.6 · m)`，单位 `Wh/kg`；
- `branch=both` 且 `x_ranges` 明确给出 `[charge_interval, discharge_interval]`
  时，分别输出充电/放电支路比容量与能量密度，并计算
  `库仑效率 = 放电容量 / 充电容量` 和能量效率；
- 无支路区间时保留旧的 `branch_scope=full_curve_integral`，并在可用性中提示
  它不是可逆比容量。

实际计算电池容量还要区分充电/放电支路、活性物质质量依据、截止电压、倍率
（C-rate）、库仑效率和循环保持率。全曲线积分不能直接叫“可逆比容量”；需要
明确填写支路区间后再算。缺少电流、质量、时间单位或支路区间时返回
`insufficient_input`。

### 4.6 SEM/TEM 显微图

`analyze_image` 的 `particles` 和 `grain` 模式都返回完整的 SEM 结构，字段即使
未识别也保留为 `null`，不会删除：

```text
mode
scale_bar_present
scale_bar_text
scale_bar_pixels
scale_bar_value
scale_bar_unit
pixels_per_unit
pixels_per_um
physical_size_available
calibration_status
scale_bar_method
mean_perimeter_px
mean_particle_size_um
mean_perimeter_um
```

没有可靠比例尺时：

```json
{
  "scale_bar_present": false,
  "pixels_per_um": null,
  "physical_size_available": false,
  "calibration_status": "uncalibrated",
  "status": "degraded",
  "review_required": true
}
```

仍然输出像素域对象数、轮廓周长和可见字段，但不输出 μm 粒径，也不把
OpenCV 轮廓数说成真实颗粒数。有比例尺时才输出 `D10/D50/D90` 的等效圆直径
估计，并说明二维投影、分割敏感性和非三维粒径的限制。

`mode="fibers"` 使用多尺度 Frangi ridge、高斯预平滑（`sigma=0.8`，避免粗亮
纤维双边缘重复计数）、Otsu 阈值和连通域几何，输出纤维数、边界截断数、
长度/宽度 `D10/D50/D90/mean`、长宽比、取向直方图和对齐度。有比例尺时换算到
真实 μm/nm；空图、全黑图或小于 16×16 的输入返回 `degraded` 或
`insufficient_input`，并标记 `review_required=true`。

### 4.7 XRD 本地 CIF 物相匹配

MCP 工具 `match_xrd_phases` 接收观测 2θ 峰位、可选候选化学式、峰位容差和
top-k。它用本地已审核 CIF 与 `pymatgen` 计算理想 Cu Kα 粉末谱，按 observed→
reference 命中、强参考峰覆盖和位置残差排序，返回候选物相、hkl、匹配明细、
分数、top1-top2 margin 和歧义原因。

当前本地静态库只有 **3 个可用真 CIF**：`NaCl`、`Si` 和
`SiO2(alpha-quartz)`；通过审核的 CIF 提交可合并到本地检索。零候选、低分或
候选接近时返回 `needs_review`，不当作唯一物相。匹配只针对理想峰位，不包含
固溶体、择优取向、仪器展宽和应变；不默认查询 Materials Project。

## 5. 为什么不共用一个公式

不同图型的物理含义不同，能用同一套结构，但不能用同一套算法：

| 图型 | 最关键前置条件 | 缺条件时的正确行为 |
| --- | --- | --- |
| XRD | 2θ 真实标定、λ、FWHM、K | 拒绝 d-spacing/Scherrer，保留像素域峰位 |
| Raman | cm⁻¹、D/G 区间、基线、height/area | 不做 D/G 解释，不跨曲线比较绝对强度 |
| XPS | eV、电荷校正、背景、双峰约束 | 只报峰位/峰高；未满足定量条件时拒绝价态比例 |
| EIS | Z'/Z'' 真实 Ω、频率轴 | 无频率轴只做几何近似；无 Ω 坐标拒绝 |
| GCD | 真实时间、电流、质量、电压、支路区间 | 缺参数返回 `insufficient_input` |
| CV/UV-Vis | 电势/波长轴、实验模式、扫速/Tauc 假设 | 单曲线不能直接判定可逆性或带隙 |
| SEM | 比例尺、分割/纤维模式 | 无比例尺保留 null 字段，只给像素域 |

## 6. 本地验证

```bash
"$MATERIAL_AGENT_PYTHON" -m pytest -q \
  agent/tests/test_professional_analyzers.py \
  agent/tests/test_xps_analysis.py \
  agent/tests/test_research_readiness.py
```

覆盖项包括：八类分析器的统一结构、未知图型回退、无比例尺 SEM 完整字段、纤维
分割与空输入、XRD d-spacing/Scherrer 与本地 CIF 匹配、Raman area/baseline、
XPS 多峰拟合与像素 y 反转、Randles-CPE 频率对齐、GCD 支路容量/库仑效率，以及
降级/拒绝状态向 `research_readiness` 的传播。

## 7. 结果能不能用于科研：四个可用等级

`analysis_contract.status` 回答“这次计算有没有执行成功”，
`research_readiness` 回答更实际的问题：“结果可以拿来做哪一步”。
两者不能互相替代；规则分流也不是统计准确率。

```text
schema_version = "materials-research-readiness/v1"
```

| 等级 | 含义 | 典型场景 |
| --- | --- | --- |
| `usable_with_limits` | 关键坐标与结构检查通过，可按写明的前提辅助分析 | x 轴真实标定、曲线绑定明确、无未决冲突 |
| `needs_review` | 存在曲线数、图例、坐标或物理规则冲突，复核后再定量 | 曲线数未确认、标签低置信、自旋轨道标签顺序冲突 |
| `trend_only` | 只能看曲线形状和相对趋势 | 只有像素/归一化坐标，或 SEM 无可靠比例尺 |
| `insufficient_input` | 缺必要曲线或计算条件，得不出有效结论 | 0 条曲线、工具错误、GCD 缺电流/质量/时间轴 |

每个结果都必须带：

- `can_use_for`：当前结果可以支持的工作；
- `do_not_use_for`：不能直接下的结论；
- `next_actions`：补齐输入或复核的具体动作；
- `issues`：导致降级的确定性冲突项；
- `evidence`：坐标空间、x/y 标定、曲线数和结果状态；
- `confidence_model`：固定为
  `rule_based_triage_not_calibrated_probability`，表示规则分流，不是置信概率。

可用性判定由 `agent/research_readiness.py` 完成，并同时接入曲线提取、
`analyze_curve_file`、SEM 合同、PDF panel、批量训练清单、Chat 和 Studio。
若最终等级为 `needs_review`，worker 会登记人工复核项。人工提交结构化修正时，
`agent/review_revision.py` 会生成新的不可变 revision 和训练记录；原始提取
artifact 保持不变。

仍需注意的限制：

- XPS 分峰面积不是自动的原子百分比；价态比例还需要灵敏度因子、电荷校正和化学
  约束；
- EIS 的 Randles-CPE 是候选模型，不等于唯一机理；缺少频率或真实阻抗轴时拒绝
  定量 Rs/Rct；
- GCD 比容量必须明确电流、质量、时间单位和充放电支路；整条曲线积分不能当作
  可逆容量；
- SEM 无可靠比例尺时只做像素域统计；纤维统计是二维投影，交叉和边界截断仍需
  复核；
- 本地 CIF 物相匹配受库规模限制，不能代替全数据库检索或实验验证；
- Rietveld 不能从渲染图反推 Rwp/GOF 或相含量；
- 规则可用性等级不是模型准确率，也不能替代原始数据和研究判断。
