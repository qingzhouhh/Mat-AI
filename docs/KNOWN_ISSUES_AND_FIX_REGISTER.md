# Mat-AI 历史问题、通用修复与验证总账

更新时间：2026-12-22

这份文档不是单张图片的故障记录，而是 Mat-AI / MatCurvs 到目前为止的“问题总账”。后续排查应先按通用类型归类，再检查是否已有规则、测试和验收证据，避免对某个文件名或某张图片写特判。

本文状态含义：

- **已修复**：通用代码已落地，并有单元测试或真实数据回归。
- **部分完成**：主风险已封住，但精度或覆盖范围仍需继续提高。
- **保留边界**：当前能力明确不支持，系统必须提示限制，不能硬做结论。

所有项目内新增或偏离官方 MatCurvs 的实现，使用以下标记便于检索和面试讲解：

```text
# ##YYYYMMDD qing.zhou [PROJECT-ONLY] [BUGFIX | HARD-PATH | OFFICIAL-DIFF]
```

## 一、必须长期坚持的通用原则

1. **先判定图型与坐标空间，再谈寻峰和物理计算。** 没有真实 x/y 轴刻度时，只允许做像素几何和相对趋势分析。
2. **图例数量不是硬真值，图例文本不是样品名真值。** 曲线数由图像轨迹、像素证据、图例提示和质量门禁共同决定。
3. **模型只做它擅长的部分。** OCR、坐标标定、曲线追踪、峰检测、曲线计数、材料式校验尽量走确定性路径；LLM 负责理解意图、补足解释和组织结论。
4. **单一物理规则冲突不能被平均置信度掩盖。** 例如 XPS 自旋–轨道顺序冲突，必须触发告警、封顶置信度并进入复核。
5. **降级不是标签，而是契约变化。** 只有真实退回像素坐标、备用引擎、缺少刻度或物理假设不成立时才标记 `degraded`，并写明原因。
6. **所有外部或模型结论必须带来源、坐标空间、单位和限制。** 不允许把相对峰高说成价态比例，也不允许在未做等效电路拟合时声称得到 Rs/Rct。
7. **缓存必须带语义版本。** 规则、提示词、模型或输出结构变化后，旧缓存不能继续冒充新结果。

## 二、坐标轴与坐标空间问题

### AX-001：OCR 漏刻度、只看到部分刻度或向外疯狂外推

- **现象**：只识别到 70–80 中少数刻度，却输出负的横轴边界；或 OCR 把图内文字当作刻度。
- **根因**：把任意 OCR 数字直接当作轴刻度，缺少位置约束、刻度等间距检查、轴标签校验和边界保护。
- **通用修复**：先定位坐标轴和图框，再筛选贴近轴线、具有合理等间距关系的刻度；不满足条件时保留可读刻度范围并标记不确定，不做无边界合成外推。若可见刻度明确以 0 为下界且没有负刻度，图框边缘的小幅外推钳制到 0，避免出现 `-29` 这类假负坐标。
- **验证**：`test_characterization_priors.py` 新增零下界钳制回归；EIS 实图的 x 范围由负外推修正为 `0–500 ohm`；`test_matcurvs_p0_contracts.py` 和 100 图 real-x 指标继续通过。
- **相关代码**：`mcp_servers/matcurvs_tool.py`、`matcurvs_patch/postprocess.py`、`matcurvs_patch/characterization_priors.py`。
- **状态**：已修复主路径，仍需持续扩充真实图评测。

### AX-002：反向坐标轴处理错误

- **现象**：XPS 色谱图横轴从左到右由高到低，寻峰、校标和相关规则仍按递增轴计算。
- **根因**：默认“左小右大”，没有根据刻度值推断轴方向。
- **通用修复**：由 OCR 刻度值确定递增/递减方向；物理规则在像素方向和物理方向上分别判断。
- **验证**：反序轴 XPS 单测通过；2026-12-17 Fe 2p 实图验证通过。
- **相关代码**：`infer_x_axis_direction`、`check_xps_spin_orbit_order`。
- **状态**：已修复。

### AX-003：把像素 y 轴误报为真实物理强度

- **现象**：y 轴没有数字刻度，报告仍暗示绝对强度或跨曲线比较峰高。
- **根因**：x 轴标定成功后被错误外推到 y 轴。
- **通用修复**：坐标空间严格区分 `real`、`x_real_y_pixel`、`pixel`、`normalized`；只有 x 真实时明确 `y_axis_real=false`。
- **验证**：曲线导出、EIS 回答和图谱回答均检查 `coordinate_space`。
- **状态**：已修复。

### AX-004：图例数字、峰标签和坐标刻度混用

- **现象**：把图例年份、样品编号、峰位标注或 Miller 指数当作 x 轴刻度。
- **根因**：OCR 只给文本框，没有对文本框所在区域和语义做过滤。
- **通用修复**：轴刻度必须位于轴线附近并满足数值间距；图例、注释、Miller 指数、参考棒单独分类，不进入坐标标定集合。
- **相关代码**：OCR 轴校准、图例绑定、XRD 晶面识别。
- **状态**：已修复主要误用路径，复杂拼图仍需复核。

### AX-005：图上有 y 轴数字刻度，结果仍退回像素 y 或声称无数值刻度

- **现象**：Raman 图左侧明明标有 `1000–9000 a.u.`，输出仍是 `x_real_y_pixel`，并写“y 轴无数字刻度”；冷启动或完整 OCR 路径与快速路径结果不一致。
- **根因**：旧语义刻度校准只在快速路径执行，完整 OCR fallback 没有复用；外层 `caveat` 又在最终坐标空间确定前生成，导致恢复真实 y 轴后仍残留旧提示。
- **通用修复**：把左侧刻度共识提取抽成共享函数，快速路径和完整 OCR/Axis 路径统一调用。只有至少 3 个可读刻度、形成稳定线性关系、无 synthetic ticks、方向单调且置信度达标时才恢复 `y_real`；支持只恢复已有 OCR 框的缺位数字，不凭空造刻度。外层 caveat 改为根据最终 `coordinate_space` 生成。
- **验证**：`test_matcurvs_p0_contracts.py` 覆盖 `1000–9000` y 轴恢复、递减方向、真实坐标与 caveat；2026-12-17 Raman 实图由 `x_real_y_pixel` 恢复为 `real`，首个真实 y 点约 2099.3。
- **相关代码**：`_calibrate_y_from_semantic_ticks`、`fast path` 与完整 OCR fallback；`CALIBRATION_VERSION=20`、`SEMANTIC_VERSION=37`。
- **状态**：已修复主路径；没有完整数字刻度或刻度不可靠的图仍保留像素/相对坐标边界。

## 三、曲线计数与追踪问题

### CT-001：把图例 OCR 数量直接当作硬 K

- **现象**：图例被漏识别或同色图例合并后，后续追踪被强行限制成错误曲线数。
- **根因**：用文本线索代替图像证据。
- **通用修复**：图例只作为提示；曲线数由独立像素轨迹、颜色/连通域、前景分离和高质量引擎共同决定，并保留 `curve_count_source`。
- **验证**：100 图回归曲线数 100/100；`test_plottracer_adapter.py`、`test_matcurvs_p0_contracts.py`。
- **状态**：已修复。

### CT-002：固定 K 模型自我验证

- **现象**：使用错误 K，再由同一模型验证，看起来“一致”但实际是自我确认偏差。
- **根因**：没有独立来源交叉校验。
- **通用修复**：将图例数、前景轨迹数、独立引擎输出和几何拓扑作为独立证据；强制记录来源，并把数量冲突交给质量门禁。
- **状态**：已修复主链路。

### CT-003：同色曲线合并、重复轨迹或短小碎片

- **现象**：两条同色曲线被连成一条；同一曲线被重复输出；小噪点变成独立曲线。
- **根因**：只按颜色分割，缺少覆盖范围、交叉连续性、长度和重复度约束。
- **通用修复**：颜色聚类后继续做独立轨迹分离、交叉修复、短轨迹过滤和去重；曲线数与点数门禁共同判断。
- **相关代码**：`matcurvs_patch/curve_count_cv.py`、`centerline_tracer.py`、`crossing_repair.py`、`trajectory_repair.py`。
- **状态**：部分完成，复杂交叉和多色重叠图继续依赖复核。

### CT-004：参考棒、箭头、插图和图框被误计为曲线

- **现象**：XRD 参考棒、趋势箭头、图例线段、插图边框被输出成曲线。
- **根因**：只检查“有颜色/有前景”，没检查形态和语义。
- **通用修复**：结合绘图区、长跨度、连续性和上下文排除非数据图元；XRD 参考棒作为独立参考线，不进入样品曲线数。
- **状态**：部分完成，极端排版仍需纳入评测集。

### CT-005：不同引擎的曲线数/标签不一致却无提示

- **现象**：lite 引擎与 Plottracer 对同一图给出不同 K 或不同标签。
- **根因**：只取第一个成功结果，没有统一输出契约。
- **通用修复**：所有引擎在导出前经 `_apply_analysis_contract` 统一曲线编号、标签、坐标空间、峰归属和状态；不同来源必须在元数据中保留。
- **状态**：已修复。

### CT-006：旧缓存污染新算法

- **现象**：代码已经修复，但线上仍输出旧曲线数、旧标签或旧规则结果。
- **根因**：缓存键只有图像哈希，没有包含语义版本。
- **通用修复**：缓存键加入 `SEMANTIC_VERSION`；改变计数、标签、坐标或规则时递增版本；并保留关闭轨迹缓存的冷启动评测参数。
- **相关位置**：`mcp_servers/matcurvs_tool.py` 中 `SEMANTIC_VERSION` 与评测脚本冷缓存开关。
- **状态**：已修复；当前语义版本为 36，校准版本为 17。

## 四、图型识别与专业表征问题

### CH-001：图型识别为 Generic，导致套用错误模板

- **现象**：明明有晶面指数和 2θ 刻度，XRD 被输出为“材料谱图”；XPS/EIS 也出现错误模板。
- **根因**：图型只依赖单一 OCR 关键词或颜色线索，缺少组合特征和上下文约束。
- **通用修复**：综合坐标轴单位/范围、峰形、标注词、图例、面板上下文判断图型；无法确认时输出 Generic，但 Generic 不应伪装成专业结论。
- **状态**：部分完成；100 图历史回归图型匹配 95/100，仍有 5 个边界样例。

### CH-002：XPS 红色平滑基线被误当作样品谱

- **现象**：系统把背景/基线识别成 Fe 2p1/2 或 Fe 2p3/2 曲线，并对基线报峰。
- **根因**：仅根据图内文字和颜色绑定曲线，没有检查曲线几何是否具备谱峰。
- **通用修复**：对 XPS 曲线做确定性角色分类：`sample_spectrum`、`background`、`unresolved`；背景线 `peak_applicable=false`，不寻峰、不做样品名绑定。
- **验证**：2026-12-17 Fe 2p 实图确认 1 条背景线 + 1 条样品谱；`test_characterization_priors.py` 8 项通过。
- **相关代码**：`classify_xps_curve_roles`、`_apply_characterization_checks`。
- **状态**：已修复。

### CH-003：XPS 轨道标注被当作曲线名或样品名

- **现象**：输出 `curve_1=Fe2P312`、`curve_2=Fe2P12`，把轨道写成样品名。
- **根因**：图内文字直接进入 series binding，没有区分样品名与轨道标注。
- **通用修复**：独立解析 `C 1s`、`Fe 2p1/2`、`Fe2P312` 等写法；同一元素多个子峰合并为母轨道 `Fe 2p`，轨道文本不进入样品名。
- **状态**：已修复；OCR 轨道保留原文，不静默篡改。

### CH-004：图内 XPS 自旋–轨道标签写反但无告警

- **现象**：低结合能侧标为 2p1/2、高结合能侧标为 2p3/2，系统照单全收，置信度仍接近 0.94。
- **根因**：缺少物理先验检查，且综合分被平均化。
- **通用修复**：根据轴方向检查 p/d/f 自旋–轨道顺序；发现冲突保留原图 OCR，增加 warning，写入 review reason，强制 `review_required=true`，综合置信度封顶 0.72。
- **验证**：2026-12-17 Fe 2p 实图触发 `spin_orbit_label_order_conflict`，输出明确说明低结合能侧通常应为 Fe 2p3/2。
- **状态**：已修复。

### CH-005：把归一化峰高说成峰面积或组分比例

- **现象**：只做曲线自身 0–1 归一化，却容易让人误解为含量、价态比例或面积比。
- **根因**：峰检测输出峰高，没有做背景扣除、基线、峰形拟合和灵敏度因子修正。
- **通用修复**：固定声明“相对强度是曲线内归一化峰高，不是积分峰面积”；价态/组分比例只在专门分峰拟合后另行计算。
- **状态**：保留边界，已在回答和 artifact 中明示。

### CH-006：EIS Nyquist 图被套用普通光谱寻峰

- **现象**：EIS 图输出“主峰 102.691”，把半圆弧当光谱峰。
- **根因**：所有曲线图都走同一套 `_analyze_spectrum_peaks`。
- **通用修复**：EIS 路径禁用普通光谱寻峰，清空 `peak_analysis`，改为 Nyquist 几何分析（半圆弧、低频尾斜率、相对几何关系），并写入 `spectral_peak_analysis.applicable=false`。
- **验证**：2026-12-17 EIS 实图 `peak_analysis=[]`，不再出现主峰；`test_characterization_priors.py` 和多选测试通过。
- **状态**：已修复。

### CH-007：EIS 在无真实 y 轴和等效电路拟合时伪造 Rs/Rct/Warburg

- **现象**：看到半圆就直接报 Rct、Rs 或 Warburg 系数。
- **根因**：忽略 y 轴单位和像素坐标，也没有等效电路拟合。
- **通用修复**：明确区分 `x_axis_real`、`y_axis_real`、`quantitative_ready`。当前只有几何比较时，只说明“哪条曲线中段更低/低频更陡/近似交点”，不冒充电路拟合数值。
- **状态**：保留边界；只有真实 x/y 坐标和明确等效电路后，才允许输出拟合参数。

### CH-008：Raman D/G 比值和峰位误判

- **现象**：在 300–1800 cm⁻¹ 图上给出明显不符的 D/G 或把其他峰错认成 D/G；或者没有 D/G 区时强行报错值。
- **根因**：基线、峰宽、波数范围和单位识别不稳。
- **通用修复**：只在下限、区间和 D/G 特征满足条件时计算；否则明确“D/G 未检出/不适用”，不编造数值。
- **状态**：部分完成；真实图仍需按区间和基线质量复核。

### CH-009：XRD 峰位、Miller 指数和参考棒混淆

- **现象**：把 (003)/(018) 等 Miller 指数当 2θ；把标准参考棒当样品曲线；只凭峰位直接断言物相。
- **根因**：未区分晶体学标注、参考谱、样品谱和理论峰。
- **通用修复**：Miller 指数仅作晶面标注，不进入峰位；参考棒单独输出；d-spacing 由 2θ 和波长计算；物相判断要求匹配标准卡片/本地 CIF，并注明数据来源。
- **状态**：部分完成；没有标准卡片时只报告峰位和 d-spacing，不强行定相。

### CH-010：Rietveld 图没有专门优化，固定输出 degraded

- **现象**：Rietveld 拟合图（Sim/Exp/Difference）被当普通曲线，或被固定标记 degraded；颜色追踪无法处理同色多段曲线。
- **根因**：之前把“颜色”当角色，忽略 OCR 文本和峰位残差结构；状态也错误依赖引擎名称。
- **通用修复方向**：先通过 OCR/图例识别 Sim、Exp、Difference 角色；Difference 用零线附近的残差特征验证；反射位置只做几何估计和 d-spacing，不宣称 Rwp/相含量；状态由坐标标定、角色绑定、残差质量决定。
- **当前状态**：部分完成；已有 Rietveld 角色识别和混合路径，但不能把当前输出当作完整精修定量。

### CH-011：SEM/显微图被曲线模板处理，缺少标尺时仍给微米结论

- **现象**：上传 SEM 纤维图，系统输出曲线提取错误结论；或没有标尺却估算 μm 尺寸。
- **根因**：没有先区分曲线图与显微图；图像分析忽略比例尺存在性。
- **通用修复**：图像入口先判类型并路由到显微分析；输出 `scale_bar_present`，无比例尺时只给像素统计，不给 μm 或真实晶粒尺寸。
- **状态**：已修复路由边界，复杂显微图检测精度仍需评测。

### CH-012：预测 XRD 被误当成实验 XRD

- **现象**：预测 SiO2 峰位与用户预期不符，或没有说明结构来源。
- **根因**：结构/物相选择不明确，把计算结果和实验测量混在一起。
- **通用修复**：预测 XRD 必须标明本地 CIF、人工指定结构或外部结构数据库来源、晶胞参数、波长和计算假设；不把单一预测结果当作实验定相结论。
- **状态**：已增加输出边界；Materials Project 仅为可选数据源，未作为默认依赖。

### CH-013：XPS 分峰拟合图被当作多条独立样品谱

- **现象**：Zn 2p 分峰图里的 ZnO、Zn⁰、Zn(OH) 拟合组分被称为“样品谱”或多条独立样品曲线；总包络/基线可能与拟合组分混在一起，综合置信度偏高。
- **根因**：只按曲线颜色和文本绑定，没有先识别 `xps_deconvolution` 图结构，也没有区分 `measured_envelope`、`fitted_envelope`、`fitted_component` 和 `background` 角色。
- **通用修复**：先做 XPS 分峰结构识别，再按角色输出：背景/基线不参与普通寻峰和样品绑定，拟合总包络不冒充组分；彩色拟合组分可寻峰，但化学态名只作为组分提示，不是独立样品。拟合总包络判定使用 90% 分位振幅并先排除低振幅基线，避免三条单峰曲线中“稍宽的一条”被误升为总包络。
- **验证**：`test_xps_analysis.py` 覆盖化学态标签解析、分峰图识别与角色回答；2026-12-17 Zn 2p 实图输出 3 条 `fitted_component`（Zn(OH)、Zn⁰、ZnO），不再称为样品谱，回答明确不计算价态比例或 3:2 面积比。
- **状态**：已修复角色与回答边界；如果原始实验点/灰色总包络未被单独追踪，系统会明确说明其未计入曲线角色，不假装完整拟合。

## 五、置信度、质量门禁与复核

### QA-001：所有备用引擎都被写成 degraded

- **现象**：lite、Plottracer、hybrid 路线明明是主动设计路径，也被统一标成 degraded。
- **根因**：状态由“是否官方权重”决定，而不是由最终质量决定。
- **通用修复**：状态只由真实质量门禁决定；记录引擎来源但不因来源名称降级；只有缺少坐标、点数不足、峰/角色冲突等真正限制导致 `degraded` 或 `needs_review`。
- **状态**：已修复主要路径。

### QA-002：物理冲突下综合置信度仍然很高

- **现象**：轨道标签绑定错误或有顺序冲突，综合置信度仍为 0.93。
- **根因**：把多个启发式分项做加权平均，没有“硬约束否决”。
- **通用修复**：冲突项触发置信度封顶 0.72、`review_required=true`，并输出 `warnings` 和 `review_reasons`；综合分声明为规则自检分，不是准确率或统计概率。
- **验证**：2026-12-17 Fe 2p 图置信度从原先约 0.937 封顶为 0.72，并进入复核原因。
- **状态**：已修复。

### QA-003：数值缺少溯源验证

- **现象**：回答里的数字无法判断来自工具、OCR、模型推断还是格式文本。
- **根因**：回答与工具证据未建立逐项校验。
- **通用修复**：数值必须能映射到工具输出或明确计算步骤；验证器对不支持的数字发出失败/复核，不把未经证实的值写成确定事实。
- **状态**：已建立基础验证；复杂多工具回答仍需增强。

### QA-004：工具调用参数不匹配

- **现象**：如 `analyze_curve_file` 参数不匹配，发生在并行/错误规划链路。
- **根因**：自然语言规划没有严格对齐工具 schema。
- **通用修复**：工具注册表暴露 JSON schema，调用前校验；可确定的任务走固定路由；错误作为结构化工具错误返回，而不是复制到最终解释里。
- **状态**：已修复主要路由，Schema 验证继续覆盖全部工具。

### QA-005：复核结果只打印，没有工程闭环

- **现象**：L2 QA 的问题只写在日志，不能追溯、复跑或进入复核队列。
- **根因**：QA 指标与运行链路分离。
- **通用修复**：规则失败写入 `warnings/review_reasons`，worker 可注册复核项；评测脚本输出可机器读取的报告；修复后按语义版本重跑。
- **状态**：部分完成；数据治理还需要长期趋势看板。

## 六、PDF、批处理与 artifact

### PDF-001：定位到 Figure 但没保存原图和曲线

- **现象**：报告“自动选图 Figure 3”，但输出里没有 panel 原图或只生成 JSON。
- **根因**：图定位、裁剪、曲线提取和 artifact 打包没有串成同一条事务链。
- **通用修复**：Figure 定位后输出 page render、panel 图片、overlay、曲线数据和统一 ZIP；每个 panel 保留页码、Figure 号、图注和来源。
- **状态**：已修复主流程，复杂多 panel 仍可能漏切。

### PDF-002：PDF 没有匹配图时输出不清或硬跑错误模板

- **现象**：没有目标图，仍生成一堆空曲线；或只给模糊提示。
- **根因**：自动选图没有“无结果”状态。
- **通用修复**：返回 `no_matching_figure` / `no_matching_panel_after_extraction`，明确建议指定 Figure 或放宽图型过滤，不输出假曲线。
- **状态**：已修复。

### PDF-003：PDF 工作流直接报 `None`

- **现象**：用户看到“PDF 图表工作流失败：None”，没有可操作信息。
- **根因**：异常信息未归一化，空异常被直接转成字符串。
- **通用修复**：统一错误对象，至少返回错误码、阶段、文件、可重试性和下一步；无图与参数错误分开。
- **状态**：已修复基础错误封装。

### PDF-004：批量输出几十个下载项，页面杂乱

- **现象**：每个 panel、CSV、XLSX、JSON 都平铺出来。
- **根因**：artifact 注册没有按交付粒度收敛。
- **通用修复**：一个任务只在前端展示核心交付包；原始 JSON/CSV/XLSX/panel 保留在 ZIP 中，`batch_summary.json` 与 `training_manifest.jsonl` 作为可检索索引。
- **状态**：已修复。

### PDF-005：PDF 必须由用户明确指定 Figure，体验不完整

- **现象**：上传整篇 PDF 后系统只列候选图，不继续分析。
- **根因**：早期工作流仅支持单图工具参数。
- **通用修复**：默认整篇扫描并自动选图；支持按图型/任务过滤，返回候选得分和选中理由；“无图”不是失败而是一种正常结果。
- **状态**：已修复主流程，选图准确率仍建议继续评测。

### PDF-006：重复上传导致重复处理

- **现象**：同内容文件换名重新执行，消耗 OCR/GPU。
- **根因**：只按路径/文件名去重。
- **通用修复**：以文件内容 SHA-256 计算指纹；批内同内容复用；`resume_from_job_id` 可按 item fingerprint 复用已成功项。
- **状态**：已修复。

## 七、RAG、Agent 与模型调用

### AG-001：架构宣称 BM25 + Dense + RRF + Rerank，实际只走 BM25

- **现象**：`meta.algorithm=tfidf-bm25-v1`，没有触发 embedding 或 reranker。
- **根因**：可能是配置未生效、索引/模型未加载或资源不足走降级，但旧回答没有暴露真实路径。
- **通用修复**：实际每次检索固定返回 `retrieval_mode`、`dense_used`、`rerank_used`、降级原因和模型版本；不能用配置值冒充执行值。共享 literature 服务集中加载模型，避免每个 worker 重复占用显存。
- **状态**：已增加真实模式上报；是否走 dense/rerank 以单次结果为准。

### AG-002：同一次问答重复调用 `search_literature` 再自我 skip

- **现象**：Step 1 检索，Step 2 又计划同一调用，然后写“已检索，跳过”。
- **根因**：Planner 的上下文不足以感知已完成工具调用，或不同 answer mode 生成了不同规划。
- **通用修复**：请求路由先判断是否需要检索；已调用工具和参数指纹写入规划上下文；重复只读工具有确定性去重；交互问答和批量确定性路径分开；最终只保留一次检索证据。
- **状态**：已修复主要重复调用，保留调用轨迹便于审计。

### AG-003：一般知识问题被本地文献不足阻挡

- **现象**：问课题组方向或通用材料概念时，被要求“必须本地检索”，检索不到就答“现有本地文献不足以回答”。
- **根因**：把所有问题都强制绑定本地 RAG。
- **通用修复**：先做意图分类。明确的本地文档/实验记录检索优先本地；通用知识问题允许 Qwen 直接回答，同时标注不是本地文献证据；涉及最新网络事实时应明确模型时效限制。
- **状态**：已修复主路由，可按需知识扩展继续增强。

### AG-004：实体和谱学标签没有 grounding

- **现象**：人名、课题组、公式、材料式、元素/轨道文本混在一起，检索和回答容易漂移。
- **根因**：缺少实体归一化和类型约束。
- **通用修复**：使用实体 grounding 区分 people/team/org/formula/material/spectral label；不同实体走不同检索和回答策略。
- **状态**：部分完成，外部结构化库尚未全面接入。

### AG-005：Auto 与 Deterministic 回答不一致

- **现象**：同一问题在两种模式下检索次数、解释风格或数值不同。
- **根因**：确定性结果仍经过自由 LLM 扩写，回答 mode 没有落实到同一事实源。
- **通用修复**：数值、峰位、坐标、置信度全部由确定性工具生成；两种模式共享事实对象，仅解释/扩展深度不同；纯提取任务优先固定模板，减少 LLM 延迟和漂移。
- **状态**：已修复主要链路，继续用模式对照测试。

### AG-006：不必要地让所有问题都经过 LLM

- **现象**：简单曲线提取很慢，LLM 还可能改写数值。
- **根因**：没有“确定性任务直通”的路由。
- **通用修复**：已有工具且输入明确的任务直通固定工具与模板；只有开放解释、方案比较、知识扩展、复杂规划才调用 LLM。
- **状态**：已实现快速路径，后续继续压缩不必要模型调用。

### AG-007：图像结论只有统一模板，没有按图型扩展

- **现象**：XRD、Raman、XPS、EIS 都输出几乎一样的“主峰/次峰”文本，没有图型专业知识。
- **根因**：后处理只有通用峰表模板。
- **通用修复**：按图型派生专业字段和说明：XPS 轨道/角色/顺序检查，EIS Nyquist 几何，Raman D/G 适用性，XRD 2θ/d-spacing/晶面/物相边界；可选知识扩展只能在确定性结果之上追加，不能覆盖原始数值。
- **状态**：部分完成，本次已补齐 XPS 与 EIS 核心边界。

### AG-008：人物/课题组问题被小模型过度保守或误配方向

- **现象**：问“刘建军课题组是做什么材料的”时，回答先强调同名无法确认，或把材料领域实体配成其他方向；检索不到就机械拒答。
- **根因**：人物/课题组问题被当作普通本地 RAG，既可能被无关键词片段污染，也可能让 14B 在缺少实体先验时先输出免责声明。
- **通用修复**：增加项目内置的材料实体先验表，按最长别名精确匹配，不做语义邻居猜测；命中后先回答材料科技语境下最可能的机构与稳定研究方向，再补充同名核验边界。未命中时才调用 Qwen，并要求有合理候选时先答候选、无候选才说明信息不足。先验表明确标注“内置整理，非在线检索”，不伪造本地论文来源。
- **时效边界**：问“最新/最近/今年”时，静态实体先验不能冒充近期成果；回答追加时效边界，返回 `freshness.verified=false`，并说明需要在线日期过滤检索才能确认最新状态。
- **验证**：`test_agent_literature_fast_path.py` 验证精确命中不调用模型或文献检索、先给机构与方向再给同名边界，以及最新时效问题包含明确限制；2026-12-17 真实 CLI 命中后回答顺序正确。
- **相关数据**：`data/literature/materials-entity-priors.json`。
- **状态**：已修复主路径；新的实体先验应通过配置表增补，不在代码中写单个人名特判。

## 八、性能、缓存与内存问题

### PERF-001：单图响应从 3–4 秒退化到 1 分钟以上

- **根因**：主要风险是每次请求重新加载 OCR/VLM/Plottracer、多个 worker 重复加载模型、同步串行调用和无效 LLM 规划；不是单一因素。
- **通用修复**：OCR 与 Plottracer 常驻 Unix socket 服务；MCP 共享模型服务；工具懒加载；确定性直通；SSE 推送真实阶段进度；缓存语义版本隔离。
- **验证**：当前本地服务常驻；历史 100 图平均 3.063 秒/图（总耗时 306.281 秒）。
- **状态**：已改善，仍需按并发档位持续压测。

### PERF-002：轨迹缓存让问题“看起来修好了”

- **现象**：同图复跑很快，但结果仍带旧曲线数/标签；或者评测无法代表冷启动。
- **根因**：轨迹缓存复用了历史输出，语义变更后缓存键未更新。
- **通用修复**：缓存键包含 `SEMANTIC_VERSION`；评测脚本显式关闭轨迹缓存或使用新输入指纹；缓存命中必须在结果中可见。
- **状态**：已修复。

### PERF-003：worker 与 artifact 重复工作

- **现象**：同一文件在批内重复提取、重复 OCR、重复写 artifact。
- **根因**：批内没有内容指纹复用，worker 与导出层重复构造结果。
- **通用修复**：批内按 SHA-256 去重；统一导出出口执行一次标签/规则/状态处理；只注册必要交付 artifact。
- **状态**：已修复主路径。

### PERF-004：慢是因为内存占满了吗

- **结论**：不能把变慢直接归因于内存。2026-12-17 快照显示容器可用内存充足且无 swap；实际更常见瓶颈是 GPU 模型竞争、OCR/Plottracer 冷启动、CPU 线程争用和串行任务。
- **观测**：RTX 3090 24 GiB，约 11 GiB 空闲；宿主可用内存约 694 GiB；运行服务 RSS 合计约 10 GiB 量级（共享页不重复计）。
- **处理**：先看各阶段耗时、GPU 占用、OCR/Plottracer 队列和 worker 并发，不先加内存。
- **详细说明**：见 `docs/BATCH_PROCESSING_CONCURRENCY_AND_CAPACITY.md`。
- **状态**：已有观测结论，生产环境需要持续指标。

## 九、API、前端与交互问题

### API-001：`500: {"raw":"Internal Server Error"}` 无法定位

- **根因**：未捕获异常被框架直接变成纯 500，调用者拿不到错误码、job/trace。
- **通用修复**：统一异常边界，可恢复错误用 4xx/429/503；未知异常保留 request_id/job_id/trace_id 和服务端日志索引，不把内部堆栈直接泄露给用户。
- **状态**：已修复基础错误处理，新增接口继续沿用。

### API-002：前端轮询慢且状态刷新不实时

- **通用修复**：交互任务通过 `GET /v1/jobs/{job_id}/events` 使用 SSE 推送真实事件；前端用 fetch/ReadableStream 保持鉴权头；不再靠高频轮询。
- **状态**：已实现。

### UI-001：上传图片/PDF 不显示，发送后文本仍留在窗口

- **根因**：前端只保存路径，没有在消息对象中保留本地预览和提交状态；提交成功后未清空输入状态。
- **通用修复**：上传后生成预览卡片；发送后保留消息快照并清空编辑区；失败时恢复输入以便重试。
- **状态**：已修复。

### UI-002：导航胶囊大、工具标签抢戏、整体拥挤

- **通用修复**：Studio 改为紧凑左侧栏、通栏 MCP 状态面板、底部状态栏；标题使用现代无衬线，品牌可用克制衬线；颜色统一为象牙/墨色/深青/铜色。
- **状态**：已迭代，继续以可用性反馈微调。

### UI-003：图表在前、冗余文本在后；`curve_1_1` 难读

- **通用修复**：结果卡片先显示图与关键指标，下面仅给短解释和限制；图表控件使用样品名，真实提取不到标签时才回退 `curve_1`；重复的“结论/来源/已写入 artifact”合并。
- **状态**：已修复主要重复，个别提示仍需按功能入口校正。

## 十、MCP、可靠性与工程结构

### ARCH-001：MCP 是否解耦、哪些能降级

- **现状**：7 个 MCP server、41 个工具（2026-12-20），支持 stdio 与 Streamable HTTP；本地栈使用 HTTP（端口 8103–8109）。Agent 通过工具注册表和统一 envelope 调用，server 内部实现与 Agent 解耦。Materials Project 作为 `materials-property:8107` 的内部底层 Provider，不单独开放 8110。
- **降级边界**：轻量只读工具在 `auto` 模式可回退进程内；`materials-literature`、`matcurvs` 等共享重模型服务默认禁止进程内回退，避免每个 worker 重新吃显存。
- **状态**：已实现。

### ARCH-002：Max Try 不能三层无界相乘

- **根因**：外层 job、Agent tool、MatCurvs source 如果各自重试，最坏情况会指数或乘法放大。
- **通用修复**：每层单独设置上限和总 deadline；`matcurvs.extract` 外层最多 2 次、总预算 1000 秒；超时/模型不可用才重试，输入错误不重试；最后以总 deadline 截断。
- **相关文档**：`docs/SINGLE_HOST_RELIABILITY.md`、`docs/TOOL_CONTRACTS_AND_TRACING.md`。
- **状态**：已实现外层和多处内层约束，继续核对全部工具的乘积上界。

### ARCH-003：队列任务取消、worker 崩溃与重复领取

- **通用修复**：SQLite `BEGIN IMMEDIATE` 领取；heartbeat；stale lease 回收；`attempt_count` 与 `max_attempts` 限制；取消请求在 queued/running 都可见；retry 用 `retry_at`，不阻塞 worker。
- **状态**：已实现并验证。

### ARCH-004：代码难读、临时产物多、偏离官方难追踪

- **通用修复**：临时文件不进入主交付；主链路模块化（路由、job store、worker、工具契约、tool registry、artifact）；项目内差异加日期、作者和 `[PROJECT-ONLY]/[OFFICIAL-DIFF]/[BUGFIX]/[HARD-PATH]` 标记；中文注释只解释不直观的约束与边界。
- **状态**：持续整理中。

### ARCH-005：批量文件到底是不是并行的

- **事实**：一个 `/v1/chat/batch` 或 `/v1/papers/batch` 最多 20 项，批次内部默认逐项顺序处理；并发来自同时提交多个批次后由独立的 model/vision/gpu/cpu worker 消费。PDF 单个内部可配置 panel/figure 级 worker，上限 4。
- **状态**：这是当前设计边界，不等于 20 路并行；详见批量与容量文档。

## 十一、2026-12-17 两张实图的专项闭环

### 1. EIS Nyquist 图

输入：`data/datasets/matcurvs/test/17987dbb934802867f47118721c25feaa8474359ff85b68c2b05435ecef40e73_2.jpg`

闭环结果：

- 图型：`eis_spectrum`，不再标记为普通未知曲线图。
- 曲线：2 条；引擎为 Plottracer 本地路线。
- 坐标：`x_real_y_pixel`，`x_axis_real=true`，`y_axis_real=false`，`quantitative_ready=false`；可见刻度 0–500 ohm，图框边界不再外推出负值。
- 峰分析：`peak_analysis=[]`，明确不使用光谱主峰模板。
- 几何比较：约 54.98–194.08 Ω 的中段，包覆 PPy 的曲线整体更低；低频尾部更陡；两条曲线近似交点约 171.02 Ω。
- 输出边界：没有真实 y 轴和等效电路拟合，不报告 Rs、Rct 或 Warburg 数值。
- 已知小问题：图例 OCR 把 `Fe2O3@PPy` 识别成 `Fe2O@PPy`，缺少数字 3；系统不应靠猜化学式静默修正，应把原 OCR 文本和低置信风险保留下来供复核。

### 2. XPS Fe 2p 高分辨谱

输入：`data/datasets/matcurvs/test/196fbb46e6c8268db84684dd102d968daed90f7412cd995917bde5b657ec06c6_4.jpg`

闭环结果：

- 图型：`xps_spectrum`，轨道：`Fe 2p`。
- 曲线角色：curve 1 为背景/基线，curve 2 为样品谱。
- 峰：只有样品谱报告 712.152 eV 与 724.340 eV 两个峰；背景线不参与寻峰。
- 冲突：图内把低结合能侧写成 Fe 2p1/2、高结合能侧写成 Fe 2p3/2，与常规顺序相反。
- 系统行为：保留原图 OCR，不静默改写；写入 `spin_orbit_label_order_conflict`；`review_required=true`；综合置信度封顶 0.72。
- 局限：峰高仍是曲线归一化强度，不是面积和价态比例。

## 十二、当前明确没有接入的能力

以下方向可以继续建设，但不能在文档或回答中写成“已经接入”：

- Materials Project、OQMD、JARVIS 的在线 API；
- MatSyn25 合成流程知识图谱；
- ICSD 商业数据库；
- 通用外部在线文献自动检索作为默认问答路径；
- 完整的自动 XPS 分峰拟合、EIS 等效电路拟合和 Rietveld 定量精修；
- 多机 PostgreSQL/Redis/MinIO 生产集群（已有迁移方案和最小表结构，不代表当前本机已经多机部署）。

## 十三、“五层知识投向”在本项目中的落地映射

这份反馈可以借鉴，但应分层落地，不能把“计划接入”写成“已经接入”。

| 层级 | 方向 | 当前已落地 | 尚未落地 |
| --- | --- | --- | --- |
| 1. 结构化材料数据库 | 让 agent 有事实可查 | 本地 CIF 目录、pymatgen 结构/预测 XRD、SMACT 成分可行性、统一 provenance | Materials Project、OQMD、JARVIS、ICSD 在线检索和 MatSyn25 知识图谱 |
| 2. 表征硬先验 | 解决 XPS/EIS 误判 | XPS 背景/样品角色、轨道解析、自旋–轨道顺序；EIS 禁止光谱寻峰并区分真实坐标与几何估计 | 全元素 XPS 典型能级表、完整 XRD 标准卡片匹配、EIS 等效电路拟合 |
| 3. 合成与工艺知识 | 让 agent 能给方案 | PDF 配方/工艺参数抽取、ELN 记录和审批 | MatSyn25 结构化合成路线、前驱体约束和工艺知识图谱 |
| 4. 角色分离 | 规划、执行、验证分开 | 请求路由、固定工具直通、工具注册表、证据校验、规则自检、人工复核队列 | 独立通用 proposer/critic 多 Agent；当前先以确定性 verifier 保持可控 |
| 5. 常见错误模式库 | 防止同错再犯 | 本问题总账、单元测试、`warnings`、`review_reasons`、置信度封顶 | 可视化长期质量看板和跨版本漂移统计 |

当前最值得继续做的是第 1 层的“可查询数据源”和第 2 层的“表征规则库”，因为它们直接决定回答是否能验证；第 3–5 层再在稳定数据契约上扩展。

## 十四、新增问题时的记录模板

```text
编号：
类别：
现象：
复现输入：
根因：
通用修复（不能只修单图）：
影响模块：
回归测试：
真实样例验证：
仍有限制：
状态：
```

## 十五、当前验证基线

2026-12-17 验证结果：

```text
本轮专项测试：27 passed
本轮全量测试：321 passed
```

重点测试文件：

```text
agent/tests/test_characterization_priors.py
agent/tests/test_xps_analysis.py
agent/tests/test_matcurvs_p0_contracts.py
agent/tests/test_chart_analyzer.py
```

历史 100 图完整 HTTP 链路评测见：

```text
eval/matcurvs_test100_full_final_general_fixes.json
```

该报告记录：HTTP 完成 100/100，曲线数匹配 100/100，图型匹配 95/100，真实 x 轴 98/100，平均 3.063 秒/图。它是特定数据集和特定版本的结果，不是所有材料图的通用准确率承诺。

## 十六、2026-12-17：Hold-90 LR0.6/LR0.7 损失与填充谱误判闭环

- **现象**：普通 XPS/谱线噪声列较厚时被误判为面积填充谱，中心线整体取到噪声上沿；
  Hold-90 的 LR0.6/LR0.7 损失无法说明来自来源差异还是边界波动；评测输出 ID 只取
  16 位 SHA 前缀，导致 15 组、33 个面板的落盘产物互相覆盖。
- **根因**：旧实现仅按列厚判断填充谱，没有检查填充端点是否稳定共同基线；结果 JSON
  只保留匹配 IoU，没有近失区间和缺失曲线零分；Hold-90 同一多面板图片共享长前缀。
- **通用修复**：
  1. 填充谱需要同时满足“典型列厚足够”和“单段列端点 IQR 收敛”；普通噪声线保留
     40% 分位线芯采样。
  2. 评测输出名追加完整 panel ID 的短哈希，保证 90 个面板产物唯一。
  3. 新增 `scripts/analyze_hold90_lr_loss.py`，按来源、IoU 区间、近失区间及多轮差值
     拆分严格阈值损失。
- **验证**：验证集 q 扫中 `0.40` 的平均 IoU 与 LR0.6 最优；v41 Hold-90 严格冷测
  90/90 有效、0 轨迹缓存命中，panel LR0.5/0.6/0.7 = 53.11% / 37.56% / 16.19%，
  平均 IoU 0.4619；全量测试 424 passed、21 subtests passed。
- **相关文档**：`docs/HOLD90_LR_QC_20261217.md`。
- **状态**：已实现并完成严格冷测确认；`q=0.40` 保留为候选配置。

## 十七、2026-12-17：水印污染、EIS 离散 marker 误连与双模式部署

### QLT-001：浅灰水印被并入 XPS 曲线并产生假峰

- **现象**：Mn 2p XPS 图带浅灰 `manuscript` 水印；旧前景阈值把与深色谱线接触的
  浅灰像素并入同一连通域，结果出现 5 个假峰。
- **根因**：前景分割只按灰度阈值保留墨水，没有区分“深色曲线主体”和“靠近主体
  但灰度明显更浅”的水印；后续骨架/寻峰把水印折线当成谱线结构。
- **通用修复**：在颜色分组前逐连通域检查是否存在深色核心；只有存在深色核心的
  组件才剔除 `gray >= 190` 的浅灰像素，纯浅灰曲线因没有深色核心而原样保留。
- **验证**：Mn 2p 冷跑由 5 个假峰恢复为 641.171 / 653.086 eV 两个峰，曲线角色
  为样品谱 1 条，overlay 不再包含水印路径。
- **相关代码**：`matcurvs_patch/lite_engine.py`。
- **状态**：已修复，并有合成单测与实图冷跑验证。

### QLT-002：EIS 稀疏 marker 被错误连成锯齿线并产生假交点

- **现象**：Nyquist 图的测量点本来是离散 marker，旧链路逐列连成连续轨迹，再对
  错误插值做曲线交叉和 Rct/Rs/Warburg 比较。
- **根因**：通用曲线追踪器默认每条曲线每列都连续；未对 `eis_spectrum` 中“多个
  紧凑 marker、局部极大值、列间空隙大”的几何特征做显式角色判断。
- **通用修复**：仅在 EIS 图型检测 marker-only 几何；只输出各颜色 marker 中心点，
  跳过骨架和折线连接；禁止自动生成交点、几何比较及未拟合的等效电路参数；
  置信度按 marker 自检分封顶并进入人工复核提示。overlay 画散点而不是 `polylines`。
- **验证**：目标 EIS 图恢复 RNaP-1～4 四组离散 marker，overlay 不再连线；
  `geometry_comparisons=[]`，未输出 Rct/Rs/Warburg；回答数值溯源通过。
- **相关代码**：`matcurvs_patch/lite_engine.py`、
  `matcurvs_patch/characterization_priors.py`、`mcp_servers/matcurvs_tool.py`、
  `agent/core.py`。
- **状态**：已修复；其它非 EIS 图型不会触发该快路径。

### QLT-003：XPS p 轨道双峰间距规则过窄，派生值缺少证据

- **现象**：Mn 2p 两峰间距 11.91 eV 原本不在 `p` 轨道允许范围，且回答中的差值无法
  被数值溯源器找到，导致正确结果被判 `unsupported_numbers=['11.91']`。
- **根因**：把过渡金属 2p 分裂误按轻元素范围 0.2–8.5 eV 限制；两峰差值只在回答
  模板里计算，没有进入结构化 `chart_analysis.features`。
- **通用修复**：p 轨道物理范围修正为 0.2–26.0 eV；所有 XPS 两峰序列都把
  `peak_spacing_eV` 作为独立确定性派生量写入证据，不依赖是否通过双峰候选规则。
- **验证**：Mn 2p 冷跑数值溯源通过；新增 `test_mn_2p_spacing_is_structured_evidence_and_verifies`。
- **状态**：已修复。

### OPS-001：stdio 与 API/Streamable HTTP 双模式部署

- **实现**：`scripts/local_stack.sh` 支持 `start|restart local|api`，记录当前模式，
  并提供 `check-stdio` / `check-http`；`api` 模式强制启用认证，缺失 token 时拒绝
  重启且不破坏现有进程；`local` 模式清除继承的认证变量，避免本机被误锁。
- **验证**：`api` 模式下 `/studio` 200、`/v1/operations` 无 key 401/有 key 200、
  `/mcp` 无 key 401、7 个 MCP 带 key 全部 initialize；`local` 模式下 HTTP 和 stdio
  均通过。测试后已恢复 `local` 模式。
- **边界**：当前只有 loopback HTTP，没有公网 TLS 反向代理；远程熟人体验使用 SSH
  隧道，直接公网部署前必须增加 HTTPS、认证、配额和审计。
- **状态**：已实现并完成实际切换验证。

### 指标口径：Hold-90 LR/IoU 能证明什么、不能证明什么

- Hold-90 v45 的 **panel LR0.5 / LR0.6 / LR0.7 = 57.74% / 40.70% / 22.94%**，
  curve-weighted 为 **61.58% / 43.35% / 25.62%**，平均匹配 IoU **0.4871**。
- 2026-12-17 最终 v49 的 **panel LR0.5 / LR0.6 / LR0.7 = 58.39% / 40.70% /
  22.94%**，curve-weighted 为 **62.56% / 43.84% / 25.12%**，平均匹配 IoU
  **0.4942**，exact K **100%**；相对 v48 的 LR0.7 低 0.19 个百分点，不能宣称
  “所有阈值同时超过旧版最好值”。
- IoU 是单条预测曲线 mask 与单条 GT 曲线 mask 的 IoU，经 Hungarian 一对一匹配；
  不是整图前景 union IoU，也不是概率置信度，更不等于 overlay 肉眼观感。
- 因此，这些总体指标确实说明中心线/粘连修复有效，但覆盖不到水印误并、EIS 离散
  marker、角色绑定和单图 overlay 结构错误；不能用平均值掩盖本轮暴露的两类问题。
- Test100 历史报告没有逐曲线 pixel trajectory GT，因此不能报告 LR/IoU；只能报告
  曲线数、图型、坐标准备度、状态和延迟等链路指标。

## 十八、2026-12-17 复测：多色堆叠谱分隔线、叠加可见性与端到端批量

### QLT-004：多色堆叠谱把子图分隔线当成黑色曲线

- **现象**：`e8be2274..._1.jpg` 是红/蓝/黑三条堆叠 XRD 曲线。lite 引擎本可分
  出 3 条候选，但黑色曲线与两条全宽分隔线进入同一个 achromatic 掩膜；骨架把
  分隔线当成其中一条，后处理因有效曲线数变为 2 而放弃快路径。批量冷跑中又
  偶发落入 `degraded:analyze_xrd_image`，返回 0 条曲线、耗时约 20 s。
- **根因**：颜色分离后的每个色相掩膜没有统一执行“零起伏全宽横线清理”；堆叠
  子图各自的左边框长度不足整图 55%，逃过初始图框扫描，分隔线删除后仍与底层
  曲线相接。
- **通用修复**：在非 EIS 的无彩色掩膜进入骨架前，调用已有的
  `_strip_straight_horizontal_runners()`（保留唯一平坦数据的保护条件）；仅清理
  分隔线附近 ±3 px 的最外侧 2% 列，以及外侧 2% 列中存在长竖段的图框残段。
  规则只依赖几何结构，不读取文件名、问题文本或固定坐标。
- **验证**：同一图冷跑由 0 条/降级恢复为 3 条/`status=ok`、`matcurvs_lite`，
  单图 IoU 0 → 0.3949，延迟 19.98 s → 3.75 s（单图重跑）。它仍未达到 LR0.5，
  所以只修复链路稳定性，不冒充高精度。

### QLT-005：黑色/灰色曲线的 overlay 与原图混在一起

- **现象**：旧 overlay 对黑色曲线仍使用深灰描边，并以 28% 权重叠加，结果肉眼
  看起来像原图没有提取；灰色 EIS 曲线也类似。
- **通用修复**：overlay 调色板改为高对比色（黑色曲线用青色、灰色曲线用洋红，
  其它颜色也改互补亮色），叠加权重调整为 45%，连续线宽 3 px，marker 轮廓 2 px。
  JSON/CSV 的坐标数据不变，只改善人工检查；overlay 不是 IoU 真值。
- **验证**：Mn 2p XPS、彩色 EIS、灰度双 EIS、XRD 负例及堆叠 XRD 的人工预览均能
  区分原线与提取线；新增 `test_overlay_uses_high_contrast_colour_for_dark_curves`。

### VAL-001：v49 全量与 Test100 复测

```text
agent/tests                                     344 passed
Hold-90 v49 (cold, oracle K, pixel-only)        90/90, exact K 100%, 0 errors
panel LR0.5 / LR0.6 / LR0.7                     58.39% / 40.70% / 22.94%
curve-weighted LR0.5 / LR0.6 / LR0.7            62.56% / 43.84% / 25.12%
mean matched IoU                                0.4942
median / mean panel latency                     2.6705 s / 4.1957 s
Test100 via HTTP batch (4 active jobs)          100/100, ok=68, degraded=32
Test100 curve-count match / family match        99/100 / 96/100
Test100 verification / real_x ready             100/100 / 98/100
Test100 total / average time                    342.5 s / 3.425 s per image
```

- **形式对比**：v49 的 LR0.5 与 v48 相同，LR0.6 +0.19 个百分点，平均 IoU +0.0044，
  exact K 由 98.89% 恢复到 100%；LR0.7 比 v48 低 0.19 个百分点。v49 的 LR0.5
  高于 v45，LR0.6/LR0.7 与 v45 持平，平均 IoU 高于 v45。
- **报告**：`eval/agent_hybrid_hold90_20261217/v49_hold90_stack_overlay_fix.json`、
  `eval/agent_hybrid_hold90_20261217/v48_v49_lr_loss_analysis.json`、
  `eval/matcurvs_test100_final_20261217_v2.json`。
- **边界**：当前没有公网 HTTPS；`local` 模式仅适合本机/SSH 隧道，`api` 模式
  提供 API Key 认证但仍需 TLS 反向代理才可公网暴露。

## 十九、2026-12-18：空心 marker、证据融合与 v50c 去重加固

### QLT-006：空心 marker 孔洞混尺度导致漏线并生成锯齿外轮廓

- **现象**：同一颜色掩膜里既有空心 marker 的大孔，也有坐标轴/文字的小孔。
  旧 `_hollow_marker_chain` 把全部孔洞放进同一面积方差池，异尺度孔洞会让合法
  marker 链失败；连续骨架又把 marker 外轮廓追踪成锯齿线。
- **根因**：孔洞分组没有按尺度隔离；离散 marker 中心天然是背景，无法用连续
  轨迹的“点是否落在墨迹上”和“正常点间距是否出现大缺口”评分。
- **通用修复**：
  1. `_hollow_marker_chain` 先按孔洞面积尺度分组，再在每组内做 y 邻域中位数、
     间距 CV、面积 CV 和横向跨度检查，只接受规则的闭合 marker 中心链。
  2. 空心 marker 检测移到 annotation/inset 过滤之后，避免 OCR 框和插图孔洞
     进入候选。
  3. 融合评分为 marker 单独计算 16 方向闭合环支持、连接后的 x 覆盖、按 marker
     数量尺度归一化的计数证据和规则性；只惩罚异常长间隔，不惩罚正常 marker 间距。
  4. 最终曲线全部为 `marker_only` 时保留离散中心语义，不沿外轮廓连线。
- **验证**：重点样本由 2 条锯齿线恢复为 3 条空心 marker 中心链（每条 49 点），
  `gap_cv≈0.01`、`area_cv≈0.02–0.04`，单样本平均 IoU 约 0.067→0.391；相关
  合成测试覆盖混尺度孔洞、随机孔洞/OCR 排除和 `marker_only` 证据保留。
- **相关代码**：`matcurvs_patch/lite_engine.py`、`mcp_servers/matcurvs_tool.py`、
  `agent/tests/test_matcurvs_regressions.py`。
- **状态**：已修复并通过合成测试与 Hold-90 冷测。

### QLT-007：多引擎证据融合、坐标空间与 K 回滚保护

- **现象**：Plottracer/trained-foreground 在空心 marker、细线或局部遮挡图上会
  给出锯齿轨迹，而 lite 候选往往更平滑；直接把非 lite 结果固定替换成 lite 会在
  其它图片上丢精度。首轮融合还发现混合 `real`/`normalized_manual`/`pixel` 空间，
  以及融合后下游碎片过滤把 K 条删成 K-1/K-2 的问题。
- **根因**：不同引擎的坐标字段可比较但坐标系未统一；融合选择没有在最终碎片
  过滤后再次核对 K；初始近重复去重阈值过高。
- **通用修复**：
  1. `_fuse_curve_candidates` 只使用同图前景墨迹、文字/图例/图框掩膜和结构规则
     比较候选，不读取文件名、哈希、GT 或固定坐标；综合支持度不高于基线时保留
     基线。
  2. 融合后坐标空间不一致时统一回落到同图栅格像素，并清空无法成对对应的 real
     字段；全部来自同一空间时不改写。
  3. `_fuse_baseline_with_lite_candidates` 在融合后先跑同一套 `_filter_curve_fragments`；
     若过滤后仍为 K 条则采用，否则回滚到基线并显式记录 `post_filter_rollback`。
  4. 前景近重复候选去重阈值由 0.62 收紧到 0.42。依据是 Hold-90 人工 GT 不同
     曲线的最大前景 IoU 为 0.418；堆叠谱图中 IoU≥0.42 的近似重复候选不能同时
     挤进 K 个名额。
- **验证**：Hold-90 v50b exact K 90/90、0 errors；v50c 进一步关闭了堆叠 XRD 中
  的重复入选问题，exact K 仍为 90/90。融合日志中 43 个 lite 面板保持原路径、
  38 个面板应用融合、6 个保留基线、2 个触发回滚。
- **相关代码**：`mcp_servers/matcurvs_tool.py`、
  `agent/tests/test_matcurvs_regressions.py`。
- **状态**：已修复并完成严格冷测；去重阈值有合成回归测试锁定。

### VAL-002：v50–v50c Hold-90 冷测对照

```text
v49  exact K=100.00%  mean IoU=0.4942  panel LR0.5/0.6/0.7=58.39%/40.70%/22.94%
v50  exact K= 97.78%  mean IoU=0.5358  panel LR0.5/0.6/0.7=64.31%/44.56%/23.33%
v50b exact K=100.00%  mean IoU=0.5350  panel LR0.5/0.6/0.7=64.87%/45.02%/23.15%
v50c exact K=100.00%  mean IoU=0.5360  panel LR0.5/0.6/0.7=64.81%/45.24%/23.37%
```

- v50c curve-weighted LR0.5/0.6/0.7 = **67.49% / 48.28% / 26.11%**；相对 v49
  平均 IoU **+0.0418**，panel LR0.5/0.6/0.7 分别 **+6.43/+4.54/+0.43** 个百分点。
- 分来源收益：`matcurvs_lite` 43 个面板 IoU 0.6064→0.6064（保持不变）；
  `plottracer` 42 个面板 0.4006→0.4682；`matcurvs_trained_foreground` 4 个面板
  0.2660→0.4980。收益来自非 lite 路径的证据融合和空心 marker 修复，而非修改
  lite 主路径。
- 速度代价：Hold-90 中位延迟 2.6705→2.9460 s，平均延迟 4.1957→4.3865 s；
  融合阶段中位 0.408 s。Test100 真实 HTTP/SSE 为 100/100 无错误、平均 3.477 s/张，
  相对 v49 3.425 s/张增加约 0.052 s/张。
- 指标口径：IoU 是单条预测 mask 与单条 GT mask 经 Hungarian 匹配后的 IoU，
  不是整图前景 union IoU，也不是概率置信度；overlay 的肉眼观感不等于 IoU。
- **报告**：`eval/agent_hybrid_hold90_20261217/v50c_hold90_dedup_guard.json`、
  `eval/matcurvs_test100_v50c_20261218.json`。
- **状态**：v50c 作为当前生产候选；v50 因 exact K 97.78% 仅保留作历史对照。

### VAL-003：Test100 自动计数残余问题

- **现象**：v50c Test100 为 100/100 无错误，但自动 K 仍有 2 个面板多计 1 条
  （XPS 分峰 5 vs 4、XAFS 3 vs 2），曲线数匹配 98/100；图型匹配 96/100；
  real-x 就绪 98/100；HTTP/SSE 校验 100/100。
- **边界**：Test100 无逐曲线 pixel trajectory GT，不能报 LR/IoU；其曲线数误差
  属于公开测试 split 的自动计数估计问题，不应通过按文件名或哈希硬裁来掩盖。
- **后续**：在自动计数路径中研究“重叠/分峰候选的重复度与峰组合同源判断”，优先
  使用与 oracle-K 路径解耦的通用规则；人工指定 K 的 Hold-90 oracle 路径不受此
  残余问题影响。
- **状态**：已记录，待下一轮计数估计专项优化。

## 二十、2026-12-18：证据融合连续质量惩罚过宽导致真实曲线回退

### QLT-008：稀疏复合轨迹误入选与质量门槛过宽的双侧边界

- **现象**：长跨度候选经过图框、inset、图例和文字碎片时，能通过大量孤立前景
  点把 `support1/support2/span/cnt` 与覆盖奖励刷高；初版连续质量惩罚加入后，
  又因阈值过宽误伤正常连续曲线，表现为 Hold-90 的 `9be51b8c..._1` 从正确
  lite 曲线（IoU 0.5974）回退为弱基线（IoU 0.1287）。
- **根因**：`span/support/coverage` 衡量跨度与前景接触，但不能单独证明一条
  轨迹连续；必须辅以真实列覆盖、插值采样支持、未支持段和颜色一致性。但若把
  这些指标设成 `0.80/0.90/0.05/0.75` 这样的常态阈值，正常遮挡与颜色波动也会
  被当成低质量，导致候选排序反转。
- **通用修复**：在 `mcp_servers/matcurvs_tool.py` 中把
  `_EVIDENCE_CONTINUOUS_QUALITY_LIMITS` 收窄为极端异常守卫：
  `column_density<0.50`（权重 0.20）、`sample_support<0.70`（0.18）、
  `unsupported_fraction>0.25`（0.14）、`color_consistency<0.55`（0.10）。
  只在越过阈值后按缺口线性扣分；空心 marker 不参与该连续轨迹惩罚；正常曲线
  不额外抬分，保持评分尺度、exact K 和坐标空间契约。
- **边界验证**：
  - `546c744d..._1` 的碎片候选特征为 `0.208/0.462/0.50/0.304`，分值
    0.8203→0.6595，不再入选；该面板保持 K=2 且 IoU 提升。
  - `9be51b8c..._1` 的真实 lite 曲线为 `0.710/0.813/0.115/0.643`，不触发
    扣分；0.8494>0.8413，IoU 恢复为 0.5974。
  - 新增合成回归测试
    `test_moderate_quality_curve_keeps_advantage_over_weaker_baseline`，与原有
    `test_sparse_composite_cannot_outrank_supported_short_curve` 同时锁定两侧
    边界；全量单测 `376 passed`。
- **冷测**：v66 Hold-90 为 90/90 有效、0 errors、exact K 100%，mean matched
  IoU 0.547740，panel LR0.5/0.6/0.7 = 68.24%/48.56%/24.98%，curve-weighted
  = 69.95%/52.71%/29.56%。在相同源码哈希下相对宽阈值版，平均 IoU +0.00740，
  panel LR0.5/0.6/0.7 分别 +1.65/+0.11/+1.70 个百分点。
- **并发与失败记录**：评测期间外部会话曾改写 `lite_engine.py`，最终结果在
  运行前后均确认其哈希为 `5b93ab1c...`；两路分片中
  `6ccef22d..._2` 因资源争用返回 `curve_extraction_failed`，串行重跑成功
  （K=2/2，IoU 0.4424）后通过 `--merge-inputs` 覆盖失败记录，未删面板或改分母。
- **报告**：`eval/agent_hybrid_hold90_20261217/v66_hold90_continuous_quality_guard.json`。
- **相关代码**：`mcp_servers/matcurvs_tool.py`、
  `agent/tests/test_matcurvs_regressions.py`、`docs/HOLD90_LR_QC_20261217.md`。
- **状态**：已修复并通过合成测试与完整严格冷测；阈值按“只拦截极端碎片复合
  轨迹”的通用规则固定，不包含文件名、图片哈希或固定坐标特判。

## 二十一、2026-12-18：宽域误删与连续曲线完整性近临界修复（v70）

### QLT-009：真实数据大域被网络图规则误删，完整轨迹又因近临界评分输给半覆盖基线

- **现象**：v67 完成自动 K 后处理修复后，Hold-90 出现两类回退：
  1. EIS 黑色实心数据曲线与文字、箭头/等效电路偶然粘连成宽连通域，被
     `_is_non_curve_network_component` 当成网络示意图整组删除；剩余 marker
     组随后只产出 1 条，`11c78c01..._1` IoU 从 0.4795 降到 0.3224。
  2. XRD 的 lite 候选覆盖 100% 列，Plottracer/trained-foreground 基线只覆盖
     约 50% 列；旧评分达到质量阈值后没有正向完整性奖励，完整轨迹因略压到
     OCR 文字框而低约 `0.00001`，`5e2da3e5..._1` 的 LR0.5 从 1 回退到 0。
- **根因**：组件清理规则只检查内孔数量、面积和填充率，没有限制“应只删除内嵌
  网络图”的尺寸域；证据评分只有低质量扣分，无法区分正常半覆盖与完整连续轨迹。
- **通用修复**：
  1. `_is_non_curve_network_component` 增加 ROI 尺度保护：组件宽或高超过
     绘图区 50% 时不在组件阶段整组删除，交由曲线质量门与同图证据融合判断。
     紧凑多孔晶格仍按原规则清理，规则不读取文件名、图型、哈希或固定坐标。
  2. `_evidence_candidate_score` 增加最多 **0.004** 的连续完整性加分，且只对
     非 marker 候选生效；`column_density/sample_support/color_consistency`
     分别在 `0.85→0.95` 做 ramp，`vertical_activity` 在 `0.08→0.16` 做 ramp。
     纵向活动度门控阻止列覆盖 100% 的平直底轴/参考线获得奖励。
  3. 中间试验先验证了无门控的 `0.010`：底部参考线会获得奖励并重排候选，因此
     不能采用；门控版 `0.010` 虽改善 Hold-90 LR0.5，但奖励尺度仍过强，LR0.7
     与整体排序不理想，也未采用。最终 `0.004` 只略高于 0.002 最小替换余量，
     仅修复近等分候选。
- **合成回归**：
  `test_network_component_guard_preserves_wide_data_region`、
  `test_complete_continuous_curve_gets_small_evidence_advantage`；与既有
  `test_sparse_composite_cannot_outrank_supported_short_curve`、
  `test_moderate_quality_curve_keeps_advantage_over_weaker_baseline` 同时守住
  碎片拒绝、真实曲线保护和近等分完整性两侧边界。
- **Hold-90 冷测**：v70 为 90/90 有效、0 errors、exact K 100%，mean IoU
  0.550389；panel LR0.5/0.6/0.7 = 68.52% / 49.30% / 23.87%，curve-weighted
  = 69.95% / 53.20% / 29.06%。相对 v66：LR0.5 +0.28、LR0.6 +0.74 个百分点、
  mean IoU +0.00265；LR0.7 下降 1.11 个百分点，作为已记录的权衡保留。
- **目标验证**：`11c78c01..._1` 恢复 lite 2 条与 IoU 0.4795；
  `5e2da3e5..._1` 恢复 LR0.5=1 与 IoU 0.6839。
- **报告**：`eval/agent_hybrid_hold90_20261217/v70_hold90_narrow_completeness_20261218.json`。
- **状态**：v70 作为当前生产候选；v66/v67 报告保留作历史对照。

### VAL-004：v70 真实 HTTP/SSE Test100、单测与部署验证

```text
agent/tests regression                          384 passed
local_stack.sh restart local                    /ready all true
MCP protocol checks                            7/7 endpoints passed
Test100 total / valid                          100 / 100
Test100 curve-count match                      100/100（v50c 98/100）
Test100 verification passed                    100/100
Test100 real_x_ready                           98/100
Test100 family match / problem samples         95/100 / 6
Test100 tool seconds median / P90              0.518 s / 6.978 s
Test100 trajectory cache hits / active jobs    0 / max 4
```

- Test100 在重启后的真实上传→批量任务→worker→MCP/SSE→artifact 链路上完成；
  第 5 批等待前 4 批释放名额属于 `MATERIAL_AGENT_MAX_ACTIVE_JOBS=4` 的正常容量
  控制，`/metrics` 无 stale running job。
- 并发运行全部 90 个 Hold-90 面板时曾出现一次瞬态前景失败（`d46d6cf2..._2`
  返回 0/1），单面板复现恢复正常并返回 1/1；最终 v70 两片冷测 0 错误，
  未使用样本特判或删除失败面板。
- **报告**：`eval/matcurvs_test100_v70_20261218.json`。

## 二十二、2026-12-18：早退质量门死分支与 marker/稀疏轨迹边界（v73）

### QLT-010：早退门禁实际未执行，且 marker 类型与融合稀疏阈值边界错误

- **现象**：v71/v72 在 Hold-90 中仍出现“lite 曲线数等于 K 就跳过完整链路”，
  例如 `00ed3152..._2` 的 lite IoU 明显低于 Plottracer；同时 EIS 的实心
  marker 被误判为空心 marker 而绕过连续结构检查，融合阶段的
  `column_density` 阈值也会错误拒绝间隔采样但前景真实存在的曲线。
- **根因**：`lite_route_gate` 初始化为 `enabled=False`，后续又以该字段作为
  执行条件，使质量检查成为死分支；`_curve_is_hollow_marker` 只看
  `trace_kind=marker_only`，没有要求空心环证据；融合门将连续曲线的列密度
  直接用于稀疏采样候选。
- **通用修复**：早退检查入口显式启用 `lite_route_gate`；空心 marker 必须
  同时满足 `sample_mode=hollow_markers` 和非空 `hollow_marker_evidence`；
  融合替换门移除 `column_density`，仅保留 `sample_support/xcov/color_consistency/gap`。
  规则只读当前图像和候选轨迹，不包含文件名、图片哈希、样本 ID 或固定坐标。
- **合成回归**：新增
  `test_lite_early_route_quality_gate_is_not_a_dead_branch`、
  `test_lite_marker_quality_exemption_requires_hollow_ring_evidence`；全量
  `agent/tests`：**386 passed**。
- **Hold-90 严格冷测**：`v73_hold90_structural_gate.json` 原始 89/90 有效、
  1 个资源错误；两张资源异常用当前代码独立冷缓存串行复跑后，合并报告
  `v73_hold90_structural_gate_merged.json` 为 90/90 有效、0 errors、Exact-K 100%：
  mean matched IoU **0.556042**，panel LR0.5/0.6/0.7 = **69.07% / 50.93% / 24.43%**，
  curve-weighted = **70.94% / 54.68% / 29.56%**。相对 v70 的
  0.550389 / 68.52% / 49.30% / 23.87% / 69.95% / 53.20% / 29.06%，
  IoU **+0.005653**、LR0.6 **+1.48 个百分点**。
- **已记录残差**：`11c78c01..._1` 的局部 EIS 曲线仍可能被 `xcov/gap` 门
  误拒；未按该样本放宽阈值。后续需要更多 EIS 开发样本验证“局部高支持曲线”
  规则，并考虑按论文分组的 panel-level 路由模型。
- **状态**：v73 规则版已作为当前 Hold-90 最佳候选保留；Test100 真实
  HTTP/SSE 回归和并发资源隔离尚未重跑，后续部署验证需补齐。

## 二十三、2026-12-19：同色虚线缺墨追踪、重合峰、图例线型与 mp-id 边界

### QLT-011：虚线/点线同色堆叠轨迹在缺墨列借用相邻曲线

- **现象**：同色实线、长虚线、点线共用一张 Raman 图时，虚线和点线在
  缺墨列没有前景像素；旧逐列动态规划强制每列选一个连续段，于是临时跳到
  相邻曲线，下一段再跳回来。overlay 出现大量竖条，曲线点序列中也有频繁
  的百像素级跳变。
- **根因**：`_trace_stacked_run_path` 只能在当前列的候选 run 中选择，没有
  “当前列缺墨、保留原轨迹继续等待”的状态；后续 `_is_single_run_column_trace`
  又要求 78% 列覆盖，合法但稀疏的虚线层被当碎片交给 `filter_components`
  再次删断。
- **通用修复**：
  1. `_trace_stacked_run_path` 改为带缺墨等待状态的集束动态规划：每个
     轨迹可携带位置与局部斜率等待下一段墨迹，只有切换代价明显更低时才
     转向相邻曲线；共享仅限贯穿整列的长竖直峰笔画。
  2. `_is_single_run_column_trace` 同时看占用列比例、横跨宽度与纵向起伏；
     点线/长虚线覆盖 45% 以上列且横跨主体时，直接进入骨架化，不再被
     连通域规则删断；多行文字仍因同列多段或纵向起伏不足被排除。
  3. 规则只读当前掩膜拓扑与像素轨迹，不读取文件名、哈希、图型或固定坐标。
- **回归用例**：新增
  `test_dashed_stacked_tracks_wait_instead_of_borrowing_neighbor_curve` 与
  `test_sparse_single_run_track_is_not_discarded_as_annotation_fragment`。

### QLT-012：重合峰只保留一条、图例线型示例导致标签缺失

- **现象**：XRD/Raman 多条曲线在同一 2θ/波数处都有峰时，旧结果只输出一条
  曲线的峰；同色实线/虚线/点线的样品名还会因行序碰巧不同而错绑。XRD 图
  首行图例 OCR 框包含线型示例时，左边界比文字图例偏左约 15 px，被列筛选
  掉出，最终只绑定两条曲线并标记 degraded。
- **通用修复**：
  1. 每条曲线独立寻峰并保留全部重合峰，只写
     `overlapping_curve_indices` 与 `overlap_peak_count` 审计字段，不合并、
     不删除曲线峰；overlay 按曲线颜色和形状分别标记。
  2. 图例和曲线两侧同时存在实线/非实线且能一一对应时，按真实线型匹配；
     多个非实线再按段密度区分长虚线与密点线，优先于颜色和行序。
  3. `_select_aligned_legend_column` 的左边界容差覆盖图例线型示例宽度，
     同时保留“纵向真实分行”检查，避免图内峰注释混入。
  4. `SEMANTIC_VERSION` 升至 `40`，旧语义缓存会失效并重建。

### MP-001：mp-id 概念题被当作数据库查询

- **现象**：问“Materials Project 的 mp-id 是什么”时，模型可能把概念词
  `mp-id` 填进 `discover_materials(material_id=...)`，工具回答“未找到 mp-id
  的条目”。
- **通用修复**：系统提示明确区分概念解释与具体查询；Agent 规划器后增加
  工具边界拦截；`discover_materials` 校验 `material_id` 必须是含数字的真实
  `mp-xxx` 编号，并拒绝空查询和 `mp-id`/`mp-ids` 概念词，统一返回
  `materials_project_query_required`。
- **回归用例**：
  `test_discover_materials_rejects_concept_word_and_empty_query`、
  `test_mp_id_concept_question_cannot_call_database_tool`。

### VAL-005：本轮真实样例与测试

```text
全量 agent/tests                                      427 passed
9c150..._1 XRD 重合峰                                  status=ok，3 曲线，13/16/16 峰，重合峰全保留
upload_0b5...jpg Raman 四曲线                           status=ok，4 曲线，重合峰全保留
upload_8a1e...jpg 实/虚/点线 Raman                     status=ok，3 曲线，line_style_match，overlay 无明显梳齿
upload_8bd0...jpg UV-Vis 透射谱                         status=ok，2 曲线，标签/坐标轴正确
upload_b549...jpg UV-Vis/发射率                          status=ok，2 曲线，标签正确
946f..._1 EIS                                           status=ok，4 轨迹，未误寻峰
196f..._4 XPS Fe                                        status=degraded，xps_spin_orbit_order_conflict 为规则自检
```

本轮**没有重跑 Hold-90/Test100 全量像素评测**，因此不宣称 IoU、LR0.5/0.6/0.7
数值提升。当前可引用的历史 v73 量化基线仍是：Mean matched IoU `0.556042`，
panel LR0.5/0.6/0.7 = `69.07% / 50.93% / 24.43%`，curve-weighted =
`70.94% / 54.68% / 29.56%`。本轮确认的是标签绑定、曲线完整性、重合峰审计、
overlay 可读性和 `mp-id` 路由边界的结构修复；这些改动是否转化为 IoU/LR 增益，
需要在更新时间戳后的冷评测中确认。

## 二十四、2026-12-19：Hold-90 v92 复核与窄峰连续性实验回退

### QLT-013：长竖段重叠奖励在堆叠/标注图上不稳定

- **现象**：尝试在 `_trace_stacked_run_path` 中奖励相邻列的纵向 IoU，以挽救窄
  高峰被抗锯齿小段截断的问题。局部面板 `8535e6..._1` 有提升，但合并 Hold-90
  从 v81 的 Mean IoU `0.564482` 回退到 `0.562297`，同时增加同迹
  `lite_keep_runners` 偏好余量后 LR0.6 由 `50.35%` 降到 `48.76%`。
- **根因**：长竖段不总等于真实峰。堆叠峰会让多个长段同时落在预测邻域；竖排
  标注和旋转文字也会形成 8%~9% 图高的短长段；在交叉/陡坡处，普通笔画的相邻
  重叠也可能被误奖。该规则缺少区分“曲线峰笔画”和“文字/相邻层笔画”的稳定
  证据，因此不同阈值和系数只会转移错误，无法得到跨面板一致收益。
- **处理**：撤销 `_EVIDENCE_KEEP_RUNNERS_PREFERENCE_MARGIN` 与
  `continuity_reward/vertical_overlap`，同时移除对应的单一面板回归测试；不保留
  任何按文件名、哈希、图型或固定坐标的补丁。
- **复核**：独立冷缓存重跑 v92，90/90 有效、0 errors、Exact-K 100%：Mean IoU
  `0.564482`，panel LR0.5/0.6/0.7 = `70.00% / 50.35% / 25.85%`，curve-weighted
  = `71.43% / 53.69% / 30.54%`。与 v81 完全一致。

### VAL-006：修复后的真实样例与全量测试

```text
全量 agent/tests                              452 passed
9c150..._1 XRD                                 status=ok，3 曲线，峰数 8/10/16
                                               重合峰审计 6/8/8，contract passed
946f..._1 EIS                                  status=ok，4 轨迹，EIS 专项分支
                                               spectral_peak_analysis=not_applicable
upload_8a1e...jpg Raman 实/虚/点线              status=ok，3 曲线，line_style_match
upload_b549...jpg UV-Vis/发射率                 status=ok，2 曲线，contract passed
```

以上结论只针对当前已复测版本；未重新跑 Test100 全量时，不把 Hold-90 结果外推
为 Test100 数值。Materials Project `mp-id` 概念题的路由边界仍由专门回归测试
锁定：解释性问题走通用知识回答，只有真实 `mp-xxx` 编号才查询材料数据库。

## 二十五、2026-12-19：科研可用性分流、复核闭环与坐标语义修复

### RQ-001：`degraded` 和 `confidence` 无法回答“结果到底能怎么用”

- **现象**：曲线提取和分析合同已有坐标质量、标定、图型与冲突字段，但前端
  只展示 `degraded` 或一个组合分数。科研人员仍需自行判断：能否报峰位、
  能否做定量比较、是否必须先补参数、哪些结果应该进入人工复核。
- **通用修复**：新增 `agent/research_readiness.py`，输出
  `materials-research-readiness/v1` 四等级确定性分流：
  `usable_with_limits / needs_review / trend_only / insufficient_input`。
  每条结果同时说明 `can_use_for`、`do_not_use_for`、`next_actions`、`issues`
  和 `evidence`；`confidence_model` 固定为
  `rule_based_triage_not_calibrated_probability`，避免把规则分流说成准确率。
- **接入范围**：`extract_curves`、`analyze_curve_file`、SEM 合同、
  `chart_analyzer`、PDF panel、`analysis_summary`、批量训练清单、
  Chat 与 Studio。`needs_review` 结果由 worker 登记复核队列；批量训练记录
  使用嵌套汇总，保留最严格等级、各等级数量、问题码与下一步动作。
- **前端闭环**：共享 `web/assets/mat-ai-research-readiness.js` 在聊天和
  Studio 展示可用性卡片；PDF 面板表增加可用性列；存在 `review_ids` 时显示
  可折叠人工复核面板，支持接受、请求修改、拒绝和备注。复核决策写入审核
  队列，不改写原始提取 artifact。所有动态文本均使用 `textContent`。

### BUG-001：`x_real_y_pixel` 被 `"pixel" in coordinate_space` 误降级

- **现象**：`x_real_y_pixel` 表示 x 已恢复真实物理坐标、仅 y 为像素坐标，
  但旧判断把整个字符串中包含 `pixel` 的结果都当成像素坐标，导致 XRD 的
  d-spacing、真实 x 单位和可用性被错误丢弃。
- **通用修复**：在 `agent/materials_metrics.py` 统一使用
  `_x_is_calibrated()` 判断 x 轴，不再用子串匹配；`x_real_y_pixel` 在
  `signal_orientation` 中正确表达为 `inverted_pixel_y`。该修复只依赖坐标
  语义，不包含文件名、样本 ID 或固定峰位。

### BUG-002：拒绝计算时丢失来源坐标

- **现象**：`analyze_curve_file` 在缺参数早退分支中只返回错误信息，没有
  复制 `coordinate_space`；外层合同因此记成 `unknown`，复核证据不可追溯。
- **通用修复**：早退后通过同一 `_load_curve_series()` 回读来源坐标，再组装
  分析合同和 `research_readiness.evidence.coordinate_space`。拒绝计算时仍
  保留“为什么拒绝”和“原始坐标是什么”两个事实。

### BUG-003：SEM 合同被后续通用图表判定覆盖

- **现象**：`analyze_image` 已为 SEM 给出无比例尺/有比例尺合同，但后续
  `analyze_chart()` 可能把结果归为 Generic，再用“必须有曲线”的规则覆盖成
  `insufficient_input`。
- **通用修复**：`chart_analyzer` 保留 SEM 合同族，并直接复用合同自带的
  `research_readiness`；SEM 无比例尺继续为 `trend_only`，不会因为曲线数 0
  被误报成工具失败或输入不足。

### VAL-007：本轮的确定性回归与真实链路验收

```text
全量 agent/tests                                      481 passed
本地服务重启                                         13 个服务运行，readiness ready
MCP 协议检查                                         7/7 组通过
真实 MCP analyze_curve_file（GCD 缺参数）             insufficient_input
                                                       coordinate=x_real_y_pixel
真实 Rietveld 图 HTTP→worker→result                  3.3 s，usable_with_limits
                                                       XRD，3 曲线，8 artifacts
隔离数据库 review GET/POST 闭环                       200，pending→changes_requested
页面资源 /chat /studio /assets                        200；JS 无 innerHTML
```

真实 Rietveld 结果明确区分：候选 2θ 峰位、Bragg 近似 d 间距可以辅助分析；
渲染图不能反算 Rwp/GOF/相含量，y 轴仍是像素/相对强度。本轮没有改动像素
曲线追踪阈值，也没有重跑 Hold-90/Test100，因此不宣称 IoU 或 LR 指标提升。
可用性等级是工程规则分流，不会替代原始数据、专业假设或研究人员判断。

## 二十六、2026-12-20：科研定量边界、路由门禁、复核与冷评测收尾

本轮按科研人员视角完成了七项改善的代码、测试和评测收尾。以下问题已经修复或
把能力边界显式写入返回契约；尚未有真值的指标继续标记为不可计算，不用规则分数
冒充准确率。

### SCI-001：EIS 无实轴交点时的拒绝条件过严，频率轴必须保持对齐

- **现象**：Nyquist 频率扫描常在两个端点都不恰好落到 `y=0`。旧逻辑把“未检测
  到实轴交点”直接当成不能做 EIS 分析，即使调用方提供了逐点 `frequency_hz`；
  另一类风险是频率数组被截断、排序或与 `Z'/Z''` 错位，仍可能进入 Randles
  拟合。
- **修复**：`mcp_servers/materials_calc.py` 的 `eis_metrics` 现在只在“既没有
  实轴交点、也没有频率轴”时拒绝；有频率轴时用 `fit_randles_cpe` 联合检查点数、
  有限值和正频率，保持 `Z'`、`Z''` 与频率的逐点对应后再排序拟合。无实轴交点
  的纯几何情况不再把最小 x 擅自当成 Rs 截距。
- **边界**：没有频率轴时只返回几何交点指标，并明确 `Rct` 不是等效电路拟合值；
  有频率轴时 Randles-CPE 也只是候选模型，不代表唯一机理。只有像素坐标时继续
  拒绝 Rs/Rct。
- **回归用例**：`test_randles_cpe_recovers_known_parameters_and_mcp_keeps_frequency_alignment`、
  `test_eis_without_frequency_or_real_axis_crossing_refuses_quantitative_fit`。

### SCI-002：XPS 去卷积的 top-left pixel y 需要建立可审计边界

- **现象**：曲线 JSON 的 `x_real_y_pixel` 采用图像左上角向下的像素 y，峰在上方
  意味着像素值更小。若直接把该轴送进峰拟合，会出现峰形倒置或把它当负峰，且
  容易把像素相对强度误称为积分峰面积。
- **修复**：`agent/xps_analysis.py` 与 `agent/analyzers/xps.py` 在像素 y 分支先
  明确反转方向再拟合；有真实结合能横轴时可报告拟合峰位、FWHM、面积占比和
  R²，但 `x_real_y_pixel` 输出继续保持 `degraded`、`review_required=true` 和
  `quantitative_area_ready=false`。
- **边界**：峰高不是积分峰面积；价态比例还需要背景、峰形、灵敏度因子和化学
  约束。没有足够峰数、区间或不收敛时拒绝，不用默认值硬凑面积。
- **回归用例**：`test_mcp_xps_deconvolution_inverts_top_left_pixel_y_and_keeps_review`
  及相关 XPS 分析测试。

### SCI-003：SEM 纤维的 Frangi 多尺度响应会产生双边缘

- **现象**：粗亮纤维的两侧在 Hessian/Frangi 响应中可能各自形成一条平行脊线，
  直接阈值会把一根纤维统计成两条，进而高估纤维数量并缩窄宽度。
- **修复**：`agent/micrograph_fibers.py` 在 Frangi 前加入轻量高斯平滑
  (`sigma=0.8`)，保留纤维整体方向响应并抑制对侧双边缘。输出同时区分有/无可靠
  比例尺：有尺度时给出物理长度/宽度，无尺度时只给像素几何统计并标记
  `review_required`。
- **边界**：SEM 纤维统计是图像几何近似，不是材料牌号、纤维直径分布或力学性能
  的替代；比例尺必须来自可验证的 OCR 文本和水平条像素长度。
- **回归用例**：`test_sem_fiber_segmentation_avoids_double_edges_and_reports_units`。

### BUG-004：复核修正落盘接口的参数接线与半状态风险

- **现象**：`POST /v1/reviews/{review_id}/decision` 在结构化 `corrections` 与
  复核决策之间有多段调用。调用 `materialize_review_corrections` 时若参数名/
  位置与函数签名不一致，可能先更新队列但没有生成不可变 revision，或者修正
  失败后留下半状态。
- **修复**：`agent/api.py` 统一通过 `existing`、`payload.corrections` 和
  `reviewer=` 关键字调用 `materialize_review_corrections`；只有 schema、父路径、
  索引和父文件哈希检查通过后才写入审核决策。生成的 correction revision 保持
  父 artifact 只读，并登记 `training_record.json` 和
  `data/reviews/training_manifest.jsonl`。
- **边界**：人工复核后的训练记录属于 `human_reviewed` 证据，不会把自动降级样本
  自我升级为“无审查真值”。

### BUG-005：维护脚本独立运行缺少项目根路径

- **现象**：`scripts/maintenance_cleanup.py` 作为顶层脚本直接执行时，Python
  没有自动把项目根放入 `sys.path`，导入 `agent.retention` 会报
  `ModuleNotFoundError: agent`；这使维护者无法先安全 dry-run 再决定是否执行。
- **修复**：脚本在导入前显式把 `Path(__file__).resolve().parents[1]` 放到
  `sys.path`，并保留 `# noqa: E402`。默认仍是 dry-run；只有显式 `--apply`
  才删除可复现缓存/运行时文件，artifact 删除还需要独立开关。
- **本轮验证**：dry-run 约 0.01 GiB 可回收，未执行 `--apply`，上传、文档、
  artifact、复核、ELN 和训练数据均未删除。

### OPS-001：单元测试污染生产共享队列指标

- **现象**：VLM 降级单测会写入真实的 `service_queue.db`，导致 `/metrics` 的
  `service_queues_24h` 出现并非线上推理产生的合成 waiting/error 行。
- **修复**：`agent/tests/conftest.py` 新增 autouse fixture，将每个测试进程的
  `MATERIAL_AGENT_SERVICE_QUEUE_ROOT` 和 `MATERIAL_AGENT_SERVICE_QUEUE_DB`
  指向 `tmp_path`。后续测试不再污染生产队列。
- **审计限制**：生产数据库里此前已留下的 8 条 VLM 合成错误记录没有在本轮
  偷偷删除；文档和监控应按“历史测试污染”解释，而不是把它们当成模型故障。

### VAL-008：严格冷缓存与请求内语义复用必须分账

- **口径**：Hold90 为每个 panel、自动 K 和 oracle-K 使用独立空
  `MATCURVS_CACHE_ROOT`。历史暖缓存会显式记为 `preexisting_cache_panels`；
  同一次调用中刚生成再读回的语义结果记为
  `request_local_semantic_reuses`，不计作历史缓存命中。
- **修正**：评测报告只有在
  `preexisting_cache_panels=0`、`trajectory_cache_hits=0`、隔离命名空间覆盖全部
  panel 时，才可写 `cold_cache_verified=true`。因此不能说“模型常驻”就是暖缓存，
  也不能把请求内 semantic reuse 说成冷启动失败。

### QLT-013：通用连续图和密集竖线被 lite/marker 快路径误抢

- **现象**：`generic_curve` 被放进 lite-first 图型集合后，可能绕过 Plottracer
  与证据融合；密集竖线、参考棒或斜线又会被 `_is_discrete_marker_profile` 误当
  离散 marker，从而出现上下边界来回跳的锯齿轨迹并错误早退。
- **修复**：
  1. `mcp_servers/matcurvs_tool.py` 从 `_LITE_FIRST_FIGURE_KINDS` 移除
     `generic_curve`，通用连续图先走完整证据链；
  2. 新增 `_lite_marker_early_route_allowed`，仅明确散点图允许 marker-only
     早退，EIS/谱图/通用图等歧义图型必须继续走完整融合，并记录
     `marker_requires_evidence_fusion`；
  3. `matcurvs_patch/lite_engine.py` 要求离散 marker 的中心间距满足
     `median_gap >= max(2.0, diameter * 0.8)`，过滤密集竖线误判。
- **回归用例**：`test_dense_vertical_strokes_do_not_pass_as_discrete_markers`、
  `test_generic_curve_keeps_strong_route_before_lite_fast_path`、
  `test_ambiguous_marker_charts_require_full_evidence_chain`。

### VAL-009：本轮最终验收数字

```text
agent/tests                                      512 passed, 4 warnings, 0 failed
agent_smoke_matrix                               41 cases, 23 passed, 0 failed, 18 skipped
单机运行环境检查                                   status=ok, 7 MCP servers / 41 tools
Hold90 正式报告                                   eval/agent_hybrid_hold90_20261217/v93_hold90_final_20261220.json
Hold90 面板有效 / 错误                            90/90 / 0
Hold90 自动 K exact                              55/90 (61.11%), MAE=0.60
Hold90 oracle-K panel LR0.5/0.6/0.7              70.00% / 49.43% / 25.85%
Hold90 oracle-K 曲线加权 LR0.5/0.6/0.7            71.43% / 52.71% / 30.54%
Hold90 Mean matched IoU                          0.562402
Hold90 严格冷缓存                                 verified=true, preexisting=0, trajectory_hits=0, namespaces=90/90
Test100 正式报告                                  eval/matcurvs_test100_v93_20261220.json
Test100 有效 / 错误                               100/100 / 0
Test100 curve-count match / family match          86/100 / 94/100
Test100 real-x ready                              98/100
Test100 trajectory cache hits                     0
Test100 总耗时 / 有效吞吐                         690.438 s / 6.904 s 每张
```

Hold90 与 v92 比较时，`source`、`tool_status`、坐标语义、x/y 标定状态和
LR0.5/LR0.7 均 90/90 一致；84/90 面板的匹配 IoU 完全一致，剩余 6 个面板存在
Plottracer 追踪非确定性，Mean IoU 小幅下降 0.21 pp。2 个面板跨过 LR0.6
阈值，使聚合 panel LR0.6 下降 0.93 pp。这是应保留的可见波动，不应被包装成
“所有数值完全不变”。

Test100 使用 `--reuse-uploads` 复用服务器已有图片副本（不是全链路严格冷缓存
声明），仍真实走 HTTP → 批量 job → worker → MCP → artifact 链路。Test100
没有逐曲线像素轨迹 GT 和逐 tick GT，因此 LR/IoU 和精确 tick 误差不适用；
Hold90 才是像素轨迹精度报告。

### SEC-001：凭据脱敏与安全扫描结果

- `agent/secret_safety.py` 在 trace/error/job payload/artifact metadata 持久化前
  脱敏凭据；`scripts/scan_secrets.py` 仅报告位置、类型和长度，不输出值。
- 本轮扫描 6 条：3 条为测试假值夹具、2 条为 Compose 环境变量引用、1 条为
  `data/runtime/security.env` 的真实运行时 secret（权限 `600`）。
- 历史对话中曾暴露 Materials Project API Key，必须由用户在 Materials Project
  控制台手动轮换旧 key 并更新本机 `data/runtime/security.env`；不要再次在聊天
  或代码仓库发送 key。扫描报告不含 key 明文。

### VAL-010：v97 Test100 通用曲线后处理与 trained-foreground 质量门对齐

- **现象**：v96 的 Test100 仍有 12 个差异样本，其中两类可稳定复现且不依赖
  样本特判：
  1. 前景分割把同一根粗谱线拆成两条置信度几乎相同的轨迹（例如 0.803/0.793），
     旧去重规则只处理“强主轨迹 + 低置信弱残段”，且 trained-foreground
     返回分支绕过通用碎片过滤器，导致曲线数多计；
  2. 细尖峰 XRD 图被拆成“密集低幅基线 + 9 个孤立峰点”，物理上仍是一条谱线，
     直接删峰点会损失峰位，单独保留又会多计一条曲线。
- **修复**：
  1. `mcp_servers/matcurvs_tool.py::_deduplicate_overlapping_curves` 增加
     近同一谱线对称去重：要求图例占位身份一致、双向 x 重合、近重合覆盖、
     纵向位置与形态相关同时满足阈值，并保留置信度/连续性更高的一条；
     Sim/Exp 等不同图例名以及纵向堆叠曲线不合并；
  2. 新增 `_merge_sparse_spectral_peaks_into_baseline`：仅对连续谱中
     “密集基线 + 少量同侧上方峰点”执行点集合并，输出一条轨迹并保留
     `merged_sparse_spectral_peaks` 审计字段；marker-only、参考棒和大量点
     组成的独立曲线不命中；
  3. trained-foreground 分支融合后调用与 Plottracer 相同的
     `_filter_curve_fragments`，并在 `evidence_fusion` 记录过滤数量与原因；
  4. 新增契约测试覆盖同置信度重复去重、不同图例保护、纵向堆叠保护、
     XRD 稀疏峰合并和基线下方独立轨迹保护。
- **v97 正式结果**（`eval/matcurvs_test100_v97_20261220.json`）：

```text
Test100 有效 / 错误                               100/100 / 0
Test100 curve-count match / family match          95/100 / 94/100
Test100 real_x_ready                              98/100
Test100 status                                    ok=66, degraded=34
Test100 problem samples / MAE                     10 / 0.06
Test100 来源                                      lite=65, Plottracer=30, foreground=4, Rietveld=1
Test100 trajectory cache hits                     0
Test100 总耗时 / 平均每张                         602.576 s / 6.026 s
extract_curves 工具耗时                           中位数 0.737 s, P90 5.573 s
全量测试                                          651 passed, 21 subtests passed, 0 failed
```

- **基线对比**：v94 `curve-count=92/100`（13 个问题样本），v96
  `curve-count=93/100`（12 个问题样本），v97 提升到 `95/100`（10 个问题样本）；
  `family_match=94/100` 与 `real_x_ready=98/100` 保持不变，平均时延与 v96
  基本持平（6.015 s → 6.026 s），没有出现新的曲线数误伤。
- **仍未解决/边界**：`fe99…` 噪声 XRD 仍产生两条部分轨迹；`0a74…` 高重叠
  多色曲线仍有 1 条漏分；`6977…` CV 图型仍误归 Generic；`d7b126…`、`2c6b03…`
  的差异涉及人工/官方曲线计数口径（图面实际包含拟合分量或基线）；无刻度
  示意图的 pixel 坐标、以及评测集把 FTIR/XPS 标成 generic 的族标签差异属于
  能力或标注边界，不应通过伪造标定或硬编码样本名消除。
- **评测限制**：Test100 没有逐曲线 pixel trajectory GT，也没有逐 tick GT，
  因此本轮只更新曲线数/图型/坐标可用性和时延；LR/IoU 仍以 Hold90 报告为准。

## 二十七、2026-12-20：曲线瞬移、XPS 语义与 COD 资产审计（P0/P1/P2）

### QLT-014：彩线邻域污染曲线颜色，OCR 标签造成双向瞬移

- **现象**：XPS 分峰图中的黑色总包络在重叠区被邻域红/蓝像素污染成彩色；
  Plottracer 轨迹从曲线跳到 `O lattice / O active` 标签后又跳回，形成假尖峰。
- **根因**：旧颜色采样对 3×3 邻域全部像素投票；Plottracer 骨架跟踪没有区分
  正常陡峰和“两次内部跳变 + 中间段位于 OCR 框内 + 偏离相邻段桥接”的瞬移段。
- **修复**：
  1. `_curve_color_class` 每点只取最暗线芯像素，每点一票，按轨迹聚合；
  2. `_teleport_jump_indices` + `_repair_curve_teleport_artifacts` 只删除满足
     多重保守条件的 OCR 异常段，并在中间缺失处线性桥接；
  3. `evidence_fusion.teleport_repairs` 与单曲线 `teleport_repair` 均保留审计；
  4. `SEMANTIC_VERSION=42`、`CALIBRATION_VERSION=21` 使旧缓存失效。
- **真实样本**：`d7b126169..._2.jpg` 总包络 335 点修复为 370 点，删除 2 段
  （38+25=63 点、text_overlap 均 1.0），桥接 2 个 gap；最终
  `blue/red/black -> 拟合组分1/拟合组分2/总包络`，overlay 不再冲入标签区。
  `8175bfa3` 与 `166b0596` 颜色保持正确，无新增瞬移修复。
- **状态**：已修复通用路径，保留复杂重叠图边界。

### XPS-001：化学态 OCR 清洗、Survey 绑定与去卷积角色

- **现象**：`Olattico` / `Oactive` 等 OCR 粘连导致化学态匹配失败；多曲线 survey
  按 OCR 行序绑定会错配；分峰的组分、总包络和基线缺少稳定角色。
- **修复**：加入受上下文限制的 `Olattico -> O lattice`、`Oactive -> O active`
  清洗；survey 多曲线按颜色和近邻绑定并过滤 OCR 噪声；分峰角色区分拟合组分、
  总包络和基线，化学态提示只绑定唯一最近邻组分峰；清理首尾轴线/框线伪影但
  保留真实边缘峰。
- **状态**：已修复并由 `test_matcurvs_p1_contracts.py` 覆盖。

### DATA-001：COD 原始资产能力与许可证边界

- **审计结果**：新增 `docs/COD_RAW_ASSET_AUDIT_20261220.md`。
  - `COD_xrd_patterns_1000.pt`：1000×4500 `float32`，全部有限，范围 `[0,1]`，
    9 条全零行；无 2θ 轴、步长、仪器或归一化元数据；
  - `crystallography_dict.json`：44,580 行合法 JSONL，每行仅含 `ru/en` 翻译，
    内容是段落而非纯术语表，也没有 COD 编号/晶胞/空间群字段；
  - 本地只有 HF 镜像名称，未保存上游许可证正文，训练/再分发前仍需补审。
- **同步修复**：更新 `XRD_README.md`、`data/SOURCES.md` 与 `scripts/prepare_cod.py`
  中“本机无 torch / 已标定 XRD”等过时描述；不修改原始数据，不静默删除零行。
- **状态**：审计完成，许可证与 2θ 网格仍属后续工作。

### VAL-011：P0/P1/P2 真实样本与完整回归

- 本轮冷缓存验证（`MATCURVS_DISABLE_TRAJECTORY_CACHE=1`，独立 cache/output）：
  `d7b12616` 3 条、`x_real_y_pixel`、x=526–536 eV；`8175bfa3` 3 条、x=10–80；
  `166b0596` 2 条、x=392–412；`fe99ac54` 1 条；`bf6f2f3c` 1 条且 x/y 均为 `real`；
  `b880b52f` 仍为既有 x 未标定 degraded。
- 工具计数：`deploy/mcp_registry.json` 实测 7 servers / 41 tools
  （`materials-calc` 13）；当前说明文档已统一为 41，历史评测数字不追改。
- 测试：定向 118 passed；完整
  `/root/autodl-tmp/local-llama/venv/bin/python -m pytest -q agent/tests`
  结果 `533 passed, 4 warnings, 0 failed`（17.51 s）。
- **仍未解决**：`b880b52f` 类缺刻度图的真实 x 标定、无 y 数值轴时的强度解释，
  以及 COD 上游许可证/2θ 网格补齐；本轮没有把未重新跑的 Hold-90/Test100 指标
  冒充新结果。

## 二十八、2026-12-20 最终硬件与安全修复：GPU 显存完整性门禁

### GPU-001：Qwen-VL CUDA 异常的真实根因是显存物理损坏，不是提示词或模型版本

- **现象**：调用 Qwen3-VL/Qwen2.5-VL 时偶发 illegal memory access、CUDA
  assert 或模型加载失败；一次失败还可能污染后续工具，使 Agent 整体进入异常
  或明显变慢。此前修复 Qwen-VL `get_placeholder_mask()` 的大型布尔索引后，
  软件隐患减少，但硬件问题仍可复现。
- **硬件级证据**：CPU 写入 256 MiB 全 `0x00`，H2D → GPU 同步 → D2H 后，
  有 171 个字节读回 `0x55`；512 MiB 时有 342 个字节读回 `0x55`。改为写入
  `0xAA` 时，相同位置读回 `0xFF`。CVD 预热、时钟调整后仍复现，且该 GPU 无
  可用 ECC 报错信息。这符合 stuck-at-1 显存/通道缺陷，会破坏权重、mask、
  索引和中间张量。
- **软件修复**：
  1. `matcurvs_patch/vision_compat.py` 为已加载的 Qwen-VL 内层模型安装
     instance-only placeholder 兼容实现：用计数·hidden_size 做校验，不再为
     返回 `numel()` 做 `inputs_embeds[mask]` 大布尔索引；forward 使用 contiguous
     mask；不修改 Transformers 安装目录。
  2. 新增 `probe_gpu_memory_integrity()` 与
     `scripts/check_gpu_memory_integrity.py`，用两种字节模式验证 256 MiB
     H2D/D2H 回环并释放临时显存。
  3. `mcp_servers/matcurvs_tool.py` 在任何 VLM 加载前执行一次完整性探测；
     失败时记录 `gpu_memory_integrity_failed`，立即阻断模型加载，转入
     OpenCV/CV 或确定性降级，避免一个失败请求拖垮 Worker 和后续工具。
- **测试**：新增 `agent/tests/test_gpu_memory_integrity.py`，并更新
  `agent/tests/test_vision_runtime_guards.py`；本轮全量 `542 passed`，目标
  视觉/GPU 测试 `10 passed`。
- **实机状态**：完整性脚本当前返回 `status=failed`、`mismatch_count=171`、
  `expected=0x00`、`observed=0x55`，退出码 1；这是正确识别故障，不应通过
  放宽断言伪装成功。
- **运行结果**：stack 重启后 `ready=true`，7 个 MCP / 41 工具和四个 Worker
  正常；重型 smoke 中确定性 `extract_curves=ok`，依赖 Qwen-VL 的
  `extract_curves_precision`、`count_chart_curves`、
  `count_chart_curves_consensus`、`classify_chart_panel` 在加载前安全返回
  `degraded`。
- **仍未解决/硬件要求**：同一故障 GPU 仍承载 `llama-server` 的 Qwen3-14B，其
  推理也存在静默损坏风险。必须换健康 GPU/迁移节点，并在健康设备上重新跑显存
  回环、VLM 加载与推理、文本生成和性能基准；在此之前不宣称完整 VLM 成功路径
  已验证。
- **文档**：完整逻辑见
  [Mat-AI_ARCHITECTURE_TOOLS_USAGE_AND_INTERVIEW_GUIDE_CN.md](Mat-AI_ARCHITECTURE_TOOLS_USAGE_AND_INTERVIEW_GUIDE_CN.md)
  第 9 节。

## 二十九、2026-12-21 本机免认证与远程鉴权并存（dual 模式）

### DEP-001：单一全局部署模式无法同时满足本机体验和公网访问

- **现象**：旧 `local`/`api` 模式切换会影响唯一的 8090 进程。切到 `api` 后，
  本机访问也必须带 Key；保持在 `local` 又不能让公网请求绕过鉴权。
- **修复**：
  1. `scripts/local_stack.sh` 新增 `dual` 模式：8090 保持 local 免 Key，8091
     提供 API Key 强制鉴权；
  2. 两个入口共享同一 SQLite job 数据库、四个 Worker、artifact、trace、review
     与 ELN，不复制任务系统；
  3. 新增 `scripts/run_public_api.py`，在独立进程中读取 runtime env 并强制
     `MATERIAL_AGENT_REQUIRE_AUTH=true`，凭据不出现在命令行参数中；
  4. 新增 `scripts/init_api_key.py`，生成随机 Key 时不打印明文，保留现有
     Materials Project 等外部 provider 凭据，并将 `security.env` 保持为 `0600`；
  5. `dual` 模式只开放 8091 给外部映射，MCP 8103–8109 继续只监听 loopback。
- **验证**：8090 无 Key `200`；8091 无 Key `401`、带 Key `200`；两个 `/ready`
  均为 `true`；`restart local`、`restart api`、`restart dual` 三种切换均通过。
  新增 3 个测试后全量 `545 passed, 4 warnings, 0 failed`。
- **边界**：公网反向代理、AutoDL 自定义服务或隧道必须指向 8091，严禁指向无
  认证的 8090；若外部 MCP client 直连需求存在，应使用独立 `api` 部署和受控网络。

## 三十、2026-12-21 overlay 预览坐标范围与原图不一致

### OVL-001：下半区按曲线自身 min/max 重绘，导致坐标范围被压缩

- **现象**：overlay 上半区是原图叠加，但下半区重绘曲线时使用提取曲线的
  `left_pixel/right_pixel` 与 `preview_y_min/preview_y_max`，曲线因此被横向
  铺满、纵向拉伸。原图 x 轴为 `10–70` 时，预览可能显示 `10.1–69.8`，且最高峰
  与最低点硬贴预览区边缘，不能与原图直接对照。
- **修复**：
  1. 新增 `_overlay_plot_frame()`，优先使用 Axis 标定阶段保存的
     `axis_detection.plot_area`，其次使用 `_chart_frame()`，兼容像素图框和
     `0..1` 归一化图框；
  2. 新增 `_overlay_axis_endpoints()`，优先读取 x/y 的原图左右、上下端点值，
     其次用线性 coefficients 或 OCR ticks 拟合到原图图框；
  3. 下半区的曲线、峰标记和网格全部按原图图框映射，不再按曲线自身范围拉伸；
  4. y 轴有真实刻度时显示原图数值；没有 y 数值刻度时保持原图相对高度，不编造
     绝对强度。
- **验证**：真实 XRD 样例的预览 x 轴由 `10.1–69.8` 恢复为原图 `10–70`，纵向
  留白与峰高比例一致。新增图框/刻度端点测试和合成图集成测试后，全量
  `548 passed, 4 warnings, 0 failed`。
- **边界**：历史 artifact 不自动回写；重新分析同一文件或生成新 artifact 时，
  会使用新逻辑覆盖/生成 `curve_overlay.png`。CSV/JSON 的原始坐标数据不受影响，
  overlay 仍只用于人工复核，不是 IoU 真值。

## 三十一、2026-12-21 XRD 参考卡误绑定、PDF 示意图门禁与端点裁剪幂等修复

### XRD-001：PDF#/JCPDS 参考卡被当成样品曲线标签

- **现象**：上传 XRD 对比图（含样品曲线 + 底部 Fe/Fe3O4 参考棒）时，旧输出把
  `Fe (PDF#06-0696)`、`(PDF#19-0629)` 写进 `series_labels`，生成的 CSV 文件名
  也以参考卡命名；曲线本身是 3 条真实样品谱，但标签与 artifact 名称错误。
- **根因**：
  1. `_bind_series_labels()` 的 `image_width` 是可选参数，水平边距与接近度阈值
     直接做 `image_width * ...`，在缺省宽度路径触发 `TypeError`，阻断标签绑定；
  2. 参考卡文本未在绑定前排除，OCR 颜色组匹配会把参考棒/卡片说明绑定给样品线。
- **修复**：
  1. 统一改用计算出的 `canvas_width`；
  2. 在 `_looks_like_material_label()` 与图例绑定前识别 `PDF#`、`JCPDS`、
     `ICDD` 等参考卡标记，只保留在 `xrd_reference_comparison.reference_cards`，
     并显式标记 `reference_card_is_sample=false`；
  3. 新增回归测试 `test_reference_cards_are_never_bound_as_sample_series`。
- **验证**：重跑样例
  `fb1e69ba..._4.jpg` 得到 3 条曲线 `BCCR / Commercial FeO / BCCR@Fe`，
  CSV 为 `curve_1_BCCR.csv`、`curve_2_Commercial_FeO.csv`、
  `curve_3_BCCR_Fe.csv`；参考卡不再进入样品曲线或 CSV 名称。

### PDF-002：无数值坐标轴的示意图仍被当成定量曲线提取

- **现象**：PDF 批量图表工作流中，无刻度示意图/结构图被输出为 1~5 条曲线并生成
  CSV/XLSX/overlay，和真实的定量谱图混在一起。
- **修复**：在 `extract_pdf_figure_curves()` 中增加 `_quantitative_panel_gate()`：
  要求存在可用的数值轴刻度或标定证据；否则把 panel 标为 `not_chart`，清空
  曲线、`n_curves=0`，不生成 CSV/XLSX/overlay，并把原始提取候选保存到
  `gate_raw_curves` 供审计。
- **验证**：重跑
  `Recent advances in machine learning interatomic potentials ...pdf` 的 5 个
  Figure 共 15 个 panel：12 个无轴示意图为 `not_chart`，仅保留 3 个真实
  定量 panel（`p14_f5_3`、`p14_f5_5`、`p14_f5_6`）的 CSV/XLSX/overlay。
  新增测试覆盖有轴/无轴两条路径。

### MET-002：range-aligned 公共图框口径与 native 像素口径必须分开报告

- **口径**：
  1. `native`：原图像素栅格，保留绝对位置与边距，5 px rail 在不同图幅下容差不同；
  2. `range-aligned`：GT 与预测统一投影到同一人工/预测 plot frame，再映射到
     512×512 网格后计算 IoU/LR；只衡量绘图区内部结构一致性，不等同于物理坐标精度，
     也不能与 native 数值一对一比较。
- **图框解析**：`_frame_from_annotation()` 优先使用 `axis_detection.x_axis_line` /
  `y_axis_line`，只在轴线缺失/无效时沿各自轴回退到 tick 位置，最后才使用预测
  `plot_area` 或整图；新增轴线方向/长度合理性过滤，避免把 y=0 标签或短 OCR 片段
  扩进图框。
- **分层报告**：`range_aligned_frame_breakdown` 输出
  `annotation_axis_frame` / `prediction_frame_fallback` / `image_fallback`
  的 panel 数、GT 曲线数、LR0.5/0.6/0.7（panel 与 curve-weighted）及平均 IoU，
  避免弱回退样本被总均值掩盖。
- **当前 Hold90 结果（90/90 valid，0 error，203 条 GT，oracle-K，冷缓存）**：

| 版本 | native LR0.5/0.6/0.7 | native 曲线加权 | native IoU | range LR0.5/0.6/0.7 | range 曲线加权 | range IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v94 修复前冷启动 | 68.52% / 48.65% / 24.52% | 70.44% / 51.23% / 29.06% | 0.5582 | 58.04% / 34.89% / 9.26% | 58.62% / 36.95% / 9.85% | 0.5037 |
| v95 修复后冷启动 | 69.72% / 49.57% / 24.52% | 71.92% / 52.22% / 29.06% | 0.5621 | 58.59% / 35.44% / 9.26% | 59.11% / 37.44% / 9.85% | 0.5075 |

  v95 图框分层：人工轴线框 61 panel / 119 条 GT（range LR0.5 59.84%，
  IoU 0.5285）；预测图框回退 29 panel / 84 条 GT（range LR0.5 55.98%，
  IoU 0.4632）；整图回退 0。相对 v94：native LR0.5 +1.20pp、LR0.6 +0.93pp；
  3 个 panel 的 LR0.5 提升、0 个下降；平均 IoU 10 个提升、3 个轻微下降
  （≤0.0066，无 LR 变化，属于已记录的 Plottracer 轻微非确定性）。
  注意：v93 的 70.00% 是旧代码/旧缓存基线；v95 是当前代码冷启动结果，不能
  声称“全面超过历史最优”。自动 K 指标未在本次 `--no-auto-k` 运行中评估。

### TRM-001：端点裁剪被重复执行，真实陡升起点被裁掉

- **现象**：冷启动重跑时 `00d6725b..._1` 的 `Si/LG` 曲线点数从
  224 → 220 → 216，native LR0.5 从 1.0 降到 0.6667，曲线起始段丢失。
- **根因**：
  1. `_normalize_curve_pixel_fields()` 在 `_try_real_axis_calibration()` 与
     `_map_curves_to_calibration()` 中被先后调用；函数非幂等，端点 burst 裁剪
     每次都从 `max_trim=4` 开始，同一端被裁两次；
  2. `isolated_endpoint_burst()` / `is_isolated_endpoint()` 把“平滑窗口”阈值
     放宽到 `max(8, 0.28*span)`，真实曲线的平段+陡升阶梯（窗口内 y 跨度约 18 px）
     也被当成坐标轴残留。
- **通用修复**：
  1. `_normalize_curve_pixel_fields()` 增加幂等标记
     `pixel_fields_normalized`；`_shift_lite_curves()` 重写点集时清除标记，确保
     只有真正的新点集才重新归一化一次；
  2. 把端点平滑窗口阈值收紧为 `max(6.0, 0.08*span)`（burst 内波动
     `max(2.0, 0.02*span)`），只接受平坦窗口，拒绝阶梯/陡升真曲线起点；
  3. `_summarize_curve_list()` 保留 `endpoint_artifacts_trimmed` 审计字段。
- **验证**：新增 `test_endpoint_burst_trim_keeps_staircase_steep_start`、
  `test_normalize_curve_pixel_fields_is_idempotent`、
  `test_summarize_curve_list_preserves_endpoint_trim_audit`；全量
  `563 passed, 4 warnings`。

### 验证产物

- `eval/agent_hybrid_hold90_20261217/v95_hold90_merged_20261221.json`（v95 正式合并报告）
- `data/matcurvs_outputs/diag_fb1e_plottracer_v2_plottracer/extraction.json`（参考卡绑定修复后样例）
- `data/papers/625af88855a624bf/curves/*/*.json`（PDF 示意图门禁后样例）

## 三十二、2026-12-21 P0/P1/P2 续做：PDF 切图、端点恢复、交叉身份与轻量连接模型

完整记录见 [P0_P1_P2_OPTIMIZATION_20261220.md](P0_P1_P2_OPTIMIZATION_20261220.md) 第 8 节。核心结论：

1. **PDF-003 轴实例切分诊断**：`_segment_figure_panels()` 输出诊断，figure manifest 写入 `panel_segmentation`；真实样本 `page_0014_figure_5_render.png` 按 `axis_instance_graph:6` 切出 6 个 panel，未把示意图内嵌图表合并。
2. **TRK-001 端点恢复**：`recover_curve_endpoints()` 只沿同色 mask 短距离恢复，竖直轴线/网格线作为 barrier；每条轨迹保留 `endpoint_recovery` 审计。
3. **TRK-002 交叉全局匹配**：列簇与活跃轨迹改用带 unmatched dummy 的 Hungarian 分配，并允许交叉处共享合并簇；保留速度状态，交叉后不换 ID、不新增伪曲线。`tracking_assignment` 与 `endpoint_recovery` 已进入最终曲线摘要。
4. **TRK-003 独立模型冲突升级**：Plottracer 自身质量门通过、但 instance router 明确发生 K 数冲突时，不再直接交付，升级到 trained-foreground；普通路由失败不触发。修复了 Hold90 唯一一个 `1/2` 冲突面板的 LR0.5 回退（0.5 → 1.0）。
5. **MOD-001 轻量连接打分器**：新增 `scripts/train_connection_scorer.py` 与 `data/models/curve_connection_scorer_v1.json`；训练排除 hold/test，按论文 GroupKFold，8 维几何/颜色特征，Grouped-CV ROC-AUC=0.917943、AP=0.970651；模型缺失或非法时回退确定性权重。
6. **验证**：定向 `14 passed`；全量 `708 passed, 21 subtests passed`；Hold90 90/90 valid、0 error、严格冷缓存，最终 oracle-K native/range 指标与 v95 持平，无净回归。

正式产物：`eval/agent_hybrid_hold90_20261217/p0p1p2_hold90_final_20261221.json`。

## 三十三、2026-12-21 next-layer：重合/相切、长遮挡、自动 K、图例与公网入口

### TRK-004：长遮挡片段与相切交叉身份

- **现象**：文字/图例造成长缺口时同一曲线被拆成两条；两条曲线相切或交叉后，尾部
  ID 偶尔互换；硬补边界会跨过第三条轨迹造出假连接。
- **通用修复**：
  1. `merge_occluded_track_segments()` 要求末端外推残差、局部斜率和缺口长度都在
     阈值内，且桥接走廊不存在第三条活动轨迹；合并后的缺口点标为插值，并记录
     `occlusion_bridges / gap_px / residual_px / confidence`；
  2. `resolve_tangent_identity_switches()` 在重叠窗口前后做双侧线性延续比较，只有
     交换尾部显著降低代价且两条尾部确有分离时才交换，记录
     `tangent_identity_repairs`；
  3. 两项均在最终 span/点数/覆盖率门禁之前运行，后续仍由统一质量门过滤，不按单个
     样本 hash 或固定坐标特判。
- **边界**：桥接点是推断插值，不应冒充原始测量；完全不可见或没有几何依据的长缺口
  仍不应补造。

### CNT-002：自动 K 多来源仲裁与图例标签全局一一绑定

- **现象**：单一 OCR 图例行数可能覆盖可靠像素轨迹；逐标签最近邻会让两个标签抢占
  同一条曲线，造成另一条真实曲线漏标。
- **修复**：
  1. lite 引擎输出独立轨迹数、图例 OCR、颜色聚类、结构容量等证据；自动 K 仲裁以
     独立像素轨迹为主，至少两个独立辅助来源一致且裕量足够时才允许覆盖，返回
     `auto_k_arbiter` 和 `count_evidence`；
  2. 图例使用带 unmatched dummy 的完整 Hungarian 代价矩阵做一对一匹配，输出未匹配
     标签/曲线和 `assignment_margin_px`，低置信标签允许不绑定。
- **验证边界**：`test_curve_tracking_next_layer.py` 覆盖遮挡桥接、竞争轨迹拒绝、
  相切交换、自动 K 保守保留/多源覆盖和标签一对一；尚无独立的自动 K/标签人工 GT
  全量效果数字，不能把单元测试当准确率。

### DEP-001：公网随机地址随隧道重启变化

- **现象**：旧的一次性 `tmole` 进程退出后历史链接返回 404，每次更新重新跑命令会
  换随机域名；面试期间不稳定。
- **修复**：新增 `scripts/tunnelmole_daemon.py`，独立于业务应用栈常驻，客户端退出
  后按 1s 起、1.6 倍增长、上限 30s 重连，并原子更新当前 URL/state；业务应用
  `local_stack.sh restart` 不停止隧道。增加 `status / url / resume / stop` 管理，
  并支持付费预订子域环境变量 `MATERIAL_AGENT_TMOLE_SUBDOMAIN`。
- **硬边界**：免费 Tunnelmole 不保证随机域名永久不变；主机重启、显式停止或在没有
  付费预订子域时由底层分配新随机域名，链接仍会变化。永久地址必须使用付费预订
  子域、Cloudflare Named Tunnel 或固定公网主机反向代理。
- **验证**：常驻守护重连、URL 更新、退出清理、子域参数和非法子域拒绝均进入测试；
  当前地址需运行 `bash scripts/share_studio.sh status` 查询，不能把历史随机地址当
  永久入口。

## 三十四、2026-12-22 全面测试发现并修复的参数契约与隧道超时问题

### VAL-001：`validate_units` 把自然量纲名当成 Pint 单位表达式

- **现象**：工具说明和测试计划传入
  `{"value":1,"unit":"eV","expected_dimension":"energy","target_unit":"J"}`，
  任务层显示 `status=ok`，业务结果却是 `valid=false`，报
  `UndefinedUnitError: 'energy' is not defined in the unit registry`。
- **根因**：`registry.Unit(expected_dimension)` 只接受 `J`、`eV`、`mAh/g`
  这类单位表达式，不接受 `energy`、`length`、`specific_capacity` 等自然量纲名；
  原 smoke 只检查任务是否执行成功，没有断言 `result.valid=true`。
- **修复**：
  1. 在 `mcp_servers/materials_calc.py` 增加常见科学量纲到代表单位的显式映射，
     同时保留具体单位表达式输入；
  2. 新增 `agent/tests/test_unit_validation.py`，覆盖 `energy`、带连字符的
     `specific-capacity`、`J`/`eV` 表达式、维度不匹配和未知量纲；
  3. `scripts/agent_smoke_matrix.py` 支持 `expect_result` 断言，`validate_units`
     的 smoke 必须真正得到 `valid=true`，不再把业务失败误计为通过。
- **验证**：定向单测通过；生产 `/v1/tools/run` 对原文档参数返回 `valid=true`，
  `converted_value=1.602176634e-19 J`。

### TUN-001：免费 Tunnelmole 12 小时到期后客户端存活但公网已超时

- **现象**：守护进程和 child 仍为 running，state 仍写 `client_ready=true`，
  日志实际已经出现 `Your Tunnelmole connection has timed out`，公网 `/studio`
  和 `/health` 超时。
- **根因**：旧守护器只在子进程退出后重启；免费隧道到期时客户端没有立即退出，
  守护器因此不会触发重连。
- **修复**：`scripts/tunnelmole_daemon.py` 检测免费隧道超时日志，终止旧客户端
  进程组并进入既有指数退避重连；state 记录
  `reason=free_tunnel_lease_expired`。增加“客户端仍存活但日志报告超时”的回归测试。
- **边界**：免费 Tunnelmole 不支持保证域名永久不变。自动重连能恢复公网访问，
  但会分配新随机域名；固定地址仍需付费预订子域、Cloudflare Named Tunnel 或固定
  公网主机反向代理。

### REL-001：测试统计口径与当前全量基线

- 2026-12-22 仓库根目录全量：`755 passed, 5 warnings, 21 subtests passed`；
  `agent/tests` 子集：`624 passed, 4 warnings`。此前 548、563、533、708、727、
  738 均是历史快照。
- 当前 RTX 3090 在冷重启后空载 5/5 通过，但加载完整 GPU 服务到约 12832 MiB 后
  立即复现 171 个字节 `0x00 → 0x55`；单进程 16 GiB 隔离测试在约 11.68 GiB 处
  出现 `0x00 → 0x04`。当前节点已停止待迁移，单次空载通过不能视为健康。

## 三十五、2026-12-22 GPU 高段显存完整性故障与节点验收

### GPU-001：冷重启后空载通过，高占用与单进程都复现位翻转

- **现象**：Agent 在 RTX 3090 上加载 Qwen3-14B、Embedding 与 MatCurvs GPU 服务后，
  总占用约 `12832 MiB`；随后执行 256 MiB H2D/D2H `0x00/0xFF` 回环检查，首次即
  读出 171 个坏字节，`expected=0x00`、`observed=0x55`。此前生产 VLM 门禁还曾
  检出 129 个字节变为 `0x41`。
- **冷重启复测**：
  1. 空载执行 `scripts/check_gpu_memory_integrity.py --json` 连续 5 次，均
     `ok=true`、`status=passed`；
  2. 启动 `llama-server` 与全部 GPU MCP 后重复探针，首次即
     `mismatch_count=171`、`first_offset=644380`、`0x00 → 0x55`；
  3. 停止全部 GPU 服务后，单进程一次占住 16 GiB 显存，对 `0x00/0xFF` 分批写入
     回读；第 1 轮 `0x00` 即在 `block=46`、全局偏移 `12541366300` 字节
     （约 11.68 GiB）处读到 `0x04`，`mismatch_count=1`。
- **判读**：分配均成功，没有 OOM；温度约 29°C、GPU 利用率 0%；单进程测试排除了
  `llama-server` 与 MCP 多进程互相踩显存。故障是显存写入后回读发生变化，重启不能
  修复。仍不能仅靠脚本区分显存颗粒、控制器、供电/主板或驱动/CUDA 栈，但当前节点
  已不适合任何 GPU 推理。
- **处置**：停止 Agent 栈、`llama-server` 与隧道，不删除数据；迁移到新 GPU 节点
  并申请更换故障节点。降低显存占用可能暂时绕过，但不保证分配位置和结果正确性，
  不能作为正式修复。
- **新节点门禁**：空载 16 GiB 单进程 3 轮 + 256 MiB 5 次全部通过；加载文本模型后
  5 次通过；加载 7 个 MCP/OCR/Plottracer 后 5 次通过；完整 Qwen-VL 推理后再测
  3～5 次通过，才可生成公网演示链接。
- **完整复现命令、原始输出和提交云平台证据**：
  [GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md](GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md)。
- **可直接执行的验收与启动命令（含 llama-server、Agent dual、VLM 和失败回滚）**：
  [GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md](GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md)。
