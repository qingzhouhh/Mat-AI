# Mat-AI 评测样例与演示手册

更新日期：2026-12-22

这份手册用于本地演示、功能验收和面试讲解。每个样例都写明：上传什么、输入什么、
系统应该走哪条链路、主要输出是什么，以及哪些结果属于降级/复核场景。

项目目录：

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python
```

Studio 地址：`http://127.0.0.1:8090/studio`

演示前建议先确认：

```bash
curl -s http://127.0.0.1:8090/ready
$PY scripts/verify_single_host_runtime.py
```

## 0. 当前故障节点最佳演示锁定（2026-12-22 实测）

当前生产 RTX 3090 存在显存完整性故障，不能运行 `llama-server`、Qwen-VL、
Qwen3-Embedding 或 MatCurvs 的 GPU 分支。要在当前节点得到稳定、可信的最佳演示
结果，必须用 CPU 安全模式启动双入口栈：

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
./scripts/local_stack.sh stop
CUDA_VISIBLE_DEVICES='' ./scripts/local_stack.sh start dual

curl -sS http://127.0.0.1:8090/ready | $PY -m json.tool
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
```

判定标准：

- `/ready` 返回 `ready=true`，7/7 MCP、41 个工具、4 个 Worker 全部就绪；
- `nvidia-smi --query-compute-apps` 无输出，证明演示没有误用故障 GPU；
- 本模式可演示确定性图谱/曲线/PDF/批量、材料解析、Materials Project、SSE 和 artifact；
- 不演示开放式 Qwen 问答、Qwen-VL 计数/分类、dense embedding/reranker，也不把
  `vision_model=true` 说成 GPU 已恢复。完整模型演示需迁移健康 GPU 后按 Gate A～D 验收。

### 0.1 五分钟锁定演示顺序

| 顺序 | 输入或操作 | 2026-12-22 实测 | 演示重点 |
| --- | --- | --- | --- |
| 1 | 打开 `/ready`、`/v1/mcp/registry` | `ready=true`，7 MCP / 41 工具 / 4 Worker；GPU 无计算进程 | 证明真实工具可用且没有偷用故障 GPU |
| 2 | 对话输入 `NaCl是什么`（deterministic） | 1.08 秒，`ok`，`resolve_material`，数值校验通过 | 确定性材料解析、58.44 g/mol、原子分数、来源 |
| 3 | 图谱分析上传 `03_al2p_xps.jpg` | 5.62 秒，`ok`，3 条曲线；73.923 / 75.396 / 75.374 eV；x=70～80 eV | 主视觉演示：真实坐标、峰位、可靠性、CSV/XLSX/overlay |
| 4 | 图谱分析上传 `10_sno2_xrd.jpg` | 4.21 秒，`ok`，3 条曲线；分别 12 / 12 / 10 个候选峰；x=10～80°；带 d 间距 | XRD 峰位与 Bragg d 间距；说明物相结论仍需 CIF/JCPDS 核验 |
| 5 | 图谱分析上传 `11_rietveld_template.jpg` | 1.87 秒，`ok`，3 条曲线 Sim / Exp / Difference；5 个 Bragg 反射 | 只演示图模板解析，明确不能从渲染图计算 Rwp/GOF 或相含量 |
| 6 | MP 材料库：`Li, Fe, O`，带隙 1～2.5 eV，`e_hull ≤ 0.05`；再对比 `mp-1020122` 与 `SiO2` | 筛选 2.88 秒、对比 2.88 秒，均为 `ok` | 确定性数据库筛选、并排性质矩阵、来源/单位/取舍，无主观综合分 |
| 7 | 曲线计算：`08_calibrated_peak_curve.csv` 峰位；`09_raman_id_ig_demo.csv` D/G 高度比 | 0.54 秒，峰位 26.5 / 35.0；1.12 秒，`I_D/I_G=0.68912456`（height，baseline=none） | 数值完全可复现，并说明必须同时报告峰高比或峰面积比 |
| 8 | 批量文件：`03_al2p_xps.jpg` + `10_sno2_xrd.jpg` | 3.41 秒，2/2 `ok` | 批量任务、独立失败隔离、manifest/ZIP |
| 9 | 可靠性边界：SEM `01_micrograph.png`；非法式 `Li2O3是什么材料` | 0.81 秒 `degraded`（无比例尺）；0.55 秒 `degraded`（常见价态总电荷 -4） | 系统正确拒绝伪报 μm 粒径或把非法化学式硬判为真实材料 |
| 10 | 可选：PDF `05_p06_wang_li_ion.pdf` 的 Figure 3 | 33.32 秒，`partial`；2 条曲线，x 标定 0.9323，第二 panel 明示 `not_chart` | PDF 可信边界：有候选曲线，但不把结构图或渲染图当定量精修结果 |

现场只展示 2～8 的成功主线，再补 1 个第 9 项的降级边界即可。`04_si2p_xps.jpg`
在 2026-12-22 实测为 `degraded`（`legend_binding_unconfirmed`，2 条曲线、x 标定
0.9488），适合讲“图例绑定未确认时进入人工复核”，不要当主成功样例。

## 1. 稳定样例文件

所有稳定输入都在 `data/demo_samples/`：

| 文件 | 类型 | 推荐用途 | 预期状态 |
| --- | --- | --- | --- |
| `03_al2p_xps.jpg` | XPS Al 2p | 图谱分析主演示 | 3 条曲线，x 真实标定，ok |
| `04_si2p_xps.jpg` | XPS Si 2p | 双曲线与图例绑定复核 | 2 条曲线，x=106→94 eV；图例绑定未确认时为 degraded |
| `10_sno2_xrd.jpg` | 三曲线 XRD | XRD 曲线、峰位、d 间距 | 3 条曲线，x=10→80°，ok 但建议复核 |
| `07_vs4_raman.jpg` | Raman | 多曲线峰位与图例绑定 | 4 条曲线，x=200→1200 cm⁻¹，ok |
| `11_rietveld_template.jpg` | Rietveld 图模板 | Sim/Exp/Difference/反射刻度 | 图模板解析成功，不做 Rwp |
| `01_micrograph.png` | SEM/显微图 | 无比例尺降级样例 | degraded，仅像素统计 |
| `02_xrd_pattern.png` | 无坐标普通曲线 | 边界/负样例 | 不应作为成功 XRD 主演示 |
| `05_p06_wang_li_ion.pdf` | 论文 PDF | Figure 3 曲线与摘要 | partial，2 条曲线，坐标 real |
| `06_li_s_bht_curves.pdf` | 论文 PDF | 批量扫描候选 Figure | 用于 PDF 候选图演示 |
| `08_calibrated_peak_curve.csv` | 合成校准曲线 | 峰位、FWHM、峰比 | 确定性计算全部可复现 |
| `09_raman_id_ig_demo.csv` | 合成 Raman 曲线 | D/G 与 I_D/I_G | 默认高度比约 0.689 |

注意：

- `08`、`09` 是合成的确定性演示数据，不是实验数据。
- `03`、`04`、`07`、`10`、`11` 为用户提供的本地演示图。
- 两篇 PDF 只用于本地功能演示，不要脱离原有许可重新分发。
- `04_si2p_overlay.png`、`07_vs4_raman_overlay.png` 是叠加结果参考，不是输入。

## 2. Studio 八个入口总览

| Studio 入口 | 推荐输入 | 关键看点 |
| --- | --- | --- |
| 对话 | `NaCl是什么`、`LiFePO4 的组成电荷中性吗` | 确定性材料解析、SMACT、LLM 边界 |
| MP 材料库 | 筛选发现：`Li, Fe, O`、带隙 `1–2.5 eV`、`e_hull ≤ 0.05`；材料档案：`mp-1020122`、`SiO2` | 两页签切换、条件筛选、单材料档案、晶型列表、2–10 条并排对比与来源/缓存 |
| 批量文件 | `03_al2p_xps.jpg` + `04_si2p_xps.jpg` | 逐文件处理、manifest、ZIP |
| 图谱分析 | `03_al2p_xps.jpg`、`11_rietveld_template.jpg` | 图型路由、曲线、峰位、坐标可靠性 |
| XRD 模拟 | `SiO2` + `alpha-quartz` | 本地 CIF + pymatgen，不猜晶胞 |
| 文献检索 | `NaCl 岩盐结构` | 本地静态快照、实体校验、实际检索路径 |
| 曲线计算 | `08_calibrated_peak_curve.csv` | 确定性峰位、FWHM、区间峰比 |
| 工具实验室 | `predict_property`、`check_composition_feasibility` | 显式 MCP 工具、输入 schema 与复核状态 |

## 3. 对话入口

### 3.1 确定性材料知识

| 建议输入 | 预期结果 | 讲解重点 |
| --- | --- | --- |
| `NaCl是什么` | NaCl，摩尔质量 58.44 g/mol，岩盐结构，Na⁺/Cl⁻ 常见价态 | 组成和结构解析走确定性工具，不靠 LLM 猜 |
| `LiFePO4 的组成电荷中性吗` | 157.755 g/mol；SMACT 完整候选 10、保守 `pymatgen_sp` 候选 4；首选 Li +1、Fe +2、P +5、O -2 | SMACT 只是化学计量规则筛查，不代表热力学稳定或可合成 |
| `Li2O3是什么材料` | 总电荷估算 -4；SMACT 未找到常见电荷中性组合；提示“不等于材料一定不存在” | 负样例：工具应明确拒绝硬判 |
| `MgB2 的电荷中性吗` | 仅在较宽的 `icsd24` 集合找到 Mg +2、B -1；提示建议复核 | 不能只展示 `pass`，要展示候选来源和 `review_required` |

### 3.2 本地文献与通用知识

| 建议输入 | 预期行为 | 讲解重点 |
| --- | --- | --- |
| `NaCl 岩盐结构` | 调用 `search_literature`，返回 `materials-fundamentals.md` 和 COD 术语库片段 | 有本地证据时给出可追溯来源 |
| `梳理催化剂的常见体系、设计方法和典型材料` | 使用 Qwen3-14B 通用知识回答，不伪造实验数值 | 通用调研与确定性材料计算分开 |
| `刘建军课题组做什么的` | 先精确命中内置材料实体先验：上海硅酸盐所刘建军研究员课题组，先给机构与稳定方向，再补充同名核验边界；不伪造论文来源 | 人物/课题组介绍不挂静态文献邻居；先验不等于在线核验 |
| `孙炳恒是做什么材料的` | 对话入口同样走通用知识并提示核验边界；如果直接在“文献检索”页查，则本地库有 2 条精确命中 | 解释 Chat 与文献检索页面的职责差异 |

人工演示时建议先运行 2–3 条确定性问答，再展示一条“模型通用知识、未核验”的问题，
这样最容易讲清确定性工具与 LLM 的分工。

## 4. 图谱分析入口

推荐设置：

- 做数据生产、评测：`回答模式 = deterministic`（数据生产）。
- 需要物理意义解释：`回答模式 = auto`（交互解释）。
- 需要额外本地知识扩展：`回答模式 = knowledge`（知识库扩展）。
- 演示时优先在图类型下拉框显式选择类型；`自动判断`适合展示路由，但显式选择更稳定。

### 4.1 XPS Al 2p：主演示

上传：`data/demo_samples/03_al2p_xps.jpg`

图类型：`XPS 谱图`

建议输入：

```text
分析这个图，提取曲线、峰值、坐标空间和可靠性
```

预期：

- 识别为 XPS Al 2p 谱图，3 条曲线；
- LIA 主峰约 76.084 eV；
- Delithiated LIA 峰约 71.197、75.454 eV；
- 第 3 条曲线峰约 73.934 eV，OCR 图例可能显示为 `AI2O3`（形近字，应理解为 Al₂O₃ 候选并复核）；
- x 轴约 80→70 eV，x 真实标定、y 为像素/相对强度；
- 启发式可靠性约为：x 标定 0.92、曲线追踪 0.82、标签绑定 0.90、峰检测 0.88；
- 输出 CSV/XLSX/JSON 和 overlay。

### 4.2 XPS Si 2p：双曲线

上传：`data/demo_samples/04_si2p_xps.jpg`

图类型：`XPS 谱图`

建议输入：

```text
分析这张 XPS Si 2p 谱图，提取每条曲线的峰位、坐标空间和可靠性
```

预期：

- 2 条曲线，x 轴 106→94 eV（从左到右递减）；
- nano-Si 约 99.030、102.781 eV；
- Si/C 约 99.404、103.022 eV；
- 可靠性约：x 标定 0.94、曲线追踪 0.82、标签绑定 0.92、峰检测 0.79；
- 可导出逐曲线 CSV、XLSX、JSON 和 overlay。

### 4.3 XRD：三曲线真实图

上传：`data/demo_samples/10_sno2_xrd.jpg`

图类型：`XRD 谱图`

建议输入：

```text
分析这张 XRD 谱图，提取曲线、峰位、d 间距、坐标空间和可靠性
```

预期：

- 3 条曲线，x 轴 10→80 degree；
- 主峰包括约 25.773°、26.294°、33.757°、48.162°、54.410°；
- 自动计算 d 间距（默认 Cu Kα，λ=1.5406 Å）；
- x 标定约 0.91、曲线追踪约 0.80、标签绑定约 0.86、峰检测约 0.65；
- 图例 OCR 可能出现 `SnO2$` 之类的符号噪声，数值追溯检查可能提示候选峰计数未完全匹配；
  这是“结果可用但需要复核”的样例，现场应主动指出。

不要把 `02_xrd_pattern.png` 当成成功 XRD 主样例。它没有可读坐标轴和峰标签，
适合演示“无真实坐标时不能报告物理峰位”的边界。

### 4.4 Raman：四条曲线与图例绑定

上传：`data/demo_samples/07_vs4_raman.jpg`

图类型：`Raman 谱图`

建议输入：

```text
分析这张 Raman 谱图，提取每条曲线的主峰、次峰、图例绑定和坐标可靠性
```

预期：

- 4 条曲线：Urchin-VS、Sea grass-VS、Octopus-VS4、Flower-VS；
- 主峰约 280.742–285.9 cm⁻¹；
- 次峰包括约 401.942、404.521、517.985、680.444、683.023、685.603、987.312、989.892 cm⁻¹；
- x 轴 200→1200 cm⁻¹；
- 可靠性约：x 标定 0.93、曲线追踪 0.80、标签绑定 0.87、峰检测 0.60；
- OCR 可能把 `Sea grass-VS` 识别成带尾随标点的文本，演示时应说明图例绑定需要复核。
- 此样例属于无机材料 Raman 低波数峰演示，不应把 1300/1580 cm⁻¹ 的碳材料 D/G 指标套到这里。

### 4.5 Rietveld 图模板：只解析图，不做定量精修

上传：`data/demo_samples/11_rietveld_template.jpg`

图类型：`Rietveld 图模板（不含量化精修）`

建议输入：

```text
解析上传的 XRD Rietveld 图模板，提取 Sim、Exp、Difference 轨迹和反射位置；仅做图模板解析，不做 Rwp 或相含量定量精修。
```

预期：

- Sim = 计算/模拟谱，Exp = 实验谱，Difference = 实验谱减计算谱的差谱；
- OCR 图例绑定 Sim / Exp / Difference，坐标空间为 `x_real_y_pixel`；
- x 轴为 5～50°，标定置信度约 0.93；
- Bragg 反射刻度约 18.23°、30.03°、35.41°、37.00°、43.09°；
- 对应 d 间距约 4.862、2.973、2.533、2.428、2.098 Å（Cu Kα Bragg 近似）；
- 输出逐点 CSV/XLSX、overlay 和反射位置；
- 明确说明：图中没有原始精修输出，不能从渲染图计算 Rwp/GOF、晶胞或相含量。

### 4.6 显微图：无比例尺交替降级样例

上传：`data/demo_samples/01_micrograph.png`

图类型：`显微图`

建议输入：

```text
分析这张 SEM 显微图，统计颗粒或轮廓数量、像素尺寸和真实尺度可用性
```

预期：

- 路由为 `detect_image_type -> analyze_image`，模式 `grain`；
- 检测到约 11 条边缘轮廓，平均周长约 489.5 px，图像 400×400；
- `scale_bar_present=false`、`calibration_status=uncalibrated`；
- 状态 `degraded`，`review_required=true`；
- 物理尺寸字段保持 `null`，不伪报 μm 粒径。

现场讲法：这不是工具失败，而是系统正确拒绝把像素统计冒充真实粒径。

## 5. 批量文件入口

### 5.1 图片批处理

上传：`03_al2p_xps.jpg` + `04_si2p_xps.jpg`

处理目标：

```text
请逐个分析这些图，说明材料、谱型、坐标空间和可靠性，并分别导出数据。
```

预期：

- 两份文件独立处理，一份失败不影响另一份；
- 生成 `batch_summary.json`、`training_manifest.jsonl` 和 `batch_delivery.zip`；
- 下载包内含逐文件摘要、曲线结果与数据文件。

### 5.2 整篇 PDF 批量扫描

上传：`05_p06_wang_li_ion.pdf`（可再叠加 `06_li_s_bht_curves.pdf`）

处理目标：

```text
请逐个总结论文，列出可处理的 Figure，并提取明显可数字化的曲线；无法标定的结果请明确标注。
```

可选 PDF 模式：

- `论文摘要 + 图表曲线 + 配方草稿`：完整演示；
- `仅摘要与 Figure 目录`：快速查看找图和摘要；
- `仅图表与曲线`：只看曲线与坐标；
- `仅配方/工艺草稿`：演示配方抽取，不自动写入 ELN。

预期：

- 全部为 PDF 时走论文级流程，生成 Figure 目录、论文摘要、曲线与配方草稿；
- 混合 PDF + 图片时走通用批处理，不承诺论文级编排；
- 单次最多 20 个文件，ZIP 展开后也受同样的数量限制；
- 任一 PDF 没有合适曲线时返回候选/降级原因，不强行套用图型。

## 6. PDF 对话与 Figure 曲线

上传：`data/demo_samples/05_p06_wang_li_ion.pdf`

建议输入：

```text
概述这篇 PDF，并提取 Figure 3 的曲线
```

预期：

- 文档标题为 *Quantitative description on structure–property relationships of Li-ion battery materials for high-throughput computations*，共 13 页；
- 定位第 4 页 Figure 3，识别为 GCD；
- 当前结果约 2 条曲线，坐标 `real`，状态 `partial`，需要复核；
- 输出论文摘要、Figure/panel 图、曲线 overlay、CSV/XLSX/JSON 和统一 ZIP；
- 推荐显式写 Figure 号；只说“提取曲线”时，系统可能先列出候选图，这是合理的。

边界：

- PDF 曲线提取是把论文图转成带来源的结构化数据，不是原始仪器文件解析；
- Rietveld/GCD 等图型的可计算指标不同；
- 坐标标定不完整时只能看曲线形状和相对趋势。

## 7. XRD 物相模拟入口

页面默认只使用本地已验证 CIF；没有 CIF 的晶型不会被静默套用。

### 7.1 成功样例：NaCl 岩盐

- 化学式：`NaCl`
- 来源：`本地已验证 CIF`
- 晶型：`rock-salt`
- 最大 2θ：`80`

预期：8 个峰，主要包括 27.39°、31.73°（最强峰 100）、45.49°、53.91°。

### 7.2 成功样例：SiO₂ α-石英

- 化学式：`SiO2`
- 来源：`本地已验证 CIF`
- 晶型：`alpha-quartz`
- 最大 2θ：`60`

预期：12 个峰，主要包括 20.88°、26.66°（最强峰 100）、36.58°、39.50°。

### 7.3 成功样例：Si 金刚石结构

- 化学式：`Si`
- 晶型：`diamond`
- 最大 2θ：`80`

预期：5 个峰，主要包括 28.47°（100）、47.34°、56.17°、69.19°。

### 7.4 边界样例：未入库晶型

- 化学式：`SiO2`
- 晶型：`alpha-cristobalite`

预期：`needs_review`、0 个峰，提示本地没有已验证 CIF。这个结果用于演示
“化学式相同也不能随便借用其他晶型的晶胞”。

## 8. 文献检索入口

该入口只检索本地静态材料文献快照，不联网，也不代表实时最新。
默认配置是 BM25 + Qwen3-Embedding + RRF + BGE rerank；实际是否启用，
以结果页显示的 `retrieval_mode`、`algorithm`、`dense_loaded`、`reranker` 为准。

### 8.1 机制解释：Rietveld

输入：

```text
XRD Rietveld 精修中差谱、Bragg 反射和 Rwp 分别代表什么？
```

预期：

- 返回 3 条本地片段；
- 当前运行时应显示 `hybrid_full` 或明确的降级路径；
- 可解释差谱、Bragg 反射、Rwp，但不会把图像模板解析冒充完整精修。

### 8.2 精确实体命中

输入：

```text
NaCl 岩盐结构
```

预期：命中 `materials-fundamentals.md` 和 COD 晶体学术语库，实体校验通过。

### 8.3 本地语料中的人名命中

输入：

```text
孙炳恒是做什么材料的
```

预期：文献检索页命中本地论文片段，`entity_grounding=grounded`。
注意：对话入口对人物/课题组介绍会优先使用 Qwen3-14B 通用知识并声明未核验，
所以同一问题在“对话”和“文献检索”页面的行为不同，这是有意设计。

### 8.4 人物/课题组实体先验

输入：

```text
刘建军课题组做什么的
```

预期：对话入口先返回“中国科学院上海硅酸盐研究所刘建军研究员课题组”以及
锂电正极、钠电、电催化和材料智能实验等稳定方向，再提示如果是其他机构同名
学者需按机构主页核验，来源标为“材料实体先验（内置整理，非在线检索）”。
不调用本地文献检索，不把语义相近论文硬归给该实体。

如果问“刘建军课题组最近最新的成果是什么”，仍可先给稳定方向，但必须追加
`[时效边界]` 并声明无法确认“最新”状态，返回 `freshness.verified=false`。

### 8.5 在线开源文献（仅工具实验室显式调用）

Chat 不会自动联网。需要时到“工具实验室”显式运行 `search_online_literature`：

```json
{
  "query": "LiCoO2 high voltage cathode",
  "top_k": 2,
  "providers": "openalex,crossref,arxiv,europe_pmc",
  "since_year": 2023,
  "timeout_seconds": 5
}
```

当前样例中 OpenAlex/Crossref 可返回结果，Europe PMC 可能超时；外层可能标记
`degraded`，但已成功来源的结果仍保留，并显示 `freshness_verified=true`。
这正是多提供方隔离的容错演示。离线或网络不稳定时不要承诺在线检索一定成功。

## 9. 曲线计算入口

输入必须是已经数字化的 JSON/CSV；这里不做原始仪器文件解析。

### 9.1 校准峰曲线

上传：`data/demo_samples/08_calibrated_peak_curve.csv`

| 分析任务 | 额外参数 | 预期 |
| --- | --- | --- |
| 曲线摘要/面积 | 无 | 49 点，x=18～42，y=0.05～1.0 |
| 峰位检测 | 无 | 2 个峰：26.5（强度 1.0）、35.0（强度 0.33） |
| 主峰 FWHM | 无 | 主峰 26.5，FWHM≈1.4129 |
| x 对应的 y | `x_query=26.5` | y=1.0 |
| 区间内最大 y 的 x | `range_a=25`、`range_b=28` | x=26.5 |
| 两个区间峰强比 | `[[25,28],[33,37]]` | 1.0 / 0.33 ≈ 3.0303 |

### 9.2 Raman D/G 曲线

上传：`data/demo_samples/09_raman_id_ig_demo.csv`

分析任务：`Raman I_D/I_G`

默认（峰高比、不扣基线）：

- D 峰约 1350 cm⁻¹，G 峰约 1580 cm⁻¹；
- `I_D/I_G ≈ 0.6891`；
- 必须同时说明“高度比，不是面积比，未扣基线”。

如果要演示面积比/基线方法，可在工具实验室调用 `analyze_curve_file`：

```json
{
  "curve_file": "<上传后的曲线文件路径>",
  "task": "raman_id_ig_ratio",
  "ratio_mode": "area",
  "baseline_method": "percentile_10"
}
```

预期 `I_D/I_G ≈ 0.7286`。当前 Studio 曲线计算页没有暴露 `ratio_mode` 和
`baseline_method`，所以面积比演示要走工具实验室。

## 10. 工具实验室样例

在“工具实验室”中搜索工具名，按页面表单填写，或查看 `/demo/tools` 的 schema。

| 工具 | 建议参数 | 预期结果 |
| --- | --- | --- |
| `parse_composition` | `{"formula":"LiMn0.5Fe0.375Mg0.125BO3"}` | 摩尔质量 117.196 g/mol，元素质量分数完整 |
| `resolve_material` | `{"query":"氯化钠","max_candidates":3}` | NaCl，58.44 g/mol，常见价态 Na+1/Cl-1，岩盐候选 |
| `check_composition_feasibility` | `{"formula":"Li2O3","oxidation_states_set":"icsd24","max_solutions":8}` | 无可信电荷中性候选，保留“不等于材料不存在”说明 |
| `check_composition_feasibility` | `{"formula":"LiFePO4","oxidation_states_set":"wiki","max_solutions":8}` | `oxidation_states_set_quality=low_trust`，强制 `review_required` |
| `predict_property` | `{"formula":"SiO2","target":"band_gap"}` | 5.362 eV；本地随机森林；R²=0.6151；MAE=0.7307 eV |
| `search_online_literature` | `{"query":"LiCoO2 high voltage cathode","top_k":2,"since_year":2023}` | 在线结果带 DOI/年份/来源；按提供方显示成功或超时 |
| `extract_pdf_recipe` | `{"pdf_path":"data/papers/Surface Acidity as Descriptor of Catalytic Activity for Oxygen Evolution Reaction in Li–O₂ Battery.pdf"}` | 配方草稿：推断目标 Co3O4，2 个前驱体、8 个工艺步骤；degraded，不自动写 ELN |

### 物性预测演示注意

`predict_property` 的正式参数名是 `target`，例如 `band_gap`。当前自然语言
Chat 的 planner 仍可能生成 `property_name` / `material_formula`，从而触发参数校验错误。
演示物性预测时请使用“工具实验室”或直接调用 MCP，不要用 Chat 作为唯一路径。

## 11. CLI 演示命令

### 11.1 确定性问答

```bash
$PY scripts/demo_cli.py \
  --question "NaCl是什么" \
  --answer-mode deterministic \
  --show-trace
```

### 11.2 XPS 主演示

```bash
$PY scripts/demo_cli.py \
  --question "分析这个图，提取曲线、峰值、坐标空间和可靠性" \
  --image data/demo_samples/03_al2p_xps.jpg \
  --answer-mode deterministic \
  --show-trace
```

### 11.3 Rietveld 图模板

```bash
$PY scripts/demo_cli.py \
  --question "解析上传的 XRD Rietveld 图模板，提取 Sim、Exp、Difference 轨迹和反射位置；仅做图模板解析，不做 Rwp 或相含量定量精修。" \
  --image data/demo_samples/11_rietveld_template.jpg \
  --answer-mode deterministic \
  --show-trace
```

### 11.4 XRD 真实图

```bash
$PY scripts/demo_cli.py \
  --question "分析这张 XRD 谱图，提取曲线、峰位、d 间距、坐标空间和可靠性" \
  --image data/demo_samples/10_sno2_xrd.jpg \
  --answer-mode deterministic \
  --show-trace
```

### 11.5 PDF Figure 3

```bash
$PY scripts/demo_cli.py \
  --question "概述这篇 PDF，并提取 Figure 3 的曲线" \
  --pdf data/demo_samples/05_p06_wang_li_ion.pdf \
  --answer-mode deterministic \
  --show-trace
```

### 11.6 曲线计算

```bash
$PY - <<'PY'
from mcp_servers.materials_calc import analyze_curve_file
print(analyze_curve_file(
    curve_file="data/demo_samples/08_calibrated_peak_curve.csv",
    task="peaks",
))
PY
```

### 11.7 全量 smoke matrix

```bash
$PY scripts/agent_smoke_matrix.py
```

如果启用本地服务后再跑，可先确认：

```bash
bash scripts/local_stack.sh status
```

## 12. 推荐演示路线

### 5 分钟快演示

1. `/ready`：7/7 MCP ready，41 tools，worker 正常。
2. Chat：`NaCl是什么`，展示确定性解析。
3. 图谱分析：上传 `03_al2p_xps.jpg`，展示 3 条曲线、峰位、坐标和可靠性。
4. 图谱分析：上传 `11_rietveld_template.jpg`，展示 Sim/Exp/Difference 与反射位置，
   同时强调不做 Rwp。
5. 曲线计算：上传 `08_calibrated_peak_curve.csv`，运行 `peaks` 和 `peak_ratio`。

### 15 分钟完整演示

1. Chat 正/负样例：`LiFePO4 的组成电荷中性吗` + `Li2O3是什么材料`。
2. 文献检索：`NaCl 岩盐结构` + `刘建军课题组做什么的`（实体未命中）。
3. 图谱分析：`03_al2p_xps.jpg` → `10_sno2_xrd.jpg` → `07_vs4_raman.jpg`。
4. 图谱分析：`01_micrograph.png`，展示无比例尺时只能像素统计的降级边界。
5. PDF：`05_p06_wang_li_ion.pdf`，明确说 Figure 3。
6. 批量文件：上传 `03` + `04`，展示 `batch_summary.json`、`training_manifest.jsonl`、ZIP。
7. XRD 模拟：`SiO2 / alpha-quartz`，再点一次未入库的 `alpha-cristobalite` 做负样例。
8. 工具实验室：`predict_property` 的 `SiO2 / band_gap`，展示模型误差说明。

## 13. 演示避坑与标准讲法

| 容易误解的点 | 建议做法/讲法 |
| --- | --- |
| 把 `02_xrd_pattern.png` 当 XRD 成功样例 | 它没有坐标轴，用作边界；成功样例用 `10_sno2_xrd.jpg` |
| 把 Rietveld 图模板解析讲成精修 | 只提取 Sim/Exp/Difference、反射位置和近似 d 间距，不输出 Rwp |
| 显微图没有比例尺仍报 μm | 明确 `degraded/uncalibrated`，物理尺寸为 null |
| OCR 图例出现 `AI2O3`、`SnO2$`、尾部标点 | 作为 OCR 噪声和人工复核项展示，不篡改成“完美识别” |
| Chat 问“预测 SiO2 带隙” | 当前 planner 参数名可能不匹配，演示改走 Tool Lab，参数名 `target` |
| 把在线检索说成 Chat 默认能力 | 在线检索需显式调用 `search_online_literature`，本地 Chat 不自动联网 |
| 把“pass”说成“可合成” | SMACT 仅做电荷/电负性规则筛查，必须附带边界说明 |
| 把 PDF 曲线结果称为原始精修数据 | PDF 是图级数字化，必须保留 `partial/degraded/review_required` |
| 把在线 provider 超时说成全部失败 | 看 provider 明细；成功的 OpenAlex/Crossref 结果仍可用 |

最终验收时，重点不是“每张图都完美”，而是四条：**是否找到了正确图型、是否
保留了坐标空间、是否说明可靠性和降级原因、是否生成了可下载可追溯的 artifact。**
