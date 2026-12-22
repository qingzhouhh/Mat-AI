# 可接入的开源材料模型与工具清单

更新日期：2026-12-16

## 1. 先说结论

Mat-AI 当前的定位不是“再包一个大模型”，而是：

```text
材料数据获取 + 确定性计算 + 可选预测/生成模型 + 可追溯工具调用
```

所以模型要分三层接入，不能混在一起：

| 层 | 回答什么问题 | 例子 |
| --- | --- | --- |
| 确定性计算 | 组成、摩尔质量、电荷、晶胞、XRD 峰位 | `pymatgen`、`ASE` |
| 性质/势函数模型 | 带隙、形成能、能量/力/应力、松弛结构 | 当前 RandomForest、MatGL、CHGNet、MACE、MatterSim |
| 逆向设计/生成 | 按组成或性能约束生成候选结构 | MatterGen、PyXtal、DiffCSP |

**最重要的一条边界**：MLIP（CHGNet/MACE/MatterSim/DeepMD）主要预测势能、力和应力，
可以用来做结构松弛和分子动力学；它不等于“直接预测容量、带隙、催化活性”。如果要输出
材料性质，必须再接专门性质模型，或明确写成“结构松弛后的候选能量”。

## 2. 当前仓库已经有什么

2026-12-16 本机环境检查结果：

```text
已安装并可导入：pymatgen、ASE、spglib、SMACT 4.0.2、torch、scikit-learn、numpy、scipy
未安装：matminer、MatGL、CHGNet、MACE、MatterSim、DeepMD、PyXtal、MatterGen
```

已经接入且真实可运行的：

| 能力 | 当前实现 | 实际边界 |
| --- | --- | --- |
| 组成解析 | `mcp_servers/structure.py::parse_composition` | 化学式、元素数、原子分数、质量分数、摩尔质量 |
| 材料实体解析 | `resolve_material` | 规范化化学式、别名、本地物相候选 |
| 电荷检查 | `materials_calc.py::validate_charge` | 需要显式给出每种元素氧化态；不猜价态 |
| 成分可行性筛查 | `structure.py::check_composition_feasibility` | SMACT 4.0.2；检查常见氧化态、电荷中性和 Pauling 电负性规则，不等于热力学稳定或可合成 |
| 晶体结构 | `build_crystal` / `analyze_structure` | ASE 常见晶体、pymatgen 成分与结构信息 |
| XRD 峰位 | `predict_xrd_peaks` | 必须有明确晶型或已审核 CIF；不跨晶型套晶胞 |
| 属性预测 | `mcp_servers/property.py::predict_property` | 本地 RandomForest，使用成分特征；模型不存在返回 `not_trained` |
| 配方校验 | `validate_recipe_record` | 检查化学式、用量、温度、步骤等结构合法性；不证明实验可复现 |

实测当前带隙模型：

```text
目标：band_gap
输入：LiCoO2
输出：0.944 eV
测试集：R²=0.6151，MAE=0.7307 eV
特征：元素数/电负性/原子量等 11 维成分特征
边界：没有晶体结构特征，不能当作 DFT 精度带隙
```

当前项目还有一个明显优点：`pymatgen` 物相库、COD 离线 CIF、XRD 峰位计算和组成检查
**不需要购买 Materials Project API**。Materials Project API 只是显式可选源。

## 3. 优先推荐接入的开源项目

以下仓库和许可证状态于 2026-12-16 通过 GitHub API 核对；`NOASSERTION` 表示 GitHub
没有识别出标准 SPDX 标识，仍需人工看仓库 `LICENSE`。

### 3.1 成分检查、化学合法性与特征工程

| 项目 | 做什么 | 适合放在哪个工具 | 推荐级别 | 仓库 |
| --- | --- | --- | --- | --- |
| `pymatgen` | 组成、结构、CIF、XRD、相图基础对象 | 已在 `materials-calc` / `materials-structure` | 已集成 | https://github.com/materialsproject/pymatgen |
| `ASE` | 原子结构读写、构建、格式转换、简单计算 | 已在 `build_crystal` | 已集成 | https://gitlab.com/ase/ase |
| `SMACT` | 元素组合、氧化态、电荷中性、化学可行性筛选 | `check_composition_feasibility` | 已集成 4.0.2 | https://github.com/WMD-group/SMACT |
| `matminer` | 成分和结构特征工程、数据集接口 | 放在独立特征服务，不塞进 Agent 主进程 | P1 候选 | https://github.com/hackingmaterials/matminer |

`SMACT` 已接成只读工具，默认使用 `icsd24`，同时用更保守的 `pymatgen_sp`
交叉检查，并把保守候选排在前面；每个候选都带
`oxidation_states_source`，低可信的 `wiki` 集合会强制 `review_required=true`：

```text
输入：formula、oxidation_states_set（默认 icsd24）、max_solutions（默认 8）
输出：feasible（true / false / null）、screen_result、整数计量比、候选氧化态、
      solution_counts（各集合完整候选数）、returned_candidate_count（本次返回数）、
      candidate_counts（保守/额外/宽集合回退构成）
source：smact:4.0.2+pymatgen:2026.10.24
边界：pass 不代表热力学稳定或实验可合成；fail 不能单独证明材料不存在；
      金属/合金、单质和混合价态会返回 null + 明确原因，不强行判对错
```

例如 `LiFePO4` 在默认 `icsd24` 下共有 10 个唯一候选，其中 4 个来自更保守的
`pymatgen_sp`。`max_solutions=8` 只限制返回数量，不会把完整候选数误报成 8。
只有当保守集合与请求集合都没有候选时，才回退到 `icsd24` 宽集合，并把可行性
标为 `null`、要求复核，而不是把宽集合兜底当成确定通过。
没有实际评估的集合在 `solution_counts` 中记为 `null`，避免把“未计算”误写成 0。

Agent 路由也有边界：普通“NaCl 是什么”只走快速实体解析；只有用户明确问
“组成是否合理 / 电荷中性 / 价态可行”，或常规价态检查已发现非中性时，才追加
SMACT 筛查，避免给所有化学式问题增加额外延迟。

`matminer` 适合做模型特征，不建议直接出现在聊天工具列表里。更合理的是在离线训练或
独立特征服务中使用，产出稳定特征版本号，再由 `predict_property` 读取。

### 3.2 性质预测与机器学习势函数

| 项目 | 核心能力 | 适合任务 | 推荐级别 | 仓库/说明 |
| --- | --- | --- | --- | --- |
| 当前 RandomForest | 成分特征带隙回归 | 快速初筛、演示、低资源 CPU | 已集成 | `models/band_gap_rf.pkl` |
| `MatGL` | M3GNet/MEGNet 等图模型与预训练势/性质模型 | 形成能、带隙候选、MLIP 松弛 | P1 首选 | https://github.com/materialyzeai/matgl，BSD-3-Clause |
| `CHGNet` | 电荷信息通用原子势 | 结构松弛、能量/力、磁矩候选 | P1 候选 | https://github.com/CederGroupHub/chgnet |
| `MACE` | 高阶等变消息传递势 | 高精度能量/力、分子动力学 | P1 候选 | https://github.com/ACEsuit/mace |
| `MatterSim` | 跨元素/温度/压力原子模型 | 泛化势函数、结构松弛、MD | P1 候选 | https://github.com/microsoft/mattersim，MIT |
| `DeepMD-kit` | 训练和部署深度势能 | 团队自建势函数、生产推理 | P2 候选 | https://github.com/deepmodeling/deepmd-kit，LGPL-3.0 |

建议不要一次把四个 MLIP 都塞进 Agent。先选一个统一推理协议：

```text
MCP tool: relax_structure / predict_interatomic_energy
输入：CIF 或结构 JSON、模型名、固定原子、最大步数
输出：松弛结构、能量变化、收敛状态、模型版本、checkpoint hash、耗时
```

预训练权重下载、模型缓存和 GPU 推理放在独立 `materials-ml` 服务中，Agent 只拿结构化
结果。原因是这些包依赖 PyTorch、e3nn、torch-geometric、CUDA 版本，装进 Agent 主环境
很容易把现有 MatCurvs/OCR/业务工具带崩。

### 3.3 逆向设计与结构生成

| 项目 | 核心能力 | 适合任务 | 推荐级别 | 仓库 |
| --- | --- | --- | --- | --- |
| `MatterGen` | 按元素/性质条件生成无机晶体 | 给定目标性质生成候选结构 | P2 首选 | https://github.com/microsoft/mattergen，MIT |
| `PyXtal` | 对称性、原型结构生成、替换和占位 | 规则式候选结构、晶型枚举 | P1/P2 | https://github.com/MaterSim/PyXtal，MIT |
| `DiffCSP` | 扩散式晶体结构生成 | 研究型生成候选 | P2 调研 | https://github.com/jiaor17/DiffCSP，MIT |

这里的优先级建议是：

1. **先接 PyXtal 或规则模板**：可解释、可控、适合演示和批量枚举；
2. **再接 MatterGen**：需要 GPU、权重和较重的依赖，结果是生成候选，不是实验结论；
3. 生成结构必须经过重复性、元素合法性、晶胞合理性、短距离碰撞、电荷/组成检查和人工复核。

建议工具契约：

```text
输入：目标组成/元素范围、结构数量、对称性约束、可选性质约束
输出：候选结构列表、生成模型版本、种子、约束满足情况、校验失败原因
状态：candidate，不是 verified
```

### 3.4 还可以关注的候选模型（未安装、需独立服务验证）

下面这些项目也属于开源材料 AI 生态，但**当前仓库没有安装或加载权重**。接入时要先核对
项目许可证、预训练权重许可证、训练数据来源、输入单位和硬件需求，不能只在文档里列名字。

| 类别 | 候选项目 | 适合做什么 | 不应误用成什么 |
| --- | --- | --- | --- |
| 成分模型 | `CrabNet`、`Roost` | 仅凭化学式做带隙、形成能、稳定性等快速初筛 | 不能代替含结构/温度/相的信息 |
| 图神经网络 | `CGCNN`、`ALIGNN`、`MEGNet`、`SchNetPack` | 用晶体图预测形成能、带隙、弹性模量等性质 | 训练数据之外体系和极端结构会外推 |
| 通用势函数 | `NequIP`、`SevenNet`、`Orb` | 结构松弛、能量/力/应力、分子动力学 | 不等于电池容量、循环寿命或催化活性预测器 |
| 催化/吸附 | `FAIR-Chem / Open Catalyst (OCP)`、`EquiformerV2` | 表面吸附能与催化剂候选筛选 | 不能直接替代真实反应条件下的实验活性 |
| 结构生成 | `CDVAE`、`MatterGen`、`DiffCSP` | 按组成或性质约束生成候选晶体 | 生成结构只是 candidate，必须做合法性与稳定性检查 |
| 对称性/结构枚举 | `PyXtal`、`pymatgen` 对称性分析、`spglib` | 原型结构生成、对称性检查、等价结构去重 | 枚举结果不代表热力学稳定 |
| 电池系统模拟 | `PyBaMM` | 电压曲线、倍率、老化等系统级模型分析 | 不负责从晶体结构直接预测材料性质 |
| 化学/配位检查 | `SMACT`、`pymatgen` BVAnalyzer / CrystalNN | 氧化态、电荷中性、键价和局部配位合理性检查 | 化学上“可能”不等于实验可合成或稳定 |

接入这些候选模型时可以复用同一套边界：

```text
输入：formula / CIF / structure JSON + 明确的模型名与版本
输出：预测值 + 单位 + 模型版本 + checkpoint hash + 误差说明
状态：prediction 或 candidate，不伪装成 DFT / 实验结论
降级：模型未安装、权重损坏或显存不足时返回 not_available / degraded，不编造数值
```

目前最值得按顺序验证的是：

1. **SMACT**：已安装并接入 `check_composition_feasibility`；
2. **PyXtal**：规则式逆向枚举，可控且容易解释；
3. **一个通用 MLIP（MatGL 或 CHGNet）**：先做结构松弛，不急着预测电池性能；
4. **CrabNet / Roost**：如果只有组成、没有 CIF，可作为轻量性质基线；
5. **MatterGen**：GPU 和依赖较重，放到独立生成服务，最后再上。

不建议把 `GNoME` 写成“可直接接入的开源模型”：其公开论文和方法可参考，但论文发布不等于
我们已经拿到可复现的开放权重和稳定推理接口。Materials Project 则主要是数据/API 来源，
不是模型本身，也不能因为接入了它就把离线 `pymatgen + CIF/COD` 主链变成付费依赖。

## 4. 推荐落地顺序

### P0：现在就能做，不增加重依赖

1. 保持当前 `pymatgen` + ASE + SMACT + RandomForest 主链；
2. 新增开源模型目录和版本记录，不把模型名写死在回答模板里；
3. `check_composition_feasibility` 已接入 `materials-structure` MCP；
4. 继续使用本地 CIF / COD 离线库，不购买 API。

### P1：独立 GPU/模型服务

1. 单独建 `materials-ml` Python 环境，先评估一个 MLIP（优先 MatGL 或 CHGNet）；
2. 用 MCP 暴露 `relax_structure`，输出统一 envelope；
3. 对能量、力、应力和不确定度做基准评测，记录模型版本和 checkpoint hash；
4. 只有在结构级模型稳定后，再增加 `predict_property` 的结构特征模型，替换当前只有
   成分特征的 RandomForest。

### P2：生成与逆向设计

1. 评估 MatterGen 权重、许可、显存和生成质量；
2. 生成结果进入 `review_queue`，不自动写入 ELN；
3. 把“生成候选 -> 合法性检查 -> 结构松弛 -> 性质预测 -> 人工审核”做成可追溯链。

## 5. 为什么不要直接都塞进 Agent 主进程

不建议直接 `pip install` 所有模型，原因很实际：

- 依赖冲突：PyTorch、CUDA、e3nn、torch-geometric、pymatgen 版本互相挑；
- 内存/显存：一个通用势模型就可能占几 GB，Agent 还有 Qwen、OCR、MatCurvs；
- 启动慢：模型权重加载会让每个 worker 变重；
- 结果难追溯：不同模型版本混在同一个进程里，无法稳定记录版本和 hash；
- 降级不清：模型加载失败时，容易把“没有模型”写成“预测值”。

因此推荐结构是：

```text
Agent / MCP
   -> materials-property     （轻量、CPU、现有 RF）
   -> materials-ml           （可选 GPU 势函数/性质模型）
   -> materials-generative   （可选离线生成模型）
   -> materials-structure    （pymatgen / ASE / SMACT）
```

每个模型服务都必须记录：

```text
model_name / version / source_repo / license
checkpoint_sha256 / input_schema / output_unit
不确定性或误差说明 / 是否使用 GPU / 是否可复现
```

## 6. 面试时可讲的一句话

> 我们不是把所有开源材料模型都塞进 Agent，而是按确定性计算、预测模型、生成模型分层。
> 当前用 pymatgen/ASE 做可验证计算，用本地 RandomForest 做可解释基线；下一阶段优先用
> MatGL/CHGNet/MACE 作为独立 MCP 服务做结构松弛和能量/力预测，逆向设计再考虑 MatterGen。
> 模型输出必须带版本、误差和 checkpoint，生成结构只是 candidate，不会直接当成实验结论。
