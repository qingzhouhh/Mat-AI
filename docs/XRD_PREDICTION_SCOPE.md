# XRD 模拟和物相匹配能做什么

`predict_xrd_peaks` 会根据明确的晶体结构计算理想 Cu Kα 粉末衍射，不会只凭化学式猜晶胞。本页说明结构从哪里来、怎么使用 Materials Project，以及哪些结果不能继续外推。图谱峰位提取见 [材料分析规则](MATERIALS_ANALYSIS_CONTRACT.md)。

## 1. 本地结构

默认使用运行时物相目录；没有运行时文件时，使用源码自带的物相目录：

```text
data/structures/phase_catalog.json              可选运行时覆盖
agent/resources/xrd/phase_catalog.json          内置基线目录
agent/resources/xrd/cif/*.cif                   已验证的参考 CIF
```

审核通过的增量 CIF 会加入物相目录。待审核或被拒绝的 CIF 可以在 `/v1/cif/library` 查看，但不会参与预测。

内置目录包含三种可直接计算的结构：

| 化学式 | 物相 | 空间群 | 说明 |
| --- | --- | --- | --- |
| NaCl | `rock-salt` | Fm-3m | 明确默认物相 |
| Si | `diamond` | Fd-3m | 明确默认物相 |
| SiO₂ | `alpha-quartz` | P3₂21 | 必须明确选择物相 |

目录里还记录了一些没有可验证 CIF 的多晶型，例如 α-方石英、鳞石英和无定形 SiO₂。这些不会用 α-石英或通用立方晶胞代替。只给 SiO₂ 时会返回 `phase_selection_required`；目录里没有可验证结构时返回 `unsupported_phase_library`。

计算前会检查 CIF 路径和 SHA-256。目录里的 `available=false` 表示已经识别这个物相，但暂时不能计算，不是没有查找到。

## 2. 怎么计算和输出什么

工具使用 pymatgen 计算 Cu Kα 粉末衍射，默认 2θ 从 `10°` 到请求上限。输出包括：

```text
canonical_formula / phase
晶胞参数、晶胞体积、密度、空间群与原子数
2θ、d 间距、相对强度、HKL 和多重度
wavelength、range_2theta_degree、provenance 和 caveat
```

相对强度按最强峰归一化为 100。这是理想计算，不包含择优取向、织构、应变、晶粒尺寸、仪器展宽、非晶相、固溶体和实验背景，所以只适合查看参考峰位、教学和候选核对，不能代替实测谱或 Rietveld 精修。

## 3. 使用 Materials Project 结构

系统不会自动查询 Materials Project。使用时需要同时给出：

```text
source = "materials_project"
material_id = "mp-..."
```

并设置 `MATERIALS_PROJECT_API_KEY`。程序直接访问 Materials Project REST v2，不需要安装 `mp-api`。没有密钥时返回 `materials_project_not_configured`，不会尝试联网。

Materials Project 的结构会标记为 `dft_relaxed`，这是计算得到的结构，不是实验 CIF。同一材料的计算晶格常数和实验值可能不同，报告里需要保留来源和这条限制。

## 4. 候选物相匹配

`match_xrd_phases` 接收已标定的 2θ 峰位，与本地已验证 CIF 的理想峰比较，返回候选排序、匹配峰数和匹配依据。结果里会记录峰容差、相对强度门槛和最大 2θ。

候选排序不等于最终物相鉴定。正式结论还需要：

- 可靠的原始峰表和仪器/波长信息；
- 与 JCPDS/ICDD、COD 或本地审核 CIF 卡片核对；
- 元素组成、合成背景、参考强度和缺失峰检查；
- 必要时结合 Rietveld 精修与人工复核。

## 5. 页面和调用方式

Studio 的“XRD 模拟”页面会读取本地物相目录，选定物相后调用 `predict_xrd_peaks`，显示晶胞信息、Bragg 峰表和下载文件。页面也能用本地 CIF 做候选物相匹配，不会把候选结果直接写成“已鉴定物相”。

Studio 的“XRD 谱图”分析是另一条流程：从图片或 PDF 中提取曲线和候选峰，不运行理想结构模拟。两种结果可以互相参考，但来源、坐标空间和限制要分别保留。

## 6. 哪些情况不计算

- 仅给化学式但无法确定具体晶体结构；
- CIF 缺失、解析失败、校验和不匹配或结构越出允许目录；
- 请求的物相在目录中标记为不可用；
- 用指标化峰位或多晶型猜测替代缺失结构；
- 把理想峰强、图中峰高或像素 y 当作相含量、结构因子或 Rwp；
- 把 Materials Project 弛豫结构当作实验测量结构。

遇到这些情况时，系统会返回原因并提示补充结构或参考数据，不会编一个看似精确的晶胞。
