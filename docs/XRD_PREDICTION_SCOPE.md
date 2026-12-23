# XRD 模拟与物相匹配范围

`predict_xrd_peaks` 从明确的晶体结构计算理想 Cu Kα 粉末衍射；它不会仅凭化学式猜一个晶胞。
本文说明可用结构来源、Materials Project 的显式入口和不可外推的结果边界。峰位提取与图型
分析规则见 [材料分析契约](MATERIALS_ANALYSIS_CONTRACT.md)。

## 1. 本地结构来源

默认优先使用运行时物相目录；没有运行时覆盖时使用随源码提供的公开基线：

```text
data/structures/phase_catalog.json              可选运行时覆盖
agent/resources/xrd/phase_catalog.json          内置基线目录
agent/resources/xrd/cif/*.cif                   已验证的参考 CIF
```

审核通过的增量 CIF 会并入物相目录。待审核或被拒绝的 CIF 可以在 `/v1/cif/library` 中查看，
但不会参与预测，避免未核对结构影响正式结果。

内置基线包含三种可直接计算的参考结构：

| 化学式 | 物相 | 空间群 | 说明 |
| --- | --- | --- | --- |
| NaCl | `rock-salt` | Fm-3m | 明确默认物相 |
| Si | `diamond` | Fd-3m | 明确默认物相 |
| SiO₂ | `alpha-quartz` | P3₂21 | 必须明确选择物相 |

目录还登记了部分尚未收录可验证 CIF 的多晶型，例如 α-方石英、鳞石英和无定形 SiO₂；它们
不会被近似成 α-石英或通用立方晶胞。对 SiO₂ 仅给化学式时返回
`phase_selection_required`；目录中没有已验证结构的化学式返回 `unsupported_phase_library`。

每个可用条目的 CIF 路径和 SHA-256 都会在计算前核对。目录中的 `available=false` 表示
“已识别但不支持计算”，不是空结果。

## 2. 计算方法和输出

工具使用 pymatgen 对明确结构生成 Cu Kα 粉末衍射，默认 2θ 范围为 `10°` 到请求上限。输出
包含：

```text
canonical_formula / phase
晶胞参数、晶胞体积、密度、空间群与原子数
2θ、d 间距、相对强度、HKL 和多重度
wavelength、range_2theta_degree、provenance 和 caveat
```

相对强度按该物相最强峰归一化为 100。这是理想运动学计算，不包含择优取向、织构、应变、
晶粒尺寸、仪器展宽、非晶相、固溶体和实验背景，因此用于参考峰位、教学和候选核对，不能
代替实测谱或 Rietveld 精修。

## 3. 可选 Materials Project 结构

Materials Project 不会被隐式查询。调用者必须同时明确：

```text
source = "materials_project"
material_id = "mp-..."
```

并设置 `MATERIALS_PROJECT_API_KEY`。实现通过统一 HTTP 客户端访问 Materials Project REST
v2，不要求安装重型 `mp-api` 包。未配置密钥时返回 `materials_project_not_configured`，不会
尝试联网。

Materials Project 返回的结构标记为 `dft_relaxed`，是计算弛豫结构而不是实验 CIF。同一材料
的 DFT 晶格常数和实验值可能不同；报告时必须保留来源和这一限制。

## 4. 物相候选筛查

`match_xrd_phases` 接收已标定的观测 2θ 峰，与本地已验证 CIF 的理想峰位比较，返回排序
候选、覆盖情况和匹配证据。参数应明确记录峰容差、相对强度门槛和最大 2θ。

候选排序不是最终物相鉴定。正式结论仍需：

- 可靠的原始峰表和仪器/波长信息；
- 与 JCPDS/ICDD、COD 或本地审核 CIF 卡片核对；
- 元素组成、合成背景、参考强度和缺失峰检查；
- 必要时结合 Rietveld 精修与人工复核。

## 5. 页面与调用入口

Studio 的“XRD 模拟”页面读取本地物相目录，选择明确物相后通过 `tool.run` 任务链路调用
`predict_xrd_peaks`，展示晶胞信息、Bragg 峰表和可下载数据。页面还提供基于本地 CIF 的
候选物相筛查；它不会自动把候选结果写成“已鉴定物相”。

Studio 的“XRD 谱图”分析是另一条链路：它从上传图片或 PDF 中提取曲线和候选峰，不运行
上述理想结构模拟。两者输出可以互相参考，但来源、坐标空间和边界必须分开保留。

## 6. 何时应拒绝结果

- 仅给化学式但无法确定具体晶体结构；
- CIF 缺失、解析失败、校验和不匹配或结构越出允许目录；
- 请求的物相在目录中标记为不可用；
- 用指标化峰位或多晶型猜测替代缺失结构；
- 把理想峰强、图中峰高或像素 y 当作相含量、结构因子或 Rwp；
- 把 Materials Project 弛豫结构当作实验测量结构。

遇到这些情况时应返回明确状态并提示补充结构或参考数据，而不是生成一个看似精确的晶胞。
