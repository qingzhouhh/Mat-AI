# Mat-AI 公开样例

这里有 4 个轻量样例，用来检查对话、图谱分析、曲线计算和结果下载是否正常。运行它们不需要本地论文库或未公开数据。

| 文件 | 大小 | 适用功能 | 内容说明 |
| --- | ---: | --- | --- |
| `01_micrograph.png` | 30,352 B | 图像分析快速检查 | 项目自带显微结构示意图 |
| `02_xrd_pattern.png` | 2,398 B | XRD 图谱分析快速检查 | 项目自带 XRD 谱图，用于图型识别和曲线提取 |
| `08_calibrated_peak_curve.csv` | 690 B | 峰位与曲线计算 | 合成曲线，主峰约在 x=26.5，次峰约在 x=35.0 |
| `09_raman_id_ig_demo.csv` | 980 B | Raman D/G 与 I_D/I_G | 合成 Raman 曲线，D/G 峰约在 1350/1580 cm⁻¹ |

## 快速验证

在仓库根目录运行：

```bash
python scripts/self_test.py

python scripts/demo_cli.py \
  --image examples/sample_data/02_xrd_pattern.png \
  --question "分析这份图谱，提取曲线、峰值和可靠性。"
```

也可以在浏览器打开工作台后，在 Chat 或工具实验室中选择上述文件：

```text
http://127.0.0.1:8090/studio
http://127.0.0.1:8090/chat
http://127.0.0.1:8090/demo/tools
```

也可以用曲线 CSV 检查曲线计算工具。把 `08_calibrated_peak_curve.csv` 上传后作为 `curve_file`：

- `task="summary"`：检查 49 个点及 x/y 范围；
- `task="peaks"`：检查约 26.5 和 35.0 的两个峰；
- `task="fwhm_main_peak"`：检查约 1.41291 的主峰 FWHM；
- `task="y_at_x", x_query=26.5`：检查插值结果 `1.0`。

`09_raman_id_ig_demo.csv` 使用 `task="raman_id_ig_ratio"`，并显式给出 `d_range`、`g_range`、`ratio_mode` 和 `baseline_method`。当前没有名为 `xrd` 的 `analyze_curve_file` 任务；直接把图型名当作 `task` 会返回 `unsupported_task`。

完整可复验题目、预期字段和边界见 [`docs/DEMO_VALIDATION_CASES.md`](../../docs/DEMO_VALIDATION_CASES.md)。

## 这些文件能做什么

- 两个 PNG 来自项目自带的快速测试资源。
- 两个 CSV 是生成的演示数据，不含真实实验测量值。
- 这些文件只适合检查软件功能，不能当作论文数据、物相鉴定依据或实验结论。
- 文件随 Mat-AI 源码按仓库 [Apache-2.0 许可证](../../LICENSE) 提供。

## 校验文件

仓库同时提供 [SHA256SUMS](SHA256SUMS)。校验方式：

```bash
cd examples/sample_data
sha256sum -c SHA256SUMS
```
