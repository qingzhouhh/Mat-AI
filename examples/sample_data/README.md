# Mat-AI 样例数据

本目录包含 4 个可随源码仓库分发的轻量样例，用于验证对话、图谱分析、曲线计算和
Artifact 下载链路。它们不依赖本地论文库或未公开训练数据。

| 文件 | 大小 | 适用功能 | 内容说明 |
| --- | ---: | --- | --- |
| `01_micrograph.png` | 30,352 B | 图像分析冒烟测试 | 项目自带显微结构示意图 |
| `02_xrd_pattern.png` | 2,398 B | XRD 图谱分析 | 项目自带 XRD 谱图，用于图型识别和曲线提取冒烟测试 |
| `08_calibrated_peak_curve.csv` | 690 B | 峰位与曲线计算 | 合成已标定曲线，主峰约在 x=26.5，次峰约在 x=35.0 |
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

曲线 CSV 可用于验证曲线计算工具。例如把 `08_calibrated_peak_curve.csv` 作为
`curve_file`，任务选择 `xrd`，可检查候选峰、峰位与可靠性字段是否同时出现。

## 数据来源与边界

- 两个 PNG 来自项目自带冒烟测试资源。
- 两个 CSV 为确定性演示生成的合成数据，不含真实实验测量值。
- 这些文件用于验证软件功能，不应作为论文数据、物相鉴定依据或实验结论来源。
- 文件随 Mat-AI 源码按仓库 [Apache-2.0 许可证](../../LICENSE) 提供。

## 完整性

仓库同时提供 [SHA256SUMS](SHA256SUMS)。校验方式：

```bash
cd examples/sample_data
sha256sum -c SHA256SUMS
```
