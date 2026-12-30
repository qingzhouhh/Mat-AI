# Stage 20 WP6.4.4：MatCurvs 与独立运行组件固定

- 状态：`wp6_4_4_complete_clean_rebuild_pending`
- 范围：MatCurvs/MatDeplot、PaddleOCR、Plottracer、llama-server 的来源、版本、构建参数和制品摘要。
- WP6.4 整体完成：`false`；后续步骤：6.4.5。
- 发布就绪：`false`。

## 固定结果

- 已固定外部组件：4 / 4。
- 本轮只记录指纹和受控 patch，不下载模型、不安装依赖、不训练、不运行 Holdout、不修改生产服务。

| 组件 | 固定版本 | 来源与提交 | 主要制品摘要 |
| --- | --- | --- | --- |
| MatCurvs / MatDeplot | 0.1.0 | `ee46694a364c` | 源码归档 `421c7821e40f…`；运行时 patch `8856f448f4fe…` |
| PaddleOCR | 3.8.0 / PaddlePaddle 3.2.1 | Python 3.12.4；独立环境 | 依赖锁 `5af6889742eb…`；3 个模型权重 |
| Plottracer | 0.2.0 | `b46ba8fafae2` / `v0.2.0` | 源码树 `dc0424f4851e…`；依赖锁 `a6f1087d0df2…` |
| llama-server | 1.1.1-dev / build 13150 | `0bc838c75ca2` | 二进制 `b50cccd4579c…`；8 个本地共享库 |

## MatCurvs 改动归属

上游提交保持 `ee46694a364c769cc604b2dfaf0858319d91dee0` 不变。当前外部 checkout 有 3 个源码改动和 1 个数据链接，均已分类；生产运行时只取干净上游加一个受控 patch。

| 文件 | 归属 | 受控记录 | 生产运行时 | 验证 |
| --- | --- | --- | --- | --- |
| `src/matdeplot/detectors.py` | 运行时 | `matcurvs_patch/upstream/matdeplot_detector_device.patch` | 包含 | patch 可应用到干净提交；结果与当前文件一致 |
| `training/foreground/engine.py` | 仅训练 | `matcurvs_patch/upstream/trainer_amp_stability.patch` | 排除 | 仅用于训练稳定性或 checkpoint 校验，不被 MatDeplot 推理导入 |
| `training/foreground/train.py` | 仅训练 | `matcurvs_patch/upstream/trainer_metrics_history.patch` | 排除 | 仅用于训练稳定性或 checkpoint 校验，不被 MatDeplot 推理导入 |
| `datasets` | 本地数据挂载 | — | 排除 | 未跟踪符号链接；训练数据不进入运行时组件 |

未分类工作区文件：0。以上受控 patch 只保存在项目仓库，不修改外部 MatCurvs checkout。

## llama-server 构建与制品

| 项目 | 值 |
| --- | --- |
| 源码提交 | `0bc838c75ca2daedab8791077f954a0b8eff0c15` |
| 源码归档 SHA-256 | `52834d6b1ff28c43df5012ec7428dd14a3e18a2e566840bf07d33423d630c5a0` |
| 构建类型 | Release |
| CMake 生成器 | Unix Makefiles |
| 共享库 | ON |
| CUDA | ON |
| CUDA 架构 | 86 |
| GGML_NATIVE / OpenMP / BLAS | ON / ON / OFF |
| 编译器版本 | GCC 11.4.0；NVCC 12.4.131 |
| 二进制品 | `llama-server` · `b50cccd4579c…` |

本地共享库指纹：

| 共享库 | 字节数 | SHA-256 |
| --- | --- | --- |
| `libllama-server-impl.so` | 8344904 | `5fbd01aff227de6010e3a32336469f00251344513202813dce1c0a9b5d9e1ebb` |
| `libllama-common.so.1` | 7402256 | `2db61de6a7e8ae19906b313e4a475aaac0b26bf4c89781e732ff6dc4101753ab` |
| `libmtmd.so.1` | 3081360 | `9e3db8567c09828f4e2e4cc9fa112a96a60a3b5eeca2c470ec95fdeb866c8bf0` |
| `libllama.so.1` | 6125920 | `150174dadff1660d3af5ea6ec1ff445a5871e7c86b33624b0c149c3dda5955d8` |
| `libggml.so.1` | 55384 | `61a6b872ee5d6da0ba824593408f1e5f68381fe11be7fc52761a27b03e0eb6d2` |
| `libggml-base.so.1` | 951976 | `5182bd00ad70a9de1907f9242238c539090f01ead744d45988977e437ec99b6d` |
| `libggml-cpu.so.1` | 1615264 | `bdd84c766d79c0e2c49a52b4316633909858b38ad81bede001ca84a18099fae1` |
| `libggml-cuda.so.1` | 299775176 | `d6456aa3012eca599bd9f524339e11e669749fba4fa5663a449ad3f4457da165` |

## OCR 与 Plottracer 权重指纹

| 制品 | 字节数 | SHA-256 |
| --- | --- | --- |
| `official_models/PP-OCRv5_server_det/inference.pdiparams` | 87932887 | `183146fe9d9910352f68482f623bcbbb9fa7b9e8fa1463b9ad288cef00524d2d` |
| `official_models/PP-OCRv5_server_rec/inference.pdiparams` | 84390117 | `63853f062a5f4089befc16f565a68277618e0da5cb45468b49d11079de0ada77` |
| `official_models/PP-LCNet_x1_0_textline_ori/inference.pdiparams` | 6743918 | `0de2bcf996cf553e2b848dd7b1769dafffc6917b1ccdf55c1d8efe7909fbf743` |
| `rapidocr/models/PP-OCRv6_det_small.onnx` | 9929594 | `090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f` |
| `rapidocr/models/PP-OCRv6_rec_small.onnx` | 21234383 | `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884` |
| `rapidocr/models/ch_ppocr_mobile_v2.0_cls_mobile.onnx` | 585532 | `e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c` |

权重只记录指纹和逻辑位置，不在本阶段复制或再分发。输出中不写入本机绝对路径。

## 复验命令

在目标机器上将占位路径替换为实际组件位置后运行：

```bash
"$PY" scripts/run_stage20_wp6_components.py \
  --matcurvs-repo matcurvs_repo \
  --llama-source /path/to/llama.cpp \
  --llama-binary /path/to/llama.cpp/build/bin/llama-server \
  --paddle-python .venv-paddle/bin/python \
  --plottracer-python .venv-plottracer/bin/python \
  --paddle-cache data/cache/paddlex \
  --plottracer-source /path/to/plottracer-source \
  --overwrite --json
```

脚本只读取组件和生成 WP6.4.4 的报告，不安装依赖、不修改外部源码、不启动服务。

## 尚未完成

- 6.4.5：通过锁文件创建两次独立干净环境，比较环境清单，并从干净 MatCurvs 提交加受控 patch 重建运行输入。
- GPU 显存完整性未在本步复验；未通过前不得把 CUDA profile 标记为已验证。
- 未创建正式 Release Manifest，`wp6_4_complete=false`，`release_ready=false`。
