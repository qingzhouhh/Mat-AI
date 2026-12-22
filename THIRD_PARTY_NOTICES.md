# Third-Party Notices

本文件说明当前仓库的第三方软件、模型和数据的边界。项目自身代码采用根目录 `LICENSE` 中的 Apache License 2.0；第三方资产仍遵循各自许可证。

## 软件组件

- **MatCurvs**：官方仓库及其衍生补丁参考项目位于独立目录 `matcurvs_repo/` 或 `matcurvs_patch/`。上游 MatCurvs 许可证为 MIT License，Copyright (c) 2026 The MatCurvs Authors。再分发时请保留其许可证和版权声明。
- **Python 依赖**：运行时依赖列在 `deploy/requirements-agent.txt` 和 `deploy/requirements-api.txt`，包括 FastAPI、Uvicorn、Pydantic、NumPy、OpenCV、SciPy、scikit-learn、Matplotlib、PyMuPDF、PyYAML、Pint、pymatgen、ASE、PyTorch、Transformers、segmentation-models-pytorch、scikit-image、Pandas、openpyxl、MCP、httpx/httpx2 等。各包的许可证以对应上游发布包为准。
- **PaddleOCR / RapidOCR / Plottracer**：作为可选运行组件使用，其模型、二进制和许可证不属于本仓库；部署时请核对上游版本和分发条款。

## 模型与数据

- 本仓库不包含 Qwen、Qwen-VL、PaddleOCR、Axis/Legend/MatCurvs checkpoint 等模型权重。公开或部署时应从官方来源获取，并遵守对应模型许可证。
- `data/`、`training_runs/`、`eval/`、`dist/`、`blobs/` 中的训练数据、COD 派生资产、评测产物和缓存不进入公开仓库。
- 本地 COD 资产审计见 `docs/COD_RAW_ASSET_AUDIT_20261220.md`。在补齐上游许可证、版本和引用信息前，不应再分发这些数据或把它们作为已审核生产物相库。

## 引用与免责声明

论文、数据库、模型和第三方数据应保留原始来源、版本和引用。项目不承诺任何第三方资产可用于商业再分发；如需发布 Release、Docker 镜像或对外服务，请在发布前单独完成许可证核验。
