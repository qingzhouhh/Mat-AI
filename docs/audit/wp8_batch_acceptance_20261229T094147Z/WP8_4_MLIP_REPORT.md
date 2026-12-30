# WP8.4 MLIP 资产核验与阻塞说明

- 本地权重存在：True，大小 79472952 字节，SHA-256 `2f2be696351ac9e94fbe01cdfb6f017679acdbd2db7645209ef55fec9826b012`。
- 权重是有效 ZIP 模型归档，但文件/归档可读不等于能够加载或推理。
- MACE-Torch 模块可用：False；Manifest 已登记：False。
- 上游仓库、固定 revision 和许可证证据不完整，当前未获安装依赖、注册资产或启用模型授权。
- 因此状态固定为 `blocked / requires_external_authorization`，没有执行 Energy、Forces、Stress 或有限差分验证。

## 边界

不得将本地权重存在或 SHA-256 一致解释为 MLIP 运行和科学验证通过。
