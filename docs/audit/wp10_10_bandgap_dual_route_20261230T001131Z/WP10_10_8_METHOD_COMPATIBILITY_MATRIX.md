# WP10.10.8 计算方法与标签隔离矩阵

| 数据域 | 方法/泛函 | 方法字段 | 计算/实验属性 | 单位 | 许可 | 处理 |
| --- | --- | --- | --- | --- | --- | --- |
| BandGap legacy labels | 未记录 | `not_recorded` | unknown | eV | `review_required` | 人工补证据前不可与结构库直接绑定 |
| Materials Project Summary | 未在本地摘要记录 | `not_recorded_in_local_summary` | computational | eV | `review_required` | 只能作为结构候选参考，不可自动并入标签 |
| JARVIS JDFT-3D | OptB88vdW | `OptB88vdW` | computational | eV | 条件允许，非训练授权 | 独立数据域，禁止直接合并 |

方法、泛函、赝势/基组、SOC、弛豫条件和带隙定义必须同时匹配才可进入同一个训练标签域。当前这些字段不足以支持跨来源数值合并，因此所有跨域 `direct_label_join_allowed` 均为 false。
