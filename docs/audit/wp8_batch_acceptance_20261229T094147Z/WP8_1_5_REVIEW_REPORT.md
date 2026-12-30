# WP8.1.5 Review / Revision 查询与不可变修订

- Review 列表、详情与 Revision 列表均为只读接口，缺失审核数据库不会创建 sidecar。
- 修订必须写入独立 corrected JSON 并登记 Artifact；父产物 SHA-256 前后保持不变。
- 重复提交相同修正返回同一 revision，不重复追加训练清单。
- Review 未完成时保持 pending，质量契约禁止将其解释为已验证结论。
- Review/Revision 与权限回归：True。

## 边界

本次仅使用临时数据库和临时项目根；生产 Review/Revision 未修改。
