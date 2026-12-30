# WP8.1.6 Research Workbench 前后端集成

- Studio 保留原有八个业务入口，并新增研究工作台入口。
- 工作台通过 `GET /v1/jobs/{job_id}/workbench` 聚合 Job、Result、Event、Artifact、Trace 和 Review。
- Job 已完成但证据不完整时显示“部分可用”；降级、复核、不可用状态不会伪装成成功。
- 前端只允许安全的下载路径并对文本进行转义；慢诊断请求不阻塞 Job 详情。
- 前端、契约和只读回归：True。

## 边界

未启动浏览器与真实服务；当前验收属于前端单元/契约与只读存储验证。
