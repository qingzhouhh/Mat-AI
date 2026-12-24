# 常驻 PaddleOCR 服务

这个服务负责识别图上的文字和坐标轴刻度。通常由 `scripts/local_stack.sh` 自动启动和停止，每次分析时不需要手动拉起。完整环境准备见 [部署指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

## 1. 为什么需要它

每次分析图谱都重新启动 PaddleOCR 环境、重新加载模型，会比 OCR 本身慢很多。常驻服务只加载一次模型，之后通过本机 Unix socket 接收文字识别和坐标轴标定请求。

## 2. 文件位置

```text
进程脚本：scripts/ocr_calibration_service.py
Socket： data/runtime/ocr-paddle.sock
PID：    data/runtime/pids/ocr-paddle.pid
日志：   data/logs/ocr-paddle.log
```

服务默认在 CPU 上运行，提供三种请求：

- `ping`：检查服务是否就绪，并返回当前 PID；
- `ocr`：返回文字、置信度和文本框，用于轴标题、图例和材料标签；
- `calibrate_axis`：根据图像和检测到的坐标轴，识别刻度并完成横轴标定。

每条连接发送一条 JSON 请求，返回一条 JSON 响应。请求大小有限制，避免大图占用过多内存；响应只返回 OCR 或标定需要的字段。

## 3. 安全限制

- 只监听本机 Unix socket，不开放网络端口。
- socket 权限为 `0600`，只有运行用户能访问。
- 不接受用户指定的输出路径，也不会写论文或任意文件。
- 响应只包含 OCR、标定结果和来源，不会把密钥写进日志或响应。
- 重启时清理旧 socket，避免连接到已经失效的文件。

## 4. 调用和失败处理

调用方优先使用常驻 socket。失败时按下面的顺序回退：

```text
常驻 PaddleOCR 服务
  -> socket 不存在、超时或返回错误时，调用原有隔离 OCR 脚本
  -> 仍不可用时，保留已有坐标轴检测结果并进入 RapidOCR 或规则标定回退
  -> 标定仍失败时，结果保留 pixel / normalized 坐标空间和降级原因
```

PaddleOCR 已经得到可靠的横轴映射时，不再额外跑一次 RapidOCR。只有主 OCR 失败、不可用或结果不可靠时才使用 RapidOCR。服务文件存在，不代表 OCR 结果一定正确。

## 5. 启动、停止和检查

```bash
./scripts/local_stack.sh start
./scripts/local_stack.sh status
./scripts/local_stack.sh stop

curl -fsS http://127.0.0.1:8090/ready
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
```

`status` 应显示 `ocr-paddle` 正在监听对应 socket。如果能看到 PID，但 `/ready` 或工具结果提示 OCR 不可用，查看 `data/logs/ocr-paddle.log`。只有 PID 文件不能说明服务正常。

## 6. 常见问题

| 现象 | 可能原因 | 处理 |
| --- | --- | --- |
| 服务不存在，但图片任务仍完成 | 已回退隔离脚本或 RapidOCR | 检查 `source`、`fallback` 和 `xs: null` 等标定字段 |
| 标定质量低 | 刻度被遮挡、分辨率不足或非标准轴 | 提高图像清晰度或提供原始谱表，不把像素坐标改成真实值 |
| socket 连接失败 | 服务未启动或重启中 | 运行 `local_stack.sh status` 并查看日志 |
| 每次请求都很慢 | 服务可能已经退出，每次都在重新启动 | 检查 `ocr-paddle` 状态和 PID，必要时重启服务栈 |

检查时重点看三件事：服务已就绪；同一张图的标定结果和原流程一致；主动停止服务后，工具仍能按顺序回退并返回正确状态。
