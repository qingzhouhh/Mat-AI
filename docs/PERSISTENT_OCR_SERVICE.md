# 常驻 PaddleOCR 坐标标定服务

本页说明常驻 OCR 服务解决的问题、运行边界、启动方式和降级顺序。通常由
`scripts/local_stack.sh` 自动管理，用户不需要在每次任务中单独启动。完整环境准备见
[操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

## 1. 解决什么问题

如果每次解析图谱都重新启动 PaddleOCR 隔离环境并加载权重，固定启动开销会远大于一次 OCR
推理，尤其在曲线追踪已经很快的简单图谱上更明显。常驻服务只加载一次模型，随后通过本机
Unix socket 接收 OCR 和坐标轴标定请求。

## 2. 服务组成

```text
进程脚本：scripts/ocr_calibration_service.py
Socket： data/runtime/ocr-paddle.sock
PID：    data/runtime/pids/ocr-paddle.pid
日志：   data/logs/ocr-paddle.log
```

服务默认在 CPU 上运行，使用 PaddleOCR 模型。它支持：

- `ping`：检查服务是否就绪和当前 PID；
- `ocr`：返回文本、分数和文本框，用于轴标题、图例与材料标签；
- `calibrate_axis`：接收图像和检测到的轴几何，执行坐标轴刻度识别与标定。

协议为“每个连接一条 JSON 请求，返回一条 JSON 响应”。请求大小有上限，避免异常输入或
大图占用无限内存；响应只包含 OCR 或坐标标定所需字段。

## 3. 安全边界

- 只监听本机文件系统上的 Unix socket，不开放网络端口。
- socket 权限设置为 `0600`，仅运行用户可访问。
- 服务不接收用户指定的输出路径，不负责写入论文或任意文件。
- 响应只包含 OCR/标定结果和来源，不把凭据写入日志或 socket 响应。
- 服务重启时清理旧 socket，避免客户端连接到失效描述符。

## 4. 调用与降级顺序

`PaddleOCRCalibrationBridge` 和其他语义 OCR 调用者优先访问常驻 socket。完整顺序为：

```text
常驻 PaddleOCR 服务
  -> socket 不存在、超时或返回错误时，调用原有隔离 OCR 脚本
  -> 仍不可用时，保留已有坐标轴检测结果并进入 RapidOCR 或规则标定回退
  -> 标定仍失败时，结果保留 pixel / normalized 坐标空间和降级原因
```

PaddleOCR 返回可靠 x 轴映射时，不再无条件启动 RapidOCR 做第二次候选；RapidOCR 只在主
OCR 失败、不可用或结果不可靠时参与。不能因为服务文件存在就假定 OCR 结果一定正确。

## 5. 启停与检查

```bash
./scripts/local_stack.sh start
./scripts/local_stack.sh status
./scripts/local_stack.sh stop

curl -fsS http://127.0.0.1:8090/ready
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
```

`status` 应显示 `ocr-paddle` 正在监听对应 socket。如果只有进程 PID 而 `/ready` 或实际
工具返回 OCR 不可用时，检查 `data/logs/ocr-paddle.log`；PID 文件本身不足以证明服务可用。

## 6. 异常判定依据

| 现象 | 可能原因 | 处理 |
| --- | --- | --- |
| 服务不存在，但图片任务仍完成 | 已回退隔离脚本或 RapidOCR | 检查 `source`、`fallback` 和 `xs: null` 等标定字段 |
| 标定质量低 | 刻度被遮挡、分辨率不足或非标准轴 | 提高图像清晰度或提供原始谱表，不把像素坐标改成真实值 |
| socket 连接失败 | 服务未启动或重启中 | 运行 `local_stack.sh status` 并查看日志 |
| 每次请求都很慢 | 服务已退出，实际在重复冷启动 | 检查 `ocr-paddle` 状态和 PID，必要时重启服务栈 |

验收重点是同时确认服务就绪、同一张图的校准结果与旧链路一致，以及主动停止服务后仍能按
既定顺序降级并返回正确状态。
