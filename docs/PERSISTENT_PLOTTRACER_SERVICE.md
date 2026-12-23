# 常驻 Plottracer 曲线追踪服务

本页说明 Plottracer 常驻服务如何减少重复启动和模型加载、如何限制资源，以及服务故障时
的降级方式。部署步骤见 [操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)，MatCurvs 模块
说明见 [MatCurvs 生产适配层](../matcurvs_patch/README.md)。

## 1. 解决什么问题

单次子进程调用 Plottracer 时，每个图像都要重新启动隔离 Python 环境、导入依赖并初始化
模型。图谱数量较多时，固定启动时间会明显超过实际追踪时间。常驻服务在隔离环境中加载一次
运行环境，通过本机 Unix socket 顺序处理请求。

## 2. 服务边界

```text
进程脚本：scripts/plottracer_service.py
Socket： data/runtime/plottracer.sock
PID：    data/runtime/pids/plottracer.pid
日志：   data/logs/plottracer.log
```

- 只监听本机 Unix socket，权限为 `0600`。
- 一个服务进程顺序使用模型，避免多个请求同时占满显存。
- 请求包含图像字节与等价 CLI 参数，但输入/输出路径由服务管理，调用方不能指定任意路径。
- 请求、响应和单次执行时间均有界。服务只返回 CSV 与 metadata 内容。
- 默认限制为四个 CPU 和四个线程：

```bash
export MATERIAL_AGENT_PLOTTRACER_CPUS=0-3
export MATERIAL_AGENT_PLOTTRACER_THREADS=4
```

限制 CPU 可避免 ONNX Runtime 按宿主机全部核心创建线程，造成调度抖动。

## 3. 自动轴探测跳过

Plottracer 的自动轴 OCR 只有在图像中存在足够的 y 轴数字刻度时才可能成功。调用前先统计
左侧和底部边缘的数字标签；当左侧可用数字刻度不足时，已知会失败的自动轴尝试会被跳过，
直接进入 Axis YOLO 的归一化模式。

如果语义探测本身不可用，系统保持原来的执行顺序，不凭猜测修改路径。跳过自动轴只节省一次
无意义的尝试，不会把归一化坐标伪装成真实物理坐标。

## 4. 降级顺序

```text
常驻 Plottracer 服务
  -> socket 不存在、超时或执行失败时，回退原 Plottracer 隔离 CLI 子进程
  -> 仍未成功时，MatCurvs 适配层进入 lite_engine、adaptive graph 或传统视觉路径
  -> 仍无可靠曲线时返回结构化 error，并保留失败阶段与原因
```

任何回退都应在结果中保留实际 `source`、`fallback`、`degradation_reasons`、曲线坐标空间和
人工复核提示。缺少官方 checkpoint 或 GPU 能力时，不能宣称结果复现官方模型精度。

## 5. 启停与验收

```bash
./scripts/local_stack.sh start
./scripts/local_stack.sh status
./scripts/local_stack.sh check-http
./scripts/local_stack.sh stop
```

验收包含三项：

1. 常驻服务与子进程对同一张图返回一致的曲线坐标和 metadata。
2. 停止服务后，请求能回退到子进程或其他已登记路径，并在结果中显示降级。
3. `/ready` 和工具结果反映真实能力，而不是只检查 PID 文件。

服务运行依赖隔离环境中的 Plottracer 与相关 OCR 组件。未安装这些组件时，MCP 服务可以
启动，但曲线能力应显示为降级或不可用，不能返回伪造的成功状态。
