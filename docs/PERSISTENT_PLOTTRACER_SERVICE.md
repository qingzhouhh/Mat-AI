# 常驻 Plottracer 曲线追踪服务

这个服务负责把图谱里的曲线提取出来。它只启动一次运行环境，之后通过本机 Unix socket 顺序处理请求。部署步骤见 [部署指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)，相关代码见 [MatCurvs 适配模块](../matcurvs_patch/README.md)。

## 1. 为什么需要它

如果每张图都单独启动 Plottracer，就要反复启动 Python、导入依赖并加载模型。图谱较多时，启动时间可能比追踪本身还长。常驻服务只启动一次，之后按顺序处理请求。

## 2. 文件位置和限制

```text
进程脚本：scripts/plottracer_service.py
Socket： data/runtime/plottracer.sock
PID：    data/runtime/pids/plottracer.pid
日志：   data/logs/plottracer.log
```

- 只监听本机 Unix socket，权限为 `0600`。
- 一个服务进程按顺序使用模型，避免多个请求同时占满显存。
- 请求里带图像和对应 CLI 参数，输入、输出路径由服务管理，调用方不能指定任意路径。
- 请求、响应和运行时间都有上限。服务只返回 CSV 和 metadata。
- 默认限制为四个 CPU 和四个线程：

```bash
export MATERIAL_AGENT_PLOTTRACER_CPUS=0-3
export MATERIAL_AGENT_PLOTTRACER_THREADS=4
```

限制 CPU 可以避免 ONNX Runtime 占满宿主机核心，减少卡顿。

## 3. 什么时候跳过自动轴识别

Plottracer 的自动轴识别需要图上存在足够的 y 轴数字刻度才能成功。调用前会先检查左侧和底部边缘的数字标签；如果 y 轴数字不足，就跳过必然失败的自动轴步骤，直接进入 Axis YOLO 的归一化模式。

如果这一步本身不可用，系统仍按原顺序执行，不会猜测。跳过自动轴只是省掉一次无效尝试，不会把归一化坐标冒充成真实物理坐标。

## 4. 失败后的回退顺序

```text
常驻 Plottracer 服务
  -> socket 不存在、超时或执行失败时，回退原 Plottracer 隔离 CLI 子进程
  -> 仍未成功时，MatCurvs 适配层进入 lite_engine、adaptive graph 或传统视觉路径
  -> 仍无可靠曲线时返回结构化 error，并保留失败阶段与原因
```

无论走哪条回退路径，结果都会记录实际的 `source`、`fallback`、`degradation_reasons`、坐标空间和是否需要人工复核。缺少官方 checkpoint 或 GPU 时，不能声称结果复现了官方模型精度。

## 5. 启动、停止和检查

```bash
./scripts/local_stack.sh start
./scripts/local_stack.sh status
./scripts/local_stack.sh check-http
./scripts/local_stack.sh stop
```

检查时看三件事：

1. 常驻服务和子进程处理同一张图时，曲线坐标和 metadata 一致。
2. 停止服务后，请求能回退到子进程或其他备用路径，结果里有降级说明。
3. `/ready` 和工具结果反映真实状态，不能只看 PID 文件。

服务依赖隔离环境中的 Plottracer 和相关 OCR 组件。没装这些组件时，MCP 服务仍可启动，但曲线能力会显示为降级或不可用，不会假装成功。
