# Persistent Plottracer Service

> 读者定位：本文件说明常驻 Plottracer 服务的作用、资源限制、降级顺序和性能验收方法。
> 推荐通过 `scripts/local_stack.sh` 统一启动；完整部署步骤见
> [操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

## Purpose

`matcurvs_patch.plottracer_adapter.extract_with_plottracer` previously started
the Plottracer Python environment for every image. That repeats interpreter
startup, package imports and automatic-axis ONNX OCR initialization.

The optional persistent service runs in the isolated Plottracer environment
and listens on:

```text
data/runtime/plottracer.sock
```

The client sends image bytes and the same CLI arguments, except for input and
output paths owned by the service. The service calls
`plottracer.cli.main(argv)` in-process and returns CSV and metadata contents.
The existing subprocess remains the automatic fallback.

## Safety

- local Unix socket only, mode `0600`;
- bounded request and response sizes;
- one process with sequential model use;
- the caller cannot select output paths;
- malformed or failed service calls fall back to the executable;
- extraction and coordinate conventions are unchanged.

## Smart automatic-axis skip

Plottracer automatic axis OCR can only succeed when visible numeric y-axis
ticks exist. Before starting it, semantic OCR counts numeric labels in the left
and bottom margins. With fewer than three left numeric ticks, MatCurvs skips
the known-failing automatic-axis attempt and goes directly to Axis YOLO
normalized extraction. If the semantic probe is unavailable, the previous
automatic-first order is preserved.

## Runtime

`./scripts/local_stack.sh` starts and stops `plottracer`, with:

```text
data/runtime/pids/plottracer.pid
data/logs/plottracer.log
```

The service is pinned to four CPUs by default:

```text
MATERIAL_AGENT_PLOTTRACER_CPUS=0-3
MATERIAL_AGENT_PLOTTRACER_THREADS=4
```

Plottracer's ONNX OCR otherwise sees every container CPU and starts threads
for all of them. On the Raman benchmark the default service took 4.375 seconds
while the four-core service took 1.802 seconds; all three rasterized output
curves had IoU 1.000 against each other.

## Checks

- compare service and subprocess CSV coordinates on known images;
- stop the service and verify subprocess fallback;
- confirm `plottracer` is listed by `scripts/local_stack.sh status`.

若未安装 Plottracer 隔离环境，文本 Agent 和确定性工具仍可使用，但曲线能力会显式降级。
不要把进程存在等同于完整曲线追踪已经就绪，应同时检查 `/ready` 和工具返回的 `status`、`fallback`
与 `caveat`。

## Measured result

On the cropped Raman image with no numeric y-axis ticks:

```text
automatic_axis_plausible = false
mode                     = axis_yolo_normalized
Plottracer tracking       = 4.878 s
OCR calibration           = 0.346 s
total extract_curves      = 14.496 s
```

The same class of image previously spent roughly 19 seconds inside
automatic-axis tracing and another 13 seconds on one-shot OCR initialization.

After pinning the Plottracer service to four CPUs and preloading Axis, legend
and instance weights at MCP startup:

```text
fully isolated cold extraction   11.786 s
  Plottracer tracking             1.767 s
  persistent OCR calibration      0.365 s
```

With the MCP already warm, the first formal `/v1/tools/run` request took
7.259 seconds end-to-end. A different fresh image took 9.129 seconds; its tool
body was 4.141 seconds and included 3.771 seconds of Plottracer tracking.
These figures depend on image complexity, while the removed costs were fixed
startup and model-load overhead.

The CPU worker now also reuses its persistent Agent service for `tool.run`
instead of starting an isolated interpreter for every direct tool invocation.
On an unprocessed image through formal `/v1/tools/run`:

```text
submit-to-artifact total       5.638 s
tool body                      2.974 s
Plottracer tracking            2.738 s
persistent OCR calibration     0.130 s
semantic OCR                   0.015 s
export                         0.064 s
```

With the same trajectory cache already present, the full submit-to-result path
was 0.895 seconds.

After semantic OCR also moved onto the persistent OCR socket, a cold trajectory
request through formal `/v1/tools/run` measured:

```text
submit-to-artifact total       4.164 s
tool body                      3.246 s
Plottracer tracking            1.842 s
```

## Worker and artifact cleanup

Direct tool jobs now compact curves before writing `result_json`; complete point
arrays remain in CSV/JSON artifacts. Artifact registration reuses the worker's
content digest instead of hashing the same file three times.

```text
job result JSON              82.7 KB -> 21.5 KB
same-trajectory cached task  0.895 s -> 0.348 s
```

The compact curve record still contains label, confidence, coordinate space,
statistics and artifact paths. Full coordinates remain unchanged in the
downloadable artifacts.
