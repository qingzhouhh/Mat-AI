"""MatCurvs 轻量提取引擎（不依赖官方权重，纯 CPU/OpenCV）。

为什么存在：MatCurvs 官方仓库是 code-only release，四个 checkpoint
（YOLO x3 + Mask2Former）全部标注 "not included"，公开渠道拿不到权重。
本引擎用确定性 CV 复现其推理管线的核心四步，用于：
  - 离线演示：无 GPU、无权重、无网络也能从论文图表提取曲线坐标
  - 工程对比：与 matcurvs_tool.py 的真实/降级链形成三级策略

管线（对齐 MatDeplot 的 paper config）：
  1. 边缘裁切     —— 去掉白边/标题，定位绘图区
  2. LAB-XY KMeans —— 按颜色+位置分离曲线（论文用 LAB-XY，不用 RGB）
  3. 连通域过滤   —— 丢掉图例短线、刻度线、文字（按面积/跨度阈值）
  4. 逐列骨架     —— 每个 cluster 每列取前景像素中位 y，形成折线
  5. 轴标定       —— OCR 不可用时返回像素坐标 + 归一化坐标，明确标注 synthetic

输出与 MatCurvs extraction.json 兼容：{"curves":[{...}], "metadata":{...}}
所有函数无副作用、可单测；失败时抛异常由上层工具链降级。

用法：
    python matcurvs_patch/lite_engine.py data/datasets/matcurvs/test/xxx.jpg
"""
# ##20261210 qing.zhou [OFFICIAL-DIFF] [FALLBACK]
# 官方无权重时不可运行；Lite 是项目替代路径，不能用于官方准确率声明。
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# ##20261217 qing.zhou [PROJECT-ONLY] [EVAL]
# 普通细线谱的列内采样分位：0.40 对应“上边界往下 40%”。该值只影响
# 线宽 2~5 px 的抗锯齿中心估计，面积填充谱仍直接取真实边缘；独立出来
# 便于用 hold90 做严格 IoU 回归，避免把调参常量埋在循环里。
LINE_CENTER_QUANTILE = 0.40

# ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
# 普通噪声谱的单个列连续段常因高频抖动达到 20~40 px，旧逻辑只看“列很厚”
# 就判成面积填充谱并取上边界，导致中心线整体上移。真实填充谱除了列厚，
# 还必须满足填充端落在共同基线上（端点的 IQR 稳定）；XRD 尖峰也会形成高
# 竖线，但其端点同样稳定在基线，因此这条结构证据不会误伤尖峰。
FILLED_TRACE_MIN_FRACTION = 0.04
FILLED_TRACE_MIN_PX = 16.0
FILLED_TRACE_MAX_ENDPOINT_SPREAD_FRACTION = 0.08
FILLED_TRACE_MAX_ENDPOINT_SPREAD_PX = 12.0

# ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
# JPEG 抗锯齿色边会形成只占极小像素比例的伪色相峰。真实多色谱线即使较细，
# 单条在整图有效彩色像素中的面积占比通常也高于 2%；低于该占比的色相峰
# 不进入颜色组，可避免后续把压缩噪声误判为曲线。
HUE_PEAK_MIN_SUPPORT_RATIO = 0.02
# ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
# 极细的压缩彩边在平滑后的色相直方图中也能形成几十像素的小峰。
# 对常规图表尺寸，少于约 100 个有效彩色像素的色相峰不足以构成
# 完整数据曲线；绝对下限与比例阈值同时生效，避免把 JPEG 色边当成
# 独立曲线，也避免大图上极小的真实曲线被比例阈值误删。
HUE_PEAK_MIN_ABS_SUPPORT = 96.0
# 彩色像素中位色度过低时，通常是无彩色曲线/文字的 JPEG 伪彩边。阈值只
# 剔除明显低色度组，保留真实但饱和度稍低的彩色曲线。
MIN_COLOR_CHROMA_PRUNE = 25.0
# 同色堆叠轨迹在峰区可能共享一条跨越多个纵向层的长竖段。只有“紧凑的”
# 已选段才整段排除给后续轨迹避让；达到该图高比例的竖段只排除中心窄带，
# 否则会把另一层的真实峰尖一并扣掉。
SHARED_STACKED_RUN_SPAN_RATIO = 0.18


# ---------- 1. 绘图区检测 ----------
def _detect_plot_area_axis(img: np.ndarray) -> tuple[int, int, int, int]:
    """定位主绘图区。

    ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    旧实现按“整行墨迹总量”找最密连续段，会把 XRD 的曲线基线误当绘图区，
    从而裁掉上方的衍射峰。现在优先寻找真正的长直图框线：一条图框线在行/
    列方向具有很长的**连续**前景像素，而带噪声的曲线基线通常不满足。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    binary = gray < 150

    def longest_run(values: np.ndarray) -> int:
        if not len(values):
            return 0
        padded = np.r_[False, values.astype(bool), False]
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        if not len(edges):
            return 0
        return int(np.max(edges[1::2] - edges[::2]))

    def groups(indices: np.ndarray, gap: int = 2) -> list[tuple[int, int]]:
        if not len(indices):
            return []
        output: list[list[int]] = [[int(indices[0])]]
        for value in indices[1:]:
            if int(value) <= output[-1][-1] + gap:
                output[-1].append(int(value))
            else:
                output.append([int(value)])
        return [(group[0], group[-1]) for group in output]

    row_runs = np.asarray(
        [longest_run(binary[row]) for row in range(h)],
        dtype=int,
    )
    col_runs = np.asarray(
        [longest_run(binary[:, col]) for col in range(w)],
        dtype=int,
    )
    row_groups = groups(np.where(row_runs >= w * 0.45)[0])
    col_groups = groups(np.where(col_runs >= h * 0.45)[0])
    if len(row_groups) >= 2 and len(col_groups) >= 2:
        top = row_groups[0][0]
        bottom = row_groups[-1][1]
        left = col_groups[0][0]
        right = col_groups[-1][1]
        if (
            right - left >= w * 0.35
            and bottom - top >= h * 0.30
        ):
            # 留 2px 余量，避免把抗锯齿边框像素切掉。
            return (
                max(0, left - 2),
                max(0, top - 2),
                min(w, right + 3),
                min(h, bottom + 3),
            )

    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 扫描/导出图中的图框有时会轻微倾斜、带 JPEG 断点，且图外还留有较宽
    # 白边。旧逻辑只检查单行/单列的严格连续段，上下框只要各抖动几像素
    # 就会同时漏检，最终返回整张图，导致图框本身被骨架追踪成“曲线”。
    # 这里在严格检测失败后，用 7 px 邻域带寻找接近全宽的横线和接近全高
    # 的竖线，并要求至少两条横线与两条竖线构成主矩形。它只做补漏，不
    # 覆盖已经成功的严格框检测；也不读取图型、文件名或固定坐标。
    tolerant = (gray < 180).astype(np.uint8)
    band_radius = max(3, int(round(min(h, w) * 0.009)))
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 扫描件图框除了轻微倾斜，还会被 JPEG 断点、图例白块或曲线遮住
    # 3~8 px。只在“线条方向”做很短的闭运算补小缺口，再用窄邻域带吸收
    # 倾斜；同时要求原始像素在整条候选线上的覆盖率 >=72%，避免把稀疏
    # 虚线数据曲线误当图框。两个方向都需重组成矩形才采用。
    bridge_size = max(
        3,
        min(9, int(round(min(h, w) * 0.010)) | 1),
    )
    horizontal_bridged = cv2.morphologyEx(
        tolerant,
        cv2.MORPH_CLOSE,
        np.ones((1, bridge_size), dtype=np.uint8),
    )
    vertical_bridged = cv2.morphologyEx(
        tolerant,
        cv2.MORPH_CLOSE,
        np.ones((bridge_size, 1), dtype=np.uint8),
    )
    horizontal_band = cv2.dilate(
        horizontal_bridged,
        np.ones((band_radius * 2 + 1, 1), dtype=np.uint8),
    )
    vertical_band = cv2.dilate(
        vertical_bridged,
        np.ones((1, band_radius * 2 + 1), dtype=np.uint8),
    )
    raw_horizontal_band = cv2.dilate(
        tolerant,
        np.ones((band_radius * 2 + 1, 1), dtype=np.uint8),
    )
    raw_vertical_band = cv2.dilate(
        tolerant,
        np.ones((1, band_radius * 2 + 1), dtype=np.uint8),
    )
    tolerant_rows = [
        row for row in range(h)
        if (
            float(raw_horizontal_band[row].mean()) >= 0.72
            and longest_run(horizontal_band[row] > 0) >= max(
                30,
                int(w * 0.58),
            )
        )
    ]
    tolerant_cols = [
        col for col in range(w)
        if (
            float(raw_vertical_band[:, col].mean()) >= 0.72
            and longest_run(vertical_band[:, col] > 0) >= max(
                24,
                int(h * 0.58),
            )
        )
    ]
    tolerant_row_groups = groups(np.asarray(tolerant_rows, dtype=int), gap=3)
    tolerant_col_groups = groups(np.asarray(tolerant_cols, dtype=int), gap=3)
    if len(tolerant_row_groups) >= 2 and len(tolerant_col_groups) >= 2:
        top = int(round(float(np.median(tolerant_row_groups[0]))))
        bottom = int(round(float(np.median(tolerant_row_groups[-1]))))
        left = int(round(float(np.median(tolerant_col_groups[0]))))
        right = int(round(float(np.median(tolerant_col_groups[-1]))))
        if right - left >= w * 0.35 and bottom - top >= h * 0.30:
            return (
                max(0, left - 2),
                max(0, top - 2),
                min(w, right + 3),
                min(h, bottom + 3),
            )

    def valid_area(box: tuple[int, int, int, int]) -> bool:
        """只接受足够大的主绘图区，拒绝坐标轴/基线的一小段投影。"""
        left, top, right, bottom = box
        return (
            float(right - left) >= w * 0.35
            and float(bottom - top) >= h * 0.30
        )

    # 无完整图框时回退到旧投影法（例如只有左/下坐标轴的开放图表）。
    ink = gray < 245
    row_counts = ink.sum(axis=1)
    col_counts = ink.sum(axis=0)
    rthr = max(3, int(w * 0.02))
    cthr = max(3, int(h * 0.02))
    rows = np.where(row_counts >= rthr)[0]
    cols = np.where(col_counts >= cthr)[0]
    if len(rows) < 10 or len(cols) < 10:
        return (0, 0, w, h)


    def densest_run(idx: np.ndarray, counts: np.ndarray) -> tuple[int, int]:
        runs, start, prev = [], idx[0], idx[0]
        for value in idx[1:]:
            if value > prev + 2:
                runs.append((start, prev))
                start = value
            prev = value
        runs.append((start, prev))
        runs = [run for run in runs if run[1] - run[0] >= 8] or runs
        return max(runs, key=lambda run: int(counts[run[0]:run[1] + 1].sum()))

    y0, y1 = densest_run(rows, row_counts)
    x0, x1 = densest_run(cols, col_counts)
    projected = (
        max(0, x0 - 2),
        max(0, y0 - 2),
        min(w, x1 + 3),
        min(h, y1 + 3),
    )
    # 轴线检测只使用较长且连续的深色线段，不允许零散文字把两段线连起来。
    axis_binary = gray < 170

    def longest_bounds(values: np.ndarray) -> tuple[int, int, int]:
        """返回一行/一列中最长连续前景段的起止位置和长度。"""
        padded = np.r_[False, values.astype(bool), False]
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        if len(edges) < 2:
            return (0, -1, 0)
        pairs = edges.reshape(-1, 2)
        lengths = pairs[:, 1] - pairs[:, 0]
        best = int(np.argmax(lengths))
        start, end = int(pairs[best, 0]), int(pairs[best, 1] - 1)
        return (start, end, end - start + 1)

    horizontal: list[tuple[int, int, int, int]] = []
    for y in range(h):
        start, end, length = longest_bounds(axis_binary[y])
        if length >= max(30, int(w * 0.28)):
            horizontal.append((y, start, end, length))
    vertical: list[tuple[int, int, int, int]] = []
    for x in range(w):
        start, end, length = longest_bounds(axis_binary[:, x])
        if length >= max(24, int(h * 0.22)):
            vertical.append((x, start, end, length))

    # 同一条抗锯齿轴线可能占相邻几行/列；按长度保留若干候选即可，既覆盖
    # 开放坐标轴，也避免在全图上做 O(H*V) 的无意义枚举。
    horizontal.sort(key=lambda item: item[3], reverse=True)
    vertical.sort(key=lambda item: item[3], reverse=True)
    best_box: tuple[int, int, int, int] | None = None
    best_area = 0.0
    for hy, ha, hb, _ in horizontal[:24]:
        for vx, va, vb, _ in vertical[:24]:
            # 纵轴应靠近横轴端点，横轴应靠近纵轴端点，形成 L/U 形坐标框。
            near_horizontal_end = (
                ha - max(12, int(w * 0.02))
                <= vx
                <= hb + max(12, int(w * 0.02))
            )
            if not near_horizontal_end:
                continue
            near_vertical_end = (
                va - max(12, int(h * 0.025)) <= hy <= vb + max(12, int(h * 0.025))
            )
            if not near_vertical_end:
                continue
            left = min(vx, ha)
            right = max(vx, hb)
            top = min(va, hy)
            bottom = max(vb, hy)
            box = (
                max(0, left - 2),
                max(0, top - 2),
                min(w, right + 3),
                min(h, bottom + 3),
            )
            if not valid_area(box):
                continue
            area = float((box[2] - box[0]) * (box[3] - box[1]))
            if area > best_area:
                best_area = area
                best_box = box
    # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # 开放坐标轴图没有完整外框，投影最密段经常落在曲线/峰形内部，而不是
    # 真正的坐标轴范围。旧逻辑只要投影框“看起来够大”就直接返回，会把峰顶
    # 或基线外侧裁掉。这里同时比较轴线交点框：若轴线框显著扩大且仍覆盖
    # 投影主体，说明前者才是完整绘图区；其余情况保留原投影逻辑，避免改变
    # 已经正确的常规图。
    def box_iou(first: tuple[int, int, int, int],
                second: tuple[int, int, int, int]) -> float:
        """计算两个像素框的交并比，用于判断轴线框是否覆盖投影主体。"""
        ix0 = max(first[0], second[0])
        iy0 = max(first[1], second[1])
        ix1 = min(first[2], second[2])
        iy1 = min(first[3], second[3])
        intersection = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        first_area = max(1, (first[2] - first[0]) * (first[3] - first[1]))
        second_area = max(1, (second[2] - second[0]) * (second[3] - second[1]))
        return float(intersection) / max(1.0, first_area + second_area - intersection)

    if best_box is not None:
        if not valid_area(projected):
            return best_box
        projected_area = max(
            1.0,
            float(projected[2] - projected[0])
            * float(projected[3] - projected[1]),
        )
        axis_area = max(
            1.0,
            float(best_box[2] - best_box[0])
            * float(best_box[3] - best_box[1]),
        )
        if axis_area > projected_area * 1.15 and box_iou(best_box, projected) >= 0.35:
            return best_box
    if valid_area(projected):
        return projected
    return best_box or (0, 0, w, h)


def _expand_plot_box_to_data_components(
    img: np.ndarray,
    box: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """把坐标轴框扩展到同一图中被裁掉的多面板数据曲线。

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    开放坐标轴图、上下双面板图或曲线超出纵轴线端点的图中，仅凭轴线交点
    往往只能覆盖其中一个面板。这里不依赖图型或固定坐标，而是在去掉长直
    竖直轴线/导引线后，寻找横向跨度大且具有真实纵向起伏的数据连通域；
    若这些连通域与当前绘图区水平对齐，就把绘图区扩展到其边界。规则明确
    排除了标题文字、图例小块和纯横线，因此不会把普通标注当成曲线。
    """
    if img is None or getattr(img, "ndim", 0) < 2:
        return box
    height, width = img.shape[:2]
    if height < 40 or width < 40:
        return box
    x0, y0, x1, y1 = (int(round(float(value))) for value in box)
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        return (0, 0, width, height)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    chroma = (
        img.max(axis=2).astype(np.int16)
        - img.min(axis=2).astype(np.int16)
    )
    foreground = (
        (gray < 205)
        | ((chroma > 24) & (gray < 238))
    ).astype(np.uint8)
    # 只用于“数据范围估计”的副本：去掉长直竖线，避免纵轴/参考导引线把
    # 上下两个面板或图外刻度文字串成一个巨大连通域。实际提取仍使用原图。
    for column in range(width):
        ys = np.flatnonzero(foreground[:, column])
        if len(ys) < max(8, int(round(height * 0.45))):
            continue
        cuts = np.where(np.diff(ys) > 1)[0] + 1
        for run in np.split(ys, cuts):
            if len(run) >= max(10, int(round(height * 0.55))):
                foreground[run, column] = 0
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        foreground,
        connectivity=8,
    )
    expanded_left, expanded_top = x0, y0
    expanded_right, expanded_bottom = x1, y1
    minimum_area = max(120, int(round(height * width * 0.001)))
    minimum_vertical_extension = max(10, int(round(height * 0.04)))
    minimum_horizontal_extension = max(10, int(round(width * 0.03)))
    for index in range(1, component_count):
        cx = int(stats[index, cv2.CC_STAT_LEFT])
        cy = int(stats[index, cv2.CC_STAT_TOP])
        cw = int(stats[index, cv2.CC_STAT_WIDTH])
        ch = int(stats[index, cv2.CC_STAT_HEIGHT])
        area = int(stats[index, cv2.CC_STAT_AREA])
        if (
            area < minimum_area
            or cw < width * 0.35
            or ch < height * 0.06
            or cw < ch * 0.60
        ):
            continue
        # 几乎覆盖整图的宽高连通域通常是“图框 + 曲线 + 刻度”粘连体，
        # 它不能证明存在轴线框外的独立面板；直接排除，避免把外侧刻度
        # 文字和留白一起纳入 ROI。
        if cw >= width * 0.85 and ch >= height * 0.70:
            continue
        horizontal_overlap = max(0, min(cx + cw, x1) - max(cx, x0))
        if horizontal_overlap < min(cw, max(1, x1 - x0)) * 0.25:
            continue
        vertical_extension = max(0, y0 - cy, (cy + ch) - y1)
        horizontal_extension = max(0, x0 - cx, (cx + cw) - x1)
        # 与当前轴线框仅差几个像素的组件通常只是紧贴坐标轴的刻度/基线；
        # 只有明显超出轴线框的曲线主体才触发扩展，避免无谓改变正常 ROI。
        if (
            vertical_extension < minimum_vertical_extension
            and horizontal_extension < minimum_horizontal_extension
        ):
            continue
        expanded_left = min(expanded_left, cx - 2)
        expanded_top = min(expanded_top, cy - 2)
        expanded_right = max(expanded_right, cx + cw + 2)
        expanded_bottom = max(expanded_bottom, cy + ch + 2)
    return (
        max(0, expanded_left),
        max(0, expanded_top),
        min(width, expanded_right),
        min(height, expanded_bottom),
    )


def detect_plot_area(img: np.ndarray) -> tuple[int, int, int, int]:
    """检测绘图区，并在必要时纳入轴线框外的同面板数据曲线。"""
    axis_box = _detect_plot_area_axis(img)
    return _expand_plot_box_to_data_components(img, axis_box)


def detect_stacked_panel_boxes(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """检测同一绘图区内由水平分隔线切开的上下堆叠子图。

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    堆叠 XRD/Raman/XPS 图常共享左右外框，只在内部用横线分层面板。旧 lite
    路径会把整张图当单一绘图区，分隔线又让不同面板的曲线粘成一个组件，最终
    只追踪到某一条基线。这里只根据“连续、细薄、横跨绘图区大部分宽度”的
    内部水平线切分面板，不读取图型、文件名或固定坐标；普通曲线偶发的水平段
    不会满足连续度和面板高度约束。
    """
    if img is None or getattr(img, "ndim", 0) < 2:
        return []
    plot_x0, plot_y0, plot_x1, plot_y1 = detect_plot_area(img)
    plot_w = plot_x1 - plot_x0
    plot_h = plot_y1 - plot_y0
    if plot_w < 80 or plot_h < 120:
        return []
    gray = cv2.cvtColor(img[plot_y0:plot_y1, plot_x0:plot_x1], cv2.COLOR_BGR2GRAY)
    binary = gray < 205

    def longest_run(values: np.ndarray) -> int:
        """返回一行中连续前景像素的最长长度。"""
        if not len(values):
            return 0
        padded = np.r_[False, values.astype(bool), False]
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        if len(edges) < 2:
            return 0
        return int(np.max(edges[1::2] - edges[::2]))

    row_runs = np.asarray([longest_run(binary[row]) for row in range(binary.shape[0])])
    candidate_rows = np.where(row_runs >= max(40, int(plot_w * 0.72)))[0]
    groups: list[list[int]] = []
    for row in candidate_rows:
        if not groups or int(row) > groups[-1][-1] + 2:
            groups.append([int(row)])
        else:
            groups[-1].append(int(row))

    edge_margin = max(6, int(round(plot_h * 0.018)))
    max_line_height = max(6, int(round(plot_h * 0.028)))
    internal_centers: list[int] = []
    for group in groups:
        start, end = group[0], group[-1]
        center = int(round((start + end) / 2.0))
        if end - start + 1 > max_line_height:
            continue
        if center <= edge_margin or center >= plot_h - edge_margin:
            continue
        internal_centers.append(center)
    if not internal_centers:
        return []
    internal_centers = sorted(set(internal_centers))[:6]
    boundaries = [0, *internal_centers, plot_h - 1]
    panels: list[tuple[int, int, int, int]] = []
    minimum_band = max(28, int(round(plot_h * 0.07)))
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if end - start < minimum_band:
            return []
        band = binary[start:end + 1]
        ink_fraction = float(band.mean()) if band.size else 0.0
        if ink_fraction < 0.002:
            return []
        panels.append((
            int(plot_x0),
            int(plot_y0 + start),
            int(plot_x1),
            int(plot_y0 + end + 1),
        ))
    return panels if len(panels) >= 2 else []


def _shift_curve_to_full_image(
    curve: dict[str, Any],
    dx: float,
    dy: float,
) -> dict[str, Any]:
    """把子图局部曲线坐标平移回整图坐标，并同步所有兼容字段。"""
    shifted = dict(curve)
    for key in ("points", "pixel_points", "pixel_coordinates"):
        raw = curve.get(key)
        if not isinstance(raw, list):
            continue
        points: list[list[float]] = []
        for point in raw:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                px, py = float(point[0]) + dx, float(point[1]) + dy
            except (TypeError, ValueError):
                continue
            if np.isfinite(px) and np.isfinite(py):
                points.append([px, py])
        shifted[key] = points
    if shifted.get("points"):
        xs = [point[0] for point in shifted["points"]]
        ys = [point[1] for point in shifted["points"]]
        shifted["x_min_px"] = float(min(xs))
        shifted["x_max_px"] = float(max(xs))
        shifted["y_min_px"] = float(min(ys))
        shifted["y_max_px"] = float(max(ys))
    shifted["coordinate_space"] = "pixel"
    return shifted


def extract_stacked_panels(
    image_path: str,
    *,
    exclude_boxes: list[list[float]] | None = None,
    marker_exclude_boxes: list[list[float]] | None = None,
    trace_side: str = "upper",
    split_parallel_traces: bool = False,
    figure_kind: str = "",
    series_labels: list[str] | None = None,
) -> dict[str, Any] | None:
    """按堆叠面板分别追踪曲线，返回整图像素坐标下的候选集合。

    该函数只作为候选生成器，不直接决定最终 K 条曲线。每个面板独立运行同一
    套 lite 引擎，候选随后进入统一的证据融合；因此参考棒面板、文字和基线
    仍会被通用结构特征淘汰，不会仅因“在某个面板里”就被接受。
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    panels = detect_stacked_panel_boxes(image)
    if len(panels) < 2:
        return None

    def shift_boxes(boxes: list[list[float]] | None, x0: float, y0: float) -> list[list[float]]:
        """把整图 OCR 框转换为当前裁剪面板的局部坐标。"""
        shifted_boxes: list[list[float]] = []
        for box in boxes or []:
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            try:
                bx0, by0, bx1, by1 = (float(value) for value in box[:4])
            except (TypeError, ValueError):
                continue
            shifted_boxes.append([
                min(bx0, bx1) - x0,
                min(by0, by1) - y0,
                max(bx0, bx1) - x0,
                max(by0, by1) - y0,
            ])
        return shifted_boxes

    full_curves: list[dict[str, Any]] = []
    panel_reports: list[dict[str, Any]] = []
    for panel_index, (px0, py0, px1, py1) in enumerate(panels):
        crop = image[py0:py1, px0:px1].copy()
        try:
            result = extract(
                str(image_path),
                n_curves=None,
                exclude_boxes=shift_boxes(exclude_boxes, px0, py0) or None,
                marker_exclude_boxes=shift_boxes(
                    marker_exclude_boxes,
                    px0,
                    py0,
                ) or None,
                trace_side=trace_side,
                split_parallel_traces=split_parallel_traces,
                figure_kind=figure_kind,
                series_labels=series_labels,
                _image=crop,
            )
        except Exception:
            panel_reports.append({
                "panel_index": panel_index,
                "panel_box": [px0, py0, px1, py1],
                "curve_count": 0,
                "error": True,
            })
            continue
        local_plot = result.get("metadata", {}).get("plot_area") or [0, 0, 0, 0]
        dx = float(px0) + float(local_plot[0])
        dy = float(py0) + float(local_plot[1])
        panel_curves = list(result.get("curves") or [])
        panel_reports.append({
            "panel_index": panel_index,
            "panel_box": [px0, py0, px1, py1],
            "curve_count": len(panel_curves),
        })
        for curve in panel_curves:
            if not isinstance(curve, dict):
                continue
            shifted = _shift_curve_to_full_image(curve, dx, dy)
            shifted["stacked_panel_index"] = panel_index
            shifted["panel"] = f"stacked_panel_{panel_index + 1}"
            full_curves.append(shifted)
    if not full_curves:
        return None
    return {
        "curves": full_curves,
        "metadata": {
            "method": "stacked_panel_rescue",
            "panel_count": len(panels),
            "panels": panel_reports,
            "candidate_count": len(full_curves),
        },
    }


def detect_inset_plot_boxes(roi: np.ndarray) -> list[list[int]]:
    """检测主绘图区内的封闭矩形 inset 坐标框。

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    旧实现把水平/竖直线直接做连通域，容易在曲线或噪声带会形成大矩形框，
    且 inset 紧贴绘图区上边界时会因“必须完全位于内部”而漏检。这里改用
    结构证据：先分别提取长水平段与长竖直段，再将上下两条平行水平段与左右
    两条竖直段配对，要求四条边都达到足够的连续覆盖。该规则只判断几何形状，
    不依赖文件名、图型或固定位置，可同时识别四角和贴边的 inset。
    """
    if roi is None or roi.size == 0 or roi.ndim < 2:
        return []
    height, width = roi.shape[:2]
    if height < 80 or width < 80:
        return []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    binary = (gray < 205).astype(np.uint8)

    def collect_segments(values: np.ndarray) -> list[list[int]]:
        """将同一条抗锯齿线在相邻行/列上的像素合并为一个线段。"""
        if not len(values):
            return []
        index = np.flatnonzero(values)
        if not len(index):
            return []
        output: list[list[int]] = []
        start = previous = int(index[0])
        for current in index[1:]:
            current = int(current)
            if current <= previous + 1:
                previous = current
                continue
            output.append([start, previous])
            start = previous = current
        output.append([start, previous])
        return output

    # 直接按行/列提取长直段，避免把所有前景线连成一个包含曲线的巨大连通域。
    raw_horizontal: list[tuple[int, int, int]] = []
    for y in range(height):
        for x0, x1 in collect_segments(binary[y] > 0):
            segment_width = x1 - x0 + 1
            if width * 0.08 <= segment_width <= width * 0.72:
                raw_horizontal.append((y, x0, x1))
    raw_vertical: list[tuple[int, int, int]] = []
    for x in range(width):
        for y0, y1 in collect_segments(binary[:, x] > 0):
            segment_height = y1 - y0 + 1
            if height * 0.05 <= segment_height <= height * 0.62:
                raw_vertical.append((x, y0, y1))

    horizontal: list[list[int]] = []
    for y, x0, x1 in sorted(raw_horizontal, key=lambda item: (item[1], item[2], item[0])):
        for group in horizontal:
            if (
                abs(x0 - group[2]) <= 5
                and abs(x1 - group[3]) <= 5
                and group[0] - 4 <= y <= group[1] + 4
            ):
                group[0] = min(group[0], y)
                group[1] = max(group[1], y)
                group[2] = min(group[2], x0)
                group[3] = max(group[3], x1)
                break
        else:
            horizontal.append([y, y, x0, x1])

    vertical: list[list[int]] = []
    for x, y0, y1 in sorted(raw_vertical, key=lambda item: (item[1], item[2], item[0])):
        for group in vertical:
            if (
                abs(y0 - group[2]) <= 5
                and abs(y1 - group[3]) <= 5
                and group[0] - 4 <= x <= group[1] + 4
            ):
                group[0] = min(group[0], x)
                group[1] = max(group[1], x)
                group[2] = min(group[2], y0)
                group[3] = max(group[3], y1)
                break
        else:
            vertical.append([x, x, y0, y1])

    candidates: list[list[int]] = []
    for index, top in enumerate(horizontal):
        top_y0, top_y1, top_x0, top_x1 = top
        for bottom in horizontal[index + 1:]:
            bottom_y0, bottom_y1, bottom_x0, bottom_x1 = bottom
            if bottom_y0 <= top_y1:
                continue
            if abs(top_x0 - bottom_x0) > 7 or abs(top_x1 - bottom_x1) > 7:
                continue
            box_x0 = max(top_x0, bottom_x0)
            box_x1 = min(top_x1, bottom_x1)
            box_w = box_x1 - box_x0
            box_h = bottom_y0 - top_y0
            if box_w > width * 0.68 or box_h > height * 0.58:
                continue
            box_aspect = float(box_w) / max(1.0, float(box_h))
            # 两种封闭框图需要区分：
            # 1. 较大且近方形的 inset，要求高度至少 12% 且宽度不显著小于高度；
            # 2. 扁平的小型图例/标注框（如相名、样品名框），高度 5%~28%，
            #    宽高比至少 1.8。竖向框和细窄字形框不按此处理，避免误抹
            #    真实曲线或把竖直标注当成图例。
            large_box = bool(
                box_h >= height * 0.12
                and box_w >= width * 0.12
                and box_w >= box_h * 0.95
            )
            small_annotation_box = bool(
                box_h <= height * 0.28
                and box_w >= width * 0.12
                and box_aspect >= 1.8
            )
            if not (large_box or small_annotation_box):
                continue
            # 上下贯穿全高或左右贯穿全宽的框是主图外框，不可整块删除。
            if box_x0 <= 4 and box_x1 >= width - 5:
                continue
            if top_y0 <= 4 and bottom_y1 >= height - 5:
                continue
            side_support: list[float] = []
            side_alignment_tolerance = max(6.0, float(box_h) * 0.18)
            for side_x in (top_x0, top_x1):
                best = 0.0
                for vx0, vx1, vy0, vy1 in vertical:
                    near_left = abs(vx0 - side_x) <= 8
                    near_right = abs(vx1 - side_x) <= 8
                    if not (near_left or near_right):
                        continue
                    overlap = max(0, min(vy1, bottom_y0) - max(vy0, top_y0))
                    # 只有竖线端点与框的上下边同时对齐，才视为该矩形的真实
                    # 侧边。若只检查“覆盖长度”，一条恰好穿过小框的曲线或
                    # 坐标轴竖段也会被误当成侧边，把曲线内部小矩形误抹掉。
                    aligned = (
                        abs(float(vy0) - float(top_y0))
                        <= side_alignment_tolerance
                        and abs(float(vy1) - float(bottom_y1))
                        <= side_alignment_tolerance
                    )
                    side_score = (
                        1.0
                        if aligned
                        else float(overlap) / max(1, box_h) * 0.25
                    )
                    best = max(best, side_score)
                side_support.append(best)
            if min(side_support) < 0.72:
                continue
            candidates.append([
                max(0, box_x0 - 2),
                max(0, top_y0 - 2),
                min(width, box_x1 + 3),
                min(height, bottom_y1 + 3),
            ])

    # 抗锯齿可能让同一条边被识别两次；合并边界几乎一致的重复框。
    boxes: list[list[int]] = []
    for candidate in sorted(candidates, key=lambda item: (item[1], item[0], item[3], item[2])):
        duplicate = False
        for existing in boxes:
            if all(abs(candidate[i] - existing[i]) <= 6 for i in range(4)):
                duplicate = True
                break
        if not duplicate:
            boxes.append(candidate)
    return boxes


# ---------- 2. 颜色+位置聚类 ----------
def _chromatic_mask(
    bgr: np.ndarray,
    hsv: np.ndarray,
    *,
    min_saturation: int = 32,
    min_chroma: int = 16,
) -> np.ndarray:
    """返回真正有颜色方向的像素掩膜。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    OpenCV 的 HSV 饱和度对近纯黑像素不稳定：JPEG 压缩后 BGR=(5,0,1)
    这类视觉黑像素仍会得到 S=255，从而把黑色曲线拆进多个假彩色簇。
    除饱和度和亮度外，再要求最大/最小通道差达到 ``min_chroma``，才能
    认为像素具有真实色相。深蓝、深红等真正彩色曲线仍有足够通道差，
    不会受此约束影响。
    """
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    chroma = (
        bgr.max(axis=2).astype(np.int16)
        - bgr.min(axis=2).astype(np.int16)
    )
    return np.asarray(
        (saturation >= int(min_saturation))
        & (chroma >= int(min_chroma))
        & (value > 0),
        dtype=bool,
    )


def _suppress_dark_edge_fringes(
    bgr: np.ndarray,
    hsv: np.ndarray,
    gray: np.ndarray,
    foreground: np.ndarray,
    chromatic: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """把紧贴黑色曲线的低色度 JPEG 彩边归回黑色轨迹。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    黑色圆点在缩放/JPEG 压缩后，边缘会出现 BGR=(23,4,0) 一类暖色或冷色
    彩边；它们色相稳定、数量也可观，会被误拆为额外彩色曲线。真正的彩色
    曲线有更高色度，或即使较浅也不紧贴纯黑核心。这里只移走“低色度且在
    3 px 内紧邻暗黑核心”的像素，高饱和彩色线与独立浅色曲线都不受影响。
    """
    chroma = (
        bgr.max(axis=2).astype(np.int16)
        - bgr.min(axis=2).astype(np.int16)
    )
    saturation = hsv[:, :, 1]
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 只有“中性黑”核心才允许触发黑边回纳。深蓝/深紫曲线的线芯同样可能
    # gray<55，但本身有明显色度；若把所有暗像素都当黑核心，会把真实彩色
    # 曲线的抗锯齿边缘移出颜色组，进而拆出多余的黑色假曲线。
    neutral_dark_core = (
        foreground
        & (gray < 55)
        & (chroma < 12)
    )
    if not neutral_dark_core.any():
        return chromatic, np.zeros_like(chromatic, dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    near_dark = cv2.dilate(
        neutral_dark_core.astype(np.uint8),
        kernel,
    ) > 0
    # JPEG 在纯黑 marker/文字旁产生的彩边通常只有约 16~28 的通道差
    # （例如 BGR=(23,4,0)）；真实深色曲线及抗锯齿边缘通常更高。限制在
    # 28 以内，避免把穿过文字/轴线的真实彩色曲线边缘误并进黑色组。
    fringe = (
        chromatic
        & (chroma < 28)
        & (saturation >= 32)
        & near_dark
    )
    return chromatic & ~fringe, fringe


def _circular_hue_peaks(hue: np.ndarray, total: int) -> list[tuple[int, int]]:
    """Estimate distinct coloured traces from the circular hue histogram."""
    if total < 60 or not len(hue):
        return []
    histogram = np.bincount(hue.astype(np.int32), minlength=180).astype(float)
    padded = np.r_[histogram[-3:], histogram, histogram[:3]]
    smooth = np.convolve(padded, np.ones(7), mode="valid")
    threshold = max(
        HUE_PEAK_MIN_ABS_SUPPORT,
        total * HUE_PEAK_MIN_SUPPORT_RATIO,
    )
    raw_peaks = [
        index for index in range(180)
        if smooth[index] > threshold
        and smooth[index] >= smooth[(index - 1) % 180]
        and smooth[index] > smooth[(index + 1) % 180]
    ]
    if not raw_peaks:
        return []
    # Circular distance merges adjacent histogram bins belonging to one colour.
    raw_peaks.sort(key=lambda index: smooth[index], reverse=True)
    selected: list[int] = []
    for index in raw_peaks:
        if all(min(abs(index - other), 180 - abs(index - other)) > 12
               for other in selected):
            selected.append(index)
    return sorted(
        ((index, int(round(smooth[index]))) for index in selected),
        key=lambda item: item[0],
    )


def _spanning_achromatic_components(
    mask: np.ndarray,
    *,
    allow_fallback: bool = True,
) -> int:
    """Count dark traces while tolerating fragments caused by overlaid colours.

    A black curve often disappears for a few columns where a red/green/blue
    curve is drawn on top of it.  Counting only single connected components
    therefore dropped the whole black curve in energy-profile figures.  We
    first count conventional full-width components and then accept a
    fragmented trace when its pieces jointly cover a large fraction of the
    x-axis while remaining horizontally spread out.
    """
    if not mask.any():
        return 0
    height, width = mask.shape
    kernel_width = max(3, int(width * 0.025) | 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_width, 2),
    )
    bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        bridged,
        connectivity=8,
    )
    minimum_area = max(80, int(height * width * 0.0008))
    spanning_regular: list[bool] = []
    for index in range(1, count):
        cw = int(stats[index, cv2.CC_STAT_WIDTH])
        ch = int(stats[index, cv2.CC_STAT_HEIGHT])
        area = int(stats[index, cv2.CC_STAT_AREA])
        if cw < width * 0.42 or area < minimum_area:
            continue
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 一列文字或箭头经横向闭运算后可能拼成“宽 40% 图宽”的高填充
        # 横带，旧逻辑会把它计算成第二条黑色曲线，随后按 K 做 KMeans
        # 时把真正的一条噪声 Raman 谱从中间劈开。除常规全宽曲线外，
        # 只接受高度足够且填充率低的真实曲线片段；实心注释带不计数。
        region = (labels == index) & (mask > 0)
        active_area = int(region.sum())
        if active_area < minimum_area:
            continue
        fill = float(active_area) / max(1, cw * ch)
        plausible_trace = bool(
            cw >= width * 0.78
            or (ch >= height * 0.055 and fill <= 0.45)
        )
        if not plausible_trace:
            continue
        # 横跨全图的直线通常是堆叠子图间的分隔线，不是数据曲线。若同一
        # 掩膜里存在明显起伏的曲线，就把零起伏横线从曲线计数中排除；若
        # 整张图确实只含平坦曲线，则下面会保留原计数，避免误删真实数据。
        columns = np.flatnonzero(region.any(axis=0))
        medians = np.asarray([
            float(np.median(np.flatnonzero(region[:, x])))
            for x in columns
        ], dtype=float)
        straightness = (
            float(np.percentile(medians, 98) - np.percentile(medians, 2))
            if len(medians) >= 3 else 0.0
        )
        mean_thickness = float(active_area) / max(1, len(columns))
        straight_runner = bool(
            cw >= width * 0.78
            and straightness <= max(2.0, height * 0.006)
            and mean_thickness <= max(8.0, height * 0.025)
        )
        spanning_regular.append(not straight_runner)
    if spanning_regular:
        non_runner = sum(1 for is_curve in spanning_regular if is_curve)
        return non_runner if non_runner else len(spanning_regular)
    if not allow_fallback:
        return 0
    pieces = [
        index for index in range(1, count)
        if int(stats[index, cv2.CC_STAT_AREA]) >= max(12, minimum_area // 4)
        and int(stats[index, cv2.CC_STAT_WIDTH]) >= max(3, int(width * 0.006))
    ]
    if not pieces:
        return 0
    union = np.zeros((height, width), dtype=bool)
    for index in pieces:
        left = int(stats[index, cv2.CC_STAT_LEFT])
        right = left + int(stats[index, cv2.CC_STAT_WIDTH])
        union[:, left:right] |= (
            labels[:, left:right] == index
        )
    columns = np.flatnonzero(union.any(axis=0))
    if len(columns) < width * 0.32:
        return 0
    if int(columns[-1] - columns[0]) < width * 0.55:
        return 0
    return 1


def _local_box_mask(
    shape: tuple[int, int],
    boxes: list[list[float]] | tuple[list[float], ...] | None,
) -> np.ndarray:
    """Build a boolean mask for ROI-local OCR text boxes."""
    height, width = shape[:2]
    output = np.zeros((height, width), dtype=bool)
    for box in boxes or []:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            x0, y0, x1, y1 = (float(value) for value in box[:4])
        except (TypeError, ValueError):
            continue
        left = max(0, int(np.floor(min(x0, x1))))
        right = min(width, int(np.ceil(max(x0, x1))) + 1)
        top = max(0, int(np.floor(min(y0, y1))))
        bottom = min(height, int(np.ceil(max(y0, y1))) + 1)
        if right > left and bottom > top:
            output[top:bottom, left:right] = True
    return output


def _split_filled_achromatic_mask(
    achromatic: np.ndarray,
    gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """拆分“灰填充谱”中的深色曲线与中灰填充边界。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    普通抗锯齿曲线只会在主色边缘产生很窄的中灰带，经过 5×5 开运算后会
    大量消失；而灰色面积填充谱的中灰区域是成片实心像素，开运算保留率很
    高。只有同时满足“中灰像素量大、横向覆盖广、开运算保留率高”时才拆分，
    避免把所有单色谱或粗线谱误拆成两条曲线。
    """
    height, width = gray.shape[:2]
    medium = (achromatic & (gray >= 60) & (gray < 200)).astype(np.uint8)
    minimum_pixels = max(160, int(height * width * 0.004))
    if int(medium.sum()) < minimum_pixels:
        return None
    opened = cv2.morphologyEx(
        medium,
        cv2.MORPH_OPEN,
        np.ones((5, 5), dtype=np.uint8),
    )
    retention = float(opened.sum()) / max(1, int(medium.sum()))
    coverage = float(np.count_nonzero(medium.any(axis=0))) / max(1, width)
    if retention < 0.60 or coverage < 0.70:
        return None
    # 深色主曲线与中灰填充边界分别追踪；两者若实际是同一条抗锯齿线，
    # 后续 merge_duplicate_curves 会按颜色签名与形状距离重新合并。
    dark = (achromatic & (gray < 60)).astype(np.uint8)
    mid = (achromatic & (gray >= 60)).astype(np.uint8)
    if int(dark.sum()) < 40 or int(mid.sum()) < 40:
        return None
    return dark, mid


def _suppress_light_gray_in_dark_components(
    foreground: np.ndarray,
    gray: np.ndarray,
    *,
    chromatic: np.ndarray | None = None,
    dark_limit: int = 160,
    light_limit: int = 190,
    halo_radius: int = 2,
) -> np.ndarray:
    """剔除与深色曲线连通的浅灰水印/底纹，同时保留纯浅灰曲线。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    JPEG 抗锯齿会把浅灰水印（常见灰度 190~240）接到黑色谱线上，使
    ``gray < 248`` 的前景连通域同时包含真实曲线和水印。如果整个组件只做
    一次二值化，骨架会被水印拉出虚假平台和额外峰。

    这里只处理“同一连通域中确有深色核心”的组件，并保留核心周围约 2 px 的
    抗锯齿光晕；只删除离深色/彩色核心较远的大面积浅灰底纹。没有深色核心的
    组件原样保留，避免误删纯浅灰曲线或灰色填充。
    """
    binary = np.asarray(foreground, dtype=bool)
    levels = np.asarray(gray)
    if binary.shape != levels.shape:
        return binary.copy()
    height, width = binary.shape
    minimum_gray_pixels = max(24, int(height * width * 0.00015))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8),
        connectivity=8,
    )
    cleaned = binary.copy()
    chromatic_support = (
        np.asarray(chromatic, dtype=bool)
        if chromatic is not None and np.asarray(chromatic).shape == binary.shape
        else np.zeros_like(binary, dtype=bool)
    )
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 旧实现会把深色曲线周围 190~247 的抗锯齿像素全部删掉，导致相邻彩色
    # 曲线被切碎、质量门禁误删；真实抗锯齿通常只有 1~2 px，而水印笔画更宽。
    core = (binary & (levels < dark_limit)) | (binary & chromatic_support)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (max(3, int(halo_radius) * 2 + 1), max(3, int(halo_radius) * 2 + 1)),
    )
    preserved_halo = cv2.dilate(core.astype(np.uint8), kernel) > 0
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < 40:
            continue
        region = labels == index
        dark_pixels = int((region & (levels < dark_limit)).sum())
        light_pixels = int((region & (levels >= light_limit)).sum())
        if dark_pixels < max(8, int(area * 0.04)):
            continue
        if light_pixels < max(12, minimum_gray_pixels):
            continue
        keep = (
            (levels < light_limit)
            | chromatic_support
            | preserved_halo
        )
        cleaned[region] = binary[region] & keep[region]
    return cleaned


def _split_stacked_fullwidth_components(
    mask: np.ndarray,
    *,
    colored_support: np.ndarray | None = None,
) -> list[np.ndarray] | None:
    """把同色相中上下堆叠的两条完整曲线拆开。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    橙色和红色、相邻蓝绿色在 HSV 中经常落进同一个色相组，单靠颜色聚类
    会把两条纵向错开的完整谱线合成一条。只有彩色掩膜里出现至少两个
    “横跨图宽、填充率低、两端不贴图框”的连通域时，才按连通域拆成独立
    曲线，防止把坐标轴、图框或实心填充区误当曲线。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    该规则只适用于真正的彩色像素。灰度/中灰填充掩膜也会出现上下两块
    全宽连通域，但它们通常是同一条填充谱的内部结构；如果盲目拆分，会
    把单条灰度谱误报成两条完整曲线并降低曲线数准确率。调用方有原始
    彩色支持掩膜时，这里要求掩膜中至少一半像素确实来自彩色区域。
    """
    height, width = mask.shape[:2]
    if width <= 0 or height <= 0 or int(mask.sum()) < 40:
        return None
    if colored_support is not None:
        support = np.asarray(colored_support, dtype=bool)
        active = mask > 0
        colored_fraction = float((active & support).sum()) / max(
            1, int(active.sum())
        )
        if colored_fraction < 0.50:
            return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8),
        connectivity=8,
    )
    minimum_area = max(100, int(width * height * 0.0008))
    accepted: list[np.ndarray] = []
    for index in range(1, count):
        x, y, cw, ch, area = (int(value) for value in stats[index])
        if (
            cw < width * 0.78
            or ch < max(6, int(height * 0.02))
            or area < minimum_area
        ):
            continue
        fill = float(area) / max(1, cw * ch)
        if fill > 0.35:
            continue
        component = (labels == index) & (mask > 0)
        ys = np.flatnonzero(component.any(axis=1))
        if not len(ys):
            continue
        # 贴住上下边界的全宽连通域通常是图框/坐标轴，不是堆叠谱线。
        p5 = float(np.percentile(ys, 5))
        p95 = float(np.percentile(ys, 95))
        if p5 <= height * 0.015 or p95 >= height * 0.985:
            continue
        accepted.append(component.astype(np.uint8))
    return accepted if len(accepted) >= 2 else None


def _is_annotation_dominant_mask(
    mask: np.ndarray,
    text_mask: np.ndarray,
) -> bool:
    """识别主要由 OCR 文字与水平箭头组成的注释色块。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    部分论文图用红色标出竖排文字和水平箭头；删掉文字字形后，剩下的箭头
    会被骨架追踪误拼成一条假曲线。规则只看“文字占比高 + 非文字残片几乎
    都是浅水平短线 + 没有跨宽曲线状残片”，不依赖具体颜色或样本名称。
    """
    height, width = mask.shape[:2]
    raw = mask > 0
    total = int(raw.sum())
    if total < 80 or not text_mask.any():
        return False
    text_fraction = float((raw & text_mask).sum()) / max(1, total)
    residual = raw & ~text_mask
    residual_fraction = float(residual.sum()) / max(1, total)
    if text_fraction < 0.55 or residual_fraction > 0.30:
        return False
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        residual.astype(np.uint8),
        connectivity=8,
    )
    shallow_strokes = 0
    curved_strokes = 0
    shallow_limit = max(12.0, height * 0.035)
    for index in range(1, count):
        _, _, cw, ch, area = (int(value) for value in stats[index])
        if area < 8:
            continue
        if ch <= shallow_limit and cw >= max(8.0, width * 0.04) and cw <= width * 0.45:
            shallow_strokes += 1
        if ch >= shallow_limit and cw >= max(8.0, width * 0.08):
            curved_strokes += 1
    return bool(shallow_strokes >= 2 and curved_strokes == 0)


def _mask_fragment_metrics(mask: np.ndarray) -> dict[str, float | int]:
    """统计掩膜的连通碎片结构，用于识别文字/导引线而非连续曲线。"""
    binary = (mask > 0).astype(np.uint8)
    height, width = binary.shape[:2]
    ys, xs = np.where(binary > 0)
    if not len(xs):
        return {
            "pixels": 0,
            "components": 0,
            "column_coverage": 0.0,
            "largest_width_ratio": 0.0,
            "largest_width_over_xspan": 0.0,
        }
    xspan = int(xs.max() - xs.min() + 1)
    yspan = int(ys.max() - ys.min() + 1)
    columns = np.unique(xs)
    column_coverage = float(len(columns)) / max(1, xspan)
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    significant = [
        index for index in range(1, component_count)
        if int(stats[index, cv2.CC_STAT_AREA]) >= 8
    ]
    largest_width = max(
        (int(stats[index, cv2.CC_STAT_WIDTH]) for index in significant),
        default=0,
    )
    return {
        "pixels": int(binary.sum()),
        "components": len(significant),
        "column_coverage": column_coverage,
        "largest_width_ratio": float(largest_width) / max(1, width),
        "largest_width_over_xspan": float(largest_width) / max(1, xspan),
        "xspan_ratio": float(xspan) / max(1, width),
        "yspan_ratio": float(yspan) / max(1, height),
    }


def _is_single_run_column_trace(mask: np.ndarray) -> bool:
    """判断掩膜是否已经是一条“逐列单段”的轨迹候选。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    同色虚线经逐列动态规划拆层后，每条轨迹在每一列最多保留一个连续段；
    由于虚线本来有间隔，连通域计数仍会很多。旧流程随后把它当
    ``fragmented_annotation_mask`` 丢掉。逐列单段、覆盖大部图宽、且有
    明确纵向起伏的掩膜已经是可骨架化的轨迹，不需要再做连通域拼接。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    点线/长虚线只有墨迹处才占列，实际列覆盖率可能只有 55%~75%。旧门槛
    0.78 会把已经正确拆层的点线重新交给连通域过滤，导致后半段被删掉。
    这里改为检查横向实际跨度与列覆盖率两项结构证据，同时仍要求每个
    占用列只有一段前景；多行文字会因同列多段、横线会因纵向起伏不足而
    被排除，因此不会把注释碎片重新收进曲线。
    """
    binary = (mask > 0).astype(np.uint8)
    height, width = binary.shape[:2]
    columns = np.flatnonzero(binary.any(axis=0))
    if len(columns) < max(12, int(round(width * 0.45))):
        return False
    x_span = int(columns[-1] - columns[0] + 1)
    if x_span < max(12, int(round(width * 0.60))):
        return False
    # 只有稀疏虚线/点线需要绕过连通域过滤；近连续实线即使逐列单段，
    # 也应照常过滤掉游离注释像素，避免为保虚线而把实线的伪碎片带进来。
    column_density = float(len(columns)) / max(1, x_span)
    ys = np.flatnonzero(binary.any(axis=1))
    if len(ys) < max(8, int(round(height * 0.05))):
        return False
    run_counts = []
    run_lengths = []
    for column in columns:
        points = np.where(binary[:, column] > 0)[0]
        runs = _column_runs(points)
        run_counts.append(len(runs))
        run_lengths.extend(len(run) for run in runs)
    if not run_counts:
        return False
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 连续实线的逐列单段轨迹同样已经是可骨架化的候选中继；不能只因为
    # 列密度高就退回连通域过滤，否则陡坡相邻列发生 >1 px 跳变时会被
    # 拆成多个小连通域并丢峰。用“典型段厚很薄”区分真实折线与实心填充区。
    thin_trace = float(np.median(run_lengths)) <= max(
        4.0,
        float(height) * 0.025,
    )
    if column_density > 0.88 and not thin_trace:
        return False
    # 轨迹追踪结果允许极少数列因两条线恰好合并而出现两段，但主体必须
    # 保持“一列一条轨迹”，否则仍交给常规连通域/碎片门禁处理。
    return bool(
        float(np.median(run_counts)) <= 1.0
        and np.mean(np.asarray(run_counts) <= 1) >= 0.96
    )


def _is_fragmented_annotation_mask(
    metrics: dict[str, float | int],
    profile: dict[str, Any] | None = None,
) -> bool:
    """识别由大量分散字形/导引线拼成的假曲线掩膜。

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    真实曲线即使被 JPEG 轻微打断，通常仍有横贯主体的连续连通域；文字、
    说明箭头和竖直参考线则由许多窄小连通域组成，列覆盖率低，且任一
    连通域都不足以跨越主要横向范围。该规则只依赖掩膜拓扑，不读取图型、
    文件名或固定坐标。散落的刻度、图例和导引线即使局部密度看起来像
    marker，只要原始列覆盖率仍很低，就不能绕过此过滤。反过来，真实的
    marker 系列在原始掩膜中会有较高列覆盖率或足够多的规则小连通块；
    这类轨迹常因抗锯齿被 ``filter_components`` 拆碎，不能随后误删。
    """
    marker_like = bool(profile and profile.get("marker_like"))
    marker_column_coverage = float(
        (profile or {}).get("column_coverage") or 0.0
    )
    compact_components = int(
        (profile or {}).get("compact_components") or 0
    )
    if marker_like and (
        marker_column_coverage >= 0.45 or compact_components >= 24
    ):
        return False
    # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # 高列覆盖的彩色虚线/点划线在组件清理后会碎成许多短段，但原始颜色
    # 掩膜已经覆盖绘图区大部分横坐标。插图、色块和文字主导掩膜此前已经
    # 被专门规则剔除；这里不能用清理后的碎片数反过来否定真实彩色轨迹。
    colored_fraction = float(
        (profile or {}).get("colored_fraction") or 0.0
    )
    if colored_fraction >= 0.85 and marker_column_coverage >= 0.85:
        return False
    components = int(metrics.get("components") or 0)
    column_coverage = float(metrics.get("column_coverage") or 0.0)
    largest_over_span = float(
        metrics.get("largest_width_over_xspan") or 0.0
    )
    return bool(
        column_coverage < 0.45
        or (
            components >= 6
            and column_coverage < 0.65
            and largest_over_span < 0.15
        )
    )


def _is_dense_inset_mask(mask: np.ndarray) -> bool:
    """识别曲线图中混入的晶体结构图、照片缩略图等实心小块。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    晶体插图和色彩块通常由多个高填充小连通域组成，5×5 开运算后仍保留
    绝大部分像素，并且整体只占图内一小块区域。真实散点/EIS 短弧虽然也可
    能很密，但原始抗锯齿线条在开运算后会大幅减少，因此不会被这条规则删掉。
    """
    height, width = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    if int(binary.sum()) < 120:
        return False
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    significant = [
        index for index in range(1, count)
        if int(stats[index, cv2.CC_STAT_AREA]) >= 12
    ]
    if len(significant) < 4:
        return False
    fills = [
        float(stats[index, cv2.CC_STAT_AREA])
        / max(1, int(stats[index, cv2.CC_STAT_WIDTH])
              * int(stats[index, cv2.CC_STAT_HEIGHT]))
        for index in significant
    ]
    median_fill = float(np.median(fills))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
    opening_ratio = float(opened.sum()) / max(1, int(binary.sum()))
    xs0 = min(int(stats[index, cv2.CC_STAT_LEFT]) for index in significant)
    ys0 = min(int(stats[index, cv2.CC_STAT_TOP]) for index in significant)
    xs1 = max(
        int(stats[index, cv2.CC_STAT_LEFT])
        + int(stats[index, cv2.CC_STAT_WIDTH])
        for index in significant
    )
    ys1 = max(
        int(stats[index, cv2.CC_STAT_TOP])
        + int(stats[index, cv2.CC_STAT_HEIGHT])
        for index in significant
    )
    width_ratio = float(xs1 - xs0) / max(1, width)
    height_ratio = float(ys1 - ys0) / max(1, height)
    return bool(
        opening_ratio >= 0.75
        and median_fill >= 0.45
        and width_ratio <= 0.42
        and height_ratio <= 0.42
    )


def _is_non_curve_network_component(region: np.ndarray) -> bool:
    """识别带大量大内孔的低填充网络状组件。

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    分子球棍图、晶格示意和网络结构会组成大量闭合的大孔洞，而真实曲线、
    抗锯齿细线和散点 marker 的内孔通常很小且数量有限。该规则只在组件同时
    满足“多个显著大孔 + 存在超大孔 + 外接框填充率低”时生效，不依赖颜色、
    图型、文件名或固定坐标，避免把空心圆 marker、EIS 圆弧或噪声小闭环删掉。
    """
    active = region > 0
    ys, xs = np.nonzero(active)
    if len(xs) < 120:
        return False
    height, width = active.shape[:2]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    cw = x1 - x0 + 1
    ch = y1 - y0 + 1
    area = int(len(xs))
    fill = float(area) / max(1, cw * ch)
    if fill > 0.36 or cw < 24 or ch < 24:
        return False
    # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # 跨越绘图区大半宽/高的连通域通常是真实数据曲线，只是与相邻文字、
    # 箭头或另一组 marker 偶然粘连。网络图规则用于剔除内嵌的分子/晶格
    # 示意图，不应把整条数据轨迹连同其内孔一起删除；宽域交给后续曲线
    # 质量门与证据融合处理，保持“组件清理不替曲线判定做决定”的边界。
    if cw > width * 0.50 or ch > height * 0.50:
        return False
    sub = active[y0:y1 + 1, x0:x1 + 1].astype(np.uint8)
    contours, hierarchy = cv2.findContours(
        sub,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if hierarchy is None or len(contours) < 8:
        return False
    holes: list[float] = []
    for index in range(len(contours)):
        # RETR_CCOMP 中“有父轮廓且自身无子轮廓”的是真正内孔。
        if hierarchy[0, index, 3] != -1 and hierarchy[0, index, 2] == -1:
            holes.append(float(abs(cv2.contourArea(contours[index]))))
    if len(holes) < 8:
        return False
    # 阈值随图面积缩放，既支持 400~700 px 的小面板，也兼容高分辨率论文图。
    minimum_hole = max(24.0, float(height * width) * 5.0e-5)
    large_holes = [value for value in holes if value >= minimum_hole]
    if len(large_holes) < 12:
        return False
    largest_hole = max(large_holes)
    # 密噪声谱线和填充边框也可能产生大量小孔，但最大孔通常只有几十像素。
    # 分子/晶格示意图则会出现接近组件尺度的超大空腔；把门槛提高到图面积
    # 的千分之一，可避免把真实 XPS 曲线误判成网络图。
    huge_hole_limit = max(300.0, float(height * width) * 1.0e-3)
    return bool(largest_hole >= huge_hole_limit)


def _is_schematic_diagram_mask(
    mask: np.ndarray,
    figure_kind: str,
) -> bool:
    """识别 EIS 图中位于主曲线上方的等效电路示意图。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    等效电路由长水平导线、竖直支路和电阻/电容符号组成。它与 EIS 数据
    曲线同为灰度前景，但整体高度很小、横向跨度较大，且轴对齐直线像素
    占比明显高于圆弧或扩散尾线。这里只在已确认的 EIS 图型中启用，避免
    把普通谱图的平坦基线和堆叠分隔线当成示意图删除。
    """
    if str(figure_kind or "").lower() != "eis_spectrum":
        return False
    height, width = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    pixels = int(binary.sum())
    if pixels < 120:
        return False
    ys, xs = np.where(binary > 0)
    bbox_width = int(xs.max() - xs.min() + 1)
    bbox_height = int(ys.max() - ys.min() + 1)
    if (
        bbox_width < width * 0.45
        or bbox_height > height * 0.28
    ):
        return False
    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(12, int(round(width * 0.12))), 1),
        ),
    )
    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1, max(8, int(round(height * 0.08)))),
        ),
    )
    horizontal_fraction = float(horizontal.sum()) / max(1, pixels)
    vertical_fraction = float(vertical.sum()) / max(1, pixels)
    return bool(
        horizontal_fraction >= 0.18
        and vertical_fraction >= 0.04
    )


def _split_luminance_curve_mask(
    roi: np.ndarray,
    mask: np.ndarray,
) -> list[np.ndarray]:
    """按亮度结构拆分同一色相中相互分离的两条轨迹。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    两条同色曲线常用浅色/深色区分，色相聚类会把它们合并成一组。这里只在
    暗、亮两组都占足量像素、都横跨主要绘图区，并且逐列纵向中心稳定分离
    时拆分；单条粗线或抗锯齿灰边不满足这组拓扑条件，不能凭亮度误拆。
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    active = mask > 0
    pixel_count = int(active.sum())
    if pixel_count < 120:
        return [mask]
    values = gray[active]
    if float(np.percentile(values, 90) - np.percentile(values, 10)) < 35.0:
        return [mask]
    # 只用曲线前景计算 Otsu：把 255 白背景一起送入直方图会把阈值拉向背景，
    # 浅灰曲线可能被整组并入深色组。
    active_values = gray[active].astype(np.uint8).reshape(-1, 1)
    threshold, _ = cv2.threshold(
        active_values,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    minimum_value = int(active_values.min())
    maximum_value = int(active_values.max())
    if threshold <= minimum_value or threshold >= maximum_value:
        # 两个离散灰度峰完全等重时，OpenCV 的 Otsu 可能把阈值落在最小或最大
        # 灰度上，导致一组为空；退回到两组中点的安全分割。
        threshold = (minimum_value + maximum_value) // 2
    dark = active & (gray < threshold)
    light = active & (gray >= threshold)
    dark_count = int(dark.sum())
    light_count = int(light.sum())
    if (
        dark_count < max(80, int(pixel_count * 0.30))
        or light_count < max(80, int(pixel_count * 0.30))
    ):
        return [mask]
    dark_x = np.flatnonzero(dark.any(axis=0))
    light_x = np.flatnonzero(light.any(axis=0))
    minimum_span = max(12, int(round(width * 0.25)))
    if (
        len(dark_x) < minimum_span
        or len(light_x) < minimum_span
        or int(dark_x[-1] - dark_x[0]) < minimum_span
        or int(light_x[-1] - light_x[0]) < minimum_span
    ):
        return [mask]
    # 单条深色曲线的 JPEG 灰边也会被 Otsu 分成“暗核/亮边”，但两组每列的
    # 纵向中心只差 1~2 px。只有两组在足够多的列上形成明显纵向间距时，才
    # 认定为两条亮度曲线，避免把单曲线抗锯齿误拆成两条。
    pair_separations: list[float] = []
    for column in range(width):
        dark_y = np.flatnonzero(dark[:, column])
        light_y = np.flatnonzero(light[:, column])
        if len(dark_y) and len(light_y):
            pair_separations.append(
                abs(float(np.median(dark_y)) - float(np.median(light_y)))
            )
    if len(pair_separations) < minimum_span:
        return [mask]
    separated_columns = sum(
        distance >= 4.0 for distance in pair_separations
    )
    if (
        float(np.median(pair_separations)) < 4.0
        and separated_columns < len(pair_separations) * 0.20
    ):
        return [mask]
    # 黑色 marker 的抗锯齿像素会被分到亮组，造成亮线在交点附近短暂跳到
    # 暗线上。仅在已确认存在两条独立轨迹后，用保守的 5 px 邻域抑制暗线
    # 边缘；再确认亮组仍有足够像素和跨度，避免拆坏曲线。
    dark_edge = cv2.dilate(
        dark.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    ) > 0
    light = light & ~dark_edge
    light_count = int(light.sum())
    light_x = np.flatnonzero(light.any(axis=0))
    if (
        light_count < max(80, int(pixel_count * 0.25))
        or len(light_x) < minimum_span
        or int(light_x[-1] - light_x[0]) < minimum_span
    ):
        return [mask]
    return [dark.astype(np.uint8), light.astype(np.uint8)]


def _split_eis_luminance_masks(
    roi: np.ndarray,
    masks: list[np.ndarray],
    target: int,
) -> list[np.ndarray]:
    """兼容旧 EIS 调用：用亮度双峰补齐灰度的暗/亮两条数据曲线。"""
    if target <= 0 or len(masks) >= target:
        return masks
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    expanded: list[np.ndarray] = []
    for mask in masks:
        expanded.extend(_split_luminance_curve_mask(roi, mask))
    if len(expanded) == len(masks) or len(expanded) < target:
        return masks
    return expanded


def _reference_stick_curve_from_attached_baseline(
    binary: np.ndarray,
) -> dict[str, Any] | None:
    """识别与连续基线相连的窄竖棒参考谱。

    ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    部分 XRD 图把 JCPDS/PDF 参考相画成“连续水平基线 + 多根窄竖棒”。
    竖棒与基线连通后，旧连通域规则只能看到一个宽组件，无法把它识别为
    参考谱，最终把基线切掉后剩下一串离散 marker，再被碎片过滤误删。
    这里只在显式参考图例启用时调用，并要求竖棒极窄、纵向填充连续、
    棒外几乎没有抬升像素，避免把真实 XRD/XPS/Raman 谱线误判成参考棒。
    """
    height, width = binary.shape[:2]
    if height < 20 or width < 40:
        return None
    active_columns = np.flatnonzero(binary.any(axis=0))
    if len(active_columns) < max(12, int(round(width * 0.40))):
        return None
    column_tops = np.full(width, height, dtype=np.int32)
    for column in active_columns:
        column_tops[int(column)] = int(
            np.flatnonzero(binary[:, int(column)])[0]
        )
    values, counts = np.unique(
        column_tops[active_columns],
        return_counts=True,
    )
    if not len(values):
        return None
    baseline_top = int(values[int(np.argmax(counts))])
    if baseline_top < int(round(height * 0.55)):
        return None
    baseline_lower = min(height, baseline_top + 3)
    full_baseline_coverage = float(
        binary[baseline_top:baseline_lower].any(axis=0).mean()
    )
    if full_baseline_coverage < 0.72:
        return None

    stem_heights = baseline_top - column_tops
    minimum_stem = max(6, int(round(height * 0.04)))
    maximum_width = max(4, int(round(width * 0.016)))
    active_stem = stem_heights >= minimum_stem
    raw_runs: list[tuple[int, int]] = []
    start: int | None = None
    for column, active in enumerate(active_stem):
        if active and start is None:
            start = column
        if start is not None and (not active or column == width - 1):
            end = column - 1 if not active else column
            raw_runs.append((start, end))
            start = None

    valid_runs: list[tuple[int, int]] = []
    for start, end in raw_runs:
        run_width = end - start + 1
        if run_width < 1 or run_width > maximum_width:
            continue
        fills: list[float] = []
        for column in range(start, end + 1):
            top = int(column_tops[column])
            if top >= baseline_top:
                continue
            fills.append(float(binary[top:baseline_top, column].mean()))
        if fills and float(np.median(fills)) >= 0.85:
            valid_runs.append((start, end))
    if len(valid_runs) < 3:
        return None

    left = min(start for start, _ in valid_runs)
    right = max(end for _, end in valid_runs)
    span_columns = right - left + 1
    if span_columns < int(round(width * 0.15)):
        return None
    above_baseline = binary[:max(0, baseline_top - 1)]
    total_above = int(above_baseline.sum())
    if total_above < 40:
        return None
    claimed_above = int(sum(
        above_baseline[:, start:end + 1].sum()
        for start, end in valid_runs
    ))
    if float(claimed_above) / float(total_above) < 0.70:
        return None

    baseline_occupied = binary[
        max(0, baseline_top - 1):baseline_lower,
        left:right + 1,
    ].any(axis=0)
    baseline_coverage = float(np.mean(baseline_occupied))
    occupied_columns = np.flatnonzero(baseline_occupied)
    if len(occupied_columns) >= 2:
        baseline_gap_fraction = float(max(
            int(occupied_columns[0]),
            span_columns - 1 - int(occupied_columns[-1]),
            int(np.diff(occupied_columns).max()),
        )) / max(1, span_columns)
    else:
        baseline_gap_fraction = 1.0
    if baseline_coverage < 0.75 or baseline_gap_fraction > 0.20:
        return None

    points: list[list[float]] = []
    for column in range(left, right + 1):
        ys = np.flatnonzero(binary[:, column] > 0)
        points.append([
            float(column),
            float(ys.min()) if len(ys) else float(baseline_top),
        ])
    if len(points) < 8:
        return None
    return {
        "points": points,
        "trace_kind": "reference_sticks",
        "stick_count": len(valid_runs),
        "stick_positions_px": sorted(
            round(float((start + end) / 2.0), 2)
            for start, end in valid_runs
        ),
        "baseline_y": round(float(baseline_top), 2),
        "baseline_coverage": round(float(baseline_coverage), 4),
        "baseline_max_gap_fraction": round(
            float(baseline_gap_fraction),
            4,
        ),
        "continuous_baseline": True,
        "detection_path": "attached_baseline_sticks",
        "x_span_px": int(span_columns),
    }


def _reference_stick_curve(
    mask: np.ndarray,
    *,
    allow_attached_baseline: bool = False,
) -> dict[str, Any] | None:
    """识别贴底的成组参考棒，并构造可追踪的峰棒包络。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    XRD 的 JCPDS/ICDD 参考相常用一排贴底竖棒表示。旧连通域过滤把它们当
    成“窄竖线标注”全部删除；现在仅在竖棒成组、底端对齐、横向覆盖足够宽
    时生成一条参考棒包络。是否保留最终结果由调用方结合图例语义决定，避免
    把没有独立图例的参考标记误报成实验曲线。
    """
    height, width = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    if int(binary.sum()) < 40:
        return None
    if allow_attached_baseline:
        attached = _reference_stick_curve_from_attached_baseline(binary)
        if attached is not None:
            return attached
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    sticks: list[tuple[int, int, int, int, int, int]] = []
    dominant_non_stick_pixels = 0
    total_pixels = int(binary.sum())
    for index in range(1, count):
        x, y, cw, ch, area = (int(value) for value in stats[index])
        fill = float(area) / max(1, cw * ch)
        if (
            area >= 16
            and cw <= max(6, int(width * 0.025))
            and ch >= max(8, int(height * 0.025))
            and y >= height * 0.55
            and fill >= 0.35
            and ch >= max(7, int(round(cw * 1.5)))
        ):
            sticks.append((x, y, cw, ch, area, y + ch))
        elif (
            cw >= width * 0.25
            and area >= max(120, int(total_pixels * 0.25))
        ):
            # 真实谱线通常形成一个横跨绘图区的连续主体；参考棒图中的
            # 标签、刻度与孤立噪点不会有这样的宽幅主体。记录该主体用于
            # 后续保护，避免把“主曲线 + 若干零散竖峰碎片”误当作纯参考棒。
            dominant_non_stick_pixels = max(dominant_non_stick_pixels, area)
    if len(sticks) < 3:
        return None
    tolerance = max(4.0, height * 0.025)
    best_group: list[tuple[int, int, int, int, int, int]] = []
    for candidate in sticks:
        bottom = float(candidate[-1])
        group = [
            item for item in sticks
            if abs(float(item[-1]) - bottom) <= tolerance
        ]
        if len(group) > len(best_group):
            best_group = group
    if len(best_group) < 3:
        return None
    left = min(item[0] for item in best_group)
    right = max(item[0] + item[2] for item in best_group)
    if float(right - left) < width * 0.15:
        return None
    stick_pixels = sum(item[4] for item in best_group)
    pixel_fraction = float(stick_pixels) / max(1, total_pixels)
    # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 同一张参考相 XRD 常把“红色参考棒”和“红色晶体结构插图原子”分到
    # 同一个色簇。整张色簇的 pixel_fraction 会被上方插图稀释到 0.45 以下，
    # 于是明明贴底成组、间距规则的参考棒整组消失。对竖直位置已经限定在
    # 下半区的候选组，额外检查其在底部带内的占比：真实曲线的大段像素会
    # 留在底部带并拉低占比，所以不会把普通谱线当成参考棒。
    lower_band_top = max(0, int(round(height * 0.55)))
    lower_band_pixels = int(binary[lower_band_top:].sum())
    lower_band_stick_fraction = float(stick_pixels) / max(
        1,
        lower_band_pixels,
    )
    # 只有当参考棒占据掩膜的主要像素时才允许把整个掩膜解释为参考棒。
    # 旧逻辑只要凑够 8 根窄竖块就丢弃整条曲线，实际会把连续谱线旁的
    # 噪声碎片、文字笔画或小峰误认成参考相，造成整条真实曲线消失。
    if dominant_non_stick_pixels >= max(120, int(total_pixels * 0.35)):
        return None
    bottom_band_supported = bool(
        lower_band_pixels > 0
        and lower_band_stick_fraction >= 0.55
    )
    if pixel_fraction < 0.45 and not bottom_band_supported:
        return None
    baseline_y = float(np.median([item[-1] - 1 for item in best_group]))
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 有些图把参考相画成“连续基线 + 竖棒”的完整谱线，另一些图只在底部放
    # 一排孤立 PDF 反射棒。仅凭 stick_count 无法区分二者，因此统计参考棒
    # 横向范围内基线附近是否存在连续像素，作为是否属于独立参考谱的几何证据。
    baseline_band = max(2, int(round(height * 0.012)))
    baseline_top = max(0, int(round(baseline_y)) - baseline_band)
    baseline_bottom = min(
        height,
        int(round(baseline_y)) + baseline_band + 1,
    )
    baseline_occupied = (
        binary[baseline_top:baseline_bottom, left:right].any(axis=0)
        if right > left else np.zeros(0, dtype=bool)
    )
    baseline_coverage = float(np.mean(baseline_occupied)) if len(
        baseline_occupied
    ) else 0.0
    occupied_columns = np.flatnonzero(baseline_occupied)
    span_columns = int(right - left)
    if len(occupied_columns) >= 2:
        baseline_gap_fraction = float(max(
            int(occupied_columns[0]),
            span_columns - 1 - int(occupied_columns[-1]),
            int(np.diff(occupied_columns).max()),
        )) / max(1, span_columns)
    elif len(occupied_columns) == 1:
        baseline_gap_fraction = 1.0
    else:
        baseline_gap_fraction = 1.0
    continuous_baseline = bool(
        baseline_coverage >= 0.20
        and baseline_gap_fraction <= 0.20
    )
    # 每列若有竖棒像素则取棒顶，否则沿同一基线连接；这样输出既保留全部
    # 参考峰位，也保持单调、连续的 x 轴覆盖，兼容后续坐标标定与导出。
    points: list[list[float]] = []
    for x in range(max(0, left), min(width, right)):
        ys = np.flatnonzero(binary[:, x] > 0)
        y_value = float(ys.min()) if len(ys) else baseline_y
        points.append([float(x), y_value])
    if len(points) < 8:
        return None
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 除用于可视化的包络点外，额外保留每根参考棒的中心 x 像素。参考棒是
    # PDF/JCPDS 相位的反射位置标记，不是实验/模拟曲线，后续只能进入
    # reference_stick_patterns 元数据，不能再参与样本曲线计数。
    stick_positions_px = sorted(
        round(float(item[0] + item[2] / 2.0), 2)
        for item in best_group
    )
    return {
        "points": points,
        "trace_kind": "reference_sticks",
        "stick_count": len(best_group),
        "stick_positions_px": stick_positions_px,
        "baseline_y": round(float(baseline_y), 2),
        "baseline_coverage": round(float(baseline_coverage), 4),
        "baseline_max_gap_fraction": round(
            float(baseline_gap_fraction),
            4,
        ),
        "pixel_fraction": round(float(pixel_fraction), 4),
        "lower_band_pixel_fraction": round(
            float(lower_band_stick_fraction),
            4,
        ),
        "lower_band_top": lower_band_top,
        "continuous_baseline": continuous_baseline,
        "x_span_px": int(right - left),
    }


def _has_reference_legend(series_labels: list[str] | None) -> bool:
    """判断图例是否明确把参考棒标为独立数据系列。

    ##20261217 qing.zhou [PROJECT-ONLY]
    仅凭红色竖棒不能断言必须计入曲线数；论文也常把无图例的 PDF 卡号写在
    曲线底部。只有图例/OCR 文本明确出现 JCPDS、ICDD、PDF#、参考相或标准
    模拟谱等术语时，才把参考棒作为独立序列保留。
    """
    text = " ".join(str(value or "") for value in (series_labels or []))
    return bool(re.search(
        r"(?:jcpds|icdd|icsd|pdf\s*#?|reference|standard|simulated|calculated|calc\.?|参考相|标准谱|模拟谱)",
        text,
        re.IGNORECASE,
    ))


def estimate_curve_count(
    roi: np.ndarray,
    n_curves_hint: int | None = None,
    exclude_boxes: list[list[float]] | None = None,
    *,
    strip_horizontal_runners: bool = True,
    horizontal_runner_rows: list[int] | None = None,
) -> dict[str, Any]:
    """Use colour/hue evidence for a fast deterministic curve-count prior.

    VLM count is useful when curves share a colour, but it frequently double
    counts scatter markers or misses thin fitted components.  Colour/hue
    evidence is deterministic and usually resolves both cases on scientific
    plots; callers can fall back to the VLM prior when confidence is low.
    """
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    value = hsv[:, :, 2]
    foreground = (value < 252) & (gray < 248)
    raw_colored = foreground & _chromatic_mask(
        roi,
        hsv,
        min_saturation=55,
        min_chroma=18,
    )
    colored, _ = _suppress_dark_edge_fringes(
        roi,
        hsv,
        gray,
        foreground,
        raw_colored,
    )
    achromatic = foreground & ~colored & (gray < 175) & (value < 245)
    # 灰度填充谱同时包含深色轮廓与中灰填充边界；颜色估计阶段预先识别，
    # 避免后续只返回一条曲线或让计数先验覆盖真实结构。
    gray_split = _split_filled_achromatic_mask(achromatic, gray)
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # First accept full-width conventional components on the original mask:
    # this preserves a monochrome XPS curve even when vertical orbital labels
    # sit across it.  Only when no conventional component exists do we retry
    # on a text-excluded mask, so dispersed black labels in a coloured plot
    # (Al 2p, O 1s deconvolution) are not stitched into a fake black trace.
    text_box_mask = _local_box_mask(gray.shape, exclude_boxes)
    hue_peaks = _circular_hue_peaks(
        hsv[:, :, 0][colored],
        int(colored.sum()),
    )
    achromatic_for_count, _ = _remove_edge_axis_runners(
        achromatic.astype(np.uint8),
        support_mask=foreground,
    )
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 堆叠 XRD/Raman 的子图分隔线也是横跨全图的细直横线。旧逻辑只清理
    # 贴边坐标轴，分隔线因此被计入 dark_traces，先得到一个偏大的 K，再
    # 把真实曲线按该 K 横切。这里复用通用横线清理；若整张图只有一条
    # 平坦数据线，清理函数自身会保留它。
    if strip_horizontal_runners:
        achromatic_for_count, removed_rows = (
            _strip_straight_horizontal_runners(achromatic_for_count)
        )
        if horizontal_runner_rows is not None:
            horizontal_runner_rows.extend(removed_rows)
    dark_traces = _spanning_achromatic_components(
        achromatic_for_count,
        allow_fallback=False,
    )
    if dark_traces == 0:
        text_free_achromatic, _ = _remove_edge_axis_runners(
            (achromatic & ~text_box_mask).astype(np.uint8),
            support_mask=foreground,
        )
        if strip_horizontal_runners:
            text_free_achromatic, removed_rows = (
                _strip_straight_horizontal_runners(text_free_achromatic)
            )
            if horizontal_runner_rows is not None:
                horizontal_runner_rows.extend(removed_rows)
        dark_traces = _spanning_achromatic_components(
            text_free_achromatic,
        )
    hue_count = len(hue_peaks)
    include_achromatic = bool(dark_traces > 0)
    if hue_count > 0 and n_curves_hint is not None:
        # 色相证据是最强先验；VLM 提示只用于“同色堆叠曲线”的补充，不能用
        # 一个偏小的 VLM 计数把已经检测到的黑色曲线删掉。
        include_achromatic = bool(dark_traces > 0)
    achromatic_estimate = 2 if gray_split is not None else (1 if dark_traces else 0)
    if hue_count > 0:
        estimated = hue_count + achromatic_estimate
    else:
        estimated = 2 if gray_split is not None else dark_traces
    if estimated <= 0:
        confidence = 0.0
        basis = "insufficient_colour_evidence"
    elif hue_count == 0 and gray_split is not None:
        estimated = 2
        confidence = 0.86
        basis = "filled_achromatic_dark_and_gray_split"
    elif hue_count == 0:
        # A monochrome plot almost always contains one measured spectrum even
        # when filled areas, annotation text or scatter markers visually look
        # like extra lines.  A noisy VLM count must not split it into fragments.
        estimated = max(1, dark_traces)
        confidence = 0.84 if dark_traces == 1 else 0.92
        basis = "single_or_stacked_achromatic_traces"
    else:
        confidence = min(0.96, 0.72 + 0.03 * hue_count)
        basis = "hue_peaks_plus_achromatic_trace"
    return {
        "count": int(estimated),
        "confidence": round(float(confidence), 4),
        "basis": basis,
        "hue_group_count": hue_count,
        "achromatic_trace_count": (
            2 if gray_split is not None else int(dark_traces)
        ),
        "include_achromatic": include_achromatic,
    }


def _split_parallel_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Separate two same-colour traces with persistent vertical separation.

    XPS deconvolution panels commonly draw both the measured envelope and the
    fitted baseline in red. A single hue mask then contains two runs in most
    columns: the upper envelope and the lower baseline. Splitting by the
    median y (the old fallback) cuts both traces into left/right halves, which
    is not a valid extraction. Here each column either contributes its
    bottommost run to the lower trace and the remaining runs to the upper
    trace, or (where the curves touch) contributes its single run to both.
    """
    height, width = mask.shape[:2]
    if width <= 0 or height <= 0 or int(mask.sum()) < 40:
        return None
    columns: list[list[np.ndarray]] = []
    separated: list[tuple[int, float, float]] = []
    minimum_gap = max(8.0, height * 0.08)
    for x in range(width):
        runs = _column_runs(np.where(mask[:, x] > 0)[0])
        columns.append(runs)
        if len(runs) >= 2:
            gap = float(runs[-1].min() - runs[0].max())
            if gap >= minimum_gap:
                separated.append((
                    x,
                    float(runs[0].mean()),
                    float(runs[-1].mean()),
                ))
    if len(separated) < max(10, int(width * 0.18)):
        return None

    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # The old splitter copied every single-run column into *both* branches.
    # O 1s deconvolution fits draw a yellow cumulative curve over a pale olive
    # baseline; where the baseline was covered by an annotation (or the curve
    # was covered by the red measured trace), the lone remaining stroke was
    # duplicated onto the other branch.  Skeleton tracing then jumped between
    # the upper peak and lower baseline, producing a vertical staircase.
    # Interpolate the two branch positions from genuinely separated columns and
    # assign a lone run only to the nearest continuous branch.  Assign it to
    # both only when the two branches really coincide.
    separated_x = np.asarray([item[0] for item in separated], dtype=float)
    upper_reference = np.interp(
        np.arange(width, dtype=float),
        separated_x,
        np.asarray([item[1] for item in separated], dtype=float),
    )
    lower_reference = np.interp(
        np.arange(width, dtype=float),
        separated_x,
        np.asarray([item[2] for item in separated], dtype=float),
    )
    assignment_tolerance = max(8.0, height * 0.075)
    shared_tolerance = max(6.0, height * 0.05)
    upper = np.zeros_like(mask, dtype=np.uint8)
    lower = np.zeros_like(mask, dtype=np.uint8)
    for x, runs in enumerate(columns):
        if not runs:
            continue
        if len(runs) >= 2:
            gap = float(runs[-1].min() - runs[0].max())
            if gap >= minimum_gap:
                # Topmost = upper branch, bottommost = lower branch.  Middle
                # runs are arrow/text fragments or another overlaid trace and
                # must not pollute either branch.
                upper[runs[0], x] = 1
                lower[runs[-1], x] = 1
            else:
                # Fragmented anti-aliasing of a single touching stroke.
                for run in runs:
                    upper[run, x] = 1
                    lower[run, x] = 1
            continue

        run = runs[0]
        y_center = float(run.mean())
        upper_distance = abs(y_center - float(upper_reference[x]))
        lower_distance = abs(y_center - float(lower_reference[x]))
        branches_close = (
            abs(float(upper_reference[x] - lower_reference[x]))
            <= 2.0 * shared_tolerance
        )
        if branches_close and min(upper_distance, lower_distance) <= (
            assignment_tolerance
        ):
            upper[run, x] = 1
            lower[run, x] = 1
        elif upper_distance <= lower_distance and upper_distance <= (
            assignment_tolerance
        ):
            upper[run, x] = 1
        elif lower_distance <= assignment_tolerance:
            lower[run, x] = 1
    if int(upper.sum()) < 20 or int(lower.sum()) < 20:
        return None
    return upper, lower


def _longest_binary_run(values: np.ndarray) -> int:
    """Return the longest contiguous true run in a 1-D boolean sequence."""
    if not len(values):
        return 0
    padded = np.r_[False, values.astype(bool), False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    if not len(edges):
        return 0
    return int(np.max(edges[1::2] - edges[::2]))


def _horizontal_row_group_core(
    binary: np.ndarray,
    group: list[int],
) -> list[int]:
    """Return rows that actually carry the horizontal stroke in a detected band.

    5 px 邻域带为了容忍 JPEG 抗锯齿会向真实横线两侧多报若干行，但“每一行
    只有 1/3 像素交错”的细线本身也需要整组删除。按组内实际前景像素数筛选
    可以处理交错抗锯齿，但会把紧贴分隔线的真实谱线基线一起吞掉：曲线单行
    虽然覆盖率高，像素却是断续的。先检查组内是否存在“单行连续长横线”，
    存在时以它作为水平轴锚点，只删除锚点覆盖的连续行；不存在时再回退到
    像素数判定，保留对交错抗锯齿细线的兼容。
    """
    if not group:
        return []
    first, last = int(group[0]), int(group[-1])
    counts = binary[first:last + 1, :].sum(axis=1).astype(float)
    peak = float(counts.max()) if len(counts) else 0.0
    if peak <= 0.0:
        return []
    width = int(binary.shape[1])
    longest_runs = np.asarray([
        _longest_binary_run(binary[first + offset, :] > 0)
        for offset in range(len(counts))
    ], dtype=float)
    peak_run = float(longest_runs.max()) if len(longest_runs) else 0.0
    # 真正的横轴/分隔线会有一到多行连续横跨大部分图宽；紧贴其上的真实谱线
    # 虽然总像素数也很高，但单行被峰谷/噪声打断，最长连续段显著更短。
    # 交错抗锯齿线（每行只有零散像素）没有这种锚点，因此不会进入该分支。
    anchor_threshold = max(
        float(width) * 0.35,
        peak_run * 0.50,
    )
    anchors = [
        first + offset
        for offset, (count, run) in enumerate(zip(counts, longest_runs))
        if count >= peak * 0.50 and run >= anchor_threshold
    ]
    if anchors and peak_run >= float(width) * 0.35:
        # 组内夹在两条强锚点行之间的抗锯齿行属于同一根横线；锚点外的
        # 断续行则是紧邻分隔线的真实谱线，不能一并删除。
        return list(range(min(anchors), max(anchors) + 1))
    threshold = max(1.0, peak * 0.50)
    core = [
        first + offset
        for offset, count in enumerate(counts)
        if float(count) >= threshold
    ]
    return core or [int(round(float(np.median(group))))]


def _full_width_horizontal_row_groups(
    binary: np.ndarray,
    *,
    min_row_width_ratio: float,
) -> list[list[int]]:
    """Locate horizontal rows using a 5 px anti-alias tolerant vertical band."""
    height, width = binary.shape[:2]
    full_width_rows: list[int] = []
    for row in range(height):
        top = max(0, row - 2)
        bottom = min(height, row + 3)
        band = binary[top:bottom, :].any(axis=0)
        if _longest_binary_run(band) >= width * float(min_row_width_ratio):
            full_width_rows.append(row)
    if not full_width_rows:
        return []
    groups: list[list[int]] = [[full_width_rows[0]]]
    for row in full_width_rows[1:]:
        if row <= groups[-1][-1] + 1:
            groups[-1].append(row)
        else:
            groups.append([row])
    # 5 px 带的并集可能把一条缓慢起伏的曲线（例如堆叠 XRD 的宽峰基线）
    # 误拼成整宽横线。真正的水平分隔线/轴线，缩小到核心行后仍应连续横跨；
    # 曲线在核心行并集中会被峰谷截断。因此用同一宽度阈值复核核心并集。
    verified: list[list[int]] = []
    # JPEG 清框后常只剩原轴线的 75%~78% 连续残段；核心复核略放宽到
    # 检测阈值的 90%。缓慢起伏曲线在核心行并集里通常只有 40%~50%，
    # 两者之间仍有明确间隔，不会把真实基线当成横轴。
    cutoff = width * float(min_row_width_ratio) * 0.90
    for group in groups:
        core = _horizontal_row_group_core(binary, group)
        if not core:
            continue
        # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
        # 密噪声 XRD/Raman 谱带在若干行里也会出现很长的连续暗像素，
        # 5 px 邻域带会把整段谱带误拼成“全宽水平线”。真正需要删除的
        # 是独立、薄的坐标轴或子图分隔线；若候选核心行本身较厚，且其
        # 上下紧邻区域在多数列同样有前景像素，说明它位于一条有厚度的
        # 数据谱带内部，不能整行擦除以避免把真实曲线截成上下两段。
        height = int(binary.shape[0])
        width = int(binary.shape[1])
        core_top = int(min(core))
        core_bottom = int(max(core))
        above = binary[max(0, core_top - 3):core_top, :].any(axis=0)
        below = binary[core_bottom + 1:min(height, core_bottom + 4), :].any(axis=0)
        supported_columns = np.flatnonzero(
            above
            | below
            | binary[core_top:core_bottom + 1, :].any(axis=0)
        )
        # 邻域覆盖只用来判断候选横线是否“嵌在有厚度的数据谱带中”，
        # 因此使用固定的 35% 支持宽度，而不是把横轴自身的全宽阈值
        # 机械复用到邻域行上。
        if len(supported_columns) >= width * 0.35:
            above_ratio = float(above[supported_columns].mean())
            below_ratio = float(below[supported_columns].mean())
            thick_core = (core_bottom - core_top + 1) >= max(
                6,
                int(round(height * 0.015)),
            )
            if (
                (thick_core and above_ratio >= 0.25 and below_ratio >= 0.25)
                or (above_ratio >= 0.55 and below_ratio >= 0.55)
            ):
                continue
        core_band = binary[core, :].any(axis=0)
        if _longest_binary_run(core_band) >= cutoff:
            verified.append(group)
    return verified


def _strip_straight_horizontal_runners(
    mask: np.ndarray,
    *,
    min_row_width_ratio: float = 0.70,
    min_component_width_ratio: float = 0.78,
) -> tuple[np.ndarray, list[int]]:
    """移除横跨全图的直线分隔框，但保留真实平坦曲线。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    多面板堆叠谱图常在子图之间画一条全宽细横线。旧实现把这条线当成一条
    黑色曲线：多条曲线先被全局 y 分簇，横线又混入各层掩膜，最终出现
    “曲线跳到分隔线再跳回来”的漏线与粘连。这里只删除零起伏、薄且全宽的
    独立连通域；若整张图只有这样的平坦轨迹，则视为真实数据并保留。
    """
    binary = (mask > 0).astype(np.uint8)
    if not binary.any():
        return binary, []
    height, width = binary.shape[:2]
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 连通域级判断只能删除完全独立的横线；堆叠谱的基线/分隔轴经常通过
    # 刻度、竖框或曲线端点连成一个大组件，最终仍会混入曲线。先做行级
    # 检测：只认“连续像素接近整图宽”的薄行，并在删除后仍存在至少一个
    # 宽轨迹时才生效。这样能清掉子图分隔轴，同时保留只有一条平坦数据线
    # 的合法谱图。
    # JPEG 细横线或抗锯齿基线常在两三行之间交替，单行最长连续段会低于
    # 阈值。改用 5 px 纵向邻域带检测：只要该带内存在接近全宽的连续水平
    # 结构，就把同一带中的像素一起视为候选横线。是否真的删除仍由下方
    # “删除后必须留下宽幅曲线”保护条件决定，避免误删唯一一条平坦数据线。
    band_groups = _full_width_horizontal_row_groups(
        binary,
        min_row_width_ratio=min_row_width_ratio,
    )
    row_removed_rows: list[int] = []
    if band_groups:
        candidate = binary.copy()
        for group in band_groups:
            # 5 px 纵向邻域带用于检出抗锯齿横线，但两端天然多包了 2 px 邻域。
            # 删除时必须只回退到检测带的核心，不能再次向外扩散；否则紧贴坐标轴
            # 上方的真实数据基线也会被一起擦掉，形成“曲线从某列突然开始”的断头。
            core_rows = _horizontal_row_group_core(binary, group)
            if not core_rows:
                continue
            candidate[core_rows[0]:core_rows[-1] + 1, :] = 0
        residual_count, _, residual_stats, _ = cv2.connectedComponentsWithStats(
            candidate,
            connectivity=8,
        )
        minimum_residual = max(60, int(height * width * 0.0006))
        residual_parts: list[tuple[int, int, int]] = []
        for index in range(1, residual_count):
            area = int(residual_stats[index, cv2.CC_STAT_AREA])
            cw = int(residual_stats[index, cv2.CC_STAT_WIDTH])
            ch = int(residual_stats[index, cv2.CC_STAT_HEIGHT])
            # 去掉横线后，真实谱图可能被峰谷拆成多个宽组件，不能只要求
            # 单个组件覆盖 42% 图宽。筛掉文字/小噪声后，只要这些曲线组件
            # 联合覆盖足够宽、且最大组件有明确曲线尺度，就视为可删除基线。
            if (
                area >= minimum_residual
                and cw >= width * 0.04
                and ch >= height * 0.035
            ):
                left = int(residual_stats[index, cv2.CC_STAT_LEFT])
                residual_parts.append((left, left + cw, cw))
        residual_curve = False
        if residual_parts:
            residual_left = min(part[0] for part in residual_parts)
            residual_right = max(part[1] for part in residual_parts)
            largest_width = max(part[2] for part in residual_parts)
            residual_curve = bool(
                (residual_right - residual_left) >= width * 0.55
                and largest_width >= width * 0.15
            )
        if residual_curve:
            binary = candidate
            row_removed_rows = sorted({
                int(round(float(np.median(group))))
                for group in band_groups
            })

    def _line_centers(values: list[int]) -> list[int]:
        if not values:
            return []
        groups: list[list[int]] = [[values[0]]]
        for value in values[1:]:
            if value <= groups[-1][-1] + 1:
                groups[-1].append(value)
            else:
                groups.append([value])
        return sorted({
            int(round(float(np.median(group)))) for group in groups
        })

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    runner_indices: list[int] = []
    curve_indices: list[int] = []
    minimum_area = max(60, int(height * width * 0.0006))
    for index in range(1, count):
        cw = int(stats[index, cv2.CC_STAT_WIDTH])
        ch = int(stats[index, cv2.CC_STAT_HEIGHT])
        area = int(stats[index, cv2.CC_STAT_AREA])
        if cw < width * float(min_component_width_ratio) or area < minimum_area:
            continue
        region = labels == index
        columns = np.flatnonzero(region.any(axis=0))
        if len(columns) < 3:
            continue
        medians = np.asarray([
            float(np.median(np.flatnonzero(region[:, x])))
            for x in columns
        ], dtype=float)
        straightness = float(
            np.percentile(medians, 98) - np.percentile(medians, 2)
        )
        thickness = float(area) / max(1, len(columns))
        is_runner = bool(
            straightness <= max(2.0, height * 0.006)
            and thickness <= max(8.0, height * 0.025)
        )
        if is_runner:
            runner_indices.append(index)
        else:
            curve_indices.append(index)
    if not runner_indices or not curve_indices:
        return binary, _line_centers(row_removed_rows)
    cleaned = binary.copy()
    for index in runner_indices:
        cleaned[labels == index] = 0
    rows = _line_centers(row_removed_rows)
    for index in runner_indices:
        ys, _ = np.where(labels == index)
        if len(ys):
            rows.append(int(round(float(np.median(ys)))))
    rows = sorted(set(rows))
    return cleaned, rows


def _remove_edge_axis_runners(
    mask: np.ndarray,
    *,
    support_mask: np.ndarray | None = None,
    edge_fraction: float = 0.12,
    min_width_ratio: float = 0.85,
) -> tuple[np.ndarray, list[int]]:
    """只清理贴近绘图区上下边缘的长轴线，避免误删图内平坦数据曲线。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    之前的全局横线清理会把 EIS 平坦数据线、XRD 参考相基线和彩色曲线水平段
    一并删掉，造成曲线数减少。坐标轴通常紧贴 ROI 上/下边缘且接近全宽；
    这里先把候选横线识别出来，但只回写位于边缘带的像素，其他位置保持原样。
    """
    binary = (mask > 0).astype(np.uint8)
    if not binary.any():
        return binary, []
    height, width = binary.shape[:2]
    analysis_mask = (
        (support_mask > 0).astype(np.uint8)
        if support_mask is not None and support_mask.shape == mask.shape
        else binary
    )
    _, rows = _strip_straight_horizontal_runners(
        analysis_mask,
        min_row_width_ratio=float(min_width_ratio),
        min_component_width_ratio=float(min_width_ratio),
    )
    if not rows:
        return binary, []
    band = max(6, int(round(height * float(edge_fraction))))
    edge_rows = [
        int(row)
        for row in rows
        if 0 <= int(row) < height
        and (int(row) < band or int(row) >= height - band)
    ]
    if not edge_rows:
        return binary, []
    # 轴线通常有 2~4 px JPEG 抗锯齿厚度。不能再围绕中心行扩成 row±2：
    # 检测阶段已经向上下各看过 2 px，这里只回退到实际被判定为轴线的核心
    # 行；找不到对应行组时才删除中心行本身。这样紧贴轴线的真实基线不会被
    # 第二次扩散误删。
    row_groups = _full_width_horizontal_row_groups(
        (analysis_mask > 0).astype(np.uint8),
        min_row_width_ratio=float(min_width_ratio),
    )
    group_cores = [
        (
            int(round(float(np.median(group)))),
            _horizontal_row_group_core((analysis_mask > 0).astype(np.uint8), group),
        )
        for group in row_groups
    ]
    remove_rows: set[int] = set()
    for edge_row in edge_rows:
        matched_cores = [
            core
            for center, core in group_cores
            if abs(center - int(edge_row)) <= 1
        ]
        if matched_cores:
            for core in matched_cores:
                remove_rows.update(int(row) for row in core)
        else:
            remove_rows.add(int(edge_row))
    # ##20261218 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 整图前景支持掩膜会把贴近底边、与其余彩色谱线同行的真实黑线基线
    # 一并识别成“边缘横轴”。若待清理的 achromatic 连通域同时跨越足够宽
    # 的 x 范围且有明显 y 起伏，它是峰/谱线骨架而不是独立轴线，不能擦除。
    # 只保护这类宽幅非平直连通域；独立的细轴线仍按原规则删除。
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    minimum_curve_width = max(20, int(round(width * 0.45)))
    minimum_curve_height = max(8, int(round(height * 0.04)))
    edge_top = min(edge_rows) - 2
    edge_bottom = max(edge_rows) + 2
    protected_curve = np.zeros_like(binary, dtype=bool)
    for index in range(1, component_count):
        cw = int(stats[index, cv2.CC_STAT_WIDTH])
        ch = int(stats[index, cv2.CC_STAT_HEIGHT])
        top = int(stats[index, cv2.CC_STAT_TOP])
        if (
            cw >= minimum_curve_width
            and ch >= minimum_curve_height
            and top <= edge_bottom
            and top + ch - 1 >= edge_top
        ):
            protected_curve |= labels == index
    row_mask = np.zeros_like(binary, dtype=bool)
    for row in remove_rows:
        row_mask[row, :] = True
    removed_axis = (binary > 0) & row_mask & (~protected_curve)
    if not removed_axis.any():
        return binary, []
    output = binary.copy()
    output[removed_axis] = 0
    return output, sorted(set(edge_rows))


def _trace_stacked_run_path(
    shape: tuple[int, int],
    runs_by_column: list[list[np.ndarray]],
    *,
    vertical_bias: float,
    excluded_runs: dict[int, list[tuple[int, int]]] | None = None,
    trace_side: str = "upper",
) -> tuple[np.ndarray, dict[int, list[tuple[int, int]]]] | None:
    """在逐列连续像素段上追踪一条可跨越缺墨和陡峰的谱线。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    旧方案有两个互相牵制的问题：

    1. 每个有墨列强制选一个 run，虚线缺墨时会跳到相邻实线再跳回来；
    2. 若完全允许等待，强峰处的陡升/陡降又会被当成“等一等更便宜”，
       导致实线在峰区横向穿过、峰顶丢失。

    本实现把状态写成“当前预测 y + 局部斜率”，在每列把候选连续段裁剪成
    扣除已分配轨迹后的剩余区间，并按以下通用规则推进：

    - 预测位置附近有自身候选时，在当前连续段内取离预测最近的点，保留
      陡峭峰段的连续性，而不是把整段竖直笔画复制给多条轨迹；
    - 细线段只在较小邻域内接受，长竖直段可放宽匹配距离，因为真实峰坡在
      单列里本来就会跨越多个像素；
    - 附近没有自身墨迹时才等待，等待期间保留并缓慢衰减斜率，使虚线/点线
      下一段墨迹能接回自身轨迹；
    - 反向回溯先恢复已选连续段，再复用 ``skeleton_curve`` 的峰顶/分位中心
      估计；这样陡峭 XRD/Raman 峰在长竖直笔画中仍能取到真实峰尖，而不会
      被“预测点始终留在旧高度”抹平。最终每条轨迹只保留约 2 px 中心线和
      ``excluded_runs`` 窄邻域，供下一条轨迹排除。两条线在同一条长竖段中
      相交时，第二条线仍能使用竖段中属于自己的另一部分。

    ``vertical_bias`` 仅用于稳定选择起始层，不读取图型、文件名或固定坐标。
    """
    height, width = shape
    if height <= 0 or width <= 0:
        return None

    def subtract_intervals(
        intervals: list[tuple[int, int]],
        blocked: list[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """从候选连续段中扣除上一条轨迹已经占用的窄中心带。"""
        output = list(intervals)
        for block_start, block_end in blocked:
            remaining: list[tuple[int, int]] = []
            for start, end in output:
                if block_end < start or block_start > end:
                    remaining.append((start, end))
                    continue
                if start < block_start:
                    remaining.append((start, min(end, block_start - 1)))
                if end > block_end:
                    remaining.append((max(start, block_end + 1), end))
            output = remaining
        return [(start, end) for start, end in output if end >= start]

    # 已分配轨迹只占一条窄中心带；标线宽 2~5 px 时，±2~3 px 足以阻止
    # 串线，同时保留同列长竖段中另一条曲线的可用部分。
    exclusion_radius = max(2, int(round(height * 0.003)))
    active_intervals: dict[int, list[tuple[int, int]]] = {}
    for x, runs in enumerate(runs_by_column):
        blocked = (
            excluded_runs.get(x, [])
            if excluded_runs is not None
            else []
        )
        intervals: list[tuple[int, int]] = []
        for run in runs:
            if not len(run):
                continue
            start = int(run.min())
            end = int(run.max())
            intervals.extend(subtract_intervals([(start, end)], blocked))
        if intervals:
            active_intervals[x] = intervals

    if len(active_intervals) < max(8, int(round(width * 0.30))):
        return None

    band_height = max(8.0, height * 0.03)
    band_count = max(1, int(np.ceil(height / band_height)))
    beam_width = max(48, min(96, int(np.ceil(height / 20.0))))
    max_slope = max(2.0, height * 0.15)
    base_match_limit = max(8.0, height * 0.08)
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 竖直峰段允许比普通曲线略宽的纵向匹配，以跨过抗锯齿/遮挡造成的
    # 小缺口。阈值和匹配余量都按图像高度归一化；该版本经过代表面板回归
    # 验证，过紧会把真实峰误判为缺口并把曲线截断，过宽则会串到相邻层。
    long_run_threshold = max(4, int(round(height * 0.012)))
    long_match_limit = max(base_match_limit, height * 0.42)
    wait_cost = max(0.25, height * 0.00045)
    observe_reward = max(2.5, height * 0.006)
    start_cost = max(4.0, height * 0.010)
    # 状态：(累计代价, 当前 y, 局部斜率, 观测列数, 回溯节点)
    # 回溯节点：(x, run_start, run_end, previous_node)，保存选中的连续段。
    states: list[tuple[float, float, float, int, tuple | None]] = []
    max_y = float(height - 1)
    for x in range(width):
        intervals = active_intervals.get(x)
        if not intervals:
            if not states:
                continue
            # 空列统一等待；斜率缓慢衰减，避免把虚线微小倾斜外推过头。
            waited: list[tuple[float, float, float, int, tuple | None]] = []
            for cost, y, slope, observed_count, node in states:
                next_y = y + slope
                if next_y < 0.0:
                    next_y = 0.0
                elif next_y > max_y:
                    next_y = max_y
                waited.append((
                    cost + wait_cost,
                    next_y,
                    slope * 0.90,
                    observed_count,
                    node,
                ))
            states = waited
            continue

        candidates: list[
            tuple[float, float, float, int, tuple | None]
        ] = []
        for cost, y, slope, observed_count, node in states:
            predicted = y + slope
            if predicted < 0.0:
                predicted = 0.0
            elif predicted > max_y:
                predicted = max_y
            near: list[tuple[int, int, float]] = []
            for start, end in intervals:
                run_length = end - start + 1
                match_limit = (
                    long_match_limit
                    if run_length >= long_run_threshold
                    else base_match_limit
                )
                distance = (
                    0.0
                    if start <= predicted <= end
                    else min(abs(start - predicted), abs(end - predicted))
                )
                if distance <= match_limit:
                    near.append((start, end, distance))
            if not near:
                # 虚线缺墨列：附近没有自身候选，保持预测并等待下一段。
                candidates.append((
                    cost + wait_cost,
                    predicted,
                    slope * 0.90,
                    observed_count,
                    node,
                ))
                continue
            for start, end, distance in near:
                target = predicted
                if target < start:
                    target = float(start)
                elif target > end:
                    target = float(end)
                raw_slope = target - y
                if raw_slope < -max_slope:
                    raw_slope = -max_slope
                elif raw_slope > max_slope:
                    raw_slope = max_slope
                new_slope = 0.70 * slope + 0.30 * raw_slope
                if new_slope < -max_slope:
                    new_slope = -max_slope
                elif new_slope > max_slope:
                    new_slope = max_slope
                candidates.append((
                    # 逐列仍只按预测位置、连续段距离和观测收益计费。纵向偏好
                    # 只用于起始层选择；每列都加偏好会在峰区把轨迹锁死在错误
                    # 层，反而造成相邻曲线换轨。
                    cost
                    + 0.06 * distance
                    - observe_reward,
                    target,
                    new_slope,
                    observed_count + 1,
                    (x, start, end, node),
                ))

        # 允许轨迹从任意通墨列开始；起始代价只防止零散短片段占优。
        for start, end in intervals:
            center = 0.5 * (start + end)
            candidates.append((
                start_cost + float(vertical_bias) * center - observe_reward,
                center,
                0.0,
                1,
                (x, start, end, None),
            ))

        # 同一 (y, 斜率) 桶只保留最低代价，防止大量近似历史占满束。
        best: dict[
            tuple[int, int],
            tuple[float, float, float, int, tuple | None],
        ] = {}
        for state in candidates:
            key = (
                int(round(state[1] / 3.0)),
                int(round(state[2] * 2.0)),
            )
            previous = best.get(key)
            if previous is None or state[0] < previous[0]:
                best[key] = state
        ordered = sorted(best.values(), key=lambda item: item[0])

        # 先给每个纵向带保留最优状态，再按全局代价补齐，保证强峰或密集
        # 注释区不会把所有其他层的候选挤出束。
        chosen: list[tuple[float, float, float, int, tuple | None]] = []
        chosen_indices: set[int] = set()
        seen_bands: set[int] = set()
        for index, state in enumerate(ordered):
            band = int(state[1] // band_height)
            if band < 0:
                band = 0
            elif band >= band_count:
                band = band_count - 1
            if band in seen_bands:
                continue
            seen_bands.add(band)
            chosen_indices.add(index)
            chosen.append(state)
            if len(chosen) >= beam_width:
                break
        if len(chosen) < beam_width:
            for index, state in enumerate(ordered):
                if index in chosen_indices:
                    continue
                chosen.append(state)
                if len(chosen) >= beam_width:
                    break
        states = chosen

    minimum_observations = max(8, int(round(width * 0.20)))
    feasible = [
        state for state in states
        if state[3] >= minimum_observations
    ]
    if not feasible:
        return None
    selected_state = min(feasible, key=lambda item: item[0])
    node = selected_state[4]
    if node is None:
        return None

    # 先恢复真实连续段，再调用同一个骨架估计器，保留研究者肉眼看到的峰顶。
    # 这一步避免在 DP 内提前压平竖直峰段，也避免把竖直峰段整段复制成曲线。
    run_mask = np.zeros(shape, dtype=np.uint8)
    observed_columns: set[int] = set()
    selected_intervals: dict[int, tuple[int, int]] = {}
    while node is not None:
        x, start, end, previous_node = node
        if 0 <= x < width:
            run_mask[max(0, int(start)):min(height, int(end) + 1), x] = 1
            observed_columns.add(x)
            selected_intervals[x] = (int(start), int(end))
        node = previous_node
    if not observed_columns:
        return None
    center_points = skeleton_curve(
        run_mask,
        min_coverage=0.10,
        trace_side=trace_side,
    )

    output = np.zeros(shape, dtype=np.uint8)
    selected_runs: dict[int, list[tuple[int, int]]] = {}
    # 已追踪轨迹只在中心附近占一条窄带，不整段屏蔽同列前景。整段排除会
    # 把本应属于下一条曲线、但在同列与上层峰段相接的有效像素一起拿掉；
    # 中心窄带既能阻止完全重复，也能保留交叉与重合峰中的另一条轨迹。
    for raw_x, raw_y in center_points:
        x = int(round(float(raw_x)))
        if x not in observed_columns or not 0 <= x < width:
            continue
        clamped_y = float(raw_y)
        if clamped_y < 0.0:
            clamped_y = 0.0
        elif clamped_y > max_y:
            clamped_y = max_y
        y_row = int(round(clamped_y))
        # 保留 2 px 标准笔画厚度：轨迹仍可被后续骨架读成中心，而不会把整条
        # 竖直峰段带入另一条曲线的掩膜。
        output[y_row:min(height, y_row + 2), x] = 1
        # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
        # 同一列原本就有多条彼此分离的连续段时，已选段明确属于当前层；
        # 后续轨迹必须整段避让，不能贴着中心窄带旁的抗锯齿边缘再次占用
        # 上层曲线。单段列可能是两条曲线的重合峰，仍只排除中心窄带，给
        # 另一条轨迹保留共享同一竖直峰段的机会。
        original_interval = selected_intervals.get(x)
        # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
        # 峰区中一条竖直连续段可能同时跨越两层曲线：例如上层尖峰向下穿过
        # 中层基线。若把已选段整段从后续轨迹扣掉，会把真正属于上层的峰顶
        # 偷走，后一条轨迹被迫改走图内文字。对跨越显著图高的共享竖段只
        # 扣除当前中心窄带；普通紧凑段仍整段避让，避免两条曲线重复占用。
        substantial_run_min = max(6, int(round(height * 0.015)))
        substantial_run_count = sum(
            1
            for run in runs_by_column[x]
            if len(run) >= substantial_run_min
        )
        interval_height = (
            original_interval[1] - original_interval[0] + 1
            if original_interval is not None
            else 0
        )
        if (
            substantial_run_count >= 2
            and original_interval is not None
            and interval_height < float(height) * SHARED_STACKED_RUN_SPAN_RATIO
        ):
            selected_runs[x] = [original_interval]
        else:
            selected_runs[x] = [(
                max(0, y_row - exclusion_radius),
                min(height - 1, y_row + exclusion_radius),
            )]
    if int(output.sum()) < 20:
        return None
    return output, selected_runs


def _stacked_run_capacity(
    mask: np.ndarray,
    *,
    max_tracks: int = 8,
) -> int:
    """估计掩膜中可稳定分离的上下堆叠轨迹数。

    这里不读取文件名或固定坐标，只用逐列连续段的纵向间距。单条噪声曲线
    在多数列中仍是一个连通段；只有多个不同高度的轨迹在足够多列中持续
    分离时，才返回大于 1 的容量，供调用方决定是否按请求数拆分。
    """
    height, width = mask.shape[:2]
    if height <= 0 or width <= 0 or int((mask > 0).sum()) < 40:
        return 1
    binary = (mask > 0).astype(np.uint8)
    minimum_gap = max(8.0, height * 0.08)
    column_counts: list[int] = []
    separated_columns = 0
    for column in range(width):
        runs = _column_runs(np.where(binary[:, column] > 0)[0])
        if not runs:
            continue
        # 把每个连续段压缩为纵坐标中心；相邻中心不足 minimum_gap 的视为
        # 同一噪声带的断裂，不计成独立轨迹。
        centers: list[float] = []
        for run in runs:
            center = float(run.mean())
            if not centers or center - centers[-1] >= minimum_gap:
                centers.append(center)
        count = min(max_tracks, max(1, len(centers)))
        column_counts.append(count)
        if count >= 2:
            separated_columns += 1
    if (
        len(column_counts) < max(10, int(round(width * 0.20)))
        or separated_columns < max(10, int(round(width * 0.18)))
    ):
        return 1
    # 用上四分位而非最大值，避免一条尖锐峰把容量抬高；同时保留多数列
    # 中真实存在的堆叠层数。
    return int(np.clip(
        int(round(float(np.percentile(column_counts, 75.0)))),
        2,
        int(max_tracks),
    ))


def _split_stacked_run_tracks(
    mask: np.ndarray,
    target: int = 2,
) -> list[np.ndarray] | None:
    """为同色上下堆叠曲线生成多条连续轨迹。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    只有图中确实存在大量“同列两段且纵向分离”的证据时才尝试轨迹拆分；
    若路径几乎重合、覆盖不足或只得到噪声碎片，则返回 ``None``，继续
    使用调用方的 KMeans 兜底，避免为了拆分而制造假曲线。

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    旧实现只支持两条曲线。堆叠 XRD/Raman 图常有三到六条同色谱线，按 y
    做 KMeans 会在峰顶处把相邻谱线切碎。这里复用逐列动态规划，每追踪
    一条路径就把已选连续段加入排除集合，再追踪下一条；整个过程只依赖
    “同列多段且纵向分离”的结构证据。
    """
    if target < 2:
        return None
    height, width = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    runs_by_column = [
        _column_runs(np.where(binary[:, column] > 0)[0])
        for column in range(width)
    ]
    minimum_gap = max(8.0, height * 0.08)
    separated_columns = 0
    for runs in runs_by_column:
        if len(runs) >= 2:
            gap = float(runs[-1].min() - runs[0].max())
            if gap >= minimum_gap:
                separated_columns += 1
    if separated_columns < max(10, int(round(width * 0.18))):
        return None

    tracks: list[np.ndarray] = []
    excluded_runs: dict[int, list[tuple[int, int]]] = {}
    for _ in range(int(target)):
        traced = _trace_stacked_run_path(
            (height, width),
            runs_by_column,
            vertical_bias=-0.02,
            excluded_runs=excluded_runs or None,
        )
        if traced is None:
            break
        track_mask, selected_runs = traced
        covered_columns = int((track_mask > 0).any(axis=0).sum())
        if covered_columns < max(10, int(round(width * 0.35))):
            break
        # 在长竖直峰段内，不同轨迹允许短暂共享同一笔画；但如果两条路径
        # 在大部分列中的中位高度几乎完全相同，说明第二遍又选回了原轨迹。
        duplicate = False
        for previous in tracks:
            common = np.flatnonzero(
                (previous > 0).any(axis=0)
                & (track_mask > 0).any(axis=0)
            )
            if len(common) < width * 0.35:
                continue
            gaps: list[float] = []
            for column in common:
                previous_y = np.where(previous[:, column] > 0)[0]
                current_y = np.where(track_mask[:, column] > 0)[0]
                if len(previous_y) and len(current_y):
                    gaps.append(abs(
                        float(np.median(previous_y))
                        - float(np.median(current_y))
                    ))
            if gaps and float(np.median(gaps)) < max(3.0, height * 0.015):
                duplicate = True
                break
        if duplicate:
            break
        tracks.append(track_mask)
        for column, segments in selected_runs.items():
            excluded_runs.setdefault(column, []).extend(segments)

    if len(tracks) < 2:
        return None
    # 两条轨迹时保留原有严格校验，避免单条曲线被横线/峰段误拆。
    if target == 2:
        common_columns = np.flatnonzero(
            (tracks[0] > 0).any(axis=0) & (tracks[1] > 0).any(axis=0)
        )
        minimum_columns = max(10, int(round(width * 0.45)))
        if len(common_columns) < minimum_columns:
            return None
        difference = int(np.count_nonzero(tracks[0] != tracks[1]))
        if difference < max(40, int(round(int(binary.sum()) * 0.03))):
            return None
    tracks.sort(key=lambda item: float(np.where(item > 0)[0].mean()))
    return tracks


def _uncross_stacked_layer_tracks(
    tracks: list[np.ndarray],
    *,
    minimum_gap: float,
) -> list[np.ndarray]:
    """在已追踪轨迹发生换层时，按列恢复一致的上下层序。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    逐条动态规划追踪同色堆叠曲线时，一条轨迹在峰区短暂缺墨后可能接到
    相邻层，另一条轨迹则补到它原来的位置。两条轨迹的像素集合仍然存在，
    但单条折线会跨过空白区画出斜线，IoU 明显下降。这里只在“大量共同
    占用列中上下顺序发生反转”时启用：按列对已观测中心排序，并允许某层
    在缺墨列保持空缺，绝不为了凑层数复制同一条连续段。若原轨迹本来顺序
    一致，则原样返回，避免干扰正常的堆叠谱。
    """
    if len(tracks) < 2:
        return tracks
    height, width = tracks[0].shape[:2]
    if width < 8 or height < 8:
        return tracks
    centers = np.full((len(tracks), width), np.nan, dtype=float)
    for index, track in enumerate(tracks):
        for column in range(width):
            values = np.flatnonzero(track[:, column] > 0)
            if len(values):
                centers[index, column] = float(np.median(values))
    joint_columns = np.flatnonzero(np.isfinite(centers).all(axis=0))
    if len(joint_columns) < max(8, int(round(width * 0.18))):
        return tracks
    inversion_tolerance = max(2.0, float(minimum_gap) * 0.20)
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 不能把所有“上下顺序反转”的列都重排：堆叠谱中下层强峰升高后会穿过
    # 上层基线，形成真实的局部交叉。只有同类反转连续出现足够宽时，才说明
    # 独立追踪发生了系统性换层。这里先按列标记反转，再按短间隙合并成区间；
    # 过短的局部交叉区间原样保留，避免把真实峰顶交换给另一条曲线上。
    inverted_columns = np.zeros(width, dtype=bool)
    for column in joint_columns:
        values = centers[:, int(column)]
        if any(
            values[left] > values[right] + inversion_tolerance
            for left in range(len(tracks))
            for right in range(left + 1, len(tracks))
        ):
            inverted_columns[int(column)] = True
    inversion_columns = np.flatnonzero(inverted_columns)
    if not len(inversion_columns):
        return tracks
    cluster_gap = max(2, int(round(width * 0.005)))
    minimum_cluster_span = max(6, int(round(width * 0.015)))
    sustained_ranges: list[tuple[int, int]] = []
    start = previous_column = int(inversion_columns[0])
    for raw_column in inversion_columns[1:]:
        column = int(raw_column)
        if column - previous_column > cluster_gap + 1:
            if previous_column - start + 1 >= minimum_cluster_span:
                sustained_ranges.append((start, previous_column))
            start = column
        previous_column = column
    if previous_column - start + 1 >= minimum_cluster_span:
        sustained_ranges.append((start, previous_column))
    if not sustained_ranges:
        return tracks
    correct_columns = np.zeros(width, dtype=bool)
    for left, right in sustained_ranges:
        correct_columns[left:right + 1] = True

    from itertools import combinations

    order_medians = np.asarray([
        float(np.nanmedian(row)) for row in centers
    ], dtype=float)
    if not np.all(np.isfinite(order_medians)):
        return tracks
    order = np.argsort(order_medians)
    order_medians = order_medians[order]
    # 未被判定为系统性换层的列直接沿用原轨迹；只重建需要校正的区间，
    # 从而保留局部交叉峰和原始笔画宽度。
    output = [track.copy() for track in tracks]
    for track_index in range(len(tracks)):
        output[track_index][:, correct_columns] = 0
    previous = np.full(len(tracks), np.nan, dtype=float)
    for column in range(width):
        if not correct_columns[column]:
            finite = np.isfinite(centers[:, column])
            if finite.any():
                previous[finite] = centers[finite, column]
            continue
        values = np.sort(centers[:, column][np.isfinite(centers[:, column])])
        unique: list[float] = []
        for value in values:
            # 两条轨迹共享同一条粗笔画时，只保留一次，避免把同一列
            # 重复写成多条假轨迹。峰顶重合像素的并集不会减少。
            if not unique or abs(float(value) - unique[-1]) > 2.0:
                unique.append(float(value))
        if not unique:
            continue
        assigned: dict[int, float] = {}
        if len(unique) >= len(tracks):
            for index, value in enumerate(unique[:len(tracks)]):
                assigned[index] = value
        else:
            reference = np.where(
                np.isfinite(previous),
                previous,
                order_medians,
            )
            best_indices: tuple[int, ...] | None = None
            best_cost = float("inf")
            for candidate in combinations(range(len(tracks)), len(unique)):
                cost = sum(
                    abs(unique[value_index] - float(reference[track_index]))
                    for value_index, track_index in enumerate(candidate)
                )
                if cost < best_cost:
                    best_cost = cost
                    best_indices = candidate
            if best_indices is not None:
                for value_index, track_index in enumerate(best_indices):
                    assigned[track_index] = unique[value_index]
        for track_index, value in assigned.items():
            row = int(round(float(np.clip(value, 0.0, height - 1.0))))
            output[track_index][row:min(height, row + 2), column] = 1
            previous[track_index] = float(row)
    return output


def _split_stacked_monochrome_mask(
    mask: np.ndarray,
    target: int,
    *,
    exclude_boxes: list[list[float]] | None = None,
    allow_run_tracks: bool = True,
    strip_horizontal_runners: bool = True,
) -> list[np.ndarray] | None:
    """优先按真实连通轨迹拆开同色上下堆叠曲线。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    旧实现只要目标数大于 1，就无条件按 y 做 KMeans。堆叠 XRD/Raman 谱线
    的峰往往跨过相邻曲线的基线，全局 y 切分会把峰顶切给另一条曲线，造成
    漏峰和串线。现在先去掉子图分隔横线，再做连通域过滤；如果恰好得到 K
    条独立的全宽轨迹，直接返回这些真实轨迹。只有曲线确实相互粘连、无法
    按连通域拆开时，才由调用方回退到旧的 y 分簇逻辑。
    """
    if target <= 1 or int(mask.sum()) < 40:
        return None
    if strip_horizontal_runners:
        cleaned, _ = _strip_straight_horizontal_runners(mask)
    else:
        cleaned = (mask > 0).astype(np.uint8)

    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 同色实线/虚线堆叠时，虚线在连通域阶段会碎成很多短段。旧顺序先调用
    # filter_components，只保留少数长组件，虚线轨迹已经丢失，之后再追层
    # 自然凑不齐 K。这里先在“仅去除文字框、保留全部前景连续段”的原始
    # 掩膜上做逐列轨迹追踪；追踪结果只有覆盖多列且构成多个稳定上下轨迹
    # 时才采用，普通单曲线和零散注释不会通过该门控。
    if allow_run_tracks and target >= 2:
        # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
        # OCR 框是“这里可能有文字”的弱证据，不是曲线洞。旧逻辑在动态规划
        # 之前把整块文本框清零，真实曲线穿过标注区时会被切成多段，后续
        # 轨迹只能跳到邻近文字/另一条曲线。保留原始前景，由运行段追踪、
        # 组件跨度和骨架邻域连续性共同决定哪些像素属于曲线。
        raw_tracks_input = cleaned.copy()
        tracked_raw = _split_stacked_run_tracks(
            raw_tracks_input,
            target=target,
        )
        if tracked_raw is not None:
            height, width = raw_tracks_input.shape[:2]
            track_span = []
            track_columns = []
            for track in tracked_raw:
                columns = np.flatnonzero((track > 0).any(axis=0))
                track_columns.append(len(columns))
                track_span.append(
                    int(columns[-1] - columns[0]) if len(columns) else 0
                )
            # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
            # 追踪器现在每列只保留一个中心点，避免把长竖直峰段整段复制给
            # 另一条曲线。旧的“轨迹像素总量 >= 原始前景像素 45%”隐含
            # 假设轨迹保存了整条笔画厚度，会拒绝已经正确拆开的虚线和细
            # 实线。这里改用与线宽无关的列覆盖证据：
            #   1. 每条轨迹覆盖足够列、横向跨度足够；
            #   2. 轨迹联合覆盖原始前景列的主要部分；
            #   3. 轨迹数达到掩膜逐列结构容量允许的数量，防“只追到两条
            #      就把其余曲线丢掉”的局部解。
            raw_column_mask = (raw_tracks_input > 0).any(axis=0)
            raw_column_count = int(raw_column_mask.sum())
            union_column_mask = np.zeros(width, dtype=bool)
            for track in tracked_raw:
                union_column_mask |= (track > 0).any(axis=0)
            captured_column_ratio = (
                float((union_column_mask & raw_column_mask).sum())
                / max(1, raw_column_count)
            )
            structural_capacity = _stacked_run_capacity(
                raw_tracks_input,
                max_tracks=max(2, int(target)),
            )
            required_tracks = min(
                max(2, int(target)),
                max(2, int(structural_capacity)),
            )
            if (
                all(
                    column_count >= max(10, int(round(width * 0.35)))
                    for column_count in track_columns
                )
                and all(
                    span >= max(10, int(round(width * 0.42)))
                    for span in track_span
                )
                and len(tracked_raw) >= required_tracks
                and captured_column_ratio >= 0.55
            ):
                tracked_raw.sort(
                    key=lambda item: float(np.where(item > 0)[0].mean())
                )
                return _uncross_stacked_layer_tracks(
                    tracked_raw,
                    minimum_gap=max(8.0, height * 0.08),
                )

    clean = filter_components(
        cleaned,
        exclude_boxes=exclude_boxes,
    )
    if int(clean.sum()) < 40:
        return None
    height, width = clean.shape[:2]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (clean > 0).astype(np.uint8),
        connectivity=8,
    )
    minimum_area = max(80, int(height * width * 0.0008))
    components: list[tuple[float, np.ndarray]] = []
    for index in range(1, count):
        cw = int(stats[index, cv2.CC_STAT_WIDTH])
        ch = int(stats[index, cv2.CC_STAT_HEIGHT])
        area = int(stats[index, cv2.CC_STAT_AREA])
        if cw < width * 0.42 or area < minimum_area:
            continue
        region = (labels == index) & (clean > 0)
        fill = float(area) / max(1, cw * ch)
        plausible_trace = bool(
            cw >= width * 0.78
            or (ch >= height * 0.055 and fill <= 0.45)
        )
        if not plausible_trace:
            continue
        ys = np.flatnonzero(region.any(axis=1))
        center_y = float(np.mean(ys)) if len(ys) else float(height)
        components.append((center_y, region.astype(np.uint8)))
    if len(components) == target:
        components.sort(key=lambda item: item[0])
        return [component for _, component in components]
    if allow_run_tracks and target >= 2:
        tracked = _split_stacked_run_tracks(clean, target=target)
        # 只有追踪结果确实覆盖请求的层数时才直接采用；若只追到少于
        # target 的子集，返回部分掩膜会让后续流程误以为已成功拆层并
        # 丢掉其余曲线。此时交给调用方的按 y 分簇兜底，至少保留全部目标。
        if tracked is not None and len(tracked) == target:
            return _uncross_stacked_layer_tracks(
                tracked,
                minimum_gap=max(8.0, height * 0.08),
            )
    return None


def _curve_mask_preview(
    mask: np.ndarray,
    *,
    exclude_boxes: list[list[float]] | None = None,
) -> dict[str, float | int | bool]:
    """检查颜色组是否具有“横向连续数据轨迹”的基本拓扑。

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    文字、竖直参考线和 JPEG 色边即使跨越较大范围，也通常由窄小碎片组成；
    真实曲线应至少有一个占据自身横向跨度 20% 的主连通段，并覆盖足够列。
    这里不删除或改写掩膜，只把结构证据提供给堆叠救援门控，防止伪色相组
    虚增“已有曲线数”。
    """
    clean = filter_components(mask, exclude_boxes=exclude_boxes)
    metrics = _mask_fragment_metrics(clean)
    valid = bool(
        int(metrics.get("pixels") or 0) >= 80
        and float(metrics.get("column_coverage") or 0.0) >= 0.45
        and float(metrics.get("largest_width_over_xspan") or 0.0) >= 0.20
        and float(metrics.get("xspan_ratio") or 0.0) >= 0.08
    )
    return {**metrics, "valid": valid}


def _rescue_stacked_curve_masks(
    masks: list[np.ndarray],
    target: int,
    *,
    exclude_boxes: list[list[float]] | None = None,
) -> list[np.ndarray]:
    """可信轨迹数不足目标 K 时，继续拆开同色上下堆叠曲线。

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    多色谱图常同时包含黑灰堆叠曲线与同色相上下叠放的谱线。旧流程会先
    把伪色相组（文字、JPEG 边缘、竖直参考线）算成一个颜色组，颜色组数量
    看似达到 K 后便停止拆层；伪组随后被清理，最终只剩合并轨迹。这里只
    使用掩膜拓扑和逐列堆叠结构，不读取文件名、图型、图例文字或固定坐标。
    候选拆分先尽可能补齐缺失的曲线容量，再按主连通段纯度、横向跨度和
    列覆盖择优，避免“单条更纯”反而压过完整的 K 条轨迹。
    """
    if target < 2 or not masks:
        return masks
    current = list(masks)
    previews = [
        _curve_mask_preview(mask, exclude_boxes=exclude_boxes)
        for mask in current
    ]
    plausible_count = sum(bool(item.get("valid")) for item in previews)
    max_rounds = max(1, int(target) - 1)
    for _ in range(max_rounds):
        deficit = int(target) - plausible_count
        if deficit <= 0:
            break
        best: tuple[
            tuple[float, ...],
            int,
            list[np.ndarray],
            list[dict[str, float | int | bool]],
        ] | None = None
        for mask_index, mask in enumerate(current):
            if not bool(previews[mask_index].get("valid")):
                continue
            maximum_parts = min(
                int(deficit) + 1,
                max(2, int(target) - plausible_count + 1),
            )
            for parts_count in range(maximum_parts, 1, -1):
                parts = _split_stacked_monochrome_mask(
                    (mask > 0).astype(np.uint8),
                    parts_count,
                    exclude_boxes=exclude_boxes,
                    allow_run_tracks=True,
                    strip_horizontal_runners=True,
                )
                if parts is None or len(parts) != parts_count:
                    continue
                child_previews = [
                    _curve_mask_preview(
                        part,
                        exclude_boxes=exclude_boxes,
                    )
                    for part in parts
                ]
                if not all(
                    bool(item.get("valid")) for item in child_previews
                ):
                    continue
                # 通用排序优先级：
                # 1. 先补齐尽可能多的缺失轨迹，防止三曲线被误选为两条更纯
                #    的子轨迹；
                # 2. 再比较最弱子轨迹的主连通段纯度、横向覆盖和列覆盖。
                fill_score = float(parts_count - 1) / float(deficit)
                purity = min(
                    float(item.get("largest_width_over_xspan") or 0.0)
                    for item in child_previews
                )
                xspan = min(
                    float(item.get("xspan_ratio") or 0.0)
                    for item in child_previews
                )
                coverage = min(
                    float(item.get("column_coverage") or 0.0)
                    for item in child_previews
                )
                score = (
                    round(fill_score, 4),
                    round(purity, 4),
                    round(xspan, 4),
                    round(coverage, 4),
                )
                if best is None or score > best[0]:
                    best = (score, mask_index, parts, child_previews)
        if best is None:
            break
        _, replace_index, parts, child_previews = best
        current[replace_index:replace_index + 1] = parts
        previews[replace_index:replace_index + 1] = child_previews
        plausible_count = sum(
            bool(item.get("valid")) for item in previews
        )
    return current


def _rescue_luminance_curve_masks(
    roi: np.ndarray,
    masks: list[np.ndarray],
    target: int,
    *,
    exclude_boxes: list[list[float]] | None = None,
) -> list[np.ndarray]:
    """在当前颜色组不足目标轨迹数时，按灰度拆分同色暗/亮曲线。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    光学谱、EIS 和部分 XRD/Raman 图会用同一种色相、不同明度表示两条
    曲线，纯色相聚类无法区分。这里复用有严格拓扑门控的亮度拆分 helper，
    仅在当前可信轨迹数不足 K（或未提供 K 的独立估计阶段）尝试，不把
    普通彩色单曲线和抗锯齿边缘误拆成额外曲线。
    """
    if not masks:
        return masks
    previews = [
        _curve_mask_preview(mask, exclude_boxes=exclude_boxes)
        for mask in masks
    ]
    plausible_count = sum(bool(item.get("valid")) for item in previews)
    if target >= 2 and plausible_count >= target:
        return masks
    expanded: list[np.ndarray] = []
    changed = False
    for mask, preview in zip(masks, previews):
        if not bool(preview.get("valid")):
            expanded.append(mask)
            continue
        parts = _split_luminance_curve_mask(roi, mask)
        if len(parts) <= 1:
            expanded.append(mask)
            continue
        child_previews = [
            _curve_mask_preview(part, exclude_boxes=exclude_boxes)
            for part in parts
        ]
        source_pixels = max(1, int((mask > 0).sum()))
        part_pixels = sum(int((part > 0).sum()) for part in parts)
        if (
            all(bool(item.get("valid")) for item in child_previews)
            and part_pixels >= int(source_pixels * 0.55)
        ):
            expanded.extend(parts)
            changed = True
        else:
            expanded.append(mask)
    return expanded if changed else masks


def _collapse_marker_groups_on_achromatic_traces(
    masks: list[np.ndarray],
    colored_support: np.ndarray,
    *,
    requested_count: int | None,
    figure_kind: str = "",
) -> list[np.ndarray]:
    """把附着在黑色连续线上的彩色 marker 并回对应数据系列。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    论文图常用“黑色连线 + 红色三角/蓝色方块”表示一条数据系列。按色相
    分组时，黑色连线与两组彩点会被当成三条曲线，既虚增曲线数又让黑色
    掩膜里的两条斜线无法拆层。这里先检查彩点连通块的质心是否紧贴无彩色
    连续轨迹；只有“稀疏 marker 组”且多数点都落在黑色轨迹邻域内时，才
    把它们视作样式而非独立曲线，并把黑色轨迹按结构容量拆成真实层数。
    独立彩色散点、离线图例 marker 和彩色连续曲线都不满足该邻接条件。
    """
    normalized_kind = str(figure_kind or "").lower()
    # EIS 有专门的 marker/导线重分配链路，避免在这里提前合并造成二次搬运。
    if normalized_kind == "eis_spectrum" or len(masks) < 2:
        return masks
    height, width = masks[0].shape[:2]
    colored = np.asarray(colored_support, dtype=bool)
    profiles: list[dict[str, Any]] = []
    colored_fractions: list[float] = []
    for mask in masks:
        active = mask > 0
        profiles.append(_marker_only_profile(mask))
        colored_fractions.append(
            float((active & colored).sum()) / max(1, int(active.sum()))
        )
    achromatic_indices = [
        index for index, mask in enumerate(masks)
        if colored_fractions[index] < 0.25
        and float(profiles[index].get("column_coverage") or 0.0) >= 0.45
    ]
    marker_indices = [
        index for index, mask in enumerate(masks)
        if colored_fractions[index] >= 0.25
        and bool(profiles[index].get("marker_like"))
        and float(profiles[index].get("column_coverage") or 0.0) < 0.65
        and int(profiles[index].get("compact_components") or 0) >= 3
    ]
    if not achromatic_indices or not marker_indices:
        return masks

    dark_union = np.zeros((height, width), dtype=np.uint8)
    for index in achromatic_indices:
        dark_union[masks[index] > 0] = 1
    max_tracks = max(
        2,
        min(
            8,
            int(requested_count)
            if requested_count is not None
            else len(achromatic_indices) + len(marker_indices),
        ),
    )
    structural_capacity = _stacked_run_capacity(
        dark_union,
        max_tracks=max_tracks,
    )
    if structural_capacity < 2:
        return masks

    distance_to_dark = cv2.distanceTransform(
        (dark_union == 0).astype(np.uint8),
        cv2.DIST_L2,
        3,
    )
    link_radius = max(6.0, float(height) * 0.02)
    linked_markers: set[int] = set()
    for index in marker_indices:
        count, _, stats, centroids = cv2.connectedComponentsWithStats(
            (masks[index] > 0).astype(np.uint8),
            connectivity=8,
        )
        near = 0
        total = 0
        for component in range(1, count):
            if int(stats[component, cv2.CC_STAT_AREA]) < 6:
                continue
            total += 1
            center_x, center_y = centroids[component]
            column = int(np.clip(round(float(center_x)), 0, width - 1))
            row = int(np.clip(round(float(center_y)), 0, height - 1))
            if float(distance_to_dark[row, column]) <= link_radius:
                near += 1
        if total >= 3 and float(near) / float(total) >= 0.65:
            linked_markers.add(index)
    if not linked_markers:
        return masks

    other_masks = [
        mask for index, mask in enumerate(masks)
        if index not in achromatic_indices and index not in linked_markers
    ]
    if requested_count is not None:
        desired_layers = max(2, int(requested_count) - len(other_masks))
    else:
        desired_layers = structural_capacity
    desired_layers = int(np.clip(desired_layers, 2, structural_capacity))

    if len(achromatic_indices) >= desired_layers:
        dark_masks = [masks[index] for index in achromatic_indices]
    else:
        split_dark = _split_stacked_monochrome_mask(
            dark_union,
            desired_layers,
            allow_run_tracks=True,
        )
        if split_dark is None:
            return masks
        dark_masks = split_dark
    return other_masks + dark_masks


def separate_by_color(
    roi: np.ndarray,
    n_curves: int | None = None,
    max_clusters: int = 8,
    exclude_boxes: list[list[float]] | None = None,
    split_parallel_traces: bool = False,
    *,
    strip_horizontal_runners: bool = True,
    horizontal_runner_rows: list[int] | None = None,
    figure_kind: str = "",
    count_evidence_out: dict[str, Any] | None = None,
) -> list[np.ndarray]:
    """按色相直接分离曲线；只有同色多曲线时才用 KMeans 继续细分。

    ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    旧 4D LAB-XY KMeans 在红/绿/蓝三线高度重叠时会把一种颜色拆成多簇，再
    错误合并不同颜色；灰度文字也会抢占一个 cluster。现在先由色相直方图
    确定颜色组并直接分配像素，只有同色上下堆叠的曲线才按 y 再拆分。
    """
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    value = hsv[:, :, 2]
    chroma = (
        roi.max(axis=2).astype(np.int16)
        - roi.min(axis=2).astype(np.int16)
    )
    foreground = (gray < 248) & (value < 253)
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 浅灰水印与深色谱线在 JPEG 中容易粘成同一组件；先按通用灰度结构清理，
    # 再进入颜色分离和骨架追踪，避免把底纹当成曲线像素。
    chromatic_support = _chromatic_mask(
        roi,
        hsv,
        min_saturation=44,
        min_chroma=18,
    )
    foreground = _suppress_light_gray_in_dark_components(
        foreground,
        gray,
        chromatic=chromatic_support,
    )
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 只删除边缘中性色坐标轴，不能对整个彩色前景做全宽横线删除；后者会
    # 把 EIS 平坦数据线、XRD 参考相基线和其他曲线的水平段一并擦除。
    neutral_foreground = foreground & ~chromatic_support & (gray < 190)
    neutral_clean, _ = _remove_edge_axis_runners(
        neutral_foreground.astype(np.uint8),
        support_mask=foreground,
    )
    removed_axis = neutral_foreground & (neutral_clean == 0)
    if removed_axis.any():
        foreground = foreground & ~removed_axis
    if int(foreground.sum()) < 50:
        return []

    estimate = estimate_curve_count(
        roi,
        n_curves_hint=n_curves,
        exclude_boxes=exclude_boxes,
        strip_horizontal_runners=strip_horizontal_runners,
        horizontal_runner_rows=horizontal_runner_rows,
    )
    structural_capacity: int | None = None
    if count_evidence_out is not None:
        count_evidence_out.clear()
        count_evidence_out.update({
            "cv_estimate": {
                "count": int(estimate.get("count") or 0),
                "confidence": float(estimate.get("confidence") or 0.0),
                "basis": str(estimate.get("basis") or ""),
                "hue_group_count": int(estimate.get("hue_group_count") or 0),
                "achromatic_trace_count": int(
                    estimate.get("achromatic_trace_count") or 0
                ),
            },
            "structural_capacity": None,
        })
    raw_colored = foreground & _chromatic_mask(
        roi,
        hsv,
        min_saturation=32,
        min_chroma=16,
    )
    colored, _ = _suppress_dark_edge_fringes(
        roi,
        hsv,
        gray,
        foreground,
        raw_colored,
    )
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 不能直接从颜色掩膜挖空 OCR 文本框：图内标注常覆盖真实曲线，
    # 而 OCR 也会把虚线/刻度误检成文字框。硬挖会切断连续谱线并让曲线
    # 数虚增。文本框保留到组件与骨架阶段作为软证据，只清理孤立文字。
    # 不能用 saturation<=32 反推黑色：JPEG 近黑像素的饱和度会虚高。
    # 颜色掩膜已经要求真实 chroma，因此剩余的暗灰像素都应归入黑色轨迹。
    achromatic = foreground & ~colored & (gray < 190)
    # 只有在深色曲线与成片中灰填充同时存在时才拆分；普通抗锯齿线不会触发。
    gray_split = _split_filled_achromatic_mask(achromatic, gray)
    hue_pixels = colored & (hsv[:, :, 1] > 55)
    hue_peaks = _circular_hue_peaks(
        hsv[:, :, 0][hue_pixels],
        int(hue_pixels.sum()),
    )
    target = int(np.clip(estimate["count"], 1, max_clusters))
    # 对单色堆叠谱，若请求的曲线数高于颜色估计，但逐列结构明确存在多条
    # 纵向分离轨迹，则允许由请求数引导拆分。这里仍要求结构容量至少为 2，
    # 因此不会仅凭模型提示把一条曲线强行切碎。
    requested_target = target
    if n_curves is not None:
        try:
            requested_target = int(np.clip(int(n_curves), 1, max_clusters))
        except (TypeError, ValueError):
            requested_target = target
    # 单色/无显著色相图不能只依赖 OCR 或模型给出的 K。逐列结构容量在
    # 多数列都有纵向分离轨迹时，可独立发现 2 条以上的同色堆叠曲线；在
    # 没有提示时用容量作为上限交给轨迹追踪器决定实际层数，有提示时则只
    # 在容量支持的前提下尊重提示，避免仅凭外部 K 把单曲线切碎。
    if not hue_peaks and (
        requested_target > target or target <= 1
    ):
        max_tracks = requested_target if n_curves is not None else max_clusters
        # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
        # 结构容量只用于判断“是否存在稳定的上下堆叠层”，不是最终曲线
        # 像素。OCR 文字框中的多行字/刻度会与同列曲线形成伪多段，旧实现
        # 直接把完整 foreground 送入容量估计，导致单条黑/灰谱被拆成两条。
        # 这里仅在容量估计中排除已定位的文字框，实际追踪仍使用原始
        # foreground，避免把穿过标注的真实曲线挖断。
        capacity_input = foreground
        if exclude_boxes:
            text_box_mask = _local_box_mask((h, w), exclude_boxes)
            without_text_boxes = foreground & ~text_box_mask
            if int(without_text_boxes.sum()) >= 40:
                capacity_input = without_text_boxes
        structural_capacity = _stacked_run_capacity(
            capacity_input.astype(np.uint8),
            max_tracks=max(1, int(max_tracks)),
        )
        if count_evidence_out is not None:
            count_evidence_out["structural_capacity"] = int(structural_capacity)
        if structural_capacity >= 2:
            if n_curves is not None:
                target = min(requested_target, structural_capacity)
            else:
                target = structural_capacity

    masks: list[np.ndarray] = []
    if hue_peaks and int(colored.sum()) >= 40:
        centers = np.asarray([item[0] for item in hue_peaks], dtype=float)
        ys, xs = np.where(colored)
        hues = hsv[:, :, 0][ys, xs].astype(float)
        distances = np.abs(hues[:, None] - centers[None, :])
        distances = np.minimum(distances, 180.0 - distances)
        nearest = np.argmin(distances, axis=1)
        for group_index in range(len(centers)):
            selected = nearest == group_index
            mask = np.zeros((h, w), np.uint8)
            if int(selected.sum()) >= 12:
                mask[ys[selected], xs[selected]] = 1
                masks.append(mask)
        if gray_split is not None:
            # 灰色填充谱拆成深色主曲线和中灰填充边界两条独立掩膜。
            masks.extend(gray_split)
        elif estimate.get("include_achromatic") or estimate.get(
            "achromatic_trace_count", 0
        ):
            black_mask = np.zeros((h, w), np.uint8)
            black_mask[achromatic] = 1
            if int(black_mask.sum()) >= 20:
                masks.append(black_mask)
    elif gray_split is not None:
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 已确认是“深色轮廓 + 中灰填充”的灰度谱时，必须直接使用拆分结果。
        # 旧逻辑在 target>1 时会继续走按 y 的 KMeans，结果把同一条填充谱
        # 的上、下边缘混成一条或拆成无意义的两截，曲线数仍然错误。
        masks = list(gray_split)
    elif target == 1:
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 单色 XRD 常同时画参考棒基线和子图分隔线。旧逻辑直接把未经
        # 清理的 foreground 交给骨架，横线一旦桥接成宽组件就会替代真实
        # 谱线（overlay 变成顶部平线）。单曲线路径也必须先移除零起伏
        # 全宽横线；纯单条平坦曲线由清理函数的残留曲线保护保留。
        if strip_horizontal_runners:
            single_clean, removed_rows = _strip_straight_horizontal_runners(
                foreground.astype(np.uint8),
                min_row_width_ratio=0.78,
                min_component_width_ratio=0.78,
            )
            if horizontal_runner_rows is not None:
                horizontal_runner_rows.extend(removed_rows)
        else:
            single_clean = foreground.astype(np.uint8)
        mask = np.zeros((h, w), np.uint8)
        mask[single_clean > 0] = 1
        masks = [mask]
    else:
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 单色堆叠谱先尝试按真实连通轨迹拆层；只有峰顶互相接触、连通域
        # 拆不开时才回退到旧的 y 方向 KMeans。分隔横线在两条路径前都移除。
        if strip_horizontal_runners:
            cleaned_monochrome, removed_rows = (
                _strip_straight_horizontal_runners(
                    foreground.astype(np.uint8),
                )
            )
            if horizontal_runner_rows is not None:
                horizontal_runner_rows.extend(removed_rows)
        else:
            cleaned_monochrome = foreground.astype(np.uint8)
        monochrome_parts = _split_stacked_monochrome_mask(
            cleaned_monochrome,
            target,
            exclude_boxes=exclude_boxes,
            allow_run_tracks=not split_parallel_traces,
            strip_horizontal_runners=strip_horizontal_runners,
        )
        if monochrome_parts is not None:
            masks = monochrome_parts
        else:
            # 不論是單色曲線還是同色堆疊曲線，都在 y 方向做主成分/KMeans；
            # 不用 x 坐标，避免把一條長曲線從中間截成左右兩段。
            fallback_mask = cleaned_monochrome
            ys, xs = np.where(fallback_mask > 0)
            if not len(ys):
                return []
            k = min(target, len(ys))
            features = ys.reshape(-1, 1).astype(np.float32)
            cv2.setRNGSeed(20261216)
            criteria = (
                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.5,
            )
            _, labels, _ = cv2.kmeans(
                features,
                k,
                None,
                criteria,
                5,
                cv2.KMEANS_PP_CENTERS,
            )
            labels = labels.flatten()
            for group_index in range(k):
                pts = labels == group_index
                mask = np.zeros((h, w), np.uint8)
                if int(pts.sum()) >= 12:
                    mask[ys[pts], xs[pts]] = 1
                    masks.append(mask)

    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 在堆叠拆分与救援之前，先判断彩色 marker 是否只是黑色连续线的样式。
    # 这能同时避免“一条带彩点的黑线被数成三条曲线”和“黑线没有拆层”。
    collapsed_masks = _collapse_marker_groups_on_achromatic_traces(
        masks,
        colored,
        requested_count=(
            int(n_curves) if n_curves is not None else None
        ),
        figure_kind=figure_kind,
    )
    # 该函数只有在确实识别并合并了“黑色连线 + 彩色 marker”样式时才返回
    # 新列表。此时颜色估计里的 marker 组已经不再是独立曲线，后续不能再按
    # 旧 hue 目标把已拆好的黑色轨迹二次切碎。
    marker_groups_collapsed = collapsed_masks is not masks
    masks = collapsed_masks

    # 相邻色相（如橙/红、深青/蓝）可能被分到同一组；若同一掩膜内存在
    # 两条横跨图宽的细连通域，说明它们是上下堆叠的真实曲线，应分别追踪。
    stacked_split: list[np.ndarray] = []
    for mask in masks:
        parts = _split_stacked_fullwidth_components(
            mask,
            colored_support=colored,
        )
        if parts is None:
            stacked_split.append(mask)
        else:
            stacked_split.extend(parts)
    masks = stacked_split

    # 颜色组数量可能被低质量色相组“虚占”；可信轨迹不足 K 时再做一次
    # 通用堆叠救援。该步骤只在当前颜色分离仍缺轨迹时触发。
    masks = _rescue_stacked_curve_masks(
        masks,
        requested_target,
        exclude_boxes=exclude_boxes,
    )

    # 色相组数量够数并不代表同色曲线已拆开；对“已知颜色组里还有暗/亮
    # 两条轨迹”的通用情况，再用亮度拓扑做一次受控救援。
    masks = _rescue_luminance_curve_masks(
        roi,
        masks,
        requested_target,
        exclude_boxes=exclude_boxes,
    )

    # ##20261216 qing.zhou [PROJECT-ONLY]
    # Deconvolution fits intentionally contain an envelope and a same-colour
    # baseline. Split persistent parallel runs before the vertical-median
    # fallback so those two lines remain complete traces rather than halves.
    if split_parallel_traces:
        expanded: list[np.ndarray] = []
        for mask in masks:
            split = _split_parallel_runs(mask)
            if split is None:
                expanded.append(mask)
            else:
                expanded.extend(split)
        masks = expanded

    # If the hint says there are more same-colour stacked curves, split the
    # vertically widest colour mask by y instead of mixing different hues.
    # Split vertically stacked same-colour curves only when the caller supplied
    # a higher curve-count hint.  Colour/hue groups alone are already complete;
    # splitting one of them merely to satisfy a noisy VLM count created fake
    # half-width spectra.
    # Use the deterministic colour/hue estimate, not the optional caller hint.
    # The hint comes from a vision model and can over-count fitted components
    # or overlapping colours.  Splitting a complete hue mask just to satisfy a
    # noisy hint creates half-width fake spectra.
    split_target = len(masks) if marker_groups_collapsed else target
    while hue_peaks and 0 < len(masks) < split_target:
        candidates = []
        for index, mask in enumerate(masks):
            ys, xs = np.where(mask > 0)
            if len(ys) < 24:
                continue
            candidates.append((int(ys.max() - ys.min()), int(len(ys)), index, ys, xs))
        if not candidates:
            break
        _, _, index, ys, xs = max(candidates)
        split_at = int(np.median(ys))
        upper = ys <= split_at
        lower = ~upper
        if not upper.any() or not lower.any():
            break
        first = np.zeros((h, w), np.uint8)
        second = np.zeros((h, w), np.uint8)
        first[ys[upper], xs[upper]] = 1
        second[ys[lower], xs[lower]] = 1
        masks[index:index + 1] = [first, second]

    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # JPEG 在深色线/红点周围会制造低色度杂色；旧色相聚类会把这些压缩边缘
    # 当成额外曲线，EIS 图还会因此误触发 marker-only。真实曲线颜色组的中位
    # 色度明显更高，这里只剔除几乎无彩度且仍被“彩色”规则接收的伪组。
    pruned_masks: list[np.ndarray] = []
    for mask in masks:
        selected = mask > 0
        pixel_count = int(selected.sum())
        if pixel_count < 80:
            pruned_masks.append(mask)
            continue
        colored_fraction = float(
            (selected & colored).sum()
        ) / max(1, pixel_count)
        if colored_fraction >= 0.25:
            median_chroma = float(np.median(chroma[selected]))
            if median_chroma < MIN_COLOR_CHROMA_PRUNE:
                continue
        pruned_masks.append(mask)
    masks = pruned_masks
    masks.sort(key=lambda m: int(m.sum()), reverse=True)
    return masks


# ---------- 3. 连通域过滤（去图例/刻度/文字） ----------
def filter_components(mask: np.ndarray, min_span_ratio: float = 0.18,
                      min_pixels: int = 24,
                      exclude_boxes: list[list[float]] | None = None) -> np.ndarray:
    """保留横向跨度足够大的连通域；图例短线、刻度线、文字会被丢弃。

    改进点：先做水平闭运算把噪声曲线的断裂像素桥接起来（噪声谱的相邻
    尖峰间常有几像素空隙），再按跨度过滤。核大小自适应图宽。

    ##20261216 qing.zhou [PROJECT-ONLY]
    1. 桥接结果只用于连通域判定，最终 mask 仍与原 mask 求交，避免把白色
       背景像素扩进曲线（此前会在图框旁生成一条全白假曲线）。
    2. 不再用 ``cw >= ch * 1.2`` 排除高而窄的曲线；XPS/Raman 强峰本身
       纵向跨度可能大于横向跨度。竖线靠横向跨度阈值即可排除。
    """
    h, w = mask.shape
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 真实谱线常从绘图区边缘直接起笔并与纵坐标轴像素粘连；若不做窄边清理，
    # 纵轴会把曲线左端包成一个很窄的组件，随后因横向跨度不足被过滤，恰好
    # 丢掉位于起始处的重合峰。这里只删除左右极窄边带中“连续高度过半”的
    # 竖直列，相当于去掉坐标轴本身而保留从轴边向右延伸的数据线。普通谱峰
    # 不会在紧贴边界的同一列连续跨越半图高，因此不会按图型或固定坐标误删。
    binary_for_edges = (mask > 0).astype(np.uint8)
    edge_columns = min(8, max(2, int(round(w * 0.015))))
    vertical_axis_columns: list[int] = []
    edge_candidates = [
        *range(min(edge_columns, w)),
        *range(max(0, w - edge_columns), w),
    ]
    minimum_axis_run = max(12, int(round(h * 0.55)))
    for column in sorted(set(edge_candidates)):
        runs = _column_runs(np.flatnonzero(binary_for_edges[:, column] > 0))
        longest = max((int(run[-1]) - int(run[0]) + 1 for run in runs), default=0)
        if longest >= minimum_axis_run:
            vertical_axis_columns.append(column)
    if vertical_axis_columns:
        binary_for_edges[:, vertical_axis_columns] = 0
        mask = binary_for_edges
    text_mask = _local_box_mask((h, w), exclude_boxes)
    box_rectangles: list[tuple[float, float, float, float]] = []
    for box in exclude_boxes or []:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            bx0, by0, bx1, by1 = (float(value) for value in box[:4])
        except (TypeError, ValueError):
            continue
        box_rectangles.append((
            min(bx0, bx1),
            min(by0, by1),
            max(bx0, bx1),
            max(by0, by1),
        ))
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 先在“未闭运算”的原始掩膜上剔除确定不是曲线的独立组件。闭运算会把
    # 分散的竖排文字、箭头和参考竖棒横向连成一条假曲线，之后再按 text
    # box 判断已经来不及（文字占比已被桥接像素稀释）。因此这里只清理
    # 三类高确定性对象：文字框内的孤立字形、高填充率实心块/照片、孤立
    # 细长竖线。主曲线即使穿过文字框，因为连通域横向跨度很大也不会被删。
    raw_count, raw_labels, raw_stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8),
        connectivity=8,
    )
    raw_components: list[dict[str, Any]] = []
    for index in range(1, raw_count):
        x, y, cw, ch, area = (int(value) for value in raw_stats[index])
        if area < 12:
            continue
        region = (raw_labels == index) & (mask > 0)
        fill = float(area) / max(1, cw * ch)
        text_fraction = (
            float(text_mask[region].mean()) if text_mask.any() else 0.0
        )
        # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
        # 组件属性在这里一次算完：后续既要判断是否裁剪孤立注释，也要先
        # 识别宽幅主轨迹，供真实竖直峰的保护规则计算像素距离。
        isolated_text = bool(
            text_fraction >= 0.72
            and cw <= max(28, int(w * 0.16))
            and ch <= max(24, int(h * 0.14))
        )
        dense_blob = bool(
            area >= max(180, int(w * h * 0.001))
            and fill >= 0.50
            and cw >= max(16.0, w * 0.042)
            and ch >= max(16.0, h * 0.042)
            and cw <= int(w * 0.55)
            and ch <= int(h * 0.55)
        )
        network_diagram = bool(
            area >= max(300, int(w * h * 0.0012))
            and cw >= max(24, int(w * 0.04))
            and ch >= max(24, int(h * 0.04))
            and _is_non_curve_network_component(region)
        )
        raw_components.append({
            "index": index,
            "mask": region,
            "x": x,
            "y": y,
            "cw": cw,
            "ch": ch,
            "area": area,
            "fill": fill,
            "text_fraction": text_fraction,
            "isolated_text": isolated_text,
            "dense_blob": dense_blob,
            "network_diagram": network_diagram,
        })
    # 竖排标注通常成组出现（Miller 指数、参考棒、图例竖线）；单个短竖尖
    # 可能是被别的颜色遮断的真实峰，不能一刀切。只有成组窄竖线，或跨越大半
    # 图高的孤立轴线，才按非曲线组件清理。
    vertical_components = [
        item for item in raw_components
        if (
            item["area"] >= 36
            and item["fill"] >= 0.35
            and item["cw"] <= max(9, int(w * 0.028))
            and item["ch"] >= max(10, int(h * 0.025))
            and item["ch"] >= item["cw"] * 2.2
        )
    ]
    prune_vertical_group = len(vertical_components) >= 3
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 很窄的强峰竖段在遮挡/抗锯齿后可能与基线断开，宽度不满足主轨迹门限，
    # 却会因“孤立竖线”规则被提前删掉。先汇总真正的宽幅曲线区域，再看窄竖段
    # 的端点是否紧贴该区域：真实峰从基线升起，端点必然靠近主轨迹；远处文字、
    # 图例竖线和独立参考棒不会被这条邻接规则救回。
    broad_curve_mask = np.zeros_like(mask, dtype=bool)
    for item in raw_components:
        if (
            item["cw"] >= w * min_span_ratio
            and item["area"] >= max(min_pixels, 24)
            and not item["isolated_text"]
            and not item["dense_blob"]
            and not item["network_diagram"]
            and item["fill"] <= 0.65
        ):
            broad_curve_mask |= item["mask"]
    broad_distance_map = (
        cv2.distanceTransform(
            (~broad_curve_mask).astype(np.uint8),
            cv2.DIST_L2,
            3,
        )
        if broad_curve_mask.any()
        else None
    )
    pruned = np.zeros_like(mask)
    for item in raw_components:
        cw = int(item["cw"])
        ch = int(item["ch"])
        region = item["mask"]
        isolated_text = bool(item["isolated_text"])
        dense_blob = bool(item["dense_blob"])
        network_diagram = bool(item["network_diagram"])
        # 竖排 Miller 指数、图例竖线、XRD 参考棒都是“窄而高”的孤立组件；
        # 真实谱峰与基线相连时 cw 是整个曲线的跨度，不会落入此条件。
        vertical_shape = any(
            item is candidate for candidate in vertical_components
        )
        vertical_annotation = bool(
            vertical_shape
            and (prune_vertical_group or ch >= h * 0.25)
        )
        vertical_peak_protected = False
        if (
            vertical_annotation
            and not prune_vertical_group
            and broad_distance_map is not None
        ):
            ys, xs = np.where(region)
            if len(ys):
                # 只检查竖段上下端点附近，不因竖段中段偶然扫过其他标记而
                # 误判。真实峰至少有一端从宽幅谱线/基线处升起或落到其上。
                tip_band = max(2, int(round(ch * 0.12)))
                tips = (
                    (ys <= int(ys.min()) + tip_band - 1)
                    | (ys >= int(ys.max()) - tip_band + 1)
                )
                tip_distance = float(
                    broad_distance_map[ys[tips], xs[tips]].min()
                )
                vertical_attachment_limit = max(
                    3.0,
                    min(7.0, float(w) * 0.018),
                )
                vertical_peak_protected = bool(
                    tip_distance <= vertical_attachment_limit
                    and ch >= max(10, int(round(h * 0.08)))
                )
        item["protected_peak"] = vertical_peak_protected
        if (
            isolated_text
            or dense_blob
            or network_diagram
            or (vertical_annotation and not vertical_peak_protected)
        ):
            continue
        pruned[region] = mask[region]
    mask = pruned

    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 横向闭运算只用于补噪声谱里的短断线，但闭运算会把曲线附近 6 px 内的
    # 文字、刻度和箭头并入同一个桥接组件；旧实现随后把这些桥接组件的原始
    # 像素全部收回，导致曲线掩膜里混入大量注释，后续同色曲线分离时会串线。
    # 若原始掩膜本身已有覆盖充分的宽连通轨迹，直接返回这些“未桥接”轨迹；
    # 只有它们覆盖不足时，才继续走桥接兜底。
    raw_clean_count, raw_clean_labels, raw_clean_stats, _ = (
        cv2.connectedComponentsWithStats(mask, connectivity=8)
    )
    raw_out = np.zeros_like(mask)
    accepted_boxes: list[tuple[int, int, int, int]] = []
    for index in range(1, raw_clean_count):
        x, y, cw, ch, area = (int(value) for value in raw_clean_stats[index])
        if area < min_pixels or cw < w * min_span_ratio:
            continue
        region = (raw_clean_labels == index) & (mask > 0)
        if text_mask.any() and float(text_mask[region].mean()) >= 0.78:
            continue
        raw_out[region] = mask[region]
        accepted_boxes.append((x, y, cw, ch))
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 受保护的窄强峰与主曲线之间存在数像素抗锯齿缺口，按列确认是连通域
    # 后仍是一个独立小竖段。若只把它留在 pruned 中，后续按宽幅主轨迹筛选
    # 时会再次丢掉，所以在这里把“已通过邻接保护”的峰段直接并入候选掩膜。
    for item in raw_components:
        if not item.get("protected_peak") or not raw_out.any():
            continue
        region = item["mask"] & (mask > 0)
        if region.any():
            raw_out[region] = mask[region]
    # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # JPEG 断裂的谱线碎片在原始连通域里宽度可能低于 18%，若直接走下面
    # 的 early-return 会把整段峰区丢掉。旧实现用“外接框相交”判断是否
    # 接回，但宽曲线本身的外接框几乎覆盖全图，任何落在这个范围内的文字、
    # 图例或标注框都会被误接回，反而在骨架上制造竖线/矩形伪影。
    #
    # 这里改为真正的像素级邻接判断：候选碎片必须在几何上靠近已接受曲线，
    # 并且满足曲线碎片的形状特征（细长或稀疏），才能按迭代方式链式接回。
    # 该规则只看掩膜拓扑和像素距离，不依赖文件名、图型或固定坐标。
    if accepted_boxes:
        fragment_records: list[dict[str, Any]] = []
        # 曲线碎片只接收足够长的横向残段；文字竖笔画、刻度和注释箭头
        # 通常又窄又短，不能为了修补断线而放宽到单个笔画尺度。
        min_fragment_width = max(12, int(round(w * 0.025)))
        min_fragment_height = max(8, int(round(h * 0.020)))
        for index in range(1, raw_clean_count):
            x, y, cw, ch, area = (
                int(value)
                for value in raw_clean_stats[
                    index,
                    [
                        cv2.CC_STAT_LEFT,
                        cv2.CC_STAT_TOP,
                        cv2.CC_STAT_WIDTH,
                        cv2.CC_STAT_HEIGHT,
                        cv2.CC_STAT_AREA,
                    ],
                ]
            )
            if area < max(24, min_pixels):
                continue
            if cw < min_fragment_width or ch < min_fragment_height:
                continue
            if cw > w * 0.30 or ch > h * 0.45:
                continue
            fill = float(area) / max(1, cw * ch)
            if fill <= 0.08 or fill >= 0.90:
                continue
            thin_segment = bool(
                ch >= 4
                and cw >= ch * 2.0
            )
            region = (raw_clean_labels == index) & (mask > 0)
            # 已经进入主曲线的连通域不再作为碎片重复处理。
            if float(raw_out[region].mean()) >= 0.50:
                continue
            if text_mask.any() and float(text_mask[region].mean()) >= 0.72:
                continue
            aspect = max(
                float(cw) / max(1.0, float(ch)),
                float(ch) / max(1.0, float(cw)),
            )
            # 曲线碎片通常是横向短线段、纵向尖峰或稀疏折线；字形和二维码
            # 块则更接近“高填充、近方形”。该门控只决定能否接回，不会删除
            # 主曲线内部本来就连续的像素。
            shaped_like_curve = bool(
                aspect >= 2.2 or fill <= 0.25
            )
            fragment_records.append({
                "index": index,
                "box": (x, y, cw, ch),
                "area": area,
                "region": region,
                "shaped_like_curve": shaped_like_curve,
                "thin_segment": thin_segment,
            })
        pending = sorted(
            fragment_records,
            key=lambda item: int(item["area"]),
            reverse=True,
        )
        accepted_mask = raw_out.copy()
        proximity_limit = max(3.0, float(w) * 0.010)
        # 水平细线段与主曲线之间的断裂常来自 JPEG 压缩、抗锯齿或另一颜色
        # 遮住少量像素；允许比普通注释近似略宽、但仍与图宽成比例的端点间隙。
        edge_attachment_limit = max(
            proximity_limit,
            min(9.0, max(5.0, float(w) * 0.020)),
        )
        while pending:
            # 每轮用当前已接受曲线重新计算距离场，支持多段断裂的链式接回。
            distance_map = cv2.distanceTransform(
                (accepted_mask == 0).astype(np.uint8),
                cv2.DIST_L2,
                3,
            )
            newly_attached: list[dict[str, Any]] = []
            remaining: list[dict[str, Any]] = []
            for record in pending:
                region = record["region"]
                distances = distance_map[region]
                near_fraction = float(
                    np.mean(distances <= proximity_limit)
                )
                min_distance = float(np.min(distances))
                aligned_edge_extension = False
                if bool(record.get("thin_segment")):
                    fx, fy, fw, fh = record["box"]
                    for ax, ay, aw, ah in accepted_boxes:
                        horizontal_gap = max(
                            0,
                            ax - (fx + fw),
                            fx - (ax + aw),
                        )
                        vertical_overlap = max(
                            0,
                            min(fy + fh, ay + ah) - max(fy, ay),
                        )
                        if (
                            horizontal_gap <= edge_attachment_limit
                            and vertical_overlap
                            >= 0.50 * max(1, min(fh, ah))
                        ):
                            aligned_edge_extension = True
                            break
                # 形态像曲线碎片时，只要求有一部分像素靠近主曲线；若是
                # 近方形高填充块，则必须有十分之一以上像素紧贴主曲线，
                # 防止偶发相邻的字形/标注被误接回。
                compatible = bool(
                    float(record["shaped_like_curve"])
                    and (
                        near_fraction >= 0.10
                        # 同一基线的横向残段必须既不远离主轨迹，又与主轨迹
                        # 纵向对齐；仅凭外接框相交不会再接回图例文字。
                        or (
                            aligned_edge_extension
                            and min_distance <= edge_attachment_limit
                        )
                    )
                )
                if compatible:
                    newly_attached.append(record)
                else:
                    remaining.append(record)
            if not newly_attached:
                break
            for record in newly_attached:
                raw_out[record["region"]] = mask[record["region"]]
                accepted_mask[record["region"]] = mask[record["region"]]
                accepted_boxes.append(record["box"])
            pending = remaining
    if raw_out.any():
        raw_columns = np.flatnonzero(raw_out.any(axis=0))
        raw_span = int(raw_columns[-1] - raw_columns[0])
        raw_coverage = len(raw_columns) / max(1, w)
        if raw_coverage >= 0.45 and raw_span >= w * 0.60:
            return raw_out

    ksize = max(3, int(w * 0.012) | 1)  # 奇数核，约 1.2% 图宽
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, 2))
    bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    out = np.zeros_like(mask)
    fallback = np.zeros_like(mask)
    fallback_pixels = 0
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area < min_pixels:
            continue
        region = (labels == i) & (mask > 0)
        region_pixels = int(region.sum())
        if region_pixels < min_pixels:
            continue

        # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # OCR boxes used to be applied only at skeleton time.  The fallback
        # branch below unions *all* short components when a curve is heavily
        # occluded, which also re-imported legend text, annotation glyphs and
        # even the coloured legend swatch into the curve mask.  On the energy
        # figure this created a visible jump from the green/red trace down to
        # the legend and back up.  Drop components that are completely text,
        # and drop short straight swatches immediately left of a legend label
        # before deciding wide/fallback membership.
        if text_mask.any():
            text_fraction = float(text_mask[region].mean())
            if text_fraction >= 0.78:
                continue
        swatch_like = (
            6 <= int(cw) <= int(w * 0.20)
            and int(ch) <= max(8, int(round(h * 0.028)))
            and float(cw) / max(1, int(ch)) >= 4.0
            and float(region_pixels) / max(1, int(cw)) <= 6.0
        )
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 旧规则只识别“短横线”图例色块，矩形/三角形/圆点符号因宽高比
        # 不满足 cw/ch>=4，会掉进 fallback 被重新拼回曲线。这里仅在符号
        # 紧邻 OCR 图例文字左侧、且尺寸足够小时剔除；不全局删除小闭环，
        # 以免误伤真实噪声曲线中的自然折返。
        if not swatch_like and box_rectangles:
            compact_marker = bool(
                3 <= int(cw) <= max(24, int(round(w * 0.06)))
                and 3 <= int(ch) <= max(20, int(round(h * 0.05)))
                and region_pixels >= 6
            )
            swatch_like = compact_marker
        if swatch_like and box_rectangles:
            right = float(x + cw)
            center_y = float(y) + float(ch) / 2.0
            for bx0, by0, bx1, by1 in box_rectangles:
                gap_to_text = bx0 - right
                if (
                    -max(12.0, w * 0.03) <= gap_to_text <= max(16.0, w * 0.09)
                    and by0 - 4.0 <= center_y <= by1 + 4.0
                ):
                    swatch_like = False
                    break
            if not swatch_like:
                continue
        if cw >= w * min_span_ratio:
            out[region] = 1
        else:
            # 同色曲线被其他颜色遮挡时会碎成多段；它们单独看都达不到图宽
            # 阈值，但合起来仍覆盖大部分 x。先保留所有非噪声段，最后由
            # 整体列覆盖率决定是否接受。
            fallback[region] = 1
            fallback_pixels += area
    if out.any():
        # A multi-coloured figure may draw coloured traces over a black curve,
        # leaving several short black fragments plus one moderately wide
        # legend swatch.  Returning only the wide component drops most of the
        # real black curve.  Add the fragments back only when the wide pieces
        # clearly fail to cover the x-axis by themselves.
        out_columns = np.flatnonzero(out.any(axis=0))
        out_span = (
            int(out_columns[-1] - out_columns[0])
            if len(out_columns) else 0
        )
        out_coverage = len(out_columns) / max(1, w)
        if fallback.any() and (
            out_coverage < 0.45 or out_span < w * 0.60
        ):
            combined = out | fallback
            combined_columns = np.flatnonzero(combined.any(axis=0))
            combined_span = (
                int(combined_columns[-1] - combined_columns[0])
                if len(combined_columns) else 0
            )
            if (
                len(combined_columns) >= max(24, int(w * 0.28))
                and combined_span >= w * 0.52
            ):
                return combined
        return out
    if fallback_pixels >= max(60, int(w * 0.25)):
        columns = np.where(fallback.any(axis=0))[0]
        if (
            len(columns) >= max(8, int(w * 0.08))
            and int(columns[-1] - columns[0]) >= w * 0.18
        ):
            return fallback
    return out


# ---------- 4. 逐列骨架 ----------
def _column_runs(values: np.ndarray) -> list[np.ndarray]:
    if not len(values):
        return []
    cuts = np.where(np.diff(values) > 1)[0] + 1
    return [run for run in np.split(values, cuts) if len(run)]


def _component_reference_trace(
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """从颜色掩膜中选出可连续拼接的主轨迹，并返回逐列中心参考。

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    同一颜色掩膜可能同时含数据曲线、另一组同色图形和标注箭头；同时一条
    数据曲线又会被 marker 或文字打断成多个横向相邻的连通域。旧逻辑只用
    “整列恰好一段”的列建立 reference，因而会被孤立箭头牵引。这里先用
    连通域的横向重叠与端点连续性把断段聚成轨迹组，再按面积和覆盖度选出
    主组。重叠且纵向分离的平行同色图形不会被错误拼接；箭头这类与主轨迹
    横向断开且纵向跳变的分量也不会进入 reference。
    """
    binary = (mask > 0).astype(np.uint8)
    height, width = binary.shape
    reference = np.full(width, np.nan, dtype=float)
    if width < 8 or height < 8 or int(binary.sum()) < 20:
        return reference, None, 0
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    components: list[dict[str, Any]] = []
    for component_id in range(1, component_count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        left = int(stats[component_id, cv2.CC_STAT_LEFT])
        top = int(stats[component_id, cv2.CC_STAT_TOP])
        box_w = int(stats[component_id, cv2.CC_STAT_WIDTH])
        box_h = int(stats[component_id, cv2.CC_STAT_HEIGHT])
        if area < 20 or box_w < max(6, int(round(width * 0.02))):
            continue
        region = labels[top:top + box_h, left:left + box_w] == component_id
        rows, cols = np.nonzero(region)
        if len(cols) < 20:
            continue
        global_cols = cols.astype(int) + left
        global_rows = rows.astype(int) + top
        column_values: dict[int, list[int]] = {}
        for column, row in zip(global_cols, global_rows):
            column_values.setdefault(int(column), []).append(int(row))
        ordered_cols = np.asarray(sorted(column_values), dtype=int)
        medians = np.asarray(
            [float(np.median(column_values[int(column)])) for column in ordered_cols],
            dtype=float,
        )
        components.append({
            "id": component_id,
            "area": area,
            "x0": int(ordered_cols[0]),
            "x1": int(ordered_cols[-1]),
            "cols": ordered_cols,
            "ys": medians,
        })
    if not components:
        return reference, None, 0

    parent = {component["id"]: component["id"] for component in components}

    def find(component_id: int) -> int:
        while parent[component_id] != component_id:
            parent[component_id] = parent[parent[component_id]]
            component_id = parent[component_id]
        return component_id

    def union(left_id: int, right_id: int) -> None:
        left_root = find(left_id)
        right_root = find(right_id)
        if left_root != right_root:
            parent[right_root] = left_root

    def compatible(left: dict[str, Any], right: dict[str, Any]) -> bool:
        """判断两个连通域是否可能是同一条曲线被遮挡后的断段。"""
        common = np.intersect1d(left["cols"], right["cols"])
        smaller_width = min(len(left["cols"]), len(right["cols"]))
        if len(common) >= max(2, int(round(smaller_width * 0.08))):
            left_y = np.interp(common, left["cols"], left["ys"])
            right_y = np.interp(common, right["cols"], right["ys"])
            return float(np.median(np.abs(left_y - right_y))) <= max(
                4.0,
                float(height) * 0.035,
            )
        first, second = (
            (left, right) if left["x0"] <= right["x0"] else (right, left)
        )
        gap = max(0, int(second["x0"]) - int(first["x1"]) - 1)
        if gap > max(8, int(round(float(width) * 0.035))):
            return False
        window = max(
            1,
            min(
                8,
                len(first["cols"]) // 4,
                len(second["cols"]) // 4,
            ),
        )
        left_end = float(np.median(first["ys"][-window:]))
        right_start = float(np.median(second["ys"][:window]))
        return abs(left_end - right_start) <= max(
            10.0,
            float(height) * 0.06,
        )

    for left_index, left in enumerate(components):
        for right in components[left_index + 1:]:
            if compatible(left, right):
                union(int(left["id"]), int(right["id"]))
    groups: dict[int, list[dict[str, Any]]] = {}
    for component in components:
        groups.setdefault(find(int(component["id"])), []).append(component)
    best_group: list[dict[str, Any]] | None = None
    best_score = -1.0
    best_coverage = 0.0
    for group in groups.values():
        covered_cols = np.unique(np.concatenate([item["cols"] for item in group]))
        coverage = float(len(covered_cols)) / max(1, width)
        area = sum(int(item["area"]) for item in group)
        score = float(area) * (0.5 + coverage)
        if score > best_score:
            best_score = score
            best_group = group
            best_coverage = coverage
    if (
        best_group is None
        or best_coverage < max(0.10, 8.0 / max(1, width))
    ):
        return reference, None, len(components)

    column_values: dict[int, list[float]] = {}
    for component in best_group:
        for column, value in zip(component["cols"], component["ys"]):
            column_values.setdefault(int(column), []).append(float(value))
    for column, values in column_values.items():
        reference[column] = float(np.median(values))
    selected_ids = [int(component["id"]) for component in best_group]
    selected_mask = np.isin(labels, selected_ids)
    return reference, selected_mask, len(components)


def _component_reference_gate(
    single_values: np.ndarray,
    component_reference: np.ndarray,
    selected_component_mask: np.ndarray | None,
    component_count: int,
) -> tuple[bool, dict[str, Any]]:
    """Decide whether the main connected-trace reference should replace ``single_values``.

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    旧“整列单段”参考只在大多数列都恰好只有一段像素时可靠。同色箭头、
    另一条同色曲线或文字遮挡会让它由少量孤立列主导；而把两条堆叠曲线
    经图框/连接线粘成一个大连通域，又会被错误聚合成单条参考。这里集中
    计算覆盖改善、旧参考重合度和轨迹填充率，只有“主组分覆盖显著更多
    列，且旧参考与主组分几乎不重合，且主组分是实心连续轨迹”时才接管。
    """
    report: dict[str, Any] = {
        "accepted": False,
        "reason": "no_selected_component",
        "component_count": int(component_count),
        "old_single_columns": int(np.isfinite(single_values).sum()),
        "group_columns": 0,
        "group_coverage": 0.0,
        "old_group_coverage": 0.0,
        "component_fill": 0.0,
    }
    if selected_component_mask is None:
        return False, report
    height, width = selected_component_mask.shape
    if width <= 0 or height <= 0:
        report["reason"] = "empty_mask"
        return False, report

    group_columns = np.flatnonzero(selected_component_mask.any(axis=0))
    group_coverage = float(len(group_columns)) / max(1, width)
    old_total = int(report["old_single_columns"])
    report.update({
        "group_columns": int(len(group_columns)),
        "group_coverage": round(group_coverage, 6),
    })
    if len(group_columns) < max(8, int(round(float(width) * 0.10))):
        report["reason"] = "insufficient_group_columns"
        return False, report
    if group_coverage < 0.25:
        report["reason"] = "insufficient_group_coverage"
        return False, report
    if len(group_columns) < int(round(old_total * 1.5)):
        report["reason"] = "old_reference_already_covers_group"
        return False, report
    if old_total == 0 and component_count < 2:
        report["reason"] = "single_component_without_old_reference"
        return False, report

    group_reference = component_reference[group_columns]
    old_values = single_values[group_columns]
    aligned = bool(np.isfinite(old_values).any()) and (
        np.isfinite(old_values)
        & (
            np.abs(old_values - group_reference)
            <= max(4.0, float(height) * 0.025)
        )
    )
    old_group_coverage = float(np.mean(aligned))
    selected_rows = selected_component_mask[:, group_columns]
    column_counts = selected_rows.sum(axis=0)
    first_rows = np.argmax(selected_rows, axis=0)
    last_rows = height - 1 - np.argmax(selected_rows[::-1, :], axis=0)
    column_spans = last_rows - first_rows + 1
    # 比较典型列厚度与典型纵向跨度，而不是先逐列相除再取中位：
    # 多条曲线粘连时，多数正常列仍可能是实心薄段，只有峰/交叉处
    # 出现大跨度；逐列比值的中位数会误报 1.0。厚度与跨度各自取
    # 中位数能稳定识别“单列内跨越两条曲线”的伪连通域。
    component_fill = float(np.median(column_counts)) / max(
        1.0,
        float(np.median(column_spans)),
    )
    report.update({
        "old_group_coverage": round(old_group_coverage, 6),
        "component_fill": round(component_fill, 6),
    })
    if old_group_coverage >= 0.18:
        report["reason"] = "old_reference_already_matches_group"
        return False, report
    if component_fill < 0.50:
        report["reason"] = "component_is_not_a_filled_trace"
        return False, report
    report.update({"accepted": True, "reason": "component_reference_selected"})
    return True, report


def skeleton_curve(
    mask: np.ndarray,
    min_coverage: float = 0.12,
    smooth_window: int = 1,
    trace_side: str = "upper",
    exclude_boxes: list[list[float]] | None = None,
) -> list[tuple[float, float]]:
    """Extract one y per column with text/curve disambiguation.

    ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    旧实现只要一列里存在多个纵向像素，就一律取上边界。科研图里的
    Miller 指数、FTIR 数字和 XPS 轨道标签与曲线处于同一列时，会被误当
    峰顶；FTIR 透射谱的吸收谷还会被截断。现在先找该列所有连续像素段，
    用邻近“单段列”建立平滑参考轨迹，再选择与参考轨迹相接的连续段。
    对填充谱/强度峰取上边界（``upper``），对透射率吸收谷取下边界
    （``lower``）；短线段仍取中位数以抑制抗锯齿抖动。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    旧逻辑只要单列连续像素达到 6 个就取上/下边界，会把 XPS 噪声线、
    陡峭峰和抗锯齿竖边整体抬到包络顶部，形成用户看到的“阶梯/平台”。
    现在先根据整条掩膜的典型列厚度判断它是否确实是面积填充谱：只有
    填充谱才取边缘；普通线谱取像素段的 40% 分位（下侧取 60% 分位），
    这样既落在真实线条内部，又不会像中位数那样被抗锯齿下沿拖低约 1 px。
    同时不再默认做 5 列中值平滑，避免抹掉真实窄峰和降低 LR0.6/LR0.7。
    """
    h, w = mask.shape
    side = "lower" if str(trace_side).lower() in {"lower", "bottom", "valley"} else "upper"
    text_mask = _local_box_mask((h, w), exclude_boxes)

    def text_overlap(run: np.ndarray, x: int) -> float:
        if not len(run):
            return 0.0
        return float(text_mask[run, x].mean())

    continuity_tolerance = max(6.0, h * 0.055)

    def usable_runs(x: int, reference: float) -> list[np.ndarray]:
        """保留所有候选段，由邻域参考决定曲线还是文字。

        ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
        OCR 框既可能框住真实标注，也可能误框住穿过标注区的曲线。旧实现
        只要存在框外段就丢弃框内段，结果把真实曲线替换成框外文字/另一层
        谱线，形成竖直尖刺。这里不再按“框内/框外”硬裁剪；是否远离参考
        轨迹只在后续评分中作为软证据，连续穿过文字框的曲线段因此可保留。
        """
        runs = runs_by_column[x]
        if not runs:
            return []
        if not np.isfinite(reference):
            return runs
        # 真实陡峰在单列本来会跨越较多像素；先保留宽邻域，避免在峰坡
        # 上删掉曲线段。真正的长标注会因离参考轨迹较远而在评分中落选。
        tolerance = continuity_tolerance
        near: list[np.ndarray] = []
        for run in runs:
            distance = run_reference_distance(run, float(reference))
            if distance <= tolerance:
                near.append(run)
        if near:
            return near
        # 参考轨迹经过峰区或多段文字区时只能插值，可能暂时被高锐峰的
        # 中位高度带偏。此时“附近没有候选段”说明连续轨迹证据已经丢失，
        # 不应再让 OCR 框内的标注笔画参与兜底竞争：同一列若存在框外
        # 墨迹段，优先保留框外段；只有整列有效墨迹都落在框内（例如 OCR
        # 误框住真实曲线）时，才回退到全部原始候选。
        unboxed = [
            run for run in runs
            if text_overlap(run, x) < 0.60
        ]
        return unboxed or runs

    def steep_peak_supported(
        x: int,
        extreme: float,
        reference_length: int,
    ) -> bool:
        """确认长竖直段来自连续峰形，而不是孤立文本/噪声竖线。

        ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        单个像素列的竖直尖峰可能是标签或异常噪声；真实 XRD/Raman 尖峰通常
        跨相邻 1~2 列，峰顶高度会在邻近列得到连续支撑。仅在邻近列也接近
        该极值时，才把长竖直段解释为陡峭峰。
        """
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 邻域容差过大时，高频 XPS/Raman 噪声的相邻列也会“互相支撑”，
        # 把普通厚噪声段误判为尖峰。这里只允许与极值非常接近的相邻列
        # 支撑，峰顶宽度约 1~3 px 的真实 XRD 尖峰仍能通过。
        #
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 仅有邻列支撑还不够：XPS 陡峭峰坡上一条 30~70 px 的竖直笔画，
        # 相邻 ±2 列都处在同一斜坡上，旧逻辑会把每列都当峰顶并取线段
        # 最上沿，整段曲线因此上移约 20~30 px。真实尖峰在当前邻域内必须
        # 接近极值本身（不能还有邻列比它更高/更低）；峰顶线宽 1~3 px 时
        # 允许 2~3 px 的平顶容差，峰坡则会因邻列继续抬升而被排除。
        tolerance = max(4.0, float(h) * 0.035)
        apex_tolerance = max(2.0, float(h) * 0.006)
        # 邻列中的参考棒横线、分隔线或文字残片只有 3~5 px 高，不能用来
        # 否决真实尖峰。只把与当前竖直笔画尺度相近的邻列段当作支撑候选。
        neighbor_minimum_length = max(
            6,
            int(round(float(reference_length) * 0.45)),
        )
        has_support = False
        for neighbor_x in range(max(0, x - 2), min(w, x + 3)):
            if neighbor_x == x:
                continue
            for run in runs_by_column[neighbor_x]:
                if len(run) < neighbor_minimum_length:
                    continue
                if text_overlap(run, neighbor_x) >= 0.60:
                    continue
                if side == "lower":
                    if float(run.max()) > extreme + apex_tolerance:
                        return False
                    if float(run.max()) >= extreme - tolerance:
                        has_support = True
                else:
                    if float(run.min()) < extreme - apex_tolerance:
                        return False
                    if float(run.min()) <= extreme + tolerance:
                        has_support = True
        return has_support

    runs_by_column: list[list[np.ndarray]] = []
    single_values = np.full(w, np.nan, dtype=float)
    reference_run_lengths: list[int] = []
    reference_run_ends: list[float] = []
    reference_signal_edges: list[float] = []
    for x in range(w):
        ys = np.where(mask[:, x] > 0)[0]
        runs = _column_runs(ys)
        runs_by_column.append(runs)
        if len(runs) == 1:
            run = runs[0]
            # Coloured labels sit inside the plot and can look like a short
            # horizontal stroke.  Do not let them define the reference trace.
            if text_overlap(run, x) >= 0.60:
                continue
            single_values[x] = float(np.median(run))
            reference_run_lengths.append(len(run))
            reference_run_ends.append(
                float(run.max() if side == "upper" else run.min())
            )
            reference_signal_edges.append(
                float(run.min() if side == "upper" else run.max())
            )

    # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 只有在旧“单段列”参考没有覆盖主轨迹时，才启用连通域参考。单条完整
    # 曲线仍沿用经过 Hold-90 验证的 single_values，避免 marker 环心让参考
    # 中心发生 1~2 px 漂移；当 single_values 实际来自箭头/另一同色曲线时，
    # 连通域参考接管并把选段限制在主轨迹组分或近邻范围内。
    component_reference, selected_component_mask, component_count = (
        _component_reference_trace(mask)
    )
    use_component_reference, _ = _component_reference_gate(
        single_values,
        component_reference,
        selected_component_mask,
        component_count,
    )

    # 常规曲线（包括带噪声的 XPS/Raman）列厚度通常只有 1~5 px；面积填充谱
    # 会在大多数列保留明显更厚的纵向实体。用参考列的典型厚度判断一次，
    # 避免逐列在“曲线中心”和“噪声包络”之间来回跳。
    if reference_run_lengths:
        typical_thickness = float(np.median(reference_run_lengths))
    else:
        typical_thickness = 1.0
    thick_columns = typical_thickness >= max(
        FILLED_TRACE_MIN_PX,
        float(h) * FILLED_TRACE_MIN_FRACTION,
    )
    if len(reference_run_ends) >= 7:
        # 面积填充谱的固定基线应在全宽度上稳定，而密噪声谱带的“底边”会
        # 随曲线整体倾斜/衰减同步移动。四分位距会低估这种单调漂移，导致
        # 噪声带被误当成填充谱并取到上包络；改用尾部跨度覆盖全宽趋势。
        endpoint_q10, endpoint_q90 = np.percentile(
            reference_run_ends,
            [10.0, 90.0],
        )
        endpoint_spread = float(endpoint_q90 - endpoint_q10)
    else:
        endpoint_spread = float("inf")
    endpoint_limit = max(
        FILLED_TRACE_MAX_ENDPOINT_SPREAD_PX,
        float(h) * FILLED_TRACE_MAX_ENDPOINT_SPREAD_FRACTION,
    )
    def _median_edge_jitter(values: list[float]) -> float:
        """计算单段列边缘的逐列高频抖动，用于区分平滑填充谱与密噪声谱带。"""
        if len(values) < 3:
            return 0.0
        differences = np.abs(np.diff(np.asarray(values, dtype=float)))
        return float(np.median(differences)) if len(differences) else 0.0

    # 真正的面积填充谱除了基线稳定，信号上沿也应平滑；密噪声谱的上下包络
    # 会逐列随机抖动，即使下端看起来接近水平，也不能当作填充面积处理。
    baseline_jitter = _median_edge_jitter(reference_run_ends)
    signal_jitter = _median_edge_jitter(reference_signal_edges)
    smooth_filled_boundary = bool(
        baseline_jitter <= 0.5 and signal_jitter <= 1.0
    )
    filled_trace = bool(
        thick_columns
        and endpoint_spread <= endpoint_limit
        and smooth_filled_boundary
    )
    # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # 密噪声 XRD/拉曼谱的纵向抖动会形成持续很厚的谱带。人工曲线通常描述
    # 谱带中心，而不是逐列噪声的最高包络；若仍取 40% 上分位，整条线会
    # 系统性上移数十像素，IoU 和峰高都会严重失真。面积填充谱的端点稳定，
    # 已在 filled_trace 分支保留上/下边界；这里仅对“持续厚且上下抖动”的
    # 连续谱带改用列中位中心，薄曲线与孤立尖峰仍沿用原尖峰规则。
    dense_noise_band = bool(
        not filled_trace
        and len(reference_run_lengths) >= max(12, int(round(w * 0.15)))
        and typical_thickness >= max(7.0, float(h) * 0.02)
    )

    reference_values = (
        component_reference if use_component_reference else single_values
    )
    good = np.flatnonzero(np.isfinite(reference_values))
    if len(good):
        values = reference_values[good]
        if len(values) >= 7:
            from scipy.ndimage import median_filter

            values = median_filter(values, size=min(9, len(values) | 1))
        target = np.interp(np.arange(w), good, values)
    else:
        target = np.full(w, float(h) / 2.0)

    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 旧实现用“单段列”的中位厚度判断 marker，但当 XRD 参考线或子图框与
    # 曲线同时存在时，一列会出现多段像素，导致单段样本为空、典型厚度退化
    # 为 1 px。随后所有正常谱线列都会被误判成“厚 marker”并改取中位数，
    # 陡峭峰坡因此整体下移。先完成逐列选段，再按真实选中段的厚度分布判断
    # 局部 marker；只有厚度相对邻列孤立、且围绕局部曲线对称时才取中位数。
    selected_by_column: list[np.ndarray | None] = []
    # 上一次由框外墨迹确认的轨迹中心。文字框内的候选只有在本列找不到
    # 可靠的框外连续段时才采用；若上一列已经确认了框外曲线，本列仍有
    # 与它相接的框外段，则优先沿真实曲线继续，避免高锐峰使插值参考偏向
    # 同列星号/数字后突然跳进 OCR 文字。
    last_unboxed_center: float | None = None

    def run_reference_distance(run: np.ndarray, reference: float) -> float:
        """返回连续段到列参考轨迹的最短纵向距离。"""
        top = float(run.min())
        bottom = float(run.max())
        if top <= reference <= bottom:
            return 0.0
        return min(abs(top - reference), abs(bottom - reference))

    for x, raw_runs in enumerate(runs_by_column):
        runs = usable_runs(x, float(target[x]))
        if not runs:
            selected_by_column.append(None)
            continue
        reference = float(target[x])
        if use_component_reference and selected_component_mask is not None:
            proximity = max(5.0, float(h) * 0.025)
            supported_runs = [
                run for run in runs
                if float(selected_component_mask[run, x].mean()) >= 0.50
                or run_reference_distance(run, reference) <= proximity
            ]
            if not supported_runs:
                selected_by_column.append(None)
                continue
            runs = supported_runs
        if len(runs) == 1:
            selected_by_column.append(runs[0])
            continue

        def score(run: np.ndarray) -> tuple[float, int]:
            distance = run_reference_distance(run, reference)
            # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
            # 长竖直段可能是真实尖峰，也可能是竖排文字笔画。只对“未落入
            # OCR 框”的段给予尖峰长度奖励；框内段使用轻量提示分而不加
            # 8px 硬惩罚，避免误框住真实曲线时反而把远处文字选为曲线。
            overlap = text_overlap(run, x)
            peak_bonus = 0.0 if overlap >= 0.60 else 0.12 * min(len(run), 36)
            text_hint = 1.25 if overlap >= 0.60 else 0.0
            adjusted = distance - peak_bonus + text_hint
            return adjusted, -len(run)

        selected_run = min(runs, key=score)
        if (
            text_overlap(selected_run, x) >= 0.60
            and last_unboxed_center is not None
        ):
            connected_unboxed = [
                run for run in raw_runs
                if text_overlap(run, x) < 0.60
                and run_reference_distance(run, last_unboxed_center)
                <= continuity_tolerance
            ]
            if connected_unboxed:
                selected_run = min(
                    connected_unboxed,
                    key=lambda run: (
                        run_reference_distance(run, last_unboxed_center),
                        -len(run),
                    ),
                )
        selected_by_column.append(selected_run)
        if (
            selected_run is not None
            and text_overlap(selected_run, x) < 0.60
        ):
            last_unboxed_center = (
                float(selected_run.min()) + float(selected_run.max())
            ) / 2.0

    chosen_lengths = np.asarray([
        len(run)
        for run in selected_by_column
        if run is not None
    ], dtype=float)
    selected_thickness = (
        float(np.median(chosen_lengths))
        if len(chosen_lengths)
        else 1.0
    )
    selected_centers = np.full(w, np.nan, dtype=float)
    for x, run in enumerate(selected_by_column):
        if run is not None:
            selected_centers[x] = float(run.min()) + float(run.max())
            selected_centers[x] /= 2.0

    pts: list[tuple[float, float]] = []
    for x, selected in enumerate(selected_by_column):
        if selected is None:
            continue
        if filled_trace and len(selected) >= 6:
            y_value = float(selected.max() if side == "lower" else selected.min())
        elif dense_noise_band:
            # 对持续密噪声谱带取列中位中心，避免把整条曲线抬到噪声顶部。
            y_value = float(np.median(selected))
        else:
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # 尖锐 XRD 峰在一列里会形成很长的连续竖直笔画。旧逻辑对该列仍
            # 取 40% 分位，相当于把峰顶截掉一半，造成“图上看得到峰、提取
            # 曲线却没有峰”。若长竖直段在邻近列有连续支撑，就按其峰尖
            # 取上/下边界；普通噪声竖线和孤立注释仍保留原来的分位策略。
            vertical_extreme = float(
                selected.max() if side == "lower" else selected.min()
            )
            # 真实尖峰应显著长于该谱的典型列厚度；6 倍阈值用于隔离
            # 噪声谱本身已有 10~30 px 的竖直抖动，避免整条曲线被抬到
            # 包络顶部。再叠加绝对图高门槛，防止低分辨率小峰被放大。
            steep_threshold = max(
                5.0,
                typical_thickness * 3.0,
                float(h) * 0.04,
            )
            steep_peak = bool(
                len(selected) >= steep_threshold
                and text_overlap(selected, x) < 0.60
                and steep_peak_supported(
                    x,
                    vertical_extreme,
                    len(selected),
                )
            )
            if steep_peak:
                y_value = vertical_extreme
            else:
                # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
                # 细线用 40%/60% 分位抵消 JPEG 抗锯齿灰边；但圆点、方块等
                # 对称 marker 只有在厚度相对邻列形成孤立尖峰时才取中位数；
                # 连续噪声谱或陡峭峰坡的厚度会持续存在，仍使用分位中心，
                # 避免把整条曲线的峰高系统性压低。
                neighbor_lengths = [
                    len(other)
                    for other in selected_by_column[
                        max(0, x - 4):min(w, x + 5)
                    ]
                    if other is not None and len(other) != len(selected)
                ]
                neighbor_centers = selected_centers[
                    max(0, x - 4):min(w, x + 5)
                ]
                neighbor_centers = neighbor_centers[
                    np.isfinite(neighbor_centers)
                ]
                local_thickness = (
                    float(np.median(neighbor_lengths))
                    if neighbor_lengths
                    else selected_thickness
                )
                local_center = (
                    float(np.median(neighbor_centers))
                    if len(neighbor_centers)
                    else float(selected.min() + selected.max()) / 2.0
                )
                run_center = float(selected.min() + selected.max()) / 2.0
                marker_smoothing = bool(
                    len(selected) >= max(6.0, selected_thickness * 2.0)
                    and len(selected) >= max(6.0, local_thickness * 1.6)
                    and abs(run_center - local_center)
                    <= max(3.0, float(len(selected)) * 0.35)
                )
                if marker_smoothing:
                    y_value = float(np.median(selected))
                else:
                    # 对普通线谱使用靠上/靠下的 40% 分位，而不是整段中位数：
                    # JPEG 抗锯齿会让暗线在下方多出 1 px 灰边，中位数会把数据
                    # 整体压低约 1 px，造成 LR0.6/LR0.7 和 IoU 在严格阈值处掉档。
                    quantile = (
                        1.0 - LINE_CENTER_QUANTILE
                        if side == "lower"
                        else LINE_CENTER_QUANTILE
                    )
                    y_value = float(np.quantile(selected, quantile))
        pts.append((float(x), y_value))
    if len(pts) < 8:
        return []
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # Bridge only short interior gaps caused by annotation boxes when both
    # sides follow the same local trend.  Never extrapolate at the left/right
    # plot border: doing that recreated frame/text fragments as fake endpoints.
    max_gap = max(4, min(18, int(round(w * 0.08))))
    filled: list[tuple[float, float]] = [pts[0]]
    for previous, current in zip(pts, pts[1:]):
        gap = int(round(current[0] - previous[0]))
        if (
            1 < gap <= max_gap
            and abs(float(current[1]) - float(previous[1]))
            <= max(10.0, h * 0.12)
        ):
            for step in range(1, gap):
                fraction = step / gap
                filled.append((
                    float(previous[0] + step),
                    float(previous[1] + fraction * (current[1] - previous[1])),
                ))
        filled.append(current)
    pts = filled
    xs = [p[0] for p in pts]
    coverage = len(pts) / w
    if coverage < min_coverage:
        return []
    # 简单中值平滑，压掉毛刺
    ys = [p[1] for p in pts]
    if smooth_window > 1:
        pad = smooth_window // 2
        padded = np.pad(np.array(ys), (pad, pad), mode="edge")
        ys = [float(np.median(padded[i:i + smooth_window]))
              for i in range(len(ys))]
    return list(zip(xs, ys))


def merge_duplicate_curves(
    curves: list[dict[str, Any]],
    roi_shape: tuple[int, int],
    *,
    max_y_gap: float = 3.0,
    min_overlap: float = 0.60,
    max_p90_gap: float | None = None,
    max_color_distance: float = 18.0,
) -> tuple[list[dict[str, Any]], int]:
    """Merge KMeans fragments that follow the same raster curve.

    ##20261216 qing.zhou [PROJECT-ONLY]
    When the adaptive cluster count exceeds the real number of colours, the
    extra centre can split one long trace into two highly overlapping pieces
    (for O 1s this produced two red curves with the same 532.1 eV peak).
    Only merge when most x positions overlap and the median y gap is tiny;
    genuinely stacked curves remain separate.
    """
    def _point_map(curve: dict[str, Any]) -> dict[float, float]:
        return {
            round(float(x), 3): float(y)
            for x, y in curve.get("points") or []
            if isinstance(x, (int, float)) and isinstance(y, (int, float))
        }

    ordered = sorted(
        curves,
        key=lambda item: len(item.get("points") or []),
        reverse=True,
    )
    kept: list[tuple[dict[float, float], dict[str, Any]]] = []
    merged_count = 0
    for curve in ordered:
        points = _point_map(curve)
        if not points:
            continue
        if curve.get("trace_kind") == "marker_only":
            kept.append((dict(points), dict(curve)))
            continue
        signature = tuple(curve.get("color_signature") or ())
        best_index = None
        best_gap = None
        for index, (other_points, _) in enumerate(kept):
            other_curve = kept[index][1]
            if other_curve.get("trace_kind") == "marker_only":
                continue
            other_signature = tuple(
                other_curve.get("color_signature") or ()
            )
            # 不同颜色的真实曲线即使形状几乎重合（例如 0a74 的 29/50 cycle
            # 和 Li2MoO4），也绝不能因为 y 接近就合并。
            if len(signature) >= 2 and len(other_signature) >= 2:
                # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
                # 彩色曲线比较 a/b 色度；灰度填充谱的深色轮廓与中灰填充
                # 必须同时比较亮度 L，否则两条语义不同但同属灰色的曲线
                # 会被误判成重复轨迹并合并。
                signature_dimensions = (
                    3 if len(signature) >= 3 and len(other_signature) >= 3
                    else 2
                )
                color_distance = float(np.linalg.norm(
                    np.asarray(signature[:signature_dimensions], dtype=float)
                    - np.asarray(
                        other_signature[:signature_dimensions],
                        dtype=float,
                    )
                ))
                if color_distance > max_color_distance:
                    continue
            common = sorted(set(points) & set(other_points))
            if len(common) < 8:
                continue
            overlap = len(common) / max(
                1, min(len(points), len(other_points))
            )
            if overlap < min_overlap:
                continue
            gaps = [
                abs(points[x] - other_points[x]) for x in common
            ]
            gap = float(np.median(gaps))
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # XPS 分峰图会画出两条几乎平行的暖色包络/拟合曲线；仅看中位
            # 间距会把交叉的独立分峰也误合并。增加 90 分位间距约束后，只有
            # 全程形状一致、没有明显交叉的重复轨迹才会合并。
            p90_gap = float(np.percentile(gaps, 90))
            if (
                gap <= max_y_gap
                and (
                    max_p90_gap is None
                    or p90_gap <= max_p90_gap
                )
                and (best_gap is None or gap < best_gap)
            ):
                best_index = index
                best_gap = gap
        if best_index is None:
            kept.append((dict(points), dict(curve)))
            continue
        other_points, kept_curve = kept[best_index]
        for x, y in points.items():
            if x in other_points:
                other_points[x] = (other_points[x] + y) / 2.0
            else:
                other_points[x] = y
        kept[best_index] = (other_points, kept_curve)
        merged_count += 1

    output: list[dict[str, Any]] = []
    for points, curve in kept:
        ordered_points = [
            [float(x), float(y)] for x, y in sorted(points.items())
        ]
        if len(ordered_points) < 8:
            continue
        xs = [point[0] for point in ordered_points]
        ys = [point[1] for point in ordered_points]
        updated = dict(curve)
        updated["points"] = ordered_points
        updated["pixel_coordinates"] = ordered_points
        updated["x_min_px"] = float(min(xs))
        updated["x_max_px"] = float(max(xs))
        updated["y_min_px"] = float(min(ys))
        updated["y_max_px"] = float(max(ys))
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 离散 marker 的置信度来自点数/紧凑度，而不是连续曲线的逐列覆盖率；
        # 合并阶段不能把它重置成连续轨迹公式的低分。
        if updated.get("trace_kind") != "marker_only":
            updated["confidence"] = confidence(
                list(zip(xs, ys)),
                roi_shape,
            )
        output.append(updated)
    output.sort(
        key=lambda item: len(item.get("points") or []),
        reverse=True,
    )
    return output, merged_count


# ---------- 4.1 图框抗锯齿残影清理 ----------
def _clear_frame_antialias_residuals(
    roi: np.ndarray,
    frame_rows: list[int],
    frame_cols: list[int],
) -> tuple[list[int], list[int]]:
    """清理图框内侧 1 px 的浅灰 JPEG 抗锯齿残影。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    JPEG 会把图框向内多染 1 px，灰度落在 230~247，逃过图框阈值，却会被
    后续 foreground 阈值收成两段宽横线。11a4 的 Ni 2p 单曲线因此把右侧
    尾段吸到顶部图框 y≈4，IoU 从 0.62 掉到 0.40。这里只清理同时满足
    “浅灰覆盖至少 55%”且“深色像素不超过 25%”的内侧邻行/邻列；真实曲线
    贴边时深色占比很高，不会被误删。返回被清理的行、列，便于审计与单测。
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    row_set = set(frame_rows)
    col_set = set(frame_cols)
    cleared_rows: list[int] = []
    cleared_cols: list[int] = []
    for y in frame_rows:
        inside = y + 1 if y < height / 2 else y - 1
        if not (0 <= inside < height) or inside in row_set:
            continue
        values = gray[inside, :]
        faint_coverage = float((values < 248).mean())
        dark_coverage = float((values < 210).mean())
        if faint_coverage >= 0.55 and dark_coverage <= 0.25:
            roi[inside, :, :] = 255
            cleared_rows.append(inside)
    for x in frame_cols:
        inside = x + 1 if x < width / 2 else x - 1
        if not (0 <= inside < width) or inside in col_set:
            continue
        values = gray[:, inside]
        faint_coverage = float((values < 248).mean())
        dark_coverage = float((values < 210).mean())
        if faint_coverage >= 0.55 and dark_coverage <= 0.25:
            roi[:, inside, :] = 255
            cleared_cols.append(inside)
    return sorted(set(cleared_rows)), sorted(set(cleared_cols))


# ---------- 5. 自洽置信度 ----------
def confidence(points: list[tuple[float, float]], roi_shape: tuple[int, int]) -> float:
    """无真值时的自洽打分：覆盖率 + 平滑度 + 纵向起伏。
    仅用于"是否可信"的排序，不代表与 ground truth 的误差。"""
    h, w = roi_shape
    if len(points) < 8:
        return 0.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    coverage = len(points) / w
    y_span = (max(ys) - min(ys)) / h
    # 相邻点 y 跳变（归一化）
    jumps = [abs(b - a) for a, b in zip(ys, ys[1:])]
    rough = float(np.mean(jumps)) / h if jumps else 0.0
    smooth = max(0.0, 1.0 - rough * 20)
    # 有起伏且覆盖好、不抖动 → 高分
    score = 0.45 * min(1.0, coverage / 0.7) + 0.30 * smooth + 0.25 * min(1.0, y_span / 0.08)
    return round(min(1.0, max(0.0, score)), 3)


def _marker_box_mask(
    shape: tuple[int, int],
    boxes: list[list[float]] | None,
) -> np.ndarray:
    """把 ROI 局部坐标的文字/图例框转换为布尔排除掩膜。"""
    return _local_box_mask(shape, boxes)


def _dense_marker_chain_points(
    active: np.ndarray,
    component_labels: np.ndarray,
    component_stats: np.ndarray,
    marker_diameter: float,
    existing_points: list[list[float]],
) -> tuple[list[list[float]], int]:
    """从黏连的密集 marker 链中心线补回离散点。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    JPEG 抗锯齿和论文中较小的 marker 间距会让相邻圆点、三角或叉号粘成
    一个长连通域，Gaussian 密度局部极大值只会在稀疏区留下少量点。对于
    已由独立紧凑组件确认的 marker-only 颜色组，这里沿长连通域的中心线
    按 marker 直径重采样；输出仍是离散点，不生成折线，也不对连续曲线
    启用。只接受单值、连续且非实心色块的链，避免把图例色块或箭头误当
    数据轨迹。
    """
    height, width = active.shape[:2]
    spacing = max(3.5, float(marker_diameter) * 0.48)
    minimum_long_side = max(12.0, float(marker_diameter) * 2.1)
    minimum_area = max(30.0, float(marker_diameter) ** 2 * 1.15)
    accepted: list[np.ndarray] = []
    chain_count = 0

    try:
        from scipy.ndimage import gaussian_filter1d, median_filter
    except Exception:
        return list(existing_points), 0

    for label_index in range(1, len(component_stats)):
        x, y, component_width, component_height, area = (
            int(value)
            for value in component_stats[
                label_index,
                [
                    cv2.CC_STAT_LEFT,
                    cv2.CC_STAT_TOP,
                    cv2.CC_STAT_WIDTH,
                    cv2.CC_STAT_HEIGHT,
                    cv2.CC_STAT_AREA,
                ],
            ]
        )
        long_side = max(component_width, component_height)
        if long_side < minimum_long_side or area < minimum_area:
            continue
        # 实心色块、图例块和色标条的包围盒填充度很高；真实 marker 链因
        # 抗锯齿边缘和曲线斜率，包围盒填充度通常远低于 0.6。
        bounding_fill = float(area) / max(1, component_width * component_height)
        if bounding_fill >= 0.68:
            continue
        if component_width > width * 0.82 or component_height > height * 0.82:
            continue

        local = component_labels[y : y + component_height, x : x + component_width]
        local_mask = local == label_index
        occupied_columns = np.flatnonzero(local_mask.any(axis=0))
        occupied_rows = np.flatnonzero(local_mask.any(axis=1))
        # Nyquist 曲线通常以 x 为自变量；优先沿列取中位中心线，避免对
        # 半圆或细长斜线按行取中位数时产生横向偏移。
        use_columns = bool(
            component_width >= minimum_long_side
            and len(occupied_columns) >= max(5, int(component_width * 0.68))
        )
        use_rows = bool(
            not use_columns
            and component_height >= minimum_long_side
            and len(occupied_rows) >= max(5, int(component_height * 0.68))
        )
        if not use_columns and not use_rows:
            continue

        if use_columns:
            xs = occupied_columns.astype(float) + x
            ys = np.asarray(
                [
                    float(np.median(np.flatnonzero(local_mask[:, column])))
                    + y
                    for column in occupied_columns
                ],
                dtype=float,
            )
            # 宽的 marker 会让逐列中位数在尖角处轻微锯齿化；短窗口平滑只
            # 修正形状起伏，不跨越整条曲线，也不抹掉拐点。
            smooth_size = max(3, min(9, int(round(marker_diameter * 0.45)) | 1))
            ys = median_filter(ys, size=smooth_size, mode="nearest")
            ys = gaussian_filter1d(
                ys,
                sigma=max(0.8, marker_diameter * 0.12),
                mode="nearest",
            )
            path = np.column_stack([xs, ys])
        else:
            ys = occupied_rows.astype(float) + y
            xs = np.asarray(
                [
                    float(np.median(np.flatnonzero(local_mask[row, :])))
                    + x
                    for row in occupied_rows
                ],
                dtype=float,
            )
            smooth_size = max(3, min(9, int(round(marker_diameter * 0.45)) | 1))
            xs = median_filter(xs, size=smooth_size, mode="nearest")
            xs = gaussian_filter1d(
                xs,
                sigma=max(0.8, marker_diameter * 0.12),
                mode="nearest",
            )
            path = np.column_stack([xs, ys])

        if len(path) < 3:
            continue
        segment_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        arc_length = np.concatenate([[0.0], np.cumsum(segment_lengths)])
        if arc_length[-1] < minimum_long_side:
            continue
        sample_distances = np.arange(0.0, arc_length[-1] + spacing * 0.5, spacing)
        sample_distances[-1] = min(sample_distances[-1], arc_length[-1])
        sampled: list[np.ndarray] = []
        for distance in sample_distances:
            position = int(np.searchsorted(arc_length, distance))
            position = min(position, len(path) - 1)
            sampled.append(path[position])
        if np.linalg.norm(sampled[-1] - path[-1]) > spacing * 0.35:
            sampled.append(path[-1])
        accepted.extend(sampled)
        chain_count += 1

    if not accepted:
        return list(existing_points), 0

    merged = [
        np.asarray(point[:2], dtype=float)
        for point in existing_points
    ]
    minimum_duplicate_distance = max(2.0, float(marker_diameter) * 0.38)
    added = 0
    for candidate in accepted:
        if any(
            float(np.linalg.norm(candidate - point))
            < minimum_duplicate_distance
            for point in merged
        ):
            continue
        merged.append(candidate)
        added += 1
    merged.sort(key=lambda point: (float(point[0]), float(point[1])))
    return [
        [round(float(point[0]), 3), round(float(point[1]), 3)]
        for point in merged
    ], added


def _hollow_marker_chain(
    mask: np.ndarray,
    *,
    exclude_boxes: list[list[float]] | None = None,
    min_markers: int = 12,
    min_x_span_ratio: float = 0.25,
    max_gap_cv: float = 0.50,
    max_area_cv: float = 0.50,
) -> dict[str, Any] | None:
    """检测由闭合空心 marker 组成的规则中心链。

    ##20261218 qing.zhou [PROJECT-ONLY] [BUGFIX]
    空心方框、菱形和圆圈经常彼此靠近，颜色掩膜会把外轮廓连成一条宽带，
    骨架追踪随后沿上/下边缘来回走成锯齿折线。这里的通用证据不是按图像
    特判，而是检测连续闭合内孔的中心：要求数量、横向跨度、相邻间距和孔洞
    面积都足够规则，并排除 OCR 文字/图例框内的孔洞。返回的是离散中心点，
    不把空白中心伪装成连续实测曲线。
    """
    if mask is None or mask.size == 0:
        return None
    active = (np.asarray(mask) > 0).astype(np.uint8) * 255
    if int((active > 0).sum()) < 80:
        return None
    height, width = active.shape[:2]
    binary = cv2.morphologyEx(
        active,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    )
    contours, hierarchy = cv2.findContours(
        binary,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if hierarchy is None or not contours:
        return None
    excluded = (
        _local_box_mask((height, width), exclude_boxes)
        if exclude_boxes else None
    )
    max_dim = max(8.0, min(56.0, float(min(height, width)) * 0.12))
    records: list[tuple[float, float, float, float]] = []
    for index, contour in enumerate(contours):
        # RETR_CCOMP 中父节点不为 -1 的轮廓是外轮廓内部孔洞。
        if int(hierarchy[0, index, 3]) < 0:
            continue
        area = float(cv2.contourArea(contour))
        x, y, box_w, box_h = cv2.boundingRect(contour)
        if (
            area < 8.0
            or area > max_dim * max_dim * 1.1
            or box_w < 3
            or box_h < 3
            or box_w > max_dim * 1.25
            or box_h > max_dim * 1.25
        ):
            continue
        long_side = float(max(box_w, box_h))
        short_side = float(max(1, min(box_w, box_h)))
        if long_side / short_side > 4.0:
            continue
        fill = area / max(1.0, float(box_w * box_h))
        if fill < 0.12:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        center_x = float(moments["m10"] / moments["m00"])
        center_y = float(moments["m01"] / moments["m00"])
        if not (0.0 <= center_x < width and 0.0 <= center_y < height):
            continue
        if excluded is not None and excluded[
            int(round(center_y)), int(round(center_x))
        ]:
            continue
        records.append((center_x, center_y, area, long_side))
    if len(records) < min_markers:
        return None

    def _deduplicate(
        items: list[tuple[float, float, float, float]],
    ) -> list[tuple[float, float, float, float]]:
        """按中心距离合并同一空心 marker 的双层内孔。"""
        if not items:
            return []
        ordered = sorted(items, key=lambda item: (item[0], item[1]))
        median_dim = float(np.median([item[3] for item in ordered]))
        duplicate_distance = max(2.5, median_dim * 0.40)
        output: list[tuple[float, float, float, float]] = []
        for record in ordered:
            duplicate_index: int | None = None
            # 按 x 排序后只需检查最近的少量记录，避免 O(n^2) 扫描。
            for candidate_index in range(
                len(output) - 1,
                max(-1, len(output) - 5),
                -1,
            ):
                previous = output[candidate_index]
                if float(np.hypot(
                    record[0] - previous[0],
                    record[1] - previous[1],
                )) < duplicate_distance:
                    duplicate_index = candidate_index
                    break
            if duplicate_index is None:
                output.append(record)
            elif record[2] > output[duplicate_index][2]:
                # 保留面积更大的主内孔，避免抗锯齿细环重复计点。
                output[duplicate_index] = record
        return output

    def _evaluate(
        items: list[tuple[float, float, float, float]],
    ) -> tuple[float, dict[str, Any]] | None:
        """评估一组同尺度孔洞是否构成规则 marker 中心链。"""
        items = _deduplicate(items)
        if len(items) < min_markers:
            return None
        items.sort(key=lambda item: (item[0], item[1]))
        median_dim = float(np.median([item[3] for item in items]))

        # 用邻域中位数去掉随机孔洞；真实 marker 链的 y 变化连续。容差同时
        # 受 marker 直径约束，避免在密集平行曲线上把两条链混为一条。
        y_tolerance = max(
            8.0,
            min(float(height) * 0.10, median_dim * 3.0),
        )
        ys_all = np.asarray([item[1] for item in items], dtype=float)
        filtered: list[tuple[float, float, float, float]] = []
        for index, record in enumerate(items):
            # 窗口包含当前点，能保留交替上下排列的三角 marker 链，同时仍可
            # 拒绝远离真实序列的单个随机孔洞。
            window = ys_all[
                max(0, index - 2): min(len(items), index + 3)
            ]
            reference_y = float(np.median(window))
            if abs(record[1] - reference_y) <= y_tolerance:
                filtered.append(record)
        if len(filtered) < min_markers:
            return None

        xs = np.asarray([item[0] for item in filtered], dtype=float)
        ys = np.asarray([item[1] for item in filtered], dtype=float)
        areas = np.asarray([item[2] for item in filtered], dtype=float)
        x_span = float(xs[-1] - xs[0])
        if x_span < max(24.0, float(width) * float(min_x_span_ratio)):
            return None
        gaps = np.diff(xs)
        if len(gaps) < min_markers - 1 or float(np.min(gaps)) <= 0.0:
            return None
        median_gap = float(np.median(gaps))
        if median_gap < max(3.0, median_dim * 0.35):
            return None
        gap_cv = float(np.std(gaps) / max(1e-6, float(np.mean(gaps))))
        area_cv = float(np.std(areas) / max(1e-6, float(np.mean(areas))))
        if gap_cv > max_gap_cv or area_cv > max_area_cv:
            return None
        # 规则性同时进入候选置信度和证据融合评分，防止偶然闭合轮廓冒充
        # marker 链；点数与横向跨度用于区分完整曲线和局部偶然孔洞。
        regularity = float(np.exp(
            -0.5 * (gap_cv / max_gap_cv) ** 2
            -0.5 * (area_cv / max_area_cv) ** 2
        ))
        count_score = min(1.0, len(filtered) / 30.0)
        span_score = min(1.0, x_span / max(1.0, float(width) * 0.75))
        confidence = float(np.clip(
            0.40 + 0.20 * regularity + 0.08 * count_score + 0.08 * span_score,
            0.0,
            0.76,
        ))
        # 比较不同孔洞尺度候选时，优先完整、规则且覆盖足够宽的链。
        selection_score = float(
            len(filtered)
            * (0.55 + 0.45 * regularity)
            * (0.50 + 0.50 * span_score)
        )
        candidate = {
            "points": [
                [round(float(x), 3), round(float(y), 3)]
                for x, y in zip(xs, ys)
            ],
            "point_count": int(len(filtered)),
            "span_px": round(x_span, 3),
            "gap_cv": round(gap_cv, 4),
            "area_cv": round(area_cv, 4),
            "median_gap_px": round(median_gap, 3),
            "marker_diameter_px": round(median_dim, 3),
            "regularity": round(regularity, 4),
            "confidence": round(confidence, 3),
        }
        return selection_score, candidate

    # 同一颜色掩膜经常同时包含 marker 内孔、坐标轴小孔和文字残孔。旧实现
    # 把全部孔洞放进一个方差池，少量异尺度孔洞就会让完整 marker 链失败。
    # 这里先按面积尺度分组，并补充中位数邻域窗口，再从中选择最规则的链。
    by_area = sorted(records, key=lambda item: item[2])
    scale_groups: list[list[tuple[float, float, float, float]]] = []
    for record in by_area:
        if (
            not scale_groups
            or record[2] > scale_groups[-1][-1][2] * 2.2
        ):
            scale_groups.append([record])
        else:
            scale_groups[-1].append(record)

    cohorts: list[list[tuple[float, float, float, float]]] = [records]
    cohorts.extend(scale_groups)
    for group in scale_groups:
        areas = np.asarray([item[2] for item in group], dtype=float)
        center = float(np.median(areas))
        cohorts.append([
            item for item in group
            if center / 2.2 <= item[2] <= center * 2.2
        ])
    overall_center = float(np.median([item[2] for item in records]))
    cohorts.append([
        item for item in records
        if overall_center / 2.2 <= item[2] <= overall_center * 2.2
    ])

    best_score = -1.0
    best_candidate: dict[str, Any] | None = None
    seen_cohorts: set[tuple[tuple[float, float], ...]] = set()
    for cohort in cohorts:
        if len(cohort) < min_markers:
            continue
        # 同一组孔洞可能由多条规则产生，按中心集合去重，减少重复计算。
        key = tuple(sorted(
            (round(item[0], 2), round(item[1], 2))
            for item in cohort
        ))
        if key in seen_cohorts:
            continue
        seen_cohorts.add(key)
        evaluated = _evaluate(cohort)
        if evaluated is None:
            continue
        score, candidate = evaluated
        if score > best_score:
            best_score = score
            best_candidate = candidate
    return best_candidate


def _marker_only_profile(
    mask: np.ndarray,
    *,
    exclude_boxes: list[list[float]] | None = None,
) -> dict[str, Any]:
    """判断单个颜色组是否由离散 marker 构成，并提取 marker 中心。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    旧流程把 EIS 的方点、三角和叉号也交给逐列骨架，结果每个颜色组都被
    强行连成折线。这里用三个相互独立的证据判断 marker-only：
    1. 颜色组中大量连通块是紧凑的小块，符合点符号而不是细长线；
    2. Gaussian 密度图上的局部极大值数量与间距符合离散数据点；
    3. 横向列覆盖率明显低于连续曲线，说明点之间确有空白，而不是连线。
    """
    if mask is None or mask.size == 0:
        return {
            "marker_like": False,
            "peak_count": 0,
            "points": [],
            "compact_components": 0,
            "column_coverage": 0.0,
            "max_column_gap": 0,
            "x_span": 0,
            "largest_component_x_fraction": 0.0,
        }
    height, width = mask.shape[:2]
    active = np.asarray(mask > 0, dtype=bool)
    if exclude_boxes:
        active &= ~_marker_box_mask(mask.shape, exclude_boxes)
    active_pixels = int(active.sum())
    empty = {
        "marker_like": False,
        "peak_count": 0,
        "points": [],
        "compact_components": 0,
        "column_coverage": 0.0,
        "max_column_gap": 0,
        "x_span": 0,
        "active_pixels": active_pixels,
        "largest_component_x_fraction": 0.0,
    }
    if active_pixels < 80:
        return empty
    columns = np.flatnonzero(active.any(axis=0))
    if len(columns) < 5:
        return empty
    x_span = int(columns[-1] - columns[0] + 1)
    column_coverage = float(len(columns)) / max(1, x_span)
    column_steps = np.diff(columns)
    max_column_gap = (
        int(column_steps.max() - 1)
        if len(column_steps)
        else x_span
    )

    count, component_labels, stats, _ = cv2.connectedComponentsWithStats(
        active.astype(np.uint8),
        connectivity=8,
    )
    largest_component_width = max(
        (int(stats[index, cv2.CC_STAT_WIDTH]) for index in range(1, count)),
        default=0,
    )
    largest_component_x_fraction = (
        float(largest_component_width) / max(1, x_span)
    )
    max_marker_dim = max(7, min(44, int(min(height, width) * 0.08)))
    compact_dimensions: list[int] = []
    for index in range(1, count):
        component_width = int(stats[index, cv2.CC_STAT_WIDTH])
        component_height = int(stats[index, cv2.CC_STAT_HEIGHT])
        area = int(stats[index, cv2.CC_STAT_AREA])
        if (
            area < 5
            or area > max(90, max_marker_dim * max_marker_dim * 0.75)
            or component_width < 3
            or component_height < 3
            or component_width > max_marker_dim
            or component_height > max_marker_dim
        ):
            continue
        short_side = min(component_width, component_height)
        long_side = max(component_width, component_height)
        aspect = float(long_side) / max(1, short_side)
        fill = float(area) / max(1, component_width * component_height)
        if aspect <= 3.0 and 0.14 <= fill <= 0.98:
            compact_dimensions.append(long_side)
    compact_components = len(compact_dimensions)
    if compact_components < 3:
        return {
            **empty,
            "compact_components": compact_components,
            "column_coverage": round(column_coverage, 4),
            "max_column_gap": max_column_gap,
            "x_span": x_span,
        }

    marker_diameter = float(np.median(compact_dimensions))
    sigma = float(np.clip(marker_diameter * 0.22, 1.4, 3.2))
    minimum_distance = int(
        np.clip(round(marker_diameter * 0.55), 4, 12)
    )
    try:
        from scipy.ndimage import gaussian_filter, maximum_filter
    except Exception:
        return {
            **empty,
            "compact_components": compact_components,
            "column_coverage": round(column_coverage, 4),
            "max_column_gap": max_column_gap,
            "x_span": x_span,
        }
    density = gaussian_filter(active.astype(float), sigma=sigma)
    local_maximum = (
        (density == maximum_filter(
            density,
            size=minimum_distance * 2 + 1,
        ))
        & (density >= max(0.26, float(density.max()) * 0.34))
    )
    peak_count, peak_labels, peak_stats, peak_centroids = (
        cv2.connectedComponentsWithStats(
            local_maximum.astype(np.uint8),
            connectivity=8,
        )
    )
    points: list[list[float]] = []
    for index in range(1, peak_count):
        if int(peak_stats[index, cv2.CC_STAT_AREA]) < 1:
            continue
        center_x, center_y = peak_centroids[index]
        points.append([
            round(float(center_x), 3),
            round(float(center_y), 3),
        ])
    points.sort(key=lambda item: (item[0], item[1]))
    peak_x_span = (
        float(max(point[0] for point in points) - min(point[0] for point in points))
        if points else 0.0
    )
    peak_y_span = (
        float(max(point[1] for point in points) - min(point[1] for point in points))
        if points else 0.0
    )
    dense_marker_series = bool(
        compact_components >= 10
        and len(points) >= max(10, compact_components)
    )
    marker_like = bool(
        len(points) >= 5
        and compact_components >= 4
        and x_span >= max(24, int(width * 0.18))
        and column_coverage <= 0.86
        and max_column_gap >= max(4, int(width * 0.004))
        # 真正离散的 marker 各自是独立小块；marker 之间若有连续连线，
        # 连通域会横跨很长区间，不能把它当成纯散点图。
        # 但密集 marker 可能因抗锯齿/JPEG 粘连成较长链，此时用紧凑组件数
        # 与峰值数交叉确认，避免把纯 marker 图误判成连续曲线。
        and (
            largest_component_x_fraction <= 0.38
            or dense_marker_series
        )
    )
    dense_chain_points_added = 0
    if marker_like:
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 密集 marker 贴在一起时，密度局部极大值会漏掉下半段；在已确认
        # 为 marker-only 的颜色组内，沿长连通域中心线按直径补回离散点。
        points, dense_chain_points_added = _dense_marker_chain_points(
            active,
            component_labels,
            stats,
            marker_diameter,
            points,
        )
        if points:
            peak_x_span = float(
                max(point[0] for point in points)
                - min(point[0] for point in points)
            )
            peak_y_span = float(
                max(point[1] for point in points)
                - min(point[1] for point in points)
            )
    positive_gaps = [
        float(points[index + 1][0] - points[index][0])
        for index in range(max(0, len(points) - 1))
        if points[index + 1][0] > points[index][0]
    ]
    median_gap_px = (
        float(np.median(positive_gaps))
        if positive_gaps
        else 0.0
    )
    return {
        "marker_like": marker_like,
        "peak_count": len(points),
        "points": points,
        "compact_components": compact_components,
        "column_coverage": round(column_coverage, 4),
        "max_column_gap": max_column_gap,
        "x_span": x_span,
        "active_pixels": active_pixels,
        "marker_diameter_px": round(marker_diameter, 2),
        "largest_component_x_fraction": round(
            largest_component_x_fraction,
            4,
        ),
        "peak_x_span": round(peak_x_span, 3),
        "peak_y_span": round(peak_y_span, 3),
        "median_gap_px": round(median_gap_px, 3),
        "dense_chain_points_added": dense_chain_points_added,
    }


def _marker_confidence(profile: dict[str, Any]) -> float:
    """离散 marker 只提供点中心，不给连续轨迹级的过高置信度。"""
    coverage = float(profile.get("column_coverage") or 0.0)
    compact = min(1.0, float(profile.get("compact_components") or 0) / 12.0)
    peak_count = min(1.0, float(profile.get("peak_count") or 0) / 20.0)
    score = 0.36 + 0.18 * coverage + 0.16 * compact + 0.10 * peak_count
    return round(min(0.68, max(0.0, score)), 3)


def _is_discrete_marker_profile(
    profile: dict[str, Any] | None,
    *,
    figure_kind: str,
    roi_width: int,
    roi_height: int,
    axis_composite: bool = False,
) -> bool:
    """判断一个颜色组是否应走离散 marker 分割，而不是连续骨架。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    EIS 散点图过去是唯一可直接走 marker-only 的图型；其他散点图虽然
    ``_marker_only_profile`` 已经能恢复中心，却仍会被后续骨架/碎片门禁
    当成注释删掉。这里把“是否离散”做成与图型解耦的几何判断：

    * 典型 marker 有足够大的直径，且列覆盖明显低于连续线；
    * 小 marker 只有点数较少、间距远大于点径时才放行；
    * 点线虽然也是低列覆盖，但其点很小且密集，继续走连续轨迹，避免
      之前修复的虚线/点线样式被误判成散点。

    EIS 保留原来的宽松判定，确保既有阻抗谱 marker-only 行为不回退。
    """
    if not isinstance(profile, dict) or not profile.get("marker_like"):
        return False
    if axis_composite:
        return False
    normalized = str(figure_kind or "").strip().lower()
    width = max(1, int(roi_width))
    height = max(1, int(roi_height))
    if int(profile.get("x_span") or 0) < max(24, int(width * 0.18)):
        return False
    if normalized in {
        "eis_spectrum",
        "scatter_plot",
        "scatter",
        "generic_scatter",
    }:
        return True

    peak_count = int(profile.get("peak_count") or 0)
    diameter = float(profile.get("marker_diameter_px") or 0.0)
    column_coverage = float(profile.get("column_coverage") or 0.0)
    median_gap = float(profile.get("median_gap_px") or 0.0)
    largest_fraction = float(
        profile.get("largest_component_x_fraction") or 0.0
    )
    max_gap = float(profile.get("max_column_gap") or 0.0)
    min_side = float(min(width, height))
    # ##20261220 qing.zhou [PROJECT-ONLY] [BUGFIX] [GENERALIZABLE]
    # Strong marker geometry must include centre-to-centre separation.  A dense
    # set of vertical strokes (for example grid lines or stick components) can
    # have a modest column coverage and a large x span, but adjacent component
    # centres are only ~1 px apart.  Treating that as discrete markers creates a
    # top/bottom zigzag curve and bypasses the continuous-route structure gate.
    separated_centres = bool(
        diameter > 0.0
        and median_gap >= max(2.0, diameter * 0.8)
    )
    strong_marker_geometry = bool(
        separated_centres
        and diameter >= max(5.0, min_side * 0.018)
        and column_coverage <= 0.82
        and largest_fraction <= 0.38
    )
    sparse_small_markers = bool(
        peak_count <= max(24, int(width / 18.0))
        and diameter >= max(4.0, min_side * 0.012)
        and max_gap >= max(8.0, diameter * 2.5)
        and largest_fraction <= 0.25
    )
    return strong_marker_geometry or sparse_small_markers


def _reassign_marker_connectors(
    masks: list[np.ndarray],
    colored_mask: np.ndarray,
    *,
    exclude_boxes: list[list[float]] | None = None,
) -> list[np.ndarray]:
    """把彩色 marker 之间的细连接线/深色描边归回该彩色系列。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    论文 EIS/动力学图常用“彩色方点 + 浅灰/黑色细线”表示同一组数据。按
    颜色分簇时，marker 本身进入彩色簇，连接线与 marker 黑描边却落入黑色
    簇，随后被拉成一条虚假的黑色曲线或让彩色簇断裂。这里先用 marker
    中心构造很窄的线段走廊，只重分配走廊内本就存在的前景像素；白色背景
    不会被补成连线，因此纯散点 EIS 仍保持 marker-only。
    """
    if len(masks) < 2:
        return masks
    height, width = masks[0].shape[:2]
    exclusion = _marker_box_mask((height, width), exclude_boxes)
    output = [mask.copy() for mask in masks]
    profiles: list[dict[str, Any]] = []
    colored_fractions: list[float] = []
    for mask in output:
        profiles.append(
            _marker_only_profile(mask, exclude_boxes=exclude_boxes)
        )
        active = mask > 0
        colored_fractions.append(
            float((active & colored_mask).sum()) / max(1, int(active.sum()))
        )

    for source_index, profile in enumerate(profiles):
        if not profile.get("marker_like"):
            continue
        # 仅处理真正的彩色 marker 系列；黑色 marker 的连接线本来就属于
        # 黑色掩膜，不需要从其他颜色组中搬运。
        if colored_fractions[source_index] < 0.25:
            continue
        points = [
            (float(point[0]), float(point[1]))
            for point in profile.get("points") or []
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        points.sort(key=lambda point: point[0])
        if len(points) < 2:
            continue
        # 去掉离主体轨迹很远的 OCR 图例符号，避免把“图例点→曲线首点”
        # 误连成一条穿过绘图区的长走廊。
        y_tolerance = max(18.0, float(height) * 0.10)
        kept: list[tuple[float, float]] = []
        for point in points:
            if len(kept) < 2:
                kept.append(point)
                continue
            x_prev, y_prev = kept[-1]
            x_prev2, y_prev2 = kept[-2]
            predicted = y_prev
            if x_prev > x_prev2 + 1e-6:
                slope = (y_prev - y_prev2) / (x_prev - x_prev2)
                predicted = y_prev + slope * (point[0] - x_prev)
            if abs(point[1] - predicted) <= y_tolerance:
                kept.append(point)
        if len(kept) < 2:
            continue
        marker_diameter = float(profile.get("marker_diameter_px") or 10.0)
        corridor_width = max(3, int(round(marker_diameter * 0.55)))
        corridor = np.zeros((height, width), dtype=np.uint8)
        for previous, current in zip(kept, kept[1:]):
            if current[0] - previous[0] > max(24.0, width * 0.22):
                continue
            cv2.line(
                corridor,
                (int(round(previous[0])), int(round(previous[1]))),
                (int(round(current[0])), int(round(current[1]))),
                1,
                thickness=corridor_width,
                lineType=cv2.LINE_8,
            )
        corridor = (corridor > 0) & ~exclusion
        if not corridor.any():
            continue
        # 只从无彩色（黑色/灰色）组搬运，不掠夺其他真实彩色曲线。
        for other_index in range(len(output)):
            if other_index == source_index:
                continue
            if colored_fractions[other_index] >= 0.25:
                continue
            moved = corridor & (output[other_index] > 0)
            if not moved.any():
                continue
            output[source_index][moved] = 1
            output[other_index][moved] = 0
    return output


# ---------- 主入口 ----------
def extract(
    image_path: str,
    n_curves: int | None = None,
    exclude_boxes: list[list[float]] | None = None,
    marker_exclude_boxes: list[list[float]] | None = None,
    trace_side: str = "upper",
    split_parallel_traces: bool = False,
    figure_kind: str = "",
    series_labels: list[str] | None = None,
    _image: np.ndarray | None = None,
    strip_horizontal_runners: bool = True,
) -> dict[str, Any]:
    """从图表提取曲线，返回与 extraction.json 兼容的 dict。

    ``exclude_boxes`` 是全图像素坐标的图内文字框，只用于把文字从“黑色
    曲线计数”中排除；曲线像素本身不会被整块擦除。``trace_side="lower"``
    用于 FTIR 透射率这类向下吸收谷，默认 ``upper`` 用于强度谱峰。
    """
    p = Path(image_path)
    if _image is not None:
        # 内部堆叠面板救援直接传入 ndarray，避免为了子图裁剪反复写临时文件。
        img = np.asarray(_image).copy()
    else:
        if not p.exists():
            raise FileNotFoundError(str(p))
        img = cv2.imread(str(p))
    if img is None:
        raise ValueError(f"cannot decode image: {p}")
    x0, y0, x1, y1 = detect_plot_area(img)
    roi = img[y0:y1, x0:x1].copy()
    if roi.size == 0:
        raise ValueError("empty ROI")

    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 旧实现把最外侧 6~9px 整块涂白。曲线往往正好接触图框边缘，这会把
    # XPS survey 的 0 eV 端点、FTIR 的低波数端和贴近顶部的强峰一起截掉。
    # 现在只删除检测到的长直图框像素行/列，最多影响 2~3px。
    roi_h, roi_w = roi.shape[:2]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # 包含 JPEG 抗锯齿的灰边；只卡 <135 会把整条图框留下 1px 灰色残影，
    # 后续颜色掩膜又会把它与图内文字桥接成一条假曲线。
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # JPEG 抗锯齿图框的最内侧常落在灰度 210~230；后续前景阈值会把它
    # 当作曲线像素，从而把上下两条堆叠曲线经左侧图框重新连成一个组件。
    # 仅在图框扫描时放宽到 230，并仍要求接近全高的连续竖线，因此不会
    # 把真实尖峰或普通曲线误当图框。
    roi_binary = roi_gray < 230

    def _strict_run(values: np.ndarray) -> int:
        if not len(values):
            return 0
        padded = np.r_[False, values.astype(bool), False]
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        if not len(edges):
            return 0
        return int(np.max(edges[1::2] - edges[::2]))

    scan_rows = [*range(min(12, roi_h)), *range(max(0, roi_h - 12), roi_h)]
    scan_cols = [*range(min(12, roi_w)), *range(max(0, roi_w - 12), roi_w)]
    # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # 图像边缘 12 px 内可能同时存在真实横轴和贴近横轴的平坦谱线。旧逻辑
    # 会把扫描带内所有长直行都当图框删除，导致靠近底轴的整条谱线消失。
    # 图框/坐标轴必然是该边缘带内最外侧的连续行组；这里只选择最靠外的
    # 一组，并限制厚度，避免把内侧数据曲线一并擦除。
    def _select_outer_frame_group(
        hits: list[int],
        *,
        outer_side: str,
        max_thickness: int = 6,
    ) -> list[int]:
        """从同一边缘带的命中行/列中选出最靠外的连续图框组。"""
        if not hits:
            return []
        ordered = sorted(int(value) for value in hits)
        groups: list[list[int]] = [[ordered[0]]]
        for value in ordered[1:]:
            if value == groups[-1][-1] + 1:
                groups[-1].append(value)
            else:
                groups.append([value])
        selected = (
            min(groups, key=lambda group: group[0])
            if outer_side in {"top", "left"}
            else max(groups, key=lambda group: group[-1])
        )
        if len(selected) > max_thickness:
            selected = (
                selected[:max_thickness]
                if outer_side in {"top", "left"}
                else selected[-max_thickness:]
            )
        return selected

    row_hits = [
        int(y) for y in scan_rows
        if _strict_run(roi_binary[y, :]) >= roi_w * 0.55
    ]
    col_hits = [
        int(x) for x in scan_cols
        if _strict_run(roi_binary[:, x]) >= roi_h * 0.55
    ]
    row_frame_thickness = max(6, int(round(roi_h * 0.02)))
    col_frame_thickness = max(6, int(round(roi_w * 0.02)))

    def _extend_frame_group(
        group: list[int],
        *,
        side: str,
        max_thickness: int,
    ) -> list[int]:
        """把已命中的外侧图框组向其内侧延伸完整厚度。

        ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
        真实导出图框常有十余像素粗，而初始扫描带只有 12px。旧实现只删除
        扫描带内命中的上半段，图框内侧重影留作一条横贯全宽的前景，最终
        被骨架追踪成假曲线。只有与已确认最外侧图框连续、且仍满足长直线
        覆盖阈值的相邻行/列才继续并入，因此不会吞掉附近的真实谱线。
        """
        if not group or max_thickness < 1:
            return []
        selected = set(int(value) for value in group)
        if side in {"top", "left"}:
            cursor = max(selected) + 1
            step = 1
        else:
            cursor = min(selected) - 1
            step = -1
        is_row = side in {"top", "bottom"}
        axis_length = roi_h if is_row else roi_w
        required_run = (roi_w if is_row else roi_h) * 0.55
        while 0 <= cursor < axis_length and len(selected) < max_thickness:
            values = roi_binary[cursor, :] if is_row else roi_binary[:, cursor]
            if _strict_run(values) < required_run:
                break
            selected.add(cursor)
            cursor += step
        return sorted(selected)

    top_frame = _extend_frame_group(
        _select_outer_frame_group(
            [y for y in row_hits if y < roi_h / 2],
            outer_side="top",
            max_thickness=row_frame_thickness,
        ),
        side="top",
        max_thickness=row_frame_thickness,
    )
    bottom_frame = _extend_frame_group(
        _select_outer_frame_group(
            [y for y in row_hits if y >= roi_h / 2],
            outer_side="bottom",
            max_thickness=row_frame_thickness,
        ),
        side="bottom",
        max_thickness=row_frame_thickness,
    )
    left_frame = _extend_frame_group(
        _select_outer_frame_group(
            [x for x in col_hits if x < roi_w / 2],
            outer_side="left",
            max_thickness=col_frame_thickness,
        ),
        side="left",
        max_thickness=col_frame_thickness,
    )
    right_frame = _extend_frame_group(
        _select_outer_frame_group(
            [x for x in col_hits if x >= roi_w / 2],
            outer_side="right",
            max_thickness=col_frame_thickness,
        ),
        side="right",
        max_thickness=col_frame_thickness,
    )
    frame_rows = sorted(
        top_frame + bottom_frame
    )
    frame_cols = sorted(
        left_frame + right_frame
    )
    def _clear_neutral_frame_pixels(region: np.ndarray) -> None:
        """只擦除图框上的中性暗色像素，保留同行的彩色参考基线与曲线。

        ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
        彩色 JCPDS/PDF 参考谱常紧贴底轴画一条连续彩色基线。图框扫描会
        把这条长水平线与底轴并组，旧实现随后整行涂白，参考谱只剩离散竖棒，
        最终被 marker 碎片规则删掉。图框/JPEG 残边是低色度深色线，因此只在
        清理阶段保护高色度像素；图框检测与其余黑色谱线行为保持不变。
        """
        chroma = (
            region.max(axis=-1).astype(np.int16)
            - region.min(axis=-1).astype(np.int16)
        )
        region[chroma < 28] = 255

    for y in frame_rows:
        _clear_neutral_frame_pixels(roi[y, :, :])
        # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # JPEG anti-aliasing leaves a dark line immediately *outside* the
        # detected frame.  Keeping that strand makes filter_components bridge
        # it to left-side panel text such as "(c)" and produces a full-height
        # fake column.  Remove only the outside neighbour, not the plot
        # interior where a real curve may touch the frame.
        outside = y - 1 if y < roi_h / 2 else y + 1
        if 0 <= outside < roi_h:
            _clear_neutral_frame_pixels(roi[outside, :, :])
    for x in frame_cols:
        _clear_neutral_frame_pixels(roi[:, x, :])
        outside = x - 1 if x < roi_w / 2 else x + 1
        if 0 <= outside < roi_w:
            _clear_neutral_frame_pixels(roi[:, outside, :])
    _clear_frame_antialias_residuals(roi, frame_rows, frame_cols)

    # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # 封闭矩形 inset 是独立小图，不应与主图曲线混在同一个颜色掩膜里。
    # 先按四边几何检测并抹白其内部，再做颜色分离，避免 inset 边框、内部
    # 曲线和主曲线连成跨区域假轨迹；原始全图坐标写入 metadata 便于复核。
    inset_boxes_local = detect_inset_plot_boxes(roi)
    removed_inset_boxes: list[list[int]] = []
    for inset_x0, inset_y0, inset_x1, inset_y1 in inset_boxes_local:
        inset_x0 = max(0, min(roi_w, int(inset_x0)))
        inset_y0 = max(0, min(roi_h, int(inset_y0)))
        inset_x1 = max(inset_x0, min(roi_w, int(inset_x1)))
        inset_y1 = max(inset_y0, min(roi_h, int(inset_y1)))
        if inset_x1 - inset_x0 < 8 or inset_y1 - inset_y0 < 8:
            continue
        roi[inset_y0:inset_y1, inset_x0:inset_x1, :] = 255
        removed_inset_boxes.append([
            int(x0 + inset_x0),
            int(y0 + inset_y0),
            int(x0 + inset_x1),
            int(y0 + inset_y1),
        ])

    local_boxes: list[list[float]] = []
    for box in exclude_boxes or []:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            bx0, by0, bx1, by1 = (float(value) for value in box[:4])
        except (TypeError, ValueError):
            continue
        local_boxes.append([
            min(bx0, bx1) - float(x0),
            min(by0, by1) - float(y0),
            max(bx0, bx1) - float(x0),
            max(by0, by1) - float(y0),
        ])
    local_marker_boxes: list[list[float]] = []
    for box in (marker_exclude_boxes if marker_exclude_boxes is not None else exclude_boxes) or []:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            bx0, by0, bx1, by1 = (float(value) for value in box[:4])
        except (TypeError, ValueError):
            continue
        local_marker_boxes.append([
            min(bx0, bx1) - float(x0),
            min(by0, by1) - float(y0),
            max(bx0, bx1) - float(x0),
            max(by0, by1) - float(y0),
        ])
    horizontal_runner_rows: list[int] = []
    count_evidence: dict[str, Any] = {}
    masks = separate_by_color(
        roi,
        n_curves=n_curves,
        exclude_boxes=local_boxes,
        split_parallel_traces=split_parallel_traces,
        strip_horizontal_runners=strip_horizontal_runners,
        horizontal_runner_rows=horizontal_runner_rows,
        figure_kind=figure_kind,
        count_evidence_out=count_evidence,
    )
    roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    roi_gray_for_color = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_foreground = (
        (roi_gray_for_color < 248)
        & (roi_hsv[:, :, 2] < 253)
    )
    colored_pixel_mask = roi_foreground & _chromatic_mask(
        roi,
        roi_hsv,
        min_saturation=32,
        min_chroma=16,
    )
    colored_pixel_mask, _ = _suppress_dark_edge_fringes(
        roi,
        roi_hsv,
        roi_gray_for_color,
        roi_foreground,
        colored_pixel_mask,
    )
    normalized_figure_kind = str(figure_kind or "").lower()
    removed_schematic_clusters: list[int] = []
    if normalized_figure_kind == "eis_spectrum":
        kept_masks: list[np.ndarray] = []
        for mask_index, mask in enumerate(masks):
            if _is_schematic_diagram_mask(mask, normalized_figure_kind):
                removed_schematic_clusters.append(mask_index)
                continue
            kept_masks.append(mask)
        masks = kept_masks
        if n_curves is not None and len(masks) < int(n_curves):
            masks = _split_eis_luminance_masks(
                roi,
                masks,
                int(n_curves),
            )
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # marker 连接线重分配只适用于 EIS/阻抗类散点链路。旧实现对所有图型
    # 无条件执行，普通 XRD 图例中的彩色 marker 会夺走黑色主曲线的像素，
    # 把真实谱线重建成顶部水平假线。非 EIS 图保持原始颜色分组。
    if normalized_figure_kind == "eis_spectrum":
        masks = _reassign_marker_connectors(
            masks,
            colored_pixel_mask,
            exclude_boxes=local_marker_boxes,
        )
    marker_profiles: list[dict[str, Any]] = []
    colored_mask_count = 0
    for idx, mask in enumerate(masks):
        profile = _marker_only_profile(
            mask,
            exclude_boxes=local_marker_boxes,
        )
        active = mask > 0
        colored_pixels = int((active & colored_pixel_mask).sum())
        colored_fraction = float(colored_pixels) / max(1, int(active.sum()))
        profile["cluster"] = idx
        profile["colored_fraction"] = round(colored_fraction, 4)
        marker_profiles.append(profile)
        if (
            colored_fraction >= 0.25
            and profile.get("x_span", 0) >= int(roi_w * 0.18)
        ):
            colored_mask_count += 1
    colored_profiles = [
        profile for profile in marker_profiles
        if profile.get("colored_fraction", 0.0) >= 0.25
        and profile.get("x_span", 0) >= int(roi_w * 0.18)
    ]
    qualifying_profiles = [
        profile for profile in colored_profiles
        if profile.get("marker_like")
    ]
    continuous_colored_evidence = any(
        float(profile.get("column_coverage") or 0.0) >= 0.87
        and not profile.get("marker_like")
        for profile in colored_profiles
    )
    all_colored_marker_like = bool(
        colored_profiles
        and all(profile.get("marker_like") for profile in colored_profiles)
    )
    # EIS 仍保留“整图均为 marker”的整体判定，避免把坐标轴/分隔线误当数据；
    # 其他图型改为逐颜色组判断，从而既支持纯散点图，也支持
    # “黑色连续曲线 + 彩色离散 marker”的混合图。
    chart_marker_only = bool(
        not continuous_colored_evidence
        and normalized_figure_kind == "eis_spectrum"
        and len(qualifying_profiles) >= 2
        and all_colored_marker_like
    )
    trace_geometry = "continuous_curve"
    lab_image = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(float)
    text_mask = _local_box_mask((roi_h, roi_w), local_boxes)
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 参考棒保存为 metadata.reference_stick_patterns。只有同时满足“图例明确
    # 标注参考相”和“参考棒带连续水平基线”时，才把它视作一条独立的参考谱
    # 曲线；底部孤立 PDF 竖棒不进入 curves，避免把反射标记误计为数据曲线。
    keep_reference_sticks = _has_reference_legend(series_labels)
    curves, dropped = [], []
    dropped.extend({
        "cluster": int(cluster_index),
        "reason": "eis_schematic_diagram",
    } for cluster_index in removed_schematic_clusters)
    reference_stick_patterns: list[dict[str, Any]] = []
    hollow_marker_candidates: list[dict[str, Any]] = []
    per_curve_marker_only_indices: set[int] = set()

    def record_reference_stick_mask(idx: int, mask: np.ndarray) -> bool:
        """Record and optionally include a geometrically confirmed stick mask."""
        stick_trace = _reference_stick_curve(
            mask,
            allow_attached_baseline=keep_reference_sticks,
        )
        if stick_trace is None:
            return False
        selected_pixels = lab_image[mask > 0]
        signature = (
            [
                round(float(value), 2)
                for value in np.median(selected_pixels, axis=0)[:3]
            ]
            if len(selected_pixels) else []
        )
        reference_stick_patterns.append({
            "cluster": idx,
            "stick_count": int(stick_trace.get("stick_count") or 0),
            "stick_positions_px": list(
                stick_trace.get("stick_positions_px") or []
            ),
            "baseline_y": float(stick_trace.get("baseline_y") or 0.0),
            "baseline_coverage": float(
                stick_trace.get("baseline_coverage") or 0.0
            ),
            "baseline_max_gap_fraction": float(
                stick_trace.get("baseline_max_gap_fraction") or 1.0
            ),
            "continuous_baseline": bool(
                stick_trace.get("continuous_baseline")
            ),
            "x_span_px": int(stick_trace.get("x_span_px") or 0),
            "pixel_fraction": float(
                stick_trace.get("pixel_fraction") or 0.0
            ),
            "lower_band_pixel_fraction": float(
                stick_trace.get("lower_band_pixel_fraction") or 0.0
            ),
            "color_signature": signature,
            "legend_present": bool(keep_reference_sticks),
        })
        include_reference_curve = bool(
            keep_reference_sticks
            and stick_trace.get("continuous_baseline")
        )
        if include_reference_curve:
            stick_points = [
                [float(x), float(y)]
                for x, y in stick_trace.get("points") or []
            ]
            if len(stick_points) < 8:
                dropped.append({
                    "cluster": idx,
                    "reason": "too_few_points",
                })
                return True
            xs = [point[0] for point in stick_points]
            ys = [point[1] for point in stick_points]
            curves.append({
                "points": stick_points,
                "pixel_coordinates": stick_points,
                "confidence": 0.86,
                "color_signature": signature,
                "trace_kind": "reference_sticks",
                "segmentation_path": "reference_stick_geometry",
                "x_min_px": float(min(xs)),
                "x_max_px": float(max(xs)),
                "y_min_px": float(min(ys)),
                "y_max_px": float(max(ys)),
                "stick_count": int(stick_trace.get("stick_count") or 0),
            })
            reference_stick_patterns[-1]["included_as_curve"] = True
            return True
        dropped.append({
            "cluster": idx,
            "reason": (
                "reference_sticks_without_continuous_baseline"
                if keep_reference_sticks
                else "reference_sticks_without_legend"
            ),
            "stick_count": int(stick_trace.get("stick_count") or 0),
        })
        reference_stick_patterns[-1]["included_as_curve"] = False
        return True

    for idx, m in enumerate(masks):
        profile = marker_profiles[idx]
        # 参考棒几何必须先于注释主导过滤执行。否则同一色簇只要同时含有
        # 上方晶体结构插图或少量文字，就可能先被标成“注释碎片”，根本到
        # 不了参考棒识别分支。这里只在“多根贴底窄竖棒 + 足够横向覆盖”的
        # 严格几何证据成立时短路，普通文字/箭头不会命中。
        if record_reference_stick_mask(idx, m):
            continue
        # 文字/箭头主导的掩膜必须在 marker 判定之前排除。否则通用图型中的
        # 红色标注字形可能被局部极大值误当成若干散点中心。
        if _is_annotation_dominant_mask(m, text_mask):
            dropped.append({
                "cluster": idx,
                "reason": "annotation_dominant_mask",
            })
            continue
        achromatic_axis_composite = bool(
            float(profile.get("colored_fraction") or 0.0) < 0.25
            and float(profile.get("peak_x_span") or 0.0) >= float(img.shape[1]) * 0.85
            and float(profile.get("peak_y_span") or 0.0) >= float(img.shape[0]) * 0.78
        )
        per_curve_marker_only = _is_discrete_marker_profile(
            profile,
            figure_kind=normalized_figure_kind,
            roi_width=roi_w,
            roi_height=roi_h,
            axis_composite=achromatic_axis_composite,
        )
        use_marker_only = bool(chart_marker_only or per_curve_marker_only)
        if use_marker_only:
            if per_curve_marker_only:
                per_curve_marker_only_indices.add(idx)
            if (
                not profile.get("marker_like")
                or (
                    chart_marker_only
                    and float(profile.get("colored_fraction") or 0.0) < 0.25
                )
            ):
                dropped.append({
                    "cluster": idx,
                    "reason": "marker_only_non_marker_mask",
                    "compact_components": int(
                        profile.get("compact_components") or 0
                    ),
                    "column_coverage": profile.get("column_coverage"),
                })
                continue
            marker_points = [
                [float(point[0]), float(point[1])]
                for point in profile.get("points") or []
                if isinstance(point, (list, tuple)) and len(point) >= 2
            ]
            if len(marker_points) < 5:
                dropped.append({
                    "cluster": idx,
                    "reason": "marker_only_too_few_points",
                })
                continue
            xs = [point[0] for point in marker_points]
            ys = [point[1] for point in marker_points]
            selected_pixels = lab_image[m > 0]
            signature = (
                [
                    round(float(value), 2)
                    for value in np.median(selected_pixels, axis=0)[:3]
                ]
                if len(selected_pixels)
                else []
            )
            curves.append({
                "points": marker_points,
                "pixel_coordinates": marker_points,
                "confidence": _marker_confidence(profile),
                "color_signature": signature,
                "trace_kind": "marker_only",
                "sample_mode": "markers",
                "segmentation_path": "discrete_marker_components",
                "marker_count": len(marker_points),
                "marker_diameter_px": profile.get("marker_diameter_px"),
                "marker_median_gap_px": profile.get(
                    "median_gap_px"
                ),
                "marker_geometry": {
                    key: profile.get(key)
                    for key in (
                        "peak_count",
                        "compact_components",
                        "column_coverage",
                        "max_column_gap",
                        "marker_diameter_px",
                        "median_gap_px",
                        "largest_component_x_fraction",
                        "dense_chain_points_added",
                    )
                    if profile.get(key) is not None
                },
                "x_min_px": float(min(xs)),
                "x_max_px": float(max(xs)),
                "y_min_px": float(min(ys)),
                "y_max_px": float(max(ys)),
            })
            continue
        # 注释掩膜已在上方排除；插图仍放在 marker 之后，避免把一簇较大的
        # 实心散点误判成 inset 图片。后续骨架路径继续使用统一几何检查。
        if _is_dense_inset_mask(m):
            dropped.append({
                "cluster": idx,
                "reason": "dense_inset_mask",
            })
            continue
        # 空心 marker 作为额外候选保留，不直接覆盖常规骨架曲线。放在注释/
        # 插图过滤之后，避免把文字闭合孔、坐标轴孔或 inset 边界误当成 marker
        # 链；最终是否采用仍由上层证据融合统一判断。
        hollow_chain = _hollow_marker_chain(
            m,
            exclude_boxes=local_marker_boxes or local_boxes,
        )
        if hollow_chain is not None:
            selected_pixels = lab_image[m > 0]
            signature = (
                [
                    round(float(value), 2)
                    for value in np.median(selected_pixels, axis=0)[:3]
                ]
                if len(selected_pixels) else []
            )
            hollow_marker_candidates.append({
                "cluster": idx,
                **hollow_chain,
                "color_signature": signature,
                "colored_fraction": profile.get("colored_fraction"),
            })
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 多色堆叠谱中，黑色/灰色数据曲线与子图分隔线会落进同一个无彩色
        # 掩膜。颜色分支此前只清理了贴边坐标轴，没有清理图内全宽分隔线，
        # 于是一个接近零起伏的分隔线会被骨架当成黑色曲线，真实黑线反而
        # 丢失，最终触发曲线数不一致并整条快路径失败。这里只在后续骨架
        # 输入上清理“独立且零起伏的全宽横线”；若掩膜中本来只有平坦数据
        # 线，_strip_straight_horizontal_runners 会因缺少残余曲线而原样
        # 保留，不会误删合法平台线。
        skeleton_mask = m
        removed_separator_rows: list[int] = []
        if (
            normalized_figure_kind != "eis_spectrum"
            and float(profile.get("colored_fraction") or 0.0) < 0.25
        ):
            if strip_horizontal_runners:
                skeleton_mask, removed_separator_rows = (
                    _strip_straight_horizontal_runners(
                        m,
                    # OCR 文本框会在骨架前把底框横轴打断，残段连续宽度可能
                    # 只有约 60%。该分支只处理无彩色掩膜，且核心行并集复核会
                    # 拒绝缓慢起伏曲线（典型约 40%~50%）；入口放宽到 55%
                    # 可清除残轴，避免它经竖刻度/虚线粘到真实谱线。
                    min_row_width_ratio=0.55,
                        min_component_width_ratio=0.78,
                    )
                )
                horizontal_runner_rows.extend(removed_separator_rows)
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # JPEG 抗锯齿会在被删除的分隔线上下各残留 1~2px，并在图框附近
            # 留下短竖钩。骨架按列取点时会把这两个端点接回真实曲线上，
            # 在最终折线中形成一条贯穿面板的假竖线。只清理分隔线行附近的
            # 左右边缘窄带，不触碰绘图区内部的真实曲线穿越段。
            if removed_separator_rows:
                edge_columns = max(4, int(round(roi_w * 0.02)))
                for row in removed_separator_rows:
                    top = max(0, int(row) - 3)
                    bottom = min(roi_h, int(row) + 4)
                    skeleton_mask[top:bottom, :edge_columns] = 0
                    skeleton_mask[top:bottom, -edge_columns:] = 0
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # 堆叠子图可能各自有独立的左边框，长度不足整图 55% 因而逃过
            # 初始图框扫描。分隔线被拿掉后，这段竖框会与下层面板曲线相接，
            # 骨架会先把竖框顶端当成曲线起点。只检查最外侧 2% 列，并且
            # 只删除存在明显长竖段的列，避免裁掉正常数据曲线的区段。
            outer_columns = max(4, int(round(roi_w * 0.02)))
            minimum_vertical_run = max(12, int(round(roi_h * 0.20)))
            for column in [
                *range(outer_columns),
                *range(max(0, roi_w - outer_columns), roi_w),
            ]:
                values = (skeleton_mask[:, column] > 0).astype(np.uint8)
                padded = np.r_[0, values, 0]
                edges = np.flatnonzero(padded[1:] != padded[:-1])
                longest_run = (
                    int(np.max(edges[1::2] - edges[::2]))
                    if len(edges) else 0
                )
                if longest_run >= minimum_vertical_run:
                    skeleton_mask[:, column] = 0
        # 同色虚线拆层后，每条轨迹天然是“逐列单段但连通域碎片多”。
        # 这类已追踪轨迹直接进入骨架化；不能再让连通域过滤把虚线短段删掉。
        tracked_single_run = _is_single_run_column_trace(skeleton_mask)
        if tracked_single_run:
            clean = skeleton_mask.copy()
        else:
            clean = filter_components(
                skeleton_mask,
                exclude_boxes=local_boxes,
            )
        fragment_metrics = _mask_fragment_metrics(clean)
        if (
            not tracked_single_run
            and _is_fragmented_annotation_mask(fragment_metrics, profile)
        ):
            dropped.append({
                "cluster": idx,
                "reason": "fragmented_annotation_mask",
                "components": int(fragment_metrics.get("components") or 0),
                "column_coverage": round(
                    float(fragment_metrics.get("column_coverage") or 0.0),
                    4,
                ),
            })
            continue
        # 每列骨架
        pts = skeleton_curve(
            clean,
            trace_side=trace_side,
            exclude_boxes=local_boxes,
        )
        if len(pts) < 8:
            dropped.append({"cluster": idx, "reason": "too_few_points"})
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        conf = conf_of(pts, roi.shape)
        # 多碎片、低自洽置信度的轨迹通常是彩色文字、箭头或图例碎片；
        # 真正被遮挡后分成两段的连续曲线通常只有 1~2 个连通域，不触发。
        if (
            not tracked_single_run
            and
            not profile.get("marker_like")
            and conf < 0.70
            and int(fragment_metrics.get("components") or 0) >= 4
        ):
            dropped.append({
                "cluster": idx,
                "reason": "low_confidence_fragmented_trace",
            })
            continue
        selected_pixels = lab_image[m > 0]
        if len(selected_pixels):
            signature = [
                round(float(value), 2)
                for value in np.median(selected_pixels, axis=0)[:3]
            ]
        else:
            signature = []
        curves.append({
            "points": [[float(a), float(b)] for a, b in pts],
            "pixel_coordinates": [[float(a), float(b)] for a, b in pts],
            "confidence": conf,
            "color_signature": signature,
            "colored_fraction": profile.get("colored_fraction"),
            "x_min_px": float(min(xs)), "x_max_px": float(max(xs)),
            "y_min_px": float(min(ys)), "y_max_px": float(max(ys)),
            "segmentation_path": "continuous_skeleton",
        })

    is_deconvolution = str(figure_kind or "").lower() == "xps_deconvolution"
    merge_gap = max(3.0, float(roi_h) * 0.04) if is_deconvolution else 3.0
    curves, merged_clusters = merge_duplicate_curves(
        curves,
        (int(roi.shape[0]), int(roi.shape[1])),
        max_y_gap=merge_gap,
        max_p90_gap=(
            max(5.0, float(roi_h) * 0.065)
            if is_deconvolution else None
        ),
        max_color_distance=(45.0 if is_deconvolution else 18.0),
    )

    marker_curve_count = sum(
        curve.get("trace_kind") == "marker_only"
        for curve in curves
    )
    continuous_curve_count = len(curves) - marker_curve_count
    if curves and marker_curve_count == len(curves):
        trace_geometry = "marker_only"
    elif marker_curve_count and continuous_curve_count:
        trace_geometry = "mixed_curve_and_marker"
    else:
        trace_geometry = "continuous_curve"

    marker_group_records = [
        {
            "cluster": profile.get("cluster"),
            "point_count": profile.get("peak_count"),
            "compact_components": profile.get("compact_components"),
            "column_coverage": profile.get("column_coverage"),
            "x_span": profile.get("x_span"),
            "colored_fraction": profile.get("colored_fraction"),
            "marker_diameter_px": profile.get("marker_diameter_px"),
            "largest_component_x_fraction": profile.get(
                "largest_component_x_fraction"
            ),
            "segmentation_path": "discrete_marker_components",
        }
        for profile in (
            qualifying_profiles
            if chart_marker_only
            else [
                marker_profiles[index]
                for index in sorted(per_curve_marker_only_indices)
            ]
        )
    ]

    return {
        "curves": curves,
        "metadata": {
            "engine": "matcurvs_lite",
            "plot_area": [int(x0), int(y0), int(x1), int(y1)],
            "image_size": [int(img.shape[1]), int(img.shape[0])],
            "n_curves": len(curves),
            "dropped": dropped,
            "reference_stick_patterns": reference_stick_patterns,
            "hollow_marker_candidates": hollow_marker_candidates,
            "merged_duplicate_clusters": merged_clusters,
            "trace_geometry": trace_geometry,
            "segmentation_paths": {
                "marker_only": "discrete_marker_components",
                "continuous": "continuous_skeleton",
                "active": (
                    "mixed_curve_and_marker"
                    if marker_curve_count and continuous_curve_count
                    else (
                        "discrete_marker_components"
                        if marker_curve_count
                        else "continuous_skeleton"
                    )
                ),
            },
            "marker_only_groups": marker_group_records,
            "figure_kind": str(figure_kind or ""),
            "reference_legend_present": keep_reference_sticks,
            "count_evidence": count_evidence,
            "calibration": {
                "synthetic_ticks_used": True,
                "ocr_available": False,
                "method": "pixel_only_normalized",
                "note": "无 OCR 与官方权重；返回像素坐标，需人工标定真实单位",
            },
            "postprocess": {
                "applied": bool(frame_rows or frame_cols),
                "frame_rows_removed": frame_rows,
                "frame_cols_removed": frame_cols,
                "trace_side": trace_side,
                "text_boxes_passed": len(local_boxes),
                "marker_exclude_boxes_passed": len(local_marker_boxes),
                "inset_boxes_removed": removed_inset_boxes,
                "horizontal_runner_cleanup": {
                    "enabled": bool(strip_horizontal_runners),
                    "removed_rows": sorted(set(horizontal_runner_rows)),
                },
            },
        },
    }


def conf_of(points: list[tuple[float, float]], shape: tuple[int, ...]) -> float:
    return confidence(points, (int(shape[0]), int(shape[1])))


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    out = extract(sys.argv[1])
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
