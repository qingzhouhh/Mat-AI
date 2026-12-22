"""成分特征工程 —— 训练脚本与预测工具共用，避免两份实现漂移。"""
from __future__ import annotations

import re
import numpy as np

# 常用元素的原子序数、Pauling 电负性、相对原子质量（覆盖数据集绝大多数元素）
ELEM = {
    "H": (1, 2.20, 1.008), "He": (2, 0.0, 4.003), "Li": (3, 0.98, 6.941),
    "Be": (4, 1.57, 9.012), "B": (5, 2.04, 10.811), "C": (6, 2.55, 12.011),
    "N": (7, 3.04, 14.007), "O": (8, 3.44, 15.999), "F": (9, 3.98, 18.998),
    "Ne": (10, 0.0, 20.180), "Na": (11, 0.93, 22.990), "Mg": (12, 1.31, 24.305),
    "Al": (13, 1.61, 26.982), "Si": (14, 1.90, 28.085), "P": (15, 2.19, 30.974),
    "S": (16, 2.58, 32.065), "Cl": (17, 3.16, 35.453), "Ar": (18, 0.0, 39.948),
    "K": (19, 0.82, 39.098), "Ca": (20, 1.00, 40.078), "Sc": (21, 1.36, 44.956),
    "Ti": (22, 1.54, 47.867), "V": (23, 1.63, 50.942), "Cr": (24, 1.66, 51.996),
    "Mn": (25, 1.55, 54.938), "Fe": (26, 1.83, 55.845), "Co": (27, 1.88, 58.933),
    "Ni": (28, 1.91, 58.693), "Cu": (29, 1.90, 63.546), "Zn": (30, 1.65, 65.409),
    "Ga": (31, 1.81, 69.723), "Ge": (32, 2.01, 72.641), "As": (33, 2.18, 74.922),
    "Se": (34, 2.55, 78.960), "Br": (35, 2.96, 79.904), "Kr": (36, 3.00, 83.798),
    "Rb": (37, 0.82, 85.468), "Sr": (38, 0.95, 87.620), "Y": (39, 1.22, 88.906),
    "Zr": (40, 1.33, 91.224), "Nb": (41, 1.6, 92.906), "Mo": (42, 2.16, 95.940),
    "Tc": (43, 1.9, 98.0), "Ru": (44, 2.2, 101.07), "Rh": (45, 2.28, 102.906),
    "Pd": (46, 2.20, 106.42), "Ag": (47, 1.93, 107.868), "Cd": (48, 1.69, 112.411),
    "In": (49, 1.78, 114.818), "Sn": (50, 1.96, 118.710), "Sb": (51, 2.05, 121.760),
    "Te": (52, 2.1, 127.60), "I": (53, 2.66, 126.904), "Xe": (54, 2.60, 131.293),
    "Cs": (55, 0.79, 132.905), "Ba": (56, 0.89, 137.327), "La": (57, 1.10, 138.905),
    "Ce": (58, 1.12, 140.116), "Pr": (59, 1.13, 140.908), "Nd": (60, 1.14, 144.242),
    "Pm": (61, 1.13, 145.0), "Sm": (62, 1.17, 150.36), "Eu": (63, 1.2, 151.964),
    "Gd": (64, 1.20, 157.25), "Tb": (65, 1.1, 158.925), "Dy": (66, 1.22, 162.500),
    "Ho": (67, 1.23, 164.930), "Er": (68, 1.24, 167.259), "Tm": (69, 1.25, 168.934),
    "Yb": (70, 1.1, 173.054), "Lu": (71, 1.27, 174.967), "Hf": (72, 1.3, 178.49),
    "Ta": (73, 1.5, 180.948), "W": (74, 2.36, 183.84), "Re": (75, 1.9, 186.207),
    "Os": (76, 2.2, 190.23), "Ir": (77, 2.20, 192.217), "Pt": (78, 2.28, 195.084),
    "Au": (79, 2.54, 196.967), "Hg": (80, 2.00, 200.59), "Tl": (81, 1.62, 204.383),
    "Pb": (82, 2.33, 207.2), "Bi": (83, 2.02, 208.980), "Th": (90, 1.3, 232.038),
    "U": (92, 1.38, 238.029),
}
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")


def parse_formula(formula: str) -> dict[str, float]:
    """把化学式解析为 {元素: 原子数}，支持括号。"""
    counts: dict[str, float] = {}
    # 递归展开括号：如 Ca(OH)2 -> Ca1 O2 H2
    s = formula.replace(" ", "")
    stack: list[dict[str, float]] = [{}]
    i = 0
    while i < len(s):
        if s[i] == "(":
            stack.append({})
            i += 1
        elif s[i] == ")":
            grp = stack.pop()
            i += 1
            m = re.match(r"\d*\.?\d*", s[i:])
            mult = float(m.group()) if m and m.group() else 1.0
            i += len(m.group()) if m else 0
            for el, n in grp.items():
                stack[-1][el] = stack[-1].get(el, 0) + n * mult
        else:
            m = _TOKEN.match(s, i)
            if not m:
                i += 1
                continue
            el, num = m.group(1), m.group(2)
            n = float(num) if num else 1.0
            stack[-1][el] = stack[-1].get(el, 0) + n
            i = m.end()
    return stack[0] if stack else counts


def featurize(formula: str) -> np.ndarray:
    """成分统计特征：元素数、原子序数/电负性/原子量的均值+标准差+极值、原子总数。"""
    counts = parse_formula(formula)
    if not counts:
        return np.zeros(11)
    total = sum(counts.values())
    zs, ens, ms = [], [], []
    weights = []
    for el, n in counts.items():
        if el not in ELEM:
            continue
        z, en, m = ELEM[el]
        zs.append(z); ens.append(en if en > 0 else 2.0); ms.append(m)
        weights.append(n)
    if not zs:
        return np.zeros(11)
    w = np.array(weights)
    arrs = [np.array(x) for x in (zs, ens, ms)]
    feats = [len(counts), total]
    for a in arrs:
        avg = float(np.average(a, weights=w))
        feats += [avg, float(np.sqrt(np.average((a - avg) ** 2, weights=w))),
                  float(a.min()), float(a.max())]
    feats += [0.0] * max(0, 11 - len(feats))
    return np.asarray(feats[:11], dtype=float)


