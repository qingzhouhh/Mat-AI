"""Intent helpers for illustrative spectrum templates.

These helpers separate three common requests that otherwise collide when a
chat request carries an attachment:

1. generate a labelled illustrative spectrum template;
2. analyse the uploaded spectrum or PDF;
3. both, when the user explicitly asks for attachment analysis and templates.

The rules depend only on request semantics and never on a filename or image
hash.
"""
from __future__ import annotations

import re


_PATH_LINE_RE = re.compile(
    r"(?m)^\s*(?:附件路径|attachment(?:_path)?)\s*[:：].*$",
    re.IGNORECASE,
)
_PATH_TOKEN_RE = re.compile(
    r"(?:[A-Za-z]:\\|(?:\.{0,2}/))[^\s\"'，。；;]+?\."
    r"(?:png|jpe?g|webp|bmp|tiff?|pdf)",
    re.IGNORECASE,
)
_OUTPUT_ACTION_RE = re.compile(
    r"(?:输出|生成|绘制|画出|画一(?:张|幅|个)?|画个|给出|展示|提供|"
    r"制作|创建|来一(?:张|幅)|"
    r"output|generate|draw|plot|render|create|provide|show)",
    re.IGNORECASE,
)
_OUTPUT_OBJECT_RE = re.compile(
    r"(?:示意图|谱图|曲线图|图|谱|pattern|spectrum|plot|chart)",
    re.IGNORECASE,
)
_ILLUSTRATIVE_RE = re.compile(
    r"(?:典型|示例|示意|模板|样例|常见|通用|"
    r"typical|example|illustrative|template|schematic|demo)",
    re.IGNORECASE,
)
_ANALYSIS_ACTION_RE = re.compile(
    r"(?:分析|解析|提取|识别|读取|检测|计算|判断|测量|拟合|精修|"
    r"核对|检查|评估|导出|概述|总结|解读|概括|"
    r"analy[sz]e|extract|parse|identify|detect|read|measure|fit|"
    r"refine|check|evaluate|export|summari[sz]e|overview)",
    re.IGNORECASE,
)
_ATTACHMENT_REFERENCE_RE = re.compile(
    r"(?:上传|附件|这张|此图|该图|这幅|当前图|原图|图中|图上|"
    r"uploaded|attachment|this image|this figure|this file|"
    r"current image|pdf)",
    re.IGNORECASE,
)
_MEASUREMENT_TERM_RE = re.compile(
    r"(?:提取曲线|曲线|峰位|峰值|衍射峰|可靠性|精修|拟合|"
    r"extract curves?|peak|reliability|refinement|fit)",
    re.IGNORECASE,
)
_TEMPLATE_BOUNDARY_RE = re.compile(
    r"(?:[。；;！？!?\n]|"
    r"(?:[，,]?\s*)?(?:并且?|再|然后|随后|同时|另外)\s*"
    r"(?:分析|解析|提取|识别|计算|判断|测量|拟合|精修|核对|检查|"
    r"评估|导出|概述|总结|解读|概括|"
    r"analy[sz]e|extract|parse|identify|detect|measure|fit|"
    r"refine|check|evaluate|export|summari[sz]e|overview))",
    re.IGNORECASE,
)
_NEGATION_BEFORE_RE = re.compile(
    r"(?:不|不要|无需|不需要|别|勿|禁止|do\s+not|don't|without|"
    r"no\s+need\s+to)\s*(?:再|去|对)?\s*$",
    re.IGNORECASE,
)
_FAMILY_PATTERNS = (
    (
        "xps",
        re.compile(
            r"(?<![A-Za-z])xps(?![A-Za-z])|x射线光电子能谱|光电子能谱",
            re.IGNORECASE,
        ),
    ),
    (
        "xrd",
        re.compile(
            r"(?<![A-Za-z])xrd(?![A-Za-z])|x射线衍射|粉末衍射",
            re.IGNORECASE,
        ),
    ),
    (
        "eels",
        re.compile(
            r"(?<![A-Za-z])(?:eels?|els)(?![A-Za-z])|电子能量损失谱|能量损失谱",
            re.IGNORECASE,
        ),
    ),
)


def _current_cleaned_text(text: str) -> str:
    value = str(text or "")
    value = value.rsplit("当前问题：", 1)[-1]
    value = _PATH_LINE_RE.sub(" ", value)
    value = _PATH_TOKEN_RE.sub(" ", value)
    return re.sub(r"\s+", " ", value).strip()


def spectrum_template_families(text: str) -> list[str]:
    """Return requested illustrative spectrum families in request order.

    The output action and an explicit plot/spectrum object are required, so
    ordinary questions such as "XPS 的横轴是什么" and analysis requests such
    as "分析上传的 XRD 图" do not enter the template path.
    """
    value = _current_cleaned_text(text)
    if (
        not value
        or len(value) > 240
        or not _OUTPUT_ACTION_RE.search(value)
        or not _OUTPUT_OBJECT_RE.search(value)
    ):
        return []

    matches: list[tuple[int, int, str]] = []
    for output_match in _OUTPUT_ACTION_RE.finditer(value):
        boundary = _TEMPLATE_BOUNDARY_RE.search(value, output_match.end())
        segment_end = boundary.start() if boundary is not None else len(value)
        segment = value[output_match.start():segment_end]
        if not _OUTPUT_OBJECT_RE.search(segment):
            continue
        for order, (family, pattern) in enumerate(_FAMILY_PATTERNS):
            family_match = pattern.search(segment)
            if family_match is not None:
                matches.append(
                    (output_match.start() + family_match.start(), order, family)
                )
    ordered: list[str] = []
    seen: set[str] = set()
    for _, _, family in sorted(matches):
        if family not in seen:
            seen.add(family)
            ordered.append(family)
    return ordered


def has_illustrative_spectrum_cue(text: str) -> bool:
    """Return whether the current request explicitly asks for a diagram."""
    return bool(_ILLUSTRATIVE_RE.search(_current_cleaned_text(text)))


def _has_unnegated_match(pattern: re.Pattern[str], text: str) -> bool:
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 16):match.start()]
        if not _NEGATION_BEFORE_RE.search(prefix):
            return True
    return False


def attachment_analysis_requested(text: str, *, has_attachment: bool = False) -> bool:
    """Return whether the request explicitly targets attached measurement data."""
    value = _current_cleaned_text(text)
    if not value:
        return False

    has_action = _has_unnegated_match(_ANALYSIS_ACTION_RE, value)
    has_measurement_term = bool(_MEASUREMENT_TERM_RE.search(value))
    has_attachment_reference = bool(_ATTACHMENT_REFERENCE_RE.search(value))

    if has_attachment_reference and (has_action or has_measurement_term):
        return True
    if has_action and has_measurement_term:
        return True
    if has_attachment and has_action and not has_illustrative_spectrum_cue(value):
        return True
    return False
