"""Deterministic bilingual paper brief and structured evidence extraction.

##20261220 qing.zhou [PROJECT-ONLY] [OFFICIAL-DIFF]
Official MatCurvs only extracts chart geometry.  This module adds a compact,
auditable paper layer used by ``paper_processor`` and the Agent answer
formatter: Chinese reading digest, English evidence, chemical elements/
formulas, experimental conditions and characterisation techniques.

The rule-based digest never invents facts.  An optional Agent-side Qwen pass
can replace the Chinese prose with a fluent translation, while this module
remains the deterministic fallback and the source of structured facts.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any


SCHEMA_VERSION = "materials-agent/paper-brief/v1"

_ELEMENT_SYMBOLS = frozenset("""
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni
Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe
Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au
Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf
Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og
""".split())

_ELEMENT_NAMES: dict[str, tuple[str, str]] = {
    "H": ("氢", "Hydrogen"), "He": ("氦", "Helium"), "Li": ("锂", "Lithium"),
    "Be": ("铍", "Beryllium"), "B": ("硼", "Boron"), "C": ("碳", "Carbon"),
    "N": ("氮", "Nitrogen"), "O": ("氧", "Oxygen"), "F": ("氟", "Fluorine"),
    "Na": ("钠", "Sodium"), "Mg": ("镁", "Magnesium"), "Al": ("铝", "Aluminium"),
    "Si": ("硅", "Silicon"), "P": ("磷", "Phosphorus"), "S": ("硫", "Sulfur"),
    "Cl": ("氯", "Chlorine"), "K": ("钾", "Potassium"), "Ca": ("钙", "Calcium"),
    "Sc": ("钪", "Scandium"), "Ti": ("钛", "Titanium"), "V": ("钒", "Vanadium"),
    "Cr": ("铬", "Chromium"), "Mn": ("锰", "Manganese"), "Fe": ("铁", "Iron"),
    "Co": ("钴", "Cobalt"), "Ni": ("镍", "Nickel"), "Cu": ("铜", "Copper"),
    "Zn": ("锌", "Zinc"), "Ga": ("镓", "Gallium"), "Ge": ("锗", "Germanium"),
    "As": ("砷", "Arsenic"), "Se": ("硒", "Selenium"), "Br": ("溴", "Bromine"),
    "Sr": ("锶", "Strontium"), "Y": ("钇", "Yttrium"), "Zr": ("锆", "Zirconium"),
    "Nb": ("铌", "Niobium"), "Mo": ("钼", "Molybdenum"), "Ru": ("钌", "Ruthenium"),
    "Rh": ("铑", "Rhodium"), "Pd": ("钯", "Palladium"), "Ag": ("银", "Silver"),
    "Cd": ("镉", "Cadmium"), "In": ("铟", "Indium"), "Sn": ("锡", "Tin"),
    "Sb": ("锑", "Antimony"), "Te": ("碲", "Tellurium"), "Ba": ("钡", "Barium"),
    "La": ("镧", "Lanthanum"), "Ce": ("铈", "Cerium"), "Pr": ("镨", "Praseodymium"),
    "Nd": ("钕", "Neodymium"), "Sm": ("钐", "Samarium"), "Eu": ("铕", "Europium"),
    "Gd": ("钆", "Gadolinium"), "Tb": ("铽", "Terbium"), "Dy": ("镝", "Dysprosium"),
    "Er": ("铒", "Erbium"), "Yb": ("镱", "Ytterbium"), "Lu": ("镥", "Lutetium"),
    "Hf": ("铪", "Hafnium"), "Ta": ("钽", "Tantalum"), "W": ("钨", "Tungsten"),
    "Re": ("铼", "Rhenium"), "Os": ("锇", "Osmium"), "Ir": ("铱", "Iridium"),
    "Pt": ("铂", "Platinum"), "Au": ("金", "Gold"), "Hg": ("汞", "Mercury"),
    "Tl": ("铊", "Thallium"), "Pb": ("铅", "Lead"), "Bi": ("铋", "Bismuth"),
    "Th": ("钍", "Thorium"), "U": ("铀", "Uranium"), "Cs": ("铯", "Cesium"),
}

_ENGLISH_ELEMENT_NAMES = {
    english.lower(): symbol
    for symbol, (_, english) in _ELEMENT_NAMES.items()
}
_ENGLISH_ELEMENT_NAMES.update({
    "aluminum": "Al", "cesium": "Cs", "sulphur": "S",
})

_FORMULA_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"((?:[A-Z][a-z]?\d*(?:\.\d+)?){2,}"
    r"(?:\((?:[A-Z][a-z]?\d*(?:\.\d+)?)+\)\d*(?:\.\d+)?)?)"
    r"(?![A-Za-z0-9])"
)
_ELEMENT_LIST_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z][a-z]?(?:\s*[,、/]\s*[A-Z][a-z]?){1,})(?![A-Za-z0-9])"
)

_NON_FORMULA_TOKENS = frozenset({
    "NCs", "QDs", "NPs", "NRs", "NWs", "NSs", "LLMs", "MARS", "POPC",
    "PEG", "PVDF", "PVA", "Nafion", "DMSO", "DMF", "THF", "MOFs", "COFs",
})
_COMMON_SMALL_FORMULAS = frozenset({
    "CO", "NO", "SO", "CS2", "CO2", "SO2", "NO2", "N2O", "N2O4",
    "H2O", "H2O2", "NH3", "CH4", "C2H4", "C2H6", "C6H6", "B2O3", "P2O5",
})

# ##20261220 qing.zhou [PROJECT-ONLY] [FACT-EXTRACTION]
# A two-symbol token without stoichiometric digits can also be an OCR/line-wrap
# fragment such as "NLi".  Reject nonmetal-leading pairs that carry a metal on
# the right while retaining normal salts (NaCl, MgO), covalent binaries (SiC)
# and common small molecules.
_NONMETALS = frozenset(
    "H He B C N O F Ne Si P S Cl Ar Ge As Se Br Kr Sb Te I Xe At Rn".split()
)

_MATERIAL_TERMS: tuple[tuple[str, str], ...] = (
    ("water-stable perovskite nanocomposite", "水稳定钙钛矿纳米复合材料"),
    ("perovskite nanocrystal", "钙钛矿纳米晶"),
    ("perovskite nanocrystals", "钙钛矿纳米晶"),
    ("solid-state electrolyte", "固态电解质"),
    ("lithium-ion battery", "锂离子电池"),
    ("sodium-ion battery", "钠离子电池"),
    ("metal-organic framework", "金属有机框架"),
    ("covalent organic framework", "共价有机框架"),
    ("metal halide perovskite", "金属卤化物钙钛矿"),
    ("perovskite", "钙钛矿"),
    ("nanocomposite", "纳米复合材料"),
    ("nanocrystal", "纳米晶"),
    ("nanoparticle", "纳米颗粒"),
    ("nanowire", "纳米线"),
    ("nanosheet", "纳米片"),
    ("quantum dot", "量子点"),
    ("graphene", "石墨烯"),
    ("mxene", "MXene"),
    ("zeolite", "分子筛"),
    ("cathode", "正极"),
    ("anode", "负极"),
    ("electrode", "电极"),
    ("electrolyte", "电解质"),
    ("catalyst", "催化剂"),
    ("photocatalyst", "光催化剂"),
    ("polymer", "聚合物"),
    ("ceramic", "陶瓷"),
    ("alloy", "合金"),
    ("semiconductor", "半导体"),
    ("solar cell", "太阳能电池"),
    ("fuel cell", "燃料电池"),
    ("biomaterial", "生物材料"),
)

_TECHNIQUES: tuple[tuple[str, str, str], ...] = (
    ("XRD", "X 射线衍射", r"\b(?:XRD|X-ray diffraction)\b"),
    ("XPS", "X 射线光电子能谱", r"\b(?:XPS|X-ray photoelectron spectroscopy)\b"),
    ("Raman", "拉曼光谱", r"\bRaman\b"),
    ("FTIR", "傅里叶变换红外光谱", r"\b(?:FTIR|FT-IR|infrared spectroscopy)\b"),
    ("UV-Vis", "紫外-可见吸收/反射光谱", r"\b(?:UV[–-]?Vis|UV[–-]?visible)\b"),
    ("SEM", "扫描电子显微镜", r"\b(?:SEM|scanning electron microscop\w*)\b"),
    ("TEM", "透射电子显微镜", r"\b(?:TEM|transmission electron microscop\w*)\b"),
    ("HRTEM", "高分辨透射电子显微镜", r"\bHRTEM\b"),
    ("AFM", "原子力显微镜", r"\b(?:AFM|atomic force microscop\w*)\b"),
    ("EIS", "电化学阻抗谱", r"\b(?:EIS|electrochemical impedance spectroscopy)\b"),
    ("CV", "循环伏安", r"\b(?:CV|cyclic voltammetry)\b"),
    ("GCD", "恒流充放电", r"\b(?:GCD|galvanostatic charge[- ]discharge)\b"),
    ("NMR", "核磁共振", r"\b(?:NMR|nuclear magnetic resonance)\b"),
    ("BET", "比表面积分析", r"\b(?:BET|Brunauer[–-]Emmett[–-]Teller)\b"),
    ("TGA", "热重分析", r"\b(?:TGA|thermogravimetric analysis)\b"),
    ("DLS", "动态光散射", r"\b(?:DLS|dynamic light scattering)\b"),
    ("XANES", "X 射线吸收近边结构", r"\bXANES\b"),
    ("EXAFS", "扩展 X 射线吸收精细结构", r"\bEXAFS\b"),
    ("XRF", "X 射线荧光光谱", r"\bXRF\b"),
    ("Rietveld", "Rietveld 精修", r"\bRietveld\b"),
    ("DFT", "密度泛函理论", r"\b(?:DFT|density functional theory)\b"),
    ("AIMD", "从头算分子动力学", r"\bAIMD\b"),
    ("NEB", "微动弹性带计算", r"\bNEB\b"),
)

_CONDITION_PATTERNS: tuple[dict[str, Any], ...] = (
    {
        "category": "heating_rate", "label_zh": "升温速率",
        "unit": "°C/min",
        "regex": re.compile(
            r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?(?:\s*[-–~]\s*\d+(?:\.\d+)?)?)\s*"
            r"(?:°C|℃)\s*(?:/|per\s*)?(?:min(?:ute)?|min[-−]1|min⁻¹)\b",
            re.I,
        ),
    },
    {
        "category": "temperature", "label_zh": "温度",
        "unit": "",
        "regex": re.compile(
            r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?(?:\s*[-–~]\s*\d+(?:\.\d+)?)?)\s*"
            r"(?P<unit>°C|℃|K)\b",
            re.I,
        ),
    },
    {
        "category": "time", "label_zh": "时间",
        "unit": "",
        "regex": re.compile(
            r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?(?:\s*[-–~]\s*\d+(?:\.\d+)?)?)\s*"
            r"(?P<unit>months?|days?|hrs?|hours?|h|mins?|minutes?|min|secs?|seconds?|s)\b"
        ),
    },
    {
        "category": "pressure", "label_zh": "压力",
        "unit": "",
        "regex": re.compile(
            r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?(?:\s*[-–~]\s*\d+(?:\.\d+)?)?)\s*"
            r"(?P<unit>GPa|MPa|kPa|bar|mbar|atm|Pa)\b",
            re.I,
        ),
    },
    {
        "category": "concentration", "label_zh": "浓度",
        "unit": "",
        "regex": re.compile(
            r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?(?:\s*[-–~]\s*\d+(?:\.\d+)?)?)\s*"
            r"(?P<unit>mol\s*L[-−]1|mmol\s*L[-−]1|mg\s*mL[-−]1|μg\s*mL[-−]1|mol/L|mmol/L|mg/mL|mM|μM|M)\b"
        ),
    },
    {
        "category": "voltage", "label_zh": "电压",
        "unit": "",
        "regex": re.compile(
            r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?(?:\s*[-–~]\s*\d+(?:\.\d+)?)?)\s*"
            r"(?P<unit>kV|mV|V)\b"
        ),
    },
    {
        "category": "current_density", "label_zh": "电流密度",
        "unit": "",
        "regex": re.compile(
            r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?(?:\s*[-–~]\s*\d+(?:\.\d+)?)?)\s*"
            r"(?P<unit>mA\s*(?:cm[-−]2|/cm2)|A\s*(?:cm[-−]2|/cm2))\b"
        ),
    },
    {
        "category": "rotation_speed", "label_zh": "转速",
        "unit": "rpm",
        "regex": re.compile(
            r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?)\s*(?:rpm|r/min)\b",
            re.I,
        ),
    },
    {
        "category": "cycles", "label_zh": "循环/迭代",
        "unit": "",
        "regex": re.compile(
            r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?(?:\s*[-–~]\s*\d+(?:\.\d+)?)?)\s*"
            r"(?P<unit>(?:experimental\s+)?(?:cycles?|iterations?))\b",
            re.I,
        ),
    },
    {
        "category": "performance", "label_zh": "比例/提升",
        "unit": "",
        "regex": re.compile(
            r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?(?:\s*[-–~]\s*\d+(?:\.\d+)?)?)\s*"
            r"(?P<unit>%|-?fold|times)\b",
            re.I,
        ),
    },
    {
        "category": "atmosphere", "label_zh": "气氛",
        "unit": "",
        "regex": re.compile(
            r"\b(?:under|in|flowing|using)\s+(?:a\s+|an\s+)?"
            r"(?P<value>(?:high[- ]purity\s+)?(?:Ar|argon|N2|nitrogen|O2|oxygen|air|CO2|H2|H2/Ar|N2/H2|vacuum))",
            re.I,
        ),
    },
    {
        "category": "pH", "label_zh": "pH",
        "unit": "",
        "regex": re.compile(r"\bpH\s*(?:of|=|:)?\s*(?P<value>\d+(?:\.\d+)?)\b", re.I),
    },
)

_TITLE_PHRASES: tuple[tuple[str, str], ...] = tuple(sorted((
    ("knowledge-driven autonomous materials research", "知识驱动的自主材料研究"),
    ("collaborative multi-agent and robotic system", "协作多智能体与机器人系统"),
    ("water-stable perovskite nanocomposite", "水稳定钙钛矿纳米复合材料"),
    ("structure–property relationships", "结构–性能关系"),
    ("structure-property relationships", "结构–性能关系"),
    ("high-throughput computations", "高通量计算"),
    ("lithium-ion battery materials", "锂离子电池材料"),
    ("li-ion battery materials", "锂离子电池材料"),
    ("first-principles calculations", "第一性原理计算"),
    ("density functional theory", "密度泛函理论"),
    ("solid-state electrolytes", "固态电解质"),
    ("quantitative description on", "定量描述"),
    ("machine learning", "机器学习"),
    ("deep learning", "深度学习"),
    ("perovskite nanocrystals", "钙钛矿纳米晶"),
    ("water-stable", "水稳定"),
    ("autonomous", "自主"),
    ("materials research", "材料研究"),
    ("synthesis", "合成"),
    ("characterization", "表征"),
    ("electrocatalysts", "电催化剂"),
    ("electrocatalyst", "电催化剂"),
    ("cathode materials", "正极材料"),
    ("anode materials", "负极材料"),
    ("battery materials", "电池材料"),
    ("materials", "材料"),
    ("batteries", "电池"),
    ("battery", "电池"),
    ("catalysts", "催化剂"),
    ("catalyst", "催化剂"),
    ("mechanisms", "机理"),
    ("mechanism", "机理"),
    ("properties", "性能"),
    ("performance", "性能"),
    ("structure", "结构"),
    ("based on", "基于"),
    ("high-throughput", "高通量"),
    ("computations", "计算"),
    ("characterization", "表征"),
    ("for", "用于"),
    ("via", "通过"),
    ("using", "采用"),
    ("and", "与"),
    ("of", "的"),
    ("on", "关于"),
), key=lambda item: len(item[0]), reverse=True))

_TITLE_EXACT_ZH = {
    "knowledge-driven autonomous materials research via collaborative multi-agent and robotic system":
        "知识驱动的协作多智能体与机器人自主材料研究系统",
}


def _collapse(value: str) -> str:
    return " ".join(str(value or "").split())


def _excerpt(text: str, start: int, end: int, radius: int = 86) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    snippet = text[left:right].strip(" ,;:，；：")
    prefix = "…" if left > 0 else ""
    suffix = "…" if right < len(text) else ""
    return f"{prefix}{snippet}{suffix}"[:240]


def _sentence_split(text: str) -> list[str]:
    return [
        _collapse(item)
        for item in re.split(r"(?<=[.!?。！？])\s+", _collapse(text))
        if item.strip()
    ]


def _compact_english(text: str | None, max_chars: int) -> str:
    sentences = _sentence_split(str(text or ""))
    selected: list[str] = []
    for sentence in sentences:
        candidate = " ".join([*selected, sentence])
        if selected and len(candidate) > max_chars:
            break
        selected.append(sentence)
        if len(" ".join(selected)) >= max_chars:
            break
    value = " ".join(selected or sentences[:1])
    return value[:max_chars].rstrip(" ,;，；") + ("…" if len(value) > max_chars else "")


def _is_formula(token: str) -> bool:
    if token in _NON_FORMULA_TOKENS:
        return False
    cleaned = re.sub(r"\(|\)\d*|\d+(?:\.\d+)?", "", token)
    parts = re.findall(r"[A-Z][a-z]?", cleaned)
    valid = (
        len(parts) >= 2
        and "".join(parts) == cleaned
        and all(part in _ELEMENT_SYMBOLS for part in parts)
    )
    if not valid:
        return False
    has_digit = bool(re.search(r"\d", token))
    if not has_digit and len(parts) > 2:
        return False
    if not has_digit and len(parts) == 2 and all(len(part) == 1 for part in parts):
        return token in _COMMON_SMALL_FORMULAS
    if not has_digit and len(parts) == 2:
        first, second = parts
        if first in _NONMETALS and second not in _NONMETALS:
            return False
    if has_digit and len(parts) == 2 and all(len(part) == 1 for part in parts):
        return token in _COMMON_SMALL_FORMULAS
    return True


def _extract_formulas(text: str, limit: int = 16) -> list[str]:
    counts: Counter[str] = Counter()
    for match in _FORMULA_CANDIDATE_RE.finditer(text):
        token = match.group(1).strip(".,;:()[]")
        if 2 <= len(token) <= 72 and _is_formula(token):
            counts[token] += 1
    ranked = sorted(counts, key=lambda token: (-counts[token], -len(token), token))
    return ranked[:limit]


def _extract_elements(text: str, formulas: list[str]) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    for formula in formulas:
        for symbol in re.findall(r"[A-Z][a-z]?", formula):
            if symbol in _ELEMENT_SYMBOLS:
                counts[symbol] += max(1, text.count(formula))
    for match in _ELEMENT_LIST_RE.finditer(text):
        symbols = re.findall(r"[A-Z][a-z]?", match.group(1))
        if len(symbols) >= 2 and all(symbol in _ELEMENT_SYMBOLS for symbol in symbols):
            for symbol in symbols:
                counts[symbol] += 1
    lowered = text.lower()
    for name, symbol in _ENGLISH_ELEMENT_NAMES.items():
        occurrences = len(re.findall(rf"\b{re.escape(name)}\b", lowered))
        if occurrences:
            counts[symbol] += occurrences
    ranked = sorted(counts, key=lambda symbol: (-counts[symbol], symbol))
    output: list[dict[str, Any]] = []
    for symbol in ranked[:20]:
        name_zh, name_en = _ELEMENT_NAMES.get(symbol, (symbol, symbol))
        output.append({
            "symbol": symbol,
            "name_zh": name_zh,
            "name_en": name_en,
            "mentions": int(counts[symbol]),
        })
    return output


def _extract_materials(text: str) -> list[dict[str, Any]]:
    matches: list[tuple[int, int, str, str]] = []
    for english, chinese in _MATERIAL_TERMS:
        pattern = re.compile(rf"(?i)\b{re.escape(english)}s?\b")
        for match in pattern.finditer(text):
            matches.append((match.start(), match.end(), english, chinese))
    # Prefer the most specific phrase when spans overlap.
    selected: list[tuple[int, int, str, str]] = []
    for item in sorted(matches, key=lambda value: (-(value[1] - value[0]), value[0])):
        if any(item[0] < other[1] and other[0] < item[1] for other in selected):
            continue
        selected.append(item)
    counts: Counter[tuple[str, str]] = Counter(
        (english, chinese) for _, _, english, chinese in selected
    )
    return [
        {"name_en": english, "name_zh": chinese, "mentions": count}
        for (english, chinese), count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0][0])
        )[:12]
    ]


def _extract_techniques(text: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for name, name_zh, pattern in _TECHNIQUES:
        mentions = len(re.findall(pattern, text, re.I))
        if mentions:
            output.append({
                "name": name,
                "name_zh": name_zh,
                "mentions": mentions,
            })
    return sorted(output, key=lambda item: (-item["mentions"], item["name"]))[:16]


def _extract_conditions(
    page_text: list[dict[str, Any]],
    *,
    limit: int = 14,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    per_page: defaultdict[int, int] = defaultdict(int)
    for page in page_text:
        page_no = int(page.get("page") or 0)
        text = _collapse(str(page.get("text") or ""))
        if not text:
            continue
        lowered = text.lower()
        method_page = any(
            token in lowered
            for token in (
                "experimental", "materials and methods", "method section",
                "synthesis", "preparation", "characterization",
            )
        )
        priority = 0 if 1 <= page_no <= 3 else 1 if method_page else 2
        for spec in _CONDITION_PATTERNS:
            for match in spec["regex"].finditer(text):
                if per_page[page_no] >= 5:
                    break
                value = _collapse(match.group("value"))
                groupdict = match.groupdict()
                unit = _collapse(groupdict.get("unit") or spec.get("unit") or "")
                if unit.startswith("-"):
                    unit = unit.lstrip("-")
                before = text[max(0, match.start() - 2): match.start()]
                if re.search(r"\d[,.]$", before):
                    continue
                canonical_unit = re.sub(
                    r"^(?:experimental\s+)", "", unit.lower()
                )
                key = (spec["category"], value.lower(), canonical_unit)
                if key in seen:
                    continue
                context = text[max(0, match.start() - 55): match.end() + 55].lower()
                if re.search(r"\b(?:page|pages|figure|fig\.|table|ref\.?|reference)\b", context):
                    # Still keep a numeric fact when the surrounding clause is
                    # clearly a measurement; reject only citation/page access.
                    if re.search(r"\b(?:page|pages)\s+\d+|\b(?:figure|fig\.|table)\s+\d+", context):
                        continue
                seen.add(key)
                per_page[page_no] += 1
                candidates.append({
                    "category": spec["category"],
                    "label_zh": spec["label_zh"],
                    "value": value,
                    "unit": unit,
                    "page": page_no,
                    "evidence": _excerpt(text, match.start(), match.end()),
                    "_priority": priority,
                    "_offset": match.start(),
                })
    # Cover categories instead of filling the brief with one repeated unit.
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in sorted(candidates, key=lambda value: (
        value["_priority"], value["page"], value["_offset"]
    )):
        grouped[item["category"]].append(item)
    for category in grouped:
        grouped[category] = grouped[category][:3]
    selected: list[dict[str, Any]] = []
    round_index = 0
    while len(selected) < limit:
        added = False
        for category in sorted(grouped):
            values = grouped[category]
            if round_index < len(values):
                selected.append(values[round_index])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        round_index += 1
    selected.sort(key=lambda value: (
        value["_priority"], value["page"], value["_offset"]
    ))
    return [
        {key: value for key, value in item.items() if not key.startswith("_")}
        for item in selected[:limit]
    ]


def _translate_title_rules(title: str) -> str:
    normalized = _collapse(title)
    exact = _TITLE_EXACT_ZH.get(normalized.lower())
    if exact:
        return exact
    translated = normalized
    for english, chinese in _TITLE_PHRASES:
        translated = re.sub(
            rf"(?i)(?<![A-Za-z]){re.escape(english)}(?![A-Za-z])",
            chinese,
            translated,
        )
    translated = _collapse(translated).strip(" -:;,，")
    translated = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", translated)
    # Only advertise a complete Chinese title when no long English term is left.
    if re.search(r"[\u4e00-\u9fff]", translated) and not re.search(r"[A-Za-z]{4,}", translated):
        return translated
    return ""


def _build_chinese_digest(
    *,
    title: str,
    title_zh: str,
    techniques: list[dict[str, Any]],
    materials: list[dict[str, Any]],
    elements: list[dict[str, Any]],
    formulas: list[str],
    conditions: list[dict[str, Any]],
) -> str:
    parts: list[str] = []
    subject = title_zh or title
    if subject:
        parts.append(f"研究对象：《{subject}》。")
    if techniques:
        parts.append(
            "方法与表征："
            + "、".join(item["name_zh"] for item in techniques[:5])
            + "。"
        )
    material_names = [item["name_zh"] for item in materials[:4]]
    if formulas:
        material_names.extend(formulas[:3])
    if material_names:
        parts.append("材料/体系：" + "、".join(dict.fromkeys(material_names)) + "。")
    elif elements:
        parts.append(
            "涉及元素："
            + "、".join(f"{item['symbol']}（{item['name_zh']}）" for item in elements[:8])
            + "。"
        )
    if conditions:
        condition_text = []
        for item in conditions[:6]:
            value = f"{item['value']} {item['unit']}".strip()
            condition_text.append(f"{item['label_zh']} {value}")
        parts.append("关键条件/量化信息：" + "；".join(condition_text) + "。")
    if not parts:
        parts.append("未从原文中稳定抽取到可核验的结构化事实，请查看英文摘要和原文。")
    return "".join(parts)[:620]


def build_paper_brief(
    *,
    metadata: dict[str, Any],
    summary: dict[str, Any],
    sections: list[dict[str, Any]],
    page_text: list[dict[str, Any]],
    figures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a compact, source-grounded bilingual brief for a paper."""

    title = _collapse(str(metadata.get("title") or "未命名论文"))
    abstract = str(summary.get("abstract") or "")
    key_points = [
        _compact_english(str(item), 260)
        for item in (summary.get("key_points") or [])
        if str(item).strip()
    ][:4]

    focus_parts = [title, abstract, " ".join(key_points)]
    focus_parts.extend(
        str(section.get("excerpt") or "")
        for section in (sections or [])[:8]
        if isinstance(section, dict)
    )
    focus_parts.extend(
        str(figure.get("caption") or "")
        for figure in (figures or [])[:12]
        if isinstance(figure, dict)
    )
    for page in (page_text or [])[:10]:
        focus_parts.append(str(page.get("text") or ""))
    focus_text = "\n".join(part for part in focus_parts if part.strip())

    formulas = _extract_formulas(focus_text)
    elements = _extract_elements(focus_text, formulas)
    materials = _extract_materials(focus_text)
    techniques = _extract_techniques(focus_text)
    conditions = _extract_conditions(page_text or [])
    title_zh = _translate_title_rules(title)
    abstract_en = _compact_english(abstract, 520)
    digest_zh = _build_chinese_digest(
        title=title,
        title_zh=title_zh,
        techniques=techniques,
        materials=materials,
        elements=elements,
        formulas=formulas,
        conditions=conditions,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "deterministic_bilingual_rules_v1",
        "title": {"en": title, "zh": title_zh},
        "abstract": {
            "en": abstract_en,
            "zh": digest_zh,
            "zh_kind": "structured_digest",
        },
        "key_conclusions": [
            {"en": item, "zh": ""}
            for item in key_points
        ],
        "materials": {
            "formulas": formulas,
            "elements": elements,
            "types": materials,
        },
        "experimental_conditions": conditions,
        "techniques": techniques,
        "notes": [
            "中文速览由确定性规则从英文原文与结构化事实生成，不添加原文没有的事实。",
            "关键结论保留英文原句作为核对依据；Agent 可在非 deterministic 模式下用本地 Qwen 补全中文译述。",
            "实验条件与量化信息均保留页码和原文片段，仍需结合原论文核对实验上下文。",
        ],
    }


def apply_translation(
    paper: dict[str, Any],
    translation: dict[str, Any],
    *,
    model: str = "",
) -> dict[str, Any]:
    """Apply optional Qwen translation to a paper brief in place."""

    brief = paper.get("paper_brief")
    if not isinstance(brief, dict) or not isinstance(translation, dict):
        return paper
    title_zh = _collapse(str(translation.get("title_zh") or ""))
    abstract_zh = _collapse(str(translation.get("abstract_zh") or ""))
    conclusions = translation.get("key_conclusions_zh")
    if title_zh:
        brief.setdefault("title", {})["zh"] = title_zh
    if abstract_zh:
        abstract = brief.setdefault("abstract", {})
        abstract["zh"] = abstract_zh
        abstract["zh_kind"] = "llm_translation"
    if isinstance(conclusions, list):
        items = brief.get("key_conclusions") or []
        for index, value in enumerate(conclusions):
            if index >= len(items):
                break
            text = _collapse(str(value or ""))
            if text:
                items[index]["zh"] = text
    brief["translation"] = {
        "status": "translated" if (title_zh or abstract_zh or conclusions) else "fallback",
        "model": model,
        "scope": "title_abstract_key_conclusions",
        "grounding": "source_text_only",
    }
    return paper

