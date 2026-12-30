"""Extract query entities and verify that retrieved evidence mentions them.

##20261215 qing.zhou [PROJECT-ONLY]
The local retriever previously allowed semantic neighbours of a missing
person/team to be attributed to that entity.  This module keeps the check
generic: people, teams, organisations, chemical formulas, explicit material
phrases and quoted terms are all treated as grounded entities.  Retrieval
must either return a chunk containing the entity or explicitly report that the
entity is absent from the local static corpus.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any, Iterable


_SUBSCRIPT_TRANSLATION = str.maketrans(
    "₀₁₂₃₄₅₆₇₈₉₊₋",
    "0123456789+-",
)

_PERIODIC_ELEMENTS = frozenset({
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
})

_COMMON_SURNAMES = frozenset(
    "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华"
    "金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方"
    "俞任袁柳酆鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅"
    "皮卞齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄米贝明臧"
    "计伏成戴谈宋茅庞熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危"
    "江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍虞万支柯昝管卢莫"
    "经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉钮龚程嵇邢滑"
    "裴陆荣翁荀羊於惠甄曲家封芮羿储靳汲邴糜松井段富巫乌焦巴弓"
    "牧隗山谷车侯宓蓬全郗班仰秋仲伊宫宁仇栾暴甘钭厉戎祖武符刘"
    "景詹束龙叶幸司韶郜黎蓟薄印宿白怀蒲邰从鄂索咸籍赖卓蔺屠蒙"
    "池乔阴郁胥能苍双闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍却璩桑桂"
    "濮牛寿通边扈燕冀郏浦尚农温别庄晏柴瞿阎充慕连茹习宦艾鱼容"
    "向古易慎戈廖庾终暨居衡步都耿满弘匡国文寇广禄阙东欧殳沃利"
    "蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空曾毋沙乜养鞠须丰"
    "巢关蒯相查后荆红游竺权逯盖益桓公"
)

_QUESTION_OR_GENERIC_TERMS = frozenset({
    "什么", "哪些", "哪种", "哪个", "这种", "那种", "该", "上述",
    "相关", "常见", "新型", "其他", "其它", "一种", "多种", "所有",
    "材料", "物质", "样品", "体系", "方向", "研究", "工作", "内容",
    "课题", "团队", "课题组", "研究组", "老师", "教授", "研究员",
    "博士", "院士", "机构", "单位", "公司", "企业", "大学", "学院",
    "研究所", "研究院", "实验室", "中心", "催化剂", "反应", "方法",
})

_ACRONYM_STOPLIST = frozenset({
    "COF", "MOF", "XRD", "XPS", "XAS", "XANES", "EXAFS", "SEM",
    "TEM", "DFT", "NEB", "EIS", "GCD", "DOS", "PDOS", "RWP",
    "SEI", "BET", "FTIR", "NMR", "EPR", "ESR", "ICP", "PL",
})

_MATERIAL_SUFFIXES = (
    "复合材料", "纳米颗粒", "量子点", "荧光材料", "发光材料", "电极材料",
    "电池材料", "催化材料", "薄膜", "晶体", "陶瓷", "合金", "电池",
    "催化剂", "荧光粉", "聚合物", "材料",
)

_MATERIAL_STOP_PREFIXES = (
    "什么", "哪些", "哪种", "这个", "这种", "该", "上述", "相关",
    "常见", "新型", "一种", "多种", "其他", "其它", "所有", "各种",
)

_MATERIAL_BAD_MARKERS = (
    "是", "做", "什么", "哪些", "哪种", "如何", "怎么", "研究", "方向",
    "课题", "团队", "老师", "教授", "制备", "合成", "性能", "应用",
    "分析", "说明", "介绍", "属于", "相关", "关于", "梳理", "总结",
    "概述", "归纳", "分类", "典型", "设计", "方法", "体系", "组成部件",
    "解释", "概括", "阐述", "简述", "比较", "对比", "列出", "列举",
)

_ORG_SUFFIXES = (
    "大学", "学院", "研究所", "研究院", "实验室", "研究中心", "公司", "企业",
)

# Conservative common Chinese material names that do not end in "材料".
# This only controls grounding; it is never used as an answer source.
_MATERIAL_LEXICON = (
    "二氧化硅", "氧化硅", "氧化铝", "氧化锌", "氧化钛", "二氧化钛",
    "钴酸锂", "磷酸铁锂", "锰酸锂", "石墨烯", "碳纳米管", "钙钛矿",
    "石榴石", "尖晶石", "橄榄石", "黑磷", "氮化硼", "二硫化钼",
    "二硫化钨", "金属有机框架", "共价有机框架",
)

_FORMULA_ALIASES = {
    "sio2": ("二氧化硅", "氧化硅"),
    "nacl": ("氯化钠", "岩盐"),
    "licoo2": ("钴酸锂",),
    "lifepo4": ("磷酸铁锂",),
    "al2o3": ("氧化铝",),
    "tio2": ("二氧化钛",),
    "zno": ("氧化锌",),
    "fe2o3": ("氧化铁", "三氧化二铁"),
    "h2o": ("水",),
}

_CASE_INSENSITIVE_FORMULAS = {
    "nacl": "NaCl",
    "sio2": "SiO2",
    "licoo2": "LiCoO2",
    "lifepo4": "LiFePO4",
    "al2o3": "Al2O3",
    "tio2": "TiO2",
    "zno": "ZnO",
    "fe2o3": "Fe2O3",
    "h2o": "H2O",
}

_INTRO_PREFIX = (
    r"(?:请问|请|帮我|我想知道|了解一下|介绍一下|解释一下|说明一下|"
    r"概括一下|梳理一下|介绍|了解|解释|说明|概括|梳理|阐述|简述|"
    r"归纳|比较|对比|列出|列举|查询|检索|搜索|查找|分析|总结|概述|"
    r"说说|谈谈|关于|有关)"
)

# Institution abbreviations are common in Chinese questions, for example
# “中科院光机所孙炳恒……”.  Keep this prefix narrow enough that ordinary
# person-name questions are not consumed as an organisation.
_CHINESE_INSTITUTION_PREFIX = (
    r"(?:(?:中国科学院|中科院|中国社会科学院|中国工程院)?"
    r"[\u4e00-\u9fff]{2,18}?"
    r"(?:研究所|研究院|大学|学院|实验室|研究中心|所|院))"
)

_PERSON_PREDICATE = (
    r"(?:是做什么材料的?|是做什么方向的?|是做什么的?|做什么材料的?|"
    r"的研究方向|研究方向是什么|是谁|主要研究什么|主要研究方向是什么)"
)

_PERSON_NAME_BLOCKLIST = (
    "课题组", "研究组", "团队", "研究所", "研究院",
    "大学", "学院", "实验室", "研究中心",
)


@dataclass(frozen=True)
class EntityMention:
    """One query entity and the aliases acceptable in retrieved evidence."""

    text: str
    kind: str
    terms: tuple[str, ...]
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_current_question(question: str) -> str:
    text = str(question or "")
    if "当前问题：" in text:
        text = text.rsplit("当前问题：", 1)[-1]
    return text.strip()


def normalize_entity_text(value: Any) -> str:
    """Normalize CJK/ASCII punctuation, whitespace, case and subscripts."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.translate(_SUBSCRIPT_TRANSLATION).lower()
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", text)


def _normalize_with_map(value: str) -> tuple[str, list[int]]:
    """Return normalized text plus the raw index for every normalized char."""
    raw = unicodedata.normalize("NFKC", str(value or ""))
    raw = raw.translate(_SUBSCRIPT_TRANSLATION).lower()
    chars: list[str] = []
    mapping: list[int] = []
    for index, char in enumerate(raw):
        if re.match(r"[0-9a-z\u4e00-\u9fff]", char):
            chars.append(char)
            mapping.append(index)
    return "".join(chars), mapping


def _clean_entity(value: str) -> str:
    cleaned = unicodedata.normalize("NFKC", str(value or "")).strip()
    cleaned = re.sub(
        rf"^(?:{_INTRO_PREFIX}\s*)+",
        "",
        cleaned,
    )
    cleaned = re.sub(r"^(?:的|是|对|在)\s*", "", cleaned)
    return cleaned.strip(" \t\r\n，。！？；：、,.!?;:\"'“”‘’()（）[]【】")


def _is_generic(value: str) -> bool:
    normalized = normalize_entity_text(value)
    if not normalized or normalized in {
        normalize_entity_text(term) for term in _QUESTION_OR_GENERIC_TERMS
    }:
        return True
    return len(normalized) < 2


def _looks_like_person_name(value: str) -> bool:
    """Apply conservative Chinese-name heuristics shared by all patterns."""
    name = _clean_entity(value)
    return bool(
        2 <= len(name) <= 4
        and name[0] in _COMMON_SURNAMES
        and not _is_generic(name)
        and not any(marker in name for marker in _PERSON_NAME_BLOCKLIST)
    )


def _dedupe_mentions(mentions: Iterable[EntityMention]) -> list[EntityMention]:
    priority = {
        "person": 0,
        "team": 1,
        "organization": 2,
        "formula": 3,
        "spectral_label": 4,
        "quoted": 5,
        "material": 6,
    }
    output: list[EntityMention] = []
    seen: dict[str, EntityMention] = {}
    for mention in mentions:
        key = normalize_entity_text(mention.text)
        if not key or _is_generic(mention.text):
            continue
        previous = seen.get(key)
        if previous is None or priority.get(mention.kind, 9) < priority.get(previous.kind, 9):
            seen[key] = mention
    for mention in seen.values():
        output.append(mention)
    output.sort(key=lambda item: (priority.get(item.kind, 9), normalize_entity_text(item.text)))
    return output[:8]


def _is_formula(candidate: str) -> bool:
    if candidate in _ACRONYM_STOPLIST:
        return False
    if not re.search(r"[A-Z]", candidate):
        return False
    tokens = re.findall(r"[A-Z][a-z]?", candidate.replace("/", ""))
    if len(tokens) < 2 or any(token not in _PERIODIC_ELEMENTS for token in tokens):
        return False
    if re.search(r"\d", candidate):
        return True
    # Require at least one lower-case element tail (NaCl, MgO) so all-caps
    # acronyms such as COF/DFT are not mistaken for chemical formulas.
    return any(len(token) == 2 for token in tokens)


def _formula_terms(candidate: str) -> tuple[str, ...]:
    key = normalize_entity_text(candidate)
    terms = [candidate, *_FORMULA_ALIASES.get(key, ())]
    return tuple(dict.fromkeys(item for item in terms if item))


def _organization_terms(display: str) -> tuple[str, ...]:
    terms = [display]
    parent = re.match(
        r"(中国科学院|中国社会科学院|中国工程院|国务院|教育部|科技部|"
        r"国家自然科学基金委员会)",
        display,
    )
    remainder = display[parent.end():] if parent else display
    if parent and len(normalize_entity_text(remainder)) >= 4:
        # "中国科学院上海硅酸盐研究所" should accept the specific institute
        # name, not every unrelated CAS institute via the parent alias.
        terms.append(remainder)
    elif parent:
        terms.append(parent.group(1))
    root_scope = remainder if parent else display
    first = re.search(
        r"(大学|学院|研究所|研究院|实验室|研究中心|公司|企业)",
        root_scope,
    )
    if first and first.end() < len(root_scope):
        root = root_scope[: first.end()]
        if len(normalize_entity_text(root)) >= 2:
            terms.append(root)
    return tuple(dict.fromkeys(
        item for item in terms
        if item and normalize_entity_text(item)
    ))


def _material_terms(phrase: str) -> tuple[str, ...]:
    cleaned = _clean_entity(phrase)
    terms: list[str] = [cleaned]
    core = cleaned
    for suffix in _MATERIAL_SUFFIXES:
        if core.endswith(suffix):
            core = core[: -len(suffix)]
            break
    core = re.sub(r"^(?:新型|高性能|复合|功能|纳米|二维|三维|高熵)+", "", core)
    core = re.sub(r"(?:基|掺杂|修饰|包覆)$", "", core)
    for candidate in (core, core.split("基")[0] if "基" in core else "", core.split("基")[-1] if "基" in core else ""):
        candidate = candidate.strip()
        if len(normalize_entity_text(candidate)) >= 2:
            terms.append(candidate)
    if core:
        terms.append(f"{core}材料")
    deduped = []
    seen = set()
    for item in terms:
        key = normalize_entity_text(item)
        if key and key not in seen:
            seen.add(key)
            deduped.append(item)
    return tuple(deduped or [cleaned])


def _has_bad_material_prefix(prefix: str) -> bool:
    return (
        any(marker in prefix for marker in _MATERIAL_BAD_MARKERS)
        or prefix.endswith(_ORG_SUFFIXES)
    )


def extract_query_entities(question: str) -> list[EntityMention]:
    """Extract high-confidence entities from a user question.

    The extractor deliberately stays conservative.  It is better to leave a
    broad conceptual query unconstrained than to reject valid synonym-based
    evidence.  Named people, teams, organisations, formulas, explicit material
    phrases and quoted terms are strong enough to require grounding.
    """
    text = _strip_current_question(question)
    text = text.translate(_SUBSCRIPT_TRANSLATION)
    mentions: list[EntityMention] = []

    # Quoted terms are the strongest possible explicit entity marker.
    quoted_spans: list[tuple[int, int]] = []
    for match in re.finditer(
        r"[\"“”‘’『』「」]([^\"“”‘’『』「」]{2,80})[\"“”‘’『』「」]",
        text,
    ):
        raw = _clean_entity(match.group(1))
        if not _is_generic(raw):
            mentions.append(EntityMention(raw, "quoted", (raw,), True))
            quoted_spans.append(match.span())

    # Chemical formulas and material formulas.  Slash formulas cover catalyst
    # notation such as Pt/C while still requiring valid periodic elements.
    formula_pattern = re.compile(
        r"(?<![A-Za-z0-9])((?:[A-Z][a-z]?\d*|\([^()]{1,20}\)\d*){2,})(?![A-Za-z0-9])"
    )
    for match in formula_pattern.finditer(text):
        if any(left <= match.start() and match.end() <= right for left, right in quoted_spans):
            continue
        candidate = match.group(1)
        if _is_formula(candidate):
            mentions.append(EntityMention(
                candidate,
                "formula",
                _formula_terms(candidate),
                True,
            ))
    # Accept common formulas typed with imperfect element casing (for example
    # "NaCL" or "SIO2") without broadly case-folding arbitrary acronyms.
    for match in re.finditer(
        r"(?<![A-Za-z0-9])(" + "|".join(
            re.escape(item) for item in _CASE_INSENSITIVE_FORMULAS
        ) + r")(?![A-Za-z0-9])",
        text,
        re.IGNORECASE,
    ):
        if any(left <= match.start() and match.end() <= right for left, right in quoted_spans):
            continue
        canonical = _CASE_INSENSITIVE_FORMULAS[match.group(1).lower()]
        mentions.append(EntityMention(
            canonical,
            "formula",
            _formula_terms(canonical),
            True,
        ))
    slash_formula_pattern = re.compile(
        r"(?<![A-Za-z0-9])([A-Z][a-z]?\d*(?:/[A-Z][a-z]?\d*)+)(?![A-Za-z0-9])"
    )
    for match in slash_formula_pattern.finditer(text):
        if any(left <= match.start() and match.end() <= right for left, right in quoted_spans):
            continue
        candidate = match.group(1)
        if _is_formula(candidate):
            mentions.append(EntityMention(
                candidate,
                "formula",
                _formula_terms(candidate),
                True,
            ))

    # Explicit spectroscopy orbital labels (e.g. XPS Si 2p / Sn 3d5/2).
    spectral_pattern = re.compile(
        r"(?:XPS|XAS|XANES|EXAFS|光电子能谱|吸收谱)\s*[:：]?\s*"
        r"([A-Z][a-z]?\s*\d[a-z](?:\d?/\d)?)(?![A-Za-z0-9])"
    )
    for match in spectral_pattern.finditer(text):
        raw = match.group(1).strip()
        compact_label = re.sub(r"\s+", "", raw)
        mentions.append(EntityMention(
            raw,
            "spectral_label",
            (raw, compact_label),
            True,
        ))

    # Chinese team/organisation suffix forms: 刘建军课题组, 清华大学,
    # 中国科学院上海硅酸盐研究所.
    team_pattern = re.compile(
        rf"(?:^|[，。！？；：、\s]|{_INTRO_PREFIX})"
        r"([\u4e00-\u9fff]{2,12}?)"
        r"(课题组|研究组|团队)"
    )
    for match in team_pattern.finditer(text):
        base = _clean_entity(match.group(1))
        suffix = match.group(2)
        if _is_generic(base):
            continue
        display = f"{base}{suffix}"
        mentions.append(EntityMention(
            display,
            "team",
            tuple(dict.fromkeys((display, base))),
            True,
        ))

    org_pattern = re.compile(
        rf"(?:^|[，。！？；：、\s]|{_INTRO_PREFIX})"
        r"((?:中国科学院|中国社会科学院|中国工程院)?"
        r"[\u4e00-\u9fff]{2,24}?"
        r"(?:大学|学院|研究所|研究院|实验室|研究中心|公司|企业)"
        r"(?:[\u4e00-\u9fff]{1,12}?(?:学院|系|中心|实验室|研究所|研究院))?)"
    )
    for match in org_pattern.finditer(text):
        display = _clean_entity(match.group(1))
        if _is_generic(display):
            continue
        mentions.append(EntityMention(
            display,
            "organization",
            _organization_terms(display),
            True,
        ))

    # Chinese person with role suffix or common query predicate.
    role_pattern = re.compile(
        rf"(?:^|[，。！？；：、\s]|{_INTRO_PREFIX})\s*"
        rf"(?:{_CHINESE_INSTITUTION_PREFIX}\s*(?:的)?\s*)?"
        r"([\u4e00-\u9fff]{2,4})"
        r"(教授|研究员|院士|老师|博士)"
    )
    for match in role_pattern.finditer(text):
        name = _clean_entity(match.group(1))
        if _looks_like_person_name(name):
            mentions.append(EntityMention(f"{name}{match.group(2)}", "person", (name,), True))

    # Plain "介绍一下张三" / "介绍一下张三，中科院某所" queries.  The surname
    # filter prevents generic overview phrases such as "介绍一下材料" from
    # being misclassified as people.
    intro_person = re.compile(
        r"^(?:请问|麻烦)?(?:介绍一下|介绍|了解|查询|检索|搜索|查找)\s*"
        r"([\u4e00-\u9fff]{2,4}?)"
        r"(?=$|[，。！？；：、\s]|教授|研究员|院士|老师|博士)"
    )
    for match in intro_person.finditer(text.strip()):
        name = _clean_entity(match.group(1))
        if _looks_like_person_name(name):
            mentions.append(EntityMention(name, "person", (name,), True))

    person_predicate = re.compile(
        rf"^(?:{_INTRO_PREFIX})?\s*"
        rf"(?:{_CHINESE_INSTITUTION_PREFIX}\s*(?:的)?\s*)?"
        r"([\u4e00-\u9fff]{2,4}?)\s*"
        rf"{_PERSON_PREDICATE}"
    )
    for match in person_predicate.finditer(text.strip()):
        name = _clean_entity(match.group(1))
        if _looks_like_person_name(name):
            mentions.append(EntityMention(name, "person", (name,), True))

    # English person/team forms.
    english_role = re.compile(
        r"(?:Prof\.?|Professor|Dr\.?)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})"
    )
    for match in english_role.finditer(text):
        name = match.group(1).strip()
        mentions.append(EntityMention(name, "person", (name,), True))
    english_team = re.compile(
        r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})(?:'s|’s)?\s+"
        r"(?:research\s+group|group|team|lab|laboratory)",
        re.IGNORECASE,
    )
    for match in english_team.finditer(text):
        name = match.group(1).strip()
        if not _is_generic(name):
            mentions.append(EntityMention(name, "team", (name,), True))

    # Explicit material phrases, including Chinese and ASCII names.  A prefix
    # containing question/action words (e.g. "孙炳恒是做什么材料") is rejected
    # so a person predicate is not misread as a material entity.
    material_pattern = re.compile(
        r"([A-Za-z][A-Za-z0-9+./·\-]{1,24}(?:\s+[A-Za-z0-9+./·\-]{1,24}){0,3}|"
        r"[\u4e00-\u9fff]{2,12}?)"
        r"\s*"
        r"(复合材料|纳米颗粒|量子点|荧光材料|发光材料|电极材料|电池材料|催化材料|"
        r"薄膜|晶体|陶瓷|合金|电池|催化剂|荧光粉|聚合物|材料)"
    )
    material_spans: list[tuple[int, int]] = []
    for match in material_pattern.finditer(text):
        prefix = _clean_entity(match.group(1))
        suffix = match.group(2)
        if not prefix or _is_generic(prefix):
            continue
        if any(prefix.startswith(item) for item in _MATERIAL_STOP_PREFIXES):
            continue
        if _has_bad_material_prefix(prefix):
            continue
        phrase = f"{prefix}{suffix}"
        if _is_generic(phrase):
            continue
        mentions.append(EntityMention(phrase, "material", _material_terms(phrase), True))
        material_spans.append(match.span())

    # Common Chinese material names that do not use a generic suffix.
    # Skip hits already contained inside a longer material phrase.
    for term in _MATERIAL_LEXICON:
        start = 0
        while True:
            index = text.find(term, start)
            if index < 0:
                break
            span = (index, index + len(term))
            if not any(
                left <= span[0] and span[1] <= right
                for left, right in material_spans
            ):
                mentions.append(EntityMention(
                    term,
                    "material",
                    _material_terms(term),
                    True,
                ))
                material_spans.append(span)
            start = index + len(term)

    return _dedupe_mentions(mentions)


def _result_haystack(result: dict[str, Any]) -> str:
    authors = result.get("authors")
    if isinstance(authors, (list, tuple)):
        authors_text = " ".join(str(item) for item in authors)
    else:
        authors_text = str(authors or "")
    parts = [
        result.get("title"),
        authors_text,
        result.get("section"),
        result.get("text"),
        result.get("source"),
    ]
    return " ".join(str(part) for part in parts if part)


def _reference_like_text(text: str) -> bool:
    """Detect bibliography/reference chunks that should not attribute people.

    An author name appearing in another paper's bibliography is not evidence
    that the named person authored the local document.
    """
    raw = str(text or "")
    if not raw:
        return False
    numbered = len(re.findall(r"[\[［]\s*\d{1,3}\s*[\]］]", raw))
    year_pages = len(re.findall(
        r"(?:19|20)\d{2}\s*[，,.;；]\s*\d{1,4}",
        raw,
    ))
    citation_hints = len(re.findall(
        r"(?:\bet\s+al\.?|\bDOI\b|doi:|\[J\]|Chin\.\s*J\.|Acta\s+Mater\.)",
        raw,
        re.IGNORECASE,
    ))
    return numbered + year_pages + citation_hints >= 3


def _metadata_haystack(result: dict[str, Any]) -> str:
    authors = result.get("authors")
    if isinstance(authors, (list, tuple)):
        authors_text = " ".join(str(item) for item in authors)
    else:
        authors_text = str(authors or "")
    return " ".join(
        str(part)
        for part in (
            result.get("title"),
            authors_text,
            result.get("journal"),
            result.get("section"),
        )
        if part
    )


def ground_results(
    question: str,
    results: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify query entities against retrieved chunks and filter ungrounded hits."""
    entities = extract_query_entities(question)
    items = [dict(item) for item in results if isinstance(item, dict)]
    if not entities:
        return items, {
            "checked": False,
            "matched": True,
            "partial": False,
            "entities": [],
            "matched_entities": [],
            "missing_entities": [],
            "discarded_results": 0,
            "action": "no_named_entity",
        }

    haystacks = [
        normalize_entity_text(_result_haystack(item))
        for item in items
    ]
    metadata_haystacks = [
        normalize_entity_text(_metadata_haystack(item))
        for item in items
    ]
    reference_flags = [
        _reference_like_text(str(item.get("text") or ""))
        for item in items
    ]
    entity_matches: dict[str, list[str]] = {}
    for entity in entities:
        matched_terms = []
        for term in entity.terms:
            needle = normalize_entity_text(term)
            searchable = haystacks
            if entity.kind in {"person", "team", "organization"}:
                searchable = [
                    metadata_haystack
                    if reference_only else full_haystack
                    for metadata_haystack, full_haystack, reference_only in zip(
                        metadata_haystacks,
                        haystacks,
                        reference_flags,
                    )
                ]
            if needle and any(needle in haystack for haystack in searchable):
                matched_terms.append(term)
        entity_matches[entity.text] = matched_terms

    matched_entities = [
        entity.text for entity in entities if entity_matches.get(entity.text)
    ]
    missing_entities = [
        entity.text for entity in entities if not entity_matches.get(entity.text)
    ]
    required = [entity for entity in entities if entity.required]
    matched_required = [
        entity for entity in required if entity_matches.get(entity.text)
    ]

    if required and not matched_required:
        return [], {
            "checked": True,
            "matched": False,
            "partial": False,
            "entities": [entity.to_dict() for entity in entities],
            "matched_entities": [],
            "missing_entities": [entity.text for entity in required],
            "candidate_count": len(items),
            "returned_count": 0,
            "discarded_results": len(items),
            "action": "entity_not_in_local_corpus",
        }

    kept: list[dict[str, Any]] = []
    matched_entity_set = set(matched_entities)
    for item, haystack, metadata_haystack, reference_only in zip(
        items,
        haystacks,
        metadata_haystacks,
        reference_flags,
    ):
        item_matches = [
            entity.text for entity in entities
            if entity.text in matched_entity_set
            and any(
                normalize_entity_text(term) in (
                    metadata_haystack
                    if reference_only
                    and entity.kind in {"person", "team", "organization"}
                    else haystack
                )
                for term in entity.terms
            )
        ]
        if required and not item_matches:
            continue
        if item_matches:
            item["matched_entities"] = item_matches
        kept.append(item)

    return kept, {
        "checked": True,
        "matched": bool(matched_entities),
        "partial": bool(missing_entities),
        "entities": [entity.to_dict() for entity in entities],
        "matched_entities": matched_entities,
        "missing_entities": missing_entities,
        "candidate_count": len(items),
        "returned_count": len(kept),
        "discarded_results": max(0, len(items) - len(kept)),
        "action": "grounded" if not missing_entities else "partial_entity_match",
    }


def focus_snippet(
    text: str,
    entities: Iterable[dict[str, Any] | EntityMention | str],
    *,
    max_chars: int = 360,
) -> str:
    """Return a bounded excerpt centered on entity occurrences."""
    raw = str(text or "")
    if not raw:
        return ""
    terms: list[str] = []
    for entity in entities:
        if isinstance(entity, dict):
            candidates = entity.get("terms") or [entity.get("text")]
        elif isinstance(entity, EntityMention):
            candidates = entity.terms
        else:
            candidates = [entity]
        for candidate in candidates or []:
            if candidate:
                terms.append(str(candidate))
    if not terms:
        return raw[:max_chars]

    normalized, mapping = _normalize_with_map(raw)
    windows: list[tuple[int, int]] = []
    for term in terms:
        needle = normalize_entity_text(term)
        if not needle:
            continue
        start = 0
        while True:
            found = normalized.find(needle, start)
            if found < 0:
                break
            raw_index = mapping[found] if found < len(mapping) else 0
            left = max(0, raw_index - max_chars // 3)
            right = min(len(raw), left + max_chars)
            windows.append((left, right))
            start = found + max(1, len(needle))
            if len(windows) >= 4:
                break
    if not windows:
        return raw[:max_chars]

    windows.sort()
    merged: list[tuple[int, int]] = []
    for left, right in windows:
        if not merged or left > merged[-1][1]:
            merged.append((left, right))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))

    pieces: list[str] = []
    remaining = max_chars
    for left, right in merged:
        if remaining <= 0:
            break
        piece = raw[left : min(right, left + remaining)].strip()
        if piece:
            pieces.append(piece)
            remaining -= len(piece)
    result = " … ".join(pieces)
    return result[:max_chars]


def entity_grounding_for_evidence(
    evidence: Iterable[dict[str, Any]],
) -> dict[str, Any] | None:
    """Find the first literature entity-grounding result in Agent evidence."""
    for item in evidence:
        if not isinstance(item, dict) or item.get("tool") != "search_literature":
            continue
        envelope = item.get("result") or {}
        payload = envelope.get("result") if isinstance(envelope, dict) else {}
        if not isinstance(payload, dict):
            continue
        grounding = (payload.get("meta") or {}).get("entity_grounding")
        if isinstance(grounding, dict) and grounding.get("checked"):
            return grounding
    return None
