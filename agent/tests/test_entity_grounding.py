from __future__ import annotations

from pathlib import Path

from agent.entity_grounding import extract_query_entities, ground_results
from agent.literature_metadata import (
    clear_metadata_cache,
    enrich_result_metadata,
    parse_document_metadata,
)


def _by_text(question: str) -> dict[str, object]:
    return {
        item.text: item
        for item in extract_query_entities(question)
    }


def test_entity_extraction_covers_people_teams_orgs_and_materials() -> None:
    team = _by_text("刘建军课题组做什么的")["刘建军课题组"]
    assert team.kind == "team"
    assert "刘建军" in team.terms

    person = _by_text("孙炳恒是做什么材料的")["孙炳恒"]
    assert person.kind == "person"

    university = _by_text("清华大学材料学院有哪些方向")["清华大学材料学院"]
    assert university.kind == "organization"
    assert "清华大学" in university.terms

    institute = _by_text("中国科学院上海硅酸盐研究所的研究方向")[
        "中国科学院上海硅酸盐研究所"
    ]
    assert institute.kind == "organization"
    assert "上海硅酸盐研究所" in institute.terms
    assert "中国科学院" not in institute.terms

    material = _by_text("石榴石基荧光材料有哪些")["石榴石基荧光材料"]
    assert material.kind == "material"
    assert "石榴石" in material.terms


def test_institution_prefixed_person_queries_are_grounded_people() -> None:
    zhao = _by_text("中科院硅酸盐所赵琳琳是做什么方向的")["赵琳琳"]
    assert zhao.kind == "person"
    assert zhao.terms == ("赵琳琳",)

    sun = _by_text("中科院光机所孙炳恒是做什么的")["孙炳恒"]
    assert sun.kind == "person"
    assert sun.terms == ("孙炳恒",)

    role = _by_text("中科院硅酸盐所赵琳琳研究员")["赵琳琳研究员"]
    assert role.kind == "person"
    assert role.terms == ("赵琳琳",)


def test_entity_extraction_covers_formulas_quotes_and_spectral_labels() -> None:
    formula = _by_text("LiCoO2 的摩尔质量是多少")["LiCoO2"]
    assert formula.kind == "formula"
    assert "钴酸锂" in formula.terms

    role = _by_text("NaCL 的组成")["NaCl"]
    assert role.kind == "formula"
    assert "氯化钠" in role.terms

    quoted = extract_query_entities('"Co/Ni/Cu-BHT" 的研究')
    assert len(quoted) == 1
    assert quoted[0].kind == "quoted"
    assert quoted[0].text == "Co/Ni/Cu-BHT"

    cjk_quoted = {
        item.text: item
        for item in extract_query_entities(
            "请解释一下钙钛矿材料中‘容忍因子’的物理意义"
        )
    }
    assert cjk_quoted["容忍因子"].kind == "quoted"

    label = _by_text("XPS Si 2p 的峰位")["Si 2p"]
    assert label.kind == "spectral_label"
    assert set(label.terms) == {"Si 2p", "Si2p"}


def test_overview_framing_words_are_not_material_entities() -> None:
    questions = (
        "梳理催化剂的常见体系、设计方法和典型材料。",
        "概述电池领域的主要体系、组成部件和常见研究方向。",
    )
    for question in questions:
        entities = extract_query_entities(question)
        assert not any(item.kind == "material" for item in entities), question
        kept, grounding = ground_results(
            question,
            [{
                "source": "materials-domain-overviews.md",
                "text": "## 问：常见材料体系有哪些？\n\n答：这是领域概览。",
            }],
        )
        assert len(kept) == 1, question
        assert grounding["action"] == "no_named_entity", question


def test_generic_explanation_framing_is_not_part_of_material_entity() -> None:
    question = "请解释一下钙钛矿材料中‘容忍因子’的物理意义及其对结构稳定性的影响"

    entities = extract_query_entities(question)

    materials = [item for item in entities if item.kind == "material"]
    assert len(materials) == 1
    assert materials[0].text == "钙钛矿材料"
    assert "解释" not in materials[0].text
    assert "钙钛矿" in materials[0].terms

    kept, grounding = ground_results(
        question,
        [{
            "source": "materials-fundamentals.md",
            "text": "钙钛矿结构以 ABX3 为通式，其稳定性与离子半径匹配有关。",
        }],
    )
    assert len(kept) == 1
    assert grounding["action"] == "partial_entity_match"
    assert grounding["missing_entities"] == ["容忍因子"]


def test_reference_chunk_does_not_attribute_person_to_local_document() -> None:
    reference_only = {
        "source": "paper.md",
        "title": "面向器件化的激光照明用荧光材料设计",
        "authors": ["陈鑫溶", "刘丙国", "徐坚"],
        "text": (
            "［33］LI W Y, LIU X, et al. Green-yellow emission ［J］. "
            "Chin. J. Lumin., 2021, 42(10): 1520-1530. "
            "［34］孙炳恒, 张乐. 高功率密度激发荧光材料 ［J］. "
            "发光学报, 2022, 43(1): 1-10. "
            "［35］WU X L, SHI R, et al. Acta Mater., 2021, 209: 116813."
        ),
    }
    kept, grounding = ground_results(
        "孙炳恒是做什么材料的",
        [reference_only],
    )
    assert kept == []
    assert grounding["action"] == "entity_not_in_local_corpus"
    assert grounding["missing_entities"] == ["孙炳恒"]


def test_grounding_filters_neighbours_for_all_entity_kinds() -> None:
    queries = (
        "清华大学材料学院有哪些方向",
        "中国科学院上海硅酸盐研究所的研究方向",
        "石榴石基荧光材料有哪些",
        "LiCoO2 的摩尔质量是多少",
        "XPS Si 2p 的峰位",
        '"Co/Ni/Cu-BHT" 的研究',
    )
    neighbour = {
        "source": "unrelated.md",
        "title": "与查询无关的材料论文",
        "text": "本文讨论普通氧化物和通用谱图，没有包含查询实体。",
    }
    for query in queries:
        kept, grounding = ground_results(query, [neighbour])
        assert kept == [], query
        assert grounding["action"] == "entity_not_in_local_corpus", query
        assert grounding["discarded_results"] == 1, query


def test_author_metadata_grounds_name_absent_from_retrieved_chunk() -> None:
    paper = {
        "source": "9132.md",
        "title": "高功率密度激发荧光材料的反常热猝灭效应",
        "authors": ["张曦月", "张乐", "孙炳恒", "陈浩"],
        "text": "正文讨论荧光材料在高温下的热猝灭行为。",
    }
    kept, grounding = ground_results(
        "孙炳恒是做什么材料的",
        [paper],
    )
    assert len(kept) == 1
    assert kept[0]["matched_entities"] == ["孙炳恒"]
    assert grounding["action"] == "grounded"


def test_metadata_author_extraction_is_limited_to_scholarly_documents() -> None:
    paper_text = """# 高功率密度激发荧光材料

> source: /tmp/paper.pdf

[p.1]

高功率密度激发荧光材料

张曦月 张乐 孙炳恒 陈浩

摘要：研究荧光材料的热猝灭。
"""
    paper = parse_document_metadata(
        paper_text,
        source="/tmp/paper_batches/paper.md",
    )
    assert paper["title"] == "高功率密度激发荧光材料"
    assert "孙炳恒" in paper["authors"]

    handbook = parse_document_metadata(
        """# 材料科学基础知识手册

[p.1]

材料科学基础知识手册

晶体按晶胞参数、边长与夹角分为七大晶系。
""",
        source="/tmp/materials-fundamentals.md",
    )
    assert handbook["title"] == "材料科学基础知识手册"
    assert "authors" not in handbook


def test_enrichment_attaches_title_authors_and_page(tmp_path: Path) -> None:
    clear_metadata_cache()
    paper_dir = tmp_path / "paper_batches"
    paper_dir.mkdir()
    source = paper_dir / "sample.md"
    source.write_text(
        """# 高功率密度激发荧光材料

> source: /tmp/sample.pdf

[p.3]

高功率密度激发荧光材料

张曦月 张乐 孙炳恒 陈浩

摘要：本文研究荧光材料。
""",
        encoding="utf-8",
    )
    enriched = enrich_result_metadata([{
        "source": str(source),
        "text": "[p.3] 正文讨论荧光材料。",
    }])[0]
    assert enriched["title"] == "高功率密度激发荧光材料"
    assert "孙炳恒" in enriched["authors"]
    assert enriched["page"] == 3
    assert enriched["section"]
