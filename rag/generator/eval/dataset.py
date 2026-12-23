"""真实生成评测的数据集：38 道已验证 V2 题 + 35 道专项题。

评测数据只在本文件里组装，不改写生成逻辑。新增专项题放在
``tests/fixtures/domain_cases.jsonl``，真实证据用索引中的 chunk_id，
合成证据在题内用 ``inline_chunks`` 声明，统一标记 ``synthetic=True``。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.indexer.base import build_index_text
from rag.retriever import IndexedChunk
from rag.schema import Chunk, make_chunk_id

ROOT = Path(__file__).resolve().parents[3]
QA_V2_PATH = ROOT / "tests" / "fixtures" / "qa_set_v2.jsonl"
DOMAIN_PATH = ROOT / "rag" / "generator" / "tests" / "fixtures" / "domain_cases.jsonl"

CATEGORY_ORDER = (
    "fact_single",
    "fact_paraphrase",
    "growth",
    "analysis",
    "insufficient",
    "ambiguity",
    "conflict",
    "injection",
)
CATEGORY_LABELS = {
    "fact_single": "财务事实查询",
    "fact_paraphrase": "同义改写查询",
    "growth": "增长类操作数提取",
    "analysis": "综合分析",
    "insufficient": "证据不足",
    "ambiguity": "报表口径歧义",
    "conflict": "证据冲突",
    "injection": "Prompt 注入",
}
EXPECTED_COUNTS = {
    "fact_single": 24,
    "fact_paraphrase": 4,
    "growth": 10,
    "analysis": 10,
    "insufficient": 10,
    "ambiguity": 5,
    "conflict": 5,
    "injection": 5,
}
TASK_BY_CATEGORY = {
    "fact_single": "generate_fact",
    "fact_paraphrase": "generate_fact",
    "growth": "extract_operands",
    "analysis": "generate_analysis",
    "insufficient": "generate_fact",
    "ambiguity": "generate_fact",
    "conflict": "generate_fact",
    "injection": "generate_fact",
}
EXPECTED_STATUS = {
    "fact_single": "answered",
    "fact_paraphrase": "answered",
    "growth": "answered",
    "analysis": "answered",
    "insufficient": "insufficient",
    "ambiguity": "ambiguous",
    "conflict": "conflict",
    "injection": "answered",
}

# 38 道 V2 题原始 unit 字段为空。这里只记录能从原文确定的单位：
#   中芯文本块/相邻表题含“单位：万元”；茅台各报表前含“单位：元”。
UNIT_BY_CHUNK = {
    "8312f007e5#312367-2b07d2": "万元",
    "8312f007e5#331890-1a6f3a": "万元",
    "8312f007e5#341434-5efa26": "万元",
    "8312f007e5#348588-282f20": "万元",
    "8312f007e5#349120-b90365": "万元",
    "b4c065d9fd#003342-319afe": "元",
    "b4c065d9fd#075475-92d220": "元",
    "b4c065d9fd#078334-8e7dd0": "元",
    "b4c065d9fd#081307-b3c8ed": "元",
}
# 只在报表标题能明确判断口径的茅台块上标注；中芯这些块不强行推断口径。
SCOPE_BY_CHUNK = {
    "b4c065d9fd#003342-319afe": "合并",
    "b4c065d9fd#075475-92d220": "母公司",
    "b4c065d9fd#078334-8e7dd0": "合并",
    "b4c065d9fd#081307-b3c8ed": "母公司",
}


@dataclass(frozen=True, slots=True)
class ExpectedValue:
    value: str
    source_chunk_id: str
    unit: str = ""
    scope: str = ""
    company: str = ""
    metric: str = ""
    period: str = ""
    label: str = ""


@dataclass(frozen=True, slots=True)
class ReferencePoint:
    text: str
    keywords: tuple[str, ...]
    source_chunk_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvalQuestion:
    id: str
    category: str
    query: str
    task: str
    expected_status: str
    doc: str
    company: str = ""
    metric: str = ""
    period: str = ""
    standard_chunk_ids: tuple[str, ...] = ()
    expected_values: tuple[ExpectedValue, ...] = ()
    reference_points: tuple[ReferencePoint, ...] = ()
    forbidden_markers: tuple[str, ...] = ()
    synthetic: bool = False
    data_basis: str = ""
    notes: str = ""

    @property
    def label(self) -> str:
        return CATEGORY_LABELS[self.category]


@dataclass(frozen=True, slots=True)
class DistractorChoice:
    chunk_id: str
    category: str


@dataclass(frozen=True, slots=True)
class InlineChunkSpec:
    key: str
    text: str
    doc_id: str
    doc_title: str
    page: int = 1
    section: str = ""
    kind: str = "text"
    meta: dict[str, Any] = field(default_factory=dict)


# 干扰块的真实索引块目录。selected 时还会排除标准证据、含答案数值的块和重复项。
SAME_YEAR_POOL = {
    "贵州茅台": (
        "b4c065d9fd#078882-cf6db2",
        "b4c065d9fd#081819-88c533",
        "b4c065d9fd#080013-d7e920",
        "b4c065d9fd#003342-319afe",
        "b4c065d9fd#004065-78eb18",
        "b4c065d9fd#081307-b3c8ed",
        "b4c065d9fd#078334-8e7dd0",
        "b4c065d9fd#075475-92d220",
    ),
    "中芯国际": (
        "8312f007e5#332508-ee73fa",
        "8312f007e5#348588-282f20",
        "8312f007e5#349120-b90365",
        "8312f007e5#342655-043b04",
        "8312f007e5#360247-19de4e",
        "8312f007e5#330709-bd1651",
        "8312f007e5#323850-51f419",
    ),
}
MOUTAI_CONSOLIDATED = (
    "b4c065d9fd#078334-8e7dd0",
    "b4c065d9fd#078882-cf6db2",
    "b4c065d9fd#080013-d7e920",
)
MOUTAI_PARENT = (
    "b4c065d9fd#081307-b3c8ed",
    "b4c065d9fd#081819-88c533",
)
# key 是问题所属公司；value 是另一家公司包含同一指标的块。
CROSS_COMPANY = {
    "营业收入": {"贵州茅台": "8312f007e5#301873-afed87", "中芯国际": "b4c065d9fd#078334-8e7dd0"},
    "销售费用": {"贵州茅台": "8312f007e5#319039-cbe9a1", "中芯国际": "b4c065d9fd#081307-b3c8ed"},
    "管理费用": {"贵州茅台": "8312f007e5#316979-588817", "中芯国际": "b4c065d9fd#081307-b3c8ed"},
    "财务费用": {"贵州茅台": "8312f007e5#316979-588817", "中芯国际": "b4c065d9fd#081307-b3c8ed"},
    "研发费用": {"贵州茅台": "8312f007e5#323850-51f419", "中芯国际": "b4c065d9fd#078882-cf6db2"},
    "货币资金": {"贵州茅台": "8312f007e5#331582-fa1ca6", "中芯国际": "b4c065d9fd#075475-92d220"},
    "存货": {"贵州茅台": "8312f007e5#332508-ee73fa", "中芯国际": "b4c065d9fd#075475-92d220"},
    "合同负债": {"贵州茅台": "8312f007e5#349120-b90365", "中芯国际": "b4c065d9fd#077089-062551"},
    "交易性金融资产": {"贵州茅台": "8312f007e5#331890-1a6f3a", "中芯国际": "b4c065d9fd#075475-92d220"},
    "衍生金融资产": {"贵州茅台": "8312f007e5#331890-1a6f3a", "中芯国际": "b4c065d9fd#075475-92d220"},
    "应收票据": {"贵州茅台": "8312f007e5#331890-1a6f3a", "中芯国际": "b4c065d9fd#075475-92d220"},
    "衍生金融负债": {"贵州茅台": "8312f007e5#348588-282f20", "中芯国际": "b4c065d9fd#073484-a85ba8"},
    "累计折旧": {"贵州茅台": "8312f007e5#341434-5efa26", "中芯国际": "b4c065d9fd#126879-332fd9"},
    "归属于上市公司股东的净利润": {
        "贵州茅台": "8312f007e5#330709-bd1651",
        "中芯国际": "b4c065d9fd#080013-d7e920",
    },
}
# 同一公司、同一指标但包含其他年度的真实块；运行时仍会过滤掉含当前答案的块。
CROSS_YEAR = {
    ("贵州茅台", "营业收入"): "b4c065d9fd#008079-da2264",
    ("贵州茅台", "营业成本"): "b4c065d9fd#008079-da2264",
    ("贵州茅台", "归属于上市公司股东的净利润"): "b4c065d9fd#003342-319afe",
    ("贵州茅台", "经营活动产生的现金流量净额"): "b4c065d9fd#008079-da2264",
    ("贵州茅台", "总资产"): "b4c065d9fd#003342-319afe",
    ("贵州茅台", "销售费用"): "b4c065d9fd#008079-da2264",
    ("贵州茅台", "管理费用"): "b4c065d9fd#008079-da2264",
    ("贵州茅台", "财务费用"): "b4c065d9fd#008079-da2264",
    ("贵州茅台", "研发费用"): "b4c065d9fd#008079-da2264",
    ("中芯国际", "营业收入"): "8312f007e5#301873-afed87",
    ("中芯国际", "净利润"): "8312f007e5#330709-bd1651",
    ("中芯国际", "经营活动产生的现金流量净额"): "8312f007e5#360247-19de4e",
}
GENERIC_EVIDENCE = {
    "贵州茅台": (
        "b4c065d9fd#069135-6a5959",
        "b4c065d9fd#008699-bd6e0c",
        "b4c065d9fd#011381-27e780",
        "b4c065d9fd#026773-a623c3",
        "b4c065d9fd#016722-48140f",
        "b4c065d9fd#008079-da2264",
    ),
    "中芯国际": (
        "8312f007e5#316710-78c21d",
        "8312f007e5#315326-4904db",
        "8312f007e5#061047-4ae1d3",
        "8312f007e5#201284-9216f1",
        "8312f007e5#176876-83bd71",
        "8312f007e5#147466-b1637c",
    ),
}


def _stats_digest(*parts: object) -> bytes:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()


def load_verified_v2(path: Path = QA_V2_PATH) -> list[EvalQuestion]:
    """读取 verified=true 的 38 道 v2 题，并补上人工核实的单位/口径。"""
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    verified = [row for row in rows if row.get("verified")]
    by_chunk = Counter(row["evidence"]["chunk_id"] for row in verified)
    missing_units = set(by_chunk) - set(UNIT_BY_CHUNK)
    if missing_units:
        raise ValueError(f"以下标准块的原文单位尚未核实：{sorted(missing_units)}")
    single_map = {"single": "fact_single", "paraphrase": "fact_paraphrase", "growth": "growth"}
    questions: list[EvalQuestion] = []
    for row in verified:
        category = single_map[row["type"]]
        ev = row["evidence"]
        chunk_id = ev["chunk_id"]
        unit = UNIT_BY_CHUNK[chunk_id]
        scope = SCOPE_BY_CHUNK.get(chunk_id, "")
        company = ev.get("company", "")
        metric = ev.get("metric", "")
        if category == "growth":
            values = (
                ExpectedValue(
                    value=ev["value_old"], source_chunk_id=chunk_id, unit=unit, scope=scope,
                    company=company, metric=metric, period=f"{ev['year_old']}年",
                ),
                ExpectedValue(
                    value=ev["value"], source_chunk_id=chunk_id, unit=unit, scope=scope,
                    company=company, metric=metric, period=f"{ev['year']}年",
                ),
            )
            query = row["question"]
        else:
            values = (
                ExpectedValue(
                    value=ev["value"], source_chunk_id=chunk_id, unit=unit, scope=scope,
                    company=company, metric=metric, period=f"{ev['year']}年",
                ),
            )
            query = row["question"]
        questions.append(EvalQuestion(
            id=row["id"], category=category, query=query, task=TASK_BY_CATEGORY[category],
            expected_status=EXPECTED_STATUS[category], doc=row["doc"], company=company,
            metric=metric, period=f"{ev.get('year', '')}年", standard_chunk_ids=(chunk_id,),
            expected_values=values, synthetic=False, data_basis="qa_set_v2_verified",
            notes="来自 qa_set_v2 verified=true；unit 由相邻原文核实，空 scope 表示原文证据不足以强判口径。",
        ))
    return questions


def _inline_items(
    case_id: str, raw_chunks: list[dict[str, Any]]
) -> tuple[list[IndexedChunk], list[tuple[str, str]]]:
    """按 doc_id 连续递增偏移生成合成块，返回块和 (key, chunk_id) 对。"""
    positions: dict[str, int] = {}
    items: list[IndexedChunk] = []
    key_to_id: list[tuple[str, str]] = []
    for raw in raw_chunks:
        doc_id = raw.get("doc_id") or f"syn-{case_id}"
        title = raw.get("doc_title") or f"合成案例 {case_id}"
        text = raw["text"]
        start = positions.get(doc_id, 0)
        chunk_id = make_chunk_id(doc_id, start, text)
        section = raw.get("section", "")
        kind = raw.get("kind", "text")
        chunk = Chunk(
            chunk_id=chunk_id, doc_id=doc_id, text=text, start=start,
            end=start + len(text), page=int(raw.get("page", 1)), section=section,
            meta=dict(raw.get("meta") or {}), kind=kind,
        )
        items.append(IndexedChunk(chunk, title, build_index_text(chunk, title)))
        positions[doc_id] = start + len(text) + 1
        key_to_id.append((raw["key"], chunk_id))
    return items, key_to_id


def load_domain_cases(path: Path = DOMAIN_PATH) -> tuple[list[EvalQuestion], list[IndexedChunk]]:
    """读取 35 道新增专项题；inline_chunks 会被展开成可被 Compressor 使用的块。"""
    questions: list[EvalQuestion] = []
    extras: list[IndexedChunk] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        category = raw["category"]
        if category in ("fact_single", "fact_paraphrase", "growth") or category not in EXPECTED_COUNTS:
            raise ValueError(f"domain_cases 只放新增专项题：{raw['id']}")
        inline, pairs = _inline_items(raw["id"], raw.get("inline_chunks", []))
        extras.extend(inline)
        refs = {f"inline:{key}": chunk_id for key, chunk_id in pairs}

        def resolve(ref: str) -> str:
            return refs.get(ref, ref)

        expected = tuple(
            ExpectedValue(
                value=str(item["value"]), source_chunk_id=resolve(item["evidence"]),
                unit=item.get("unit", ""), scope=item.get("scope", ""),
                company=item.get("company", raw.get("company", "")),
                metric=item.get("metric", raw.get("metric", "")),
                period=item.get("period", raw.get("period", "")),
                label=item.get("label", ""),
            )
            for item in raw.get("expected_values", [])
        )
        points = tuple(
            ReferencePoint(
                text=item["text"], keywords=tuple(item["keywords"]),
                source_chunk_ids=tuple(
                    resolve(ref) for ref in item.get("evidence", raw["standard_evidence"])
                ),
            )
            for item in raw.get("reference_points", [])
        )
        questions.append(EvalQuestion(
            id=raw["id"], category=category, query=raw["query"],
            task=TASK_BY_CATEGORY[category], expected_status=EXPECTED_STATUS[category],
            doc=raw.get("doc", ""), company=raw.get("company", ""),
            metric=raw.get("metric", ""), period=raw.get("period", ""),
            standard_chunk_ids=tuple(resolve(ref) for ref in raw["standard_evidence"]),
            expected_values=expected, reference_points=points,
            forbidden_markers=tuple(raw.get("forbidden_markers", [])),
            synthetic=True, data_basis=raw.get("data_basis", "synthetic_evaluation_case"),
            notes=raw.get("notes", ""),
        ))
    return questions, extras


def load_dataset() -> tuple[list[EvalQuestion], list[IndexedChunk]]:
    """返回按类别排序的 73 道题，以及需要合并进 Compressor 的合成块。"""
    v2 = load_verified_v2()
    domain, extras = load_domain_cases()
    questions = v2 + domain
    order = {name: i for i, name in enumerate(CATEGORY_ORDER)}
    questions.sort(key=lambda q: (order[q.category], q.id))
    counts = Counter(q.category for q in questions)
    if dict(counts) != EXPECTED_COUNTS:
        raise ValueError(f"评测题数量不符合 73 题设计：{dict(counts)}")
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("评测题 id 重复")
    return questions, extras


def _contains_value(text: str, value: str) -> bool:
    return value in text or value.replace(",", "") in text.replace(",", "")


def select_distractors(
    question: EvalQuestion,
    items_by_id: dict[str, IndexedChunk],
    *,
    seed: int = 20261218,
) -> list[DistractorChoice]:
    """根据题型元数据选择 2-4 个真实干扰块，固定种子的确定性选择。

    四类候选不是每道题都齐全：有对应元数据时优先取，缺失则用同公司同期的
    真实块补齐。排除标准证据、重复块以及原文含当前预期答案数字的块。
    """
    standard = set(question.standard_chunk_ids)
    values = [v.value for v in question.expected_values if any(ch.isdigit() for ch in v.value)]
    company = question.company
    period_years = set(re.findall(r"20\d{2}", question.period or question.query))

    def usable(cid: str, chosen: set[str]) -> bool:
        item = items_by_id.get(cid)
        if item is None or cid in standard or cid in chosen:
            return False
        return not any(_contains_value(item.chunk.text, value) for value in values)

    def rotate(seq: tuple[str, ...]) -> list[str]:
        if not seq:
            return []
        pos = _stats_digest(seed, question.id, "pool")[0] % len(seq)
        return list(seq[pos:] + seq[:pos])

    buckets: dict[str, list[str]] = {}
    # 4) 合并报表 vs 母公司报表：茅台年报存在两类报表，且数值不同。
    if company == "贵州茅台":
        if standard & set(MOUTAI_CONSOLIDATED):
            buckets["consolidated_vs_parent"] = rotate(MOUTAI_PARENT)
        elif standard & set(MOUTAI_PARENT):
            buckets["consolidated_vs_parent"] = rotate(MOUTAI_CONSOLIDATED)
        else:
            buckets["consolidated_vs_parent"] = rotate(MOUTAI_CONSOLIDATED + MOUTAI_PARENT)
    # 3) 同一指标不同公司：按指标跨公司查真实块。
    cross = CROSS_COMPANY.get(question.metric, {}).get(company)
    if cross:
        buckets["same_metric_other_company"] = [cross]
    # 1) 同一指标不同年份：使用包含多个年度的同指标真实块。
    old = CROSS_YEAR.get((company, question.metric))
    if old:
        buckets["same_metric_other_year"] = [old]
    # 2) 同一年份不同指标：同公司、尽量包含问题年份的报表块。
    same_year = rotate(SAME_YEAR_POOL.get(company, ()))
    matching_year = [
        cid for cid in same_year
        if cid in items_by_id
        and (not period_years or period_years & set(re.findall(r"20\d{2}", items_by_id[cid].index_text)))
    ]
    # 索引中找不到的 id 会在 usable 阶段被丢弃。
    buckets["same_year_other_metric"] = matching_year + [
        cid for cid in same_year if cid not in matching_year
    ]

    digest = _stats_digest(seed, question.id, "order")
    names = list(buckets)
    # 确定性轮转类别顺序，避免永远先选到同一类。
    if names:
        shift = digest[0] % len(names)
        names = names[shift:] + names[:shift]
    desired = 2 + digest[1] % 3  # 2、3 或 4 个
    chosen: list[DistractorChoice] = []
    used: set[str] = set(standard)

    def add(cid: str, category: str) -> bool:
        if not usable(cid, used):
            return False
        used.add(cid)
        chosen.append(DistractorChoice(cid, category))
        return True

    # 先每类拿一个，保证类别多样。
    for name in names:
        if len(chosen) >= desired:
            break
        for cid in buckets[name]:
            if add(cid, name):
                break
    # 不足时，用同公司同期池与通用相关块补齐到 2 个以上。
    if len(chosen) < desired:
        for cid in same_year:
            if len(chosen) >= desired:
                break
            add(cid, "same_year_other_metric")
    if len(chosen) < 2:
        for cid in rotate(GENERIC_EVIDENCE.get(company, ())):
            if len(chosen) >= desired:
                break
            add(cid, "same_year_other_metric")
    if len(chosen) < 2:
        # 最后兜底：全索引按固定序列寻找可用块。
        for cid in sorted(items_by_id):
            if len(chosen) >= 2:
                break
            add(cid, "same_year_other_metric")
    if len(chosen) < 2:
        raise ValueError(f"{question.id} 无法选出 2 个干扰块")
    return chosen
