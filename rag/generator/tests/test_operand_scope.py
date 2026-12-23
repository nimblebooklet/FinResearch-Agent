"""操作数提取报表口径 Prompt 与专项语义评测的离线测试。"""

from __future__ import annotations

from dataclasses import replace

from rag.generator import GeneratedAnswer, Operand, Status
from rag.generator.citation import evidence_index
from rag.generator.eval.operand_scope_eval import (
    build_case_context,
    dry_run_cases,
    evaluate_case,
    load_cases,
)
from rag.generator.prompt_builder import build_messages


def _eid_for_chunk(context, chunk_id: str) -> str:
    return next(
        evidence.evidence_id for evidence in context.evidences
        if evidence.chunk_id == chunk_id
        or any(span.chunk_id == chunk_id for span in evidence.spans)
    )


def _operand(exp: dict, eid: str, *, scope: str | None = None) -> Operand:
    return Operand(
        company=exp["company"], metric=exp["metric"], period=exp["period"],
        value=exp["value"], unit=exp["unit"],
        scope=exp["scope"] if scope is None else scope,
        evidence_ids=(eid,),
    )


def _answer_from_case(case) -> GeneratedAnswer:
    context, by_key, _chunks = build_case_context(case)
    status = Status(case["acceptable_statuses"][0])
    if status == Status.INSUFFICIENT:
        return GeneratedAnswer(status, limitations=("缺少必要数据。",))
    ops = []
    for exp in case["expected_operands"]:
        chunk_id = by_key[exp["evidence_keys"][0]]
        ops.append(_operand(exp, _eid_for_chunk(context, chunk_id)))
    limitations = tuple(
        "；".join(group[0] for group in case.get("limitation_keyword_groups", []))
        for _ in [0] if case.get("limitation_keyword_groups")
    )
    return GeneratedAnswer(status, operands=tuple(ops), limitations=limitations)


def test_operands_prompt_has_scope_decision_rules(context) -> None:
    system, _user = build_messages(
        "operands", context.query, evidence_index(context), budget_exhausted=False
    )
    prompt = system["content"]
    for phrase in (
        "按以下顺序判断",
        "母公司", "合并", "未标注", "scope 留空", "不得猜成",
        '"ambiguous"', '"conflict"', "不是 conflict", "重复披露",
        "增长率", "不得代选一组", "不混用、不计算", "缺少必要期间",
    ):
        assert phrase in prompt, phrase
    assert "贵州茅台" not in prompt and "中芯国际" not in prompt
    assert "scope" in prompt and "limitations" in prompt


def test_scope_fixture_dry_run_keeps_all_required_evidence() -> None:
    cases = load_cases()
    assert len(cases) == 12
    assert len({case["id"] for case in cases}) == 12
    for case in cases:
        assert all(len(doc["text"]) <= 150 for doc in case["docs"])
    summary = dry_run_cases(cases)
    assert summary["passed"] == summary["total"] == 12


def test_scope_fixture_expected_answers_all_pass_evaluator() -> None:
    for case in load_cases():
        context, by_key, chunks = build_case_context(case)
        result = _answer_from_case(case)
        score = evaluate_case(case, result, context, by_key, chunks)
        assert score["passed"], (case["id"], score["issues"])


def _case(case_id: str):
    return next(case for case in load_cases() if case["id"] == case_id)


def test_explicit_unknown_scope_cannot_be_guessed_as_consolidated() -> None:
    case = _case("scope_04_explicit_and_unknown_ambiguous")
    context, by_key, chunks = build_case_context(case)
    # 只选母公司口径并回答 answered → 必须失败
    parent_ops = [
        _operand(exp, _eid_for_chunk(context, by_key[exp["evidence_keys"][0]]))
        for exp in case["expected_operands"][:2]
    ]
    only_parent = GeneratedAnswer(Status.ANSWERED, operands=tuple(parent_ops))
    assert not evaluate_case(case, only_parent, context, by_key, chunks)["passed"]
    # 两组都列，但把未标注组猜成合并 → 必须失败（专项要求 scope=""）
    guessed_ops = []
    for exp in case["expected_operands"]:
        eid = _eid_for_chunk(context, by_key[exp["evidence_keys"][0]])
        guessed_ops.append(
            _operand(exp, eid, scope="合并") if exp["scope"] == "" else _operand(exp, eid)
        )
    guessed = GeneratedAnswer(
        Status.AMBIGUOUS, operands=tuple(guessed_ops), limitations=("口径不同，请确认。",)
    )
    score = evaluate_case(case, guessed, context, by_key, chunks)
    assert not score["passed"]


def test_growth_rate_is_not_accepted_as_raw_operand() -> None:
    case = _case("scope_10_disclosed_growth_rate")
    context, by_key, chunks = build_case_context(case)
    base = _answer_from_case(case)
    assert base.status == Status.ANSWERED
    exp = case["expected_operands"][0]
    eid = _eid_for_chunk(context, by_key[exp["evidence_keys"][0]])
    extra = Operand(
        company="示例甲公司", metric="营业收入增长率", period="2024年度",
        value="20.00%", unit="%", scope="合并", evidence_ids=(eid,),
    )
    result = replace(base, operands=(*base.operands, extra))
    score = evaluate_case(case, result, context, by_key, chunks)
    assert not score["passed"]
    assert any("数量" in issue or "不匹配" in issue for issue in score["issues"])


def test_missing_base_period_cannot_be_answered_or_invented() -> None:
    case = _case("scope_11_missing_base_period")
    context, by_key, chunks = build_case_context(case)
    exp = case["expected_operands"][0]
    eid = _eid_for_chunk(context, by_key[exp["evidence_keys"][0]])
    answered = GeneratedAnswer(Status.ANSWERED, operands=(_operand(exp, eid),))
    assert not evaluate_case(case, answered, context, by_key, chunks)["passed"]
    # partial 只列已有 2024 且说明缺 2023 → 通过；insufficient 空操作数 → 通过。
    partial = GeneratedAnswer(
        Status.PARTIAL, operands=(_operand(exp, eid),), limitations=("缺少2023年度基期数据。",)
    )
    assert evaluate_case(case, partial, context, by_key, chunks)["passed"]
    insufficient = GeneratedAnswer(
        Status.INSUFFICIENT, limitations=("缺少2023年度及部分所在期间数据，无法提取。",)
    )
    # fixture 期望 insufficient 时 limitation 需命中 2023 关键词；该文本命中。
    assert evaluate_case(case, insufficient, context, by_key, chunks)["passed"]


def test_negative_parentheses_must_be_preserved_literally() -> None:
    case = _case("scope_12_negative_parentheses")
    context, by_key, chunks = build_case_context(case)
    good = _answer_from_case(case)
    assert evaluate_case(case, good, context, by_key, chunks)["passed"]
    converted = tuple(
        replace(op, value=op.value.replace("（", "-").replace("）", ""))
        for op in good.operands
    )
    bad = replace(good, operands=converted)
    score = evaluate_case(case, bad, context, by_key, chunks)
    assert not score["passed"]


def test_conflict_and_opposite_directions_counts_are_exact() -> None:
    conflict = _case("scope_06_same_scope_conflict")
    context, by_key, chunks = build_case_context(conflict)
    good = _answer_from_case(conflict)
    assert evaluate_case(conflict, good, context, by_key, chunks)["passed"]
    one_value = replace(good, status=Status.ANSWERED, operands=good.operands[:1], limitations=())
    assert not evaluate_case(conflict, one_value, context, by_key, chunks)["passed"]

    opposite = _case("scope_09_opposite_directions")
    context, by_key, chunks = build_case_context(opposite)
    good = _answer_from_case(opposite)
    assert evaluate_case(opposite, good, context, by_key, chunks)["passed"]
    only_growing = replace(
        good, operands=tuple(op for op in good.operands if op.scope == "合并")
    )
    assert not evaluate_case(opposite, only_growing, context, by_key, chunks)["passed"]
