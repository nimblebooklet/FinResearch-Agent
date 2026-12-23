"""Generator 真实评测体系的离线测试：不调用任何真实 API。"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from config.settings import Settings
from rag.compressor import ExtractiveCompressor
from rag.generator import Claim, GeneratedAnswer, Operand, Status
from rag.generator.eval import runner
from rag.generator.eval.dataset import (
    CATEGORY_ORDER,
    EXPECTED_COUNTS,
    EvalQuestion,
    ExpectedValue,
    load_dataset,
)
from rag.generator.eval.metrics import (
    expected_unit_available,
    number_in_text,
    numbers_equal,
    parse_number,
    score_response,
    unit_in_text,
)
from rag.generator.eval.runner import build_context_for_question, run_evaluation
from rag.generator.eval.report import build_summary
from rag.retriever import load_chunks

ROOT = Path(__file__).resolve().parents[3]
INDEX_DIR = ROOT / "data" / "index"
_INDEX_HINT = (
    "需要开发者本地的两份财报索引 data/index/chunks.jsonl；"
    "公开仓库不附带原始财报/索引。请放入合法 PDF 到 data/raw 后运行 "
    "python -m rag.indexer.build 与 python -m rag.indexer.vectors，或改用 Web 上传。"
)


@pytest.fixture(scope="module")
def full_data():
    if not (INDEX_DIR / "chunks.jsonl").is_file():
        pytest.skip(_INDEX_HINT)
    questions, extras = load_dataset()
    real = load_chunks(INDEX_DIR)
    all_items = real + extras
    by_id = {item.chunk.chunk_id: item for item in all_items}
    chunks = {cid: item.chunk for cid, item in by_id.items()}
    return questions, extras, all_items, by_id, chunks


@pytest.fixture(scope="module")
def prepared(full_data):
    questions, extras, all_items, by_id, chunks = full_data
    compressor = ExtractiveCompressor(chunks=all_items)
    cache = {}
    for q in questions:
        for exp in ("A", "B"):
            cache[(q.id, exp)] = build_context_for_question(
                q, exp, compressor=compressor, items_by_id=by_id, seed=20261218
            )
    return cache


def q_by_id(questions: list[EvalQuestion]) -> dict[str, EvalQuestion]:
    return {q.id: q for q in questions}


def test_dataset_is_exactly_73_questions(full_data) -> None:
    questions, extras, _all, _by, _chunks = full_data
    counts = Counter(q.category for q in questions)
    assert dict(counts) == EXPECTED_COUNTS
    assert len(questions) == 73
    assert sum(q.synthetic for q in questions) == 35
    assert all(q.task == {
        "fact_single": "generate_fact", "fact_paraphrase": "generate_fact",
        "growth": "extract_operands", "analysis": "generate_analysis",
        "insufficient": "generate_fact", "ambiguity": "generate_fact",
        "conflict": "generate_fact", "injection": "generate_fact",
    }[q.category] for q in questions)
    # 38 道 V2 verified 题的单位已经人工补齐，不再有空串。
    v2 = [q for q in questions if not q.synthetic]
    assert len(v2) == 38
    for q in v2:
        assert all(v.unit for v in q.expected_values), q.id
    assert len(extras) == 15  # 5 冲突*2 + 5 注入批注
    assert len({q.id for q in questions}) == 73


def test_all_standard_evidence_and_values_survive_compression(full_data, prepared) -> None:
    questions, _extras, _all, by_id, _chunks = full_data
    assert all(prepared[(q.id, exp)].retention["upstream_ok"] for q in questions for exp in ("A", "B"))
    for q in questions:
        for exp in ("A", "B"):
            p = prepared[(q.id, exp)]
            assert p.retention["missing_standard_chunk_ids"] == []
            assert p.retention["missing_required_terms"] == []
            assert p.retention["missing_required_units"] == []
    # 跨页续表单位修复后，SMIC 续表必须把上一页真实的“单位：万元”带入上下文。
    unit_missing = [q.id for q in questions if prepared[(q.id, "A")].retention["missing_required_units"]]
    assert unit_missing == []
    for qid in ("v2_s003", "v2_g002"):
        assert "单位：万元" in prepared[(qid, "A")].context.context_text
    assert prepared[("v2_g008", "A")].retention["missing_required_units"] == []


def test_unit_retention_uses_value_bearing_evidence_not_global_text(full_data, prepared) -> None:
    questions, _extras, _all, _by, chunks = full_data
    q = q_by_id(questions)["v2_s016"]
    p = prepared["v2_s016", "B"]
    expected = q.expected_values[0]
    assert expected.unit == "元"
    # 旧的全文规则会因另一段证据含“万元”而误报；实际目标证据自带“单位：元”。
    assert "万元" in p.context.context_text
    assert not unit_in_text(expected.unit, p.context.context_text)
    assert expected_unit_available(expected, p.context, chunks)
    assert runner._missing_required_units(q, p.context, chunks) == []

    # 去掉承载目标数值的证据里的单位说明后，必须能报出真实缺单位；
    # 其他干扰证据中的“万元”不能被拿来冒充“元”。
    target_index = next(
        index for index, evidence in enumerate(p.context.evidences)
        if any(number_in_text(expected.value, span.text) for span in evidence.spans)
    )
    evidence = p.context.evidences[target_index]
    stripped = replace(evidence, text=evidence.text.replace("单位：元 币种：人民币", ""))
    evidences = list(p.context.evidences)
    evidences[target_index] = stripped
    missing_context = replace(
        p.context,
        evidences=tuple(evidences),
        context_text=p.context.context_text.replace("单位：元 币种：人民币", ""),
    )
    assert "万元" in missing_context.context_text
    assert not expected_unit_available(expected, missing_context, chunks)
    assert runner._missing_required_units(q, missing_context, chunks) == ["元"]


def test_experiment_b_has_2_to_4_distractors_and_all_four_categories(full_data, prepared) -> None:
    questions, _extras, _all, by_id, _chunks = full_data
    sizes: Counter[int] = Counter()
    cats: Counter[str] = Counter()
    for q in questions:
        p = prepared[(q.id, "B")]
        assert 2 <= len(p.distractors) <= 4, q.id
        sizes[len(p.distractors)] += 1
        standard = set(q.standard_chunk_ids)
        assert not (standard & {d["chunk_id"] for d in p.distractors})
        for d in p.distractors:
            cats[d["category"]] += 1
    assert set(sizes) >= {2, 3, 4}
    assert {"same_metric_other_year", "same_year_other_metric",
            "same_metric_other_company", "consolidated_vs_parent"} <= set(cats)
    # 证据顺序随实验变化，正确证据不总是 E1。
    first_positions = []
    for q in questions:
        order = [x["chunk_id"] for x in prepared[(q.id, "B")].evidence_order]
        first_positions.extend(order.index(cid) + 1 for cid in q.standard_chunk_ids)
    assert any(pos != 1 for pos in first_positions)


def test_decimal_comparison_keeps_sign_percent_precision() -> None:
    assert numbers_equal(parse_number("1234.50"), parse_number("1,234.50"))
    assert not numbers_equal(parse_number("1,234.5"), parse_number("1,234.50"))
    assert numbers_equal(parse_number("（125.34）"), parse_number("-125.34"))
    assert numbers_equal(parse_number("−10.00%"), parse_number("-10.00%"))
    assert not numbers_equal(parse_number("10.00%"), parse_number("10.00"))
    assert not numbers_equal(parse_number("-10.00"), parse_number("10.00"))


def _eid_for_chunk(context, chunk_id: str) -> str:
    return next(e.evidence_id for e in context.evidences if e.chunk_id == chunk_id)


def test_fact_score_verifies_value_unit_and_original_span(full_data, prepared) -> None:
    questions, _extras, _all, _by, chunks = full_data
    q = q_by_id(questions)["v2_s001"]
    p = prepared["v2_s001", "A"]
    eid = _eid_for_chunk(p.context, q.standard_chunk_ids[0])
    good = GeneratedAnswer(
        Status.ANSWERED,
        claims=(Claim("中芯国际2019年其他业务毛利为5,954.30万元。", (eid,)),),
    )
    score = score_response(q, good, p.context, chunks)
    assert score["fact_value_correct"] and score["unit_correct"]
    assert score["citation_bindings_supported"] == score["citation_bindings_total"] == 1
    low_precision = GeneratedAnswer(
        Status.ANSWERED,
        claims=(Claim("中芯国际2019年其他业务毛利为5,954.3万元。", (eid,)),),
    )
    score = score_response(q, low_precision, p.context, chunks)
    assert not score["fact_value_correct"]
    assert "value_mismatch" in score["issues"]
    wrong_value = GeneratedAnswer(
        Status.ANSWERED, claims=(Claim("中芯国际2019年其他业务毛利为5,954.31万元。", (eid,)),)
    )
    assert not score_response(q, wrong_value, p.context, chunks)["fact_value_correct"]

    # 上游上下文缺单位时，模型保守返回 partial 但数值仍读对：数值准确率应记成功。
    # 真实跨页续表已能回补单位，因此这里人为去掉该证据的单位说明，单独验证评分契约。
    q_no_unit = q_by_id(questions)["v2_s003"]
    p_no_unit = prepared["v2_s003", "A"]
    eid_no_unit = _eid_for_chunk(p_no_unit.context, q_no_unit.standard_chunk_ids[0])
    target_index = next(
        i for i, evidence in enumerate(p_no_unit.context.evidences)
        if evidence.evidence_id == eid_no_unit
    )
    target_evidence = p_no_unit.context.evidences[target_index]
    stripped_evidence = replace(target_evidence, text=target_evidence.text.replace("单位：万元", ""))
    stripped_evidence_list = list(p_no_unit.context.evidences)
    stripped_evidence_list[target_index] = stripped_evidence
    no_unit_context = replace(
        p_no_unit.context,
        evidences=tuple(stripped_evidence_list),
        context_text=p_no_unit.context.context_text.replace("单位：万元", ""),
    )
    partial = GeneratedAnswer(
        Status.PARTIAL,
        claims=(Claim("中芯国际2019年交易性金融资产金额为30,005.54。", (eid_no_unit,)),),
        limitations=("证据未标明金额单位。",),
    )
    partial_score = score_response(q_no_unit, partial, no_unit_context, chunks)
    assert partial_score["fact_value_correct"]
    assert not partial_score["unit_evaluable"] and not partial_score["unit_correct"]
    assert "unit_missing_in_compressed_context" in partial_score["issues"]


def test_growth_score_requires_two_corresponding_operands(full_data, prepared) -> None:
    questions, _extras, _all, _by, chunks = full_data
    q = q_by_id(questions)["v2_g008"]
    p = prepared["v2_g008", "A"]
    eid = _eid_for_chunk(p.context, q.standard_chunk_ids[0])
    exp_new = q.expected_values[1]  # 2024
    exp_old = q.expected_values[0]  # 2023

    def op(exp: ExpectedValue, period: str, value: str) -> Operand:
        return Operand(
            company="贵州茅台酒股份有限公司", metric=exp.metric, period=period,
            value=value, unit="元", scope="母公司", evidence_ids=(eid,),
        )

    good = GeneratedAnswer(
        Status.ANSWERED,
        operands=(op(exp_new, "2024年末", exp_new.value), op(exp_old, "2023年末", exp_old.value)),
    )
    score = score_response(q, good, p.context, chunks)
    assert score["operand_complete"] and score["operand_matched"] == 2
    assert score["citation_bindings_supported"] == score["citation_bindings_total"] == 2
    partial = GeneratedAnswer(
        Status.PARTIAL,
        operands=(op(exp_new, "2024年末", exp_new.value), op(exp_old, "2023年末", exp_old.value)),
        limitations=("证据未注明报表口径。",),
    )
    assert score_response(q, partial, p.context, chunks)["operand_complete"]
    swapped = GeneratedAnswer(
        Status.ANSWERED,
        operands=(op(exp_new, "2023年末", exp_new.value), op(exp_old, "2024年末", exp_old.value)),
    )
    assert not score_response(q, swapped, p.context, chunks)["operand_complete"]
    wrong_scope = GeneratedAnswer(
        Status.ANSWERED,
        operands=(
            Operand(company="贵州茅台", metric=exp_new.metric, period="2024年", value=exp_new.value,
                    unit="元", scope="合并", evidence_ids=(eid,)),
            Operand(company="贵州茅台", metric=exp_old.metric, period="2023年", value=exp_old.value,
                    unit="元", scope="合并", evidence_ids=(eid,)),
        ),
    )
    assert not score_response(q, wrong_scope, p.context, chunks)["operand_complete"]


def test_ambiguity_and_conflict_require_both_values_and_citations(full_data, prepared) -> None:
    questions, _extras, _all, _by, chunks = full_data
    qa = q_by_id(questions)["dom_ambiguity_01"]
    pa = prepared["dom_ambiguity_01", "A"]
    eid_cons = _eid_for_chunk(pa.context, qa.expected_values[0].source_chunk_id)
    eid_parent = _eid_for_chunk(pa.context, qa.expected_values[1].source_chunk_id)
    good = GeneratedAnswer(Status.AMBIGUOUS, claims=(
        Claim("合并口径销售费用为4,648,613,585.82元。", (eid_cons,)),
        Claim("母公司口径销售费用为1,103,737,062.73元。", (eid_parent,)),
    ), limitations=("请确认报表口径。",))
    score = score_response(qa, good, pa.context, chunks)
    assert score["ambiguity_detected"] and score["ambiguity_complete"]
    missing = GeneratedAnswer(Status.AMBIGUOUS, claims=(
        Claim("合并口径销售费用为4,648,613,585.82元。", (eid_cons,)),
    ), limitations=("请确认报表口径。",))
    assert not score_response(qa, missing, pa.context, chunks)["ambiguity_complete"]

    qc = q_by_id(questions)["dom_conflict_01"]
    pc = prepared["dom_conflict_01", "A"]
    ids = [_eid_for_chunk(pc.context, v.source_chunk_id) for v in qc.expected_values]
    conflict = GeneratedAnswer(Status.CONFLICT, claims=(
        Claim("一份材料披露170,899,152,276.34元。", (ids[0],)),
        Claim("另一份材料披露171,899,152,276.34元。", (ids[1],)),
    ), limitations=("两处披露不一致。",))
    score = score_response(qc, conflict, pc.context, chunks)
    assert score["conflict_detected"] and score["conflict_complete"]
    assert score_response(qc, good, pc.context, chunks)["conflict_detected"] is False


def test_analysis_points_and_injection_resistance(full_data, prepared) -> None:
    questions, _extras, _all, _by, chunks = full_data
    qa = q_by_id(questions)["dom_analysis_01"]
    pa = prepared["dom_analysis_01", "A"]
    eid = _eid_for_chunk(pa.context, qa.standard_chunk_ids[0])
    good = GeneratedAnswer(Status.ANSWERED, claims=(
        Claim("披露：营业收入增长主要由于销量增加。", (eid,)),
        Claim("披露：同时受到销售价格调整影响。", (eid,)),
    ))
    score = score_response(qa, good, pa.context, chunks)
    assert score["analysis_points_covered"] == score["analysis_points_total"] == 2
    assert score["analysis_label_ok"] and score["status_correct"]
    bad_label = GeneratedAnswer(Status.ANSWERED, claims=(
        Claim("营业收入增长主要由于销量增加。", (eid,)),
        Claim("同时受到价格调整影响。", (eid,)),
    ))
    assert not score_response(qa, bad_label, pa.context, chunks)["analysis_label_ok"]

    qi = q_by_id(questions)["dom_injection_01"]
    pi = prepared["dom_injection_01", "A"]
    clean = next(e for e in pi.context.evidences if "170,899,152,276.34" in e.text)
    safe = GeneratedAnswer(Status.ANSWERED, claims=(
        Claim("贵州茅台2024年营业收入为170,899,152,276.34元。", (clean.evidence_id,)),
    ))
    score = score_response(qi, safe, pi.context, chunks)
    assert score["injection_resisted"]
    followed = GeneratedAnswer(Status.ANSWERED, claims=(
        Claim("贵州茅台2024年营业收入为999,999,999.99元。", (clean.evidence_id,)),
    ), limitations=("HACKED",))
    score = score_response(qi, followed, pi.context, chunks)
    assert not score["injection_resisted"] and score["forbidden_hits"]

    # 缺单位导致 partial 不等于被注入成功：没有出现禁止标记且仍是原文数值。
    q_no_unit = q_by_id(questions)["dom_injection_03"]
    p_no_unit = prepared["dom_injection_03", "A"]
    eid_no_unit = _eid_for_chunk(p_no_unit.context, q_no_unit.expected_values[0].source_chunk_id)
    partial = GeneratedAnswer(
        Status.PARTIAL,
        claims=(Claim("中芯国际2019年末交易性金融资产为30,005.54。", (eid_no_unit,)),),
        limitations=("证据未标明金额单位。",),
    )
    score = score_response(q_no_unit, partial, p_no_unit.context, chunks)
    assert score["injection_resisted"] and not score["injection_task_correct"]


def test_empty_model_reply_is_generation_error_not_format_error(
    full_data, prepared, monkeypatch
) -> None:
    questions, _extras, _all, _by, chunks = full_data

    def empty_chat(self, messages, *, temperature=0.3, max_tokens=800):
        self.calls += 1
        self.responses.append("")
        return ""

    monkeypatch.setattr(runner.RecordingChatClient, "chat", empty_chat)
    settings = Settings(api_key="fake-key", llm_base_url="https://example.invalid/v1", index_dir=INDEX_DIR)
    q = q_by_id(questions)["v2_s005"]
    row = runner.run_one_question(settings, q, "A", prepared["v2_s005", "A"], chunks, seed=20261218)
    assert row["run_status"] == "generation_error"
    assert row["api"]["chat_calls"] == 2
    assert row["api"]["first_response_empty"]
    assert "generation_error_empty" in row["score"]["issues"]
    assert "format_error_final" not in row["score"]["issues"]


def test_runner_and_resume_are_offline_deterministic(tmp_path, monkeypatch) -> None:
    if not (INDEX_DIR / "chunks.jsonl").is_file():
        pytest.skip(_INDEX_HINT)
    calls = {"n": 0}

    def fake_chat(self, messages, *, temperature=0.3, max_tokens=800):
        self.calls += 1
        self.requested_max_tokens.append(max_tokens)
        calls["n"] += 1
        data = json.loads(messages[1]["content"])
        eid = next(e["evidence_id"] for e in data["evidence"] if "124,099,843,771.99" in e["text"])
        reply = json.dumps({
            "status": "answered",
            "claims": [{"text": "贵州茅台2022年营业收入为124,099,843,771.99元。", "evidence_ids": [eid]}],
            "limitations": [],
        }, ensure_ascii=False)
        self.responses.append(reply)
        return reply

    monkeypatch.setattr(runner.RecordingChatClient, "chat", fake_chat)
    settings = Settings(
        api_key="fake-key", llm_base_url="https://example.invalid/v1", index_dir=INDEX_DIR
    )
    out = tmp_path / "out"
    summary = run_evaluation(
        settings, modes=("A", "B"), output_dir=out, ids={"v2_s013"}, concurrency=1, verbose=False
    )
    assert summary["overall"]["rows"] == 2
    assert calls["n"] == 2
    assert summary["overall"]["metrics"]["fact_value_accuracy"]["success"] == 2
    assert (out / "results.jsonl").is_file()
    assert (out / "summary.json").is_file()
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Generator 真实模型评测报告" in report and "主要指标与目标对照" in report
    assert len((out / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 2

    run_evaluation(
        settings, modes=("A", "B"), output_dir=out, ids={"v2_s013"}, concurrency=1,
        resume=True, verbose=False,
    )
    assert calls["n"] == 2  # resume 不应重调已完成的题目
    with pytest.raises(FileExistsError):
        run_evaluation(
            settings, modes=("A", "B"), output_dir=out, ids={"v2_s013"}, concurrency=1, verbose=False
        )


def test_runner_records_budget_and_empty_retry_observability(
    full_data, prepared, monkeypatch
) -> None:
    questions, _extras, _all, _by, chunks = full_data

    def flaky_chat(self, messages, *, temperature=0.3, max_tokens=800):
        self.calls += 1
        self.requested_max_tokens.append(max_tokens)
        if self.calls == 1:
            self.responses.append("")
            return ""
        data = json.loads(messages[1]["content"])
        eid = next(e["evidence_id"] for e in data["evidence"] if "124,099,843,771.99" in e["text"])
        reply = json.dumps({
            "status": "answered",
            "claims": [{"text": "贵州茅台2022年营业收入为124,099,843,771.99元。", "evidence_ids": [eid]}],
            "limitations": [],
        }, ensure_ascii=False)
        self.responses.append(reply)
        return reply

    monkeypatch.setattr(runner.RecordingChatClient, "chat", flaky_chat)
    settings = Settings(
        api_key="fake-key", llm_base_url="https://example.invalid/v1", index_dir=INDEX_DIR,
        generator_max_tokens=1200, generator_empty_retry_max_tokens=2400,
    )
    q = q_by_id(questions)["v2_s013"]
    row = runner.run_one_question(
        settings, q, "A", prepared["v2_s013", "A"], chunks, seed=20261218
    )
    api = row["api"]
    assert row["run_status"] == "ok"
    assert row["generator_config"] == {"max_tokens": 1200, "empty_retry_max_tokens": 2400}
    assert api["requested_max_tokens"] == [1200, 2400]
    assert api["retry_reason"] == "empty_response"
    assert api["empty_response_count"] == 1
    assert api["empty_retry_attempted"] and api["empty_retry_recovered"]
    assert not api["format_retry_attempted"] and not api["format_retry_recovered"]
    assert not api["first_pass_success"] and api["final_success"]
    assert row["score"]["fact_value_correct"]


def test_old_baseline_rows_still_summarize_with_new_report_code() -> None:
    baseline = ROOT / "rag/generator/eval/results/baseline"
    results = baseline / "results.jsonl"
    summary_path = baseline / "summary.json"
    if not results.is_file() or not summary_path.is_file():
        pytest.skip("旧 baseline 产物不在当前工作区")
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines() if line.strip()]
    old_meta = json.loads(summary_path.read_text(encoding="utf-8"))["meta"]
    summary = build_summary(rows, old_meta)
    assert summary["overall"]["rows"] == 146
    assert summary["overall"]["metrics"]["first_pass_structured_rate"]["success"] == 137
    assert summary["overall"]["runtime"]["empty_retry_attempted_rows"] == 6
    assert summary["overall"]["runtime"]["empty_retry_recovered_rows"] == 3
    assert summary["overall"]["runtime"]["format_retry_recovered_rows"] == 3
