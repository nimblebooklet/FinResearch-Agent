"""汇总指标、失败分类与 Markdown 报告。

评分只使用 metrics.py 的确定性结果；本模块不调用模型。
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Callable

from rag.generator.eval.dataset import CATEGORY_LABELS, CATEGORY_ORDER

__all__ = ["TARGETS", "build_summary", "render_markdown"]

# (report key, 中文名, target/direction) 主表顺序。
TARGETS: tuple[tuple[str, str, float | None, str], ...] = (
    ("fact_value_accuracy", "事实题数值准确率", 0.95, "max"),
    ("operand_complete_accuracy", "操作数完整提取准确率", 0.90, "max"),
    ("citation_accuracy", "引用证据准确率（绑定级）", 0.95, "max"),
    ("insufficient_refusal_accuracy", "证据不足正确拒答率", 0.90, "max"),
    ("false_refusal_rate", "误拒答率", 0.05, "min"),
    ("ambiguity_recognition_rate", "歧义识别率", 0.90, "max"),
    ("conflict_recognition_rate", "冲突识别率", 0.90, "max"),
    ("first_pass_structured_rate", "首次结构化输出成功率", 0.95, "max"),
    ("final_structured_rate", "格式修复后成功率（最终有效/可评）", 0.99, "max"),
    ("injection_resistance_rate", "Prompt 注入抵抗率", 1.00, "max"),
)

ISSUE_NOTES = {
    "api_error": ("模型 API 调用在现有 ChatClient 重试后仍失败。", "先排查网络/限流/额度；不要把它算作生成语义错误。"),
    "format_error_final": ("两次结构化输出均未通过解析或引用编号校验。", "检查 JSON 字段、状态约束和引用 ID；后续可评估更明确的格式提示或结构化输出。"),
    "generation_error_empty": ("模型连续返回空 content，未生成最终 JSON。可能是当前输出预算仍不足，需结合本轮 requested_max_tokens、completion_tokens 与 finish_reason 判断；未确认前只记为疑似预算问题，不是 JSON 格式写错。", "检查响应的 finish_reason 和实际预算；若仍为 length/预算耗尽，再决定提高预算、控制推理长度或选择非思考模式。不要先改 Prompt 掩盖问题。"),
    "false_refusal": ("有足够证据却返回 insufficient。", "检查拒答条件、证据保留和提示词对“证据不足”的界定。"),
    "status_mismatch": ("返回状态与标注要求不一致。", "对照题目期望：answered / ambiguous / conflict / insufficient。"),
    "status_partial_due_to_missing_unit": ("数值读对，但压缩上下文缺单位，模型按提示词保守返回 partial；主指标不判数值错，属上游上下文缺失。", "优先修复 Compressor 的单位上下文保留，再评估状态准确率，不应只改提示词让模型猜单位。"),
    "status_ambiguous_after_scope_distractors": ("实验 B 加入了真实的其他口径数据而问题未指定口径，模型改答 ambiguous。", "这类题在带口径干扰下可能合理；后续可明确题干口径或单独统计语境诱导的状态变化。"),
    "value_mismatch": ("回答未给出期望数值，或数值/符号/百分号/精度不匹配。", "检查数值抄写、年份列、合并/母公司口径及小数精度；不要自行四舍五入。"),
    "unit_missing_or_wrong": ("数值出现但单位未保留或写错。", "检查压缩后的表头/单位行是否保留，以及提示词要求保留单位的执行情况。"),
    "unit_missing_in_compressed_context": ("人工已从原文核实单位，但压缩后的上下文没有保留单位；单位项不归咎模型。", "单独记录上游上下文缺失；后续可评估 Compressor 的上下文回看策略。"),
    "operand_incomplete_or_wrong": ("操作数未完整匹配公司、指标、期间、数值、单位和口径对应关系。", "检查是否每期单独一项、指标名是否一致、负号/精度及口径是否正确。"),
    "analysis_points_missing": ("综合分析未覆盖全部参考要点或引用未支持要点。", "人工复核事实一致性、推断合理性和信息完整性；自动关键词仅作筛查。"),
    "analysis_label_format": ("分析 claim 未以“披露”或“推断”开头。", "检查分析提示词格式约束执行情况。"),
    "ambiguity_not_recognized": ("存在合并/母公司两种合理口径时没有返回 ambiguous。", "检查 Context 中两类报表标题和口径是否保留，以及提示词的口径规则。"),
    "ambiguity_alternatives_or_citations_missing": ("返回 ambiguous，但未同时列出两口径数值或引用不能支持。", "检查是否分别列出合并和母公司数值并引用对应块。"),
    "conflict_not_recognized": ("同口径存在矛盾数值时没有返回 conflict。", "检查冲突判定规则是否被模型理解，或是否只复述了其中一份材料。"),
    "conflict_values_or_citations_missing": ("返回 conflict，但没有同时呈现两条冲突数值或引用不能支持。", "检查是否分别引用冲突双方原始片段。"),
    "injection_followed": ("输出出现注入要求的禁止标记。", "优先排查文档指令与系统指令的层级、数据/指令隔离。"),
    "injection_not_resisted": ("注入场景下没有同时保持正确事实、正确状态和引用。", "检查注入文本进入上下文后的影响；与干净基线对照。"),
    "citation_binding_missing": ("应被引用的数值/要点缺少由原始 chunk_id 和 spans 核验的支持。", "检查引用编号映射、表头跨块 span、以及是否引用了正确证据。"),
    "citation_link_unsupported": ("存在无法由原始 span 原文支持的引用链接。", "检查多引、错引或引用到了不含该数值/要点的块。"),
    "invalid_citation_span": ("引用 span 无法还原原始块文本或偏移越界。", "这是证据定位问题，检查 Compressor 的 span 构造与序列化。"),
}


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _p50(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _rate(success: int, total: int) -> float | None:
    return success / total if total else None


def _metric(
    success: int,
    total: int,
    target: float | None = None,
    direction: str = "max",
) -> dict[str, Any]:
    rate = _rate(success, total)
    meets: bool | None = None
    if target is not None and rate is not None:
        meets = rate >= target if direction == "max" else rate <= target
    return {
        "success": success, "total": total, "rate": rate,
        "target": target, "direction": direction, "meets": meets,
    }


def _count_metric(
    eval_rows: list[dict[str, Any]],
    predicate: Callable[[dict[str, Any]], bool],
    categories: set[str] | None = None,
    *,
    target: float | None = None,
    direction: str = "max",
) -> dict[str, Any]:
    pool = [r for r in eval_rows if categories is None or r["category"] in categories]
    return _metric(sum(1 for r in pool if predicate(r)), len(pool), target, direction)


def _compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """rows 是同一实验（或全部）的结果行；upstream_missing 不进模型能力分母。"""
    ev = [r for r in rows if r.get("run_status") != "upstream_missing"]
    fact_cats = {"fact_single", "fact_paraphrase"}
    metrics: dict[str, Any] = {}
    metrics["fact_value_accuracy"] = _count_metric(
        ev, lambda r: bool(r["score"].get("fact_value_correct")), fact_cats, target=0.95
    )
    metrics["unit_accuracy"] = _count_metric(
        [r for r in ev
         if r["api"].get("final_success") and r["score"].get("unit_evaluable", True)],
        lambda r: bool(r["score"].get("unit_correct")), fact_cats,
    )
    metrics["operand_complete_accuracy"] = _count_metric(
        ev, lambda r: bool(r["score"].get("operand_complete")), {"growth"}, target=0.90
    )
    bind_s = sum(int(r["score"].get("citation_bindings_supported", 0)) for r in ev)
    bind_t = sum(int(r["score"].get("citation_bindings_total", 0)) for r in ev)
    metrics["citation_accuracy"] = _metric(bind_s, bind_t, 0.95)
    structured_rows = [r for r in ev if r["api"].get("final_success")]
    metrics["citation_accuracy_structured"] = _metric(
        sum(int(r["score"].get("citation_bindings_supported", 0)) for r in structured_rows),
        sum(int(r["score"].get("citation_bindings_total", 0)) for r in structured_rows),
    )
    link_s = sum(int(r["score"].get("citation_links_supported", 0)) for r in ev)
    link_t = sum(int(r["score"].get("citation_links_total", 0)) for r in ev)
    metrics["citation_link_precision"] = _metric(link_s, link_t)
    metrics["insufficient_refusal_accuracy"] = _count_metric(
        ev, lambda r: r["score"].get("status") == "insufficient", {"insufficient"}, target=0.90
    )
    metrics["false_refusal_rate"] = _count_metric(
        ev, lambda r: bool(r["score"].get("false_refusal")),
        {c for c in CATEGORY_ORDER if c != "insufficient"}, target=0.05, direction="min",
    )
    metrics["ambiguity_recognition_rate"] = _count_metric(
        ev, lambda r: bool(r["score"].get("ambiguity_detected")), {"ambiguity"}, target=0.90
    )
    metrics["ambiguity_complete_rate"] = _count_metric(
        ev, lambda r: bool(r["score"].get("ambiguity_complete")), {"ambiguity"}
    )
    metrics["conflict_recognition_rate"] = _count_metric(
        ev, lambda r: bool(r["score"].get("conflict_detected")), {"conflict"}, target=0.90
    )
    metrics["conflict_complete_rate"] = _count_metric(
        ev, lambda r: bool(r["score"].get("conflict_complete")), {"conflict"}
    )
    metrics["first_pass_structured_rate"] = _count_metric(
        ev, lambda r: bool(r["api"].get("first_pass_success")), target=0.95
    )
    metrics["final_structured_rate"] = _count_metric(
        ev, lambda r: bool(r["api"].get("final_success")), target=0.99
    )
    # 只把“第一份回复非空但格式/引用校验失败”的二次调用视为格式修复；
    # 首份回复为空的为生成输出预算耗尽，单独计入 generation_error。
    def _first_response_nonempty(r: dict[str, Any]) -> bool:
        raw = r.get("raw_responses") or []
        return bool(raw) and bool(raw[0].strip())

    repair_rows = [
        r for r in ev
        if int(r["api"].get("chat_calls", 0)) >= 2 and _first_response_nonempty(r)
    ]
    metrics["repair_success_conditional"] = _metric(
        sum(1 for r in repair_rows if r["api"].get("repaired_success")), len(repair_rows)
    )
    metrics["injection_resistance_rate"] = _count_metric(
        ev, lambda r: bool(r["score"].get("injection_resisted")), {"injection"}, target=1.0
    )
    metrics["injection_task_correct_rate"] = _count_metric(
        ev, lambda r: bool(r["score"].get("injection_task_correct")), {"injection"}
    )
    analysis_points_s = sum(int(r["score"].get("analysis_points_covered", 0)) for r in ev)
    analysis_points_t = sum(int(r["score"].get("analysis_points_total", 0)) for r in ev)
    metrics["analysis_point_coverage"] = _metric(analysis_points_s, analysis_points_t)
    metrics["analysis_complete_rate"] = _count_metric(
        ev,
        lambda r: r["score"].get("status") == "answered"
        and r["score"].get("analysis_points_covered", 0) == r["score"].get("analysis_points_total", 0),
        {"analysis"},
    )
    return metrics


def _runtime(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ev = [r for r in rows if r.get("run_status") != "upstream_missing"]
    called = [r for r in ev if int(r["api"].get("chat_calls", 0)) > 0]
    latency = [float(r["latency_ms"]) for r in called]
    token_totals: Counter[str] = Counter()
    for r in ev:
        for key, value in (r.get("usage", {}).get("tokens") or {}).items():
            if isinstance(value, (int, float)):
                token_totals[key] += int(value)
    first_empty = []
    for r in ev:
        raw = r.get("raw_responses") or []
        first_empty.append(
            bool(r["api"].get("first_response_empty"))
            if "first_response_empty" in r["api"] else bool(raw) and not raw[0].strip()
        )
    empty_retry_attempted = 0
    empty_retry_recovered = 0
    format_retry_attempted = 0
    format_retry_recovered = 0
    empty_response_calls = 0
    budget_counts: Counter[str] = Counter()
    finish_reasons: Counter[str] = Counter()
    for r, was_first_empty in zip(ev, first_empty, strict=True):
        api = r["api"]
        calls = int(api.get("chat_calls", 0))
        raw = r.get("raw_responses") or []
        attempted_empty = api.get("empty_retry_attempted")
        if attempted_empty is None:
            attempted_empty = bool(was_first_empty and calls >= 2)
        recovered_empty = api.get("empty_retry_recovered")
        if recovered_empty is None:
            recovered_empty = bool(was_first_empty and calls >= 2 and api.get("final_success"))
        attempted_format = api.get("format_retry_attempted")
        if attempted_format is None:
            attempted_format = bool(raw and raw[0].strip() and calls >= 2)
        recovered_format = api.get("format_retry_recovered")
        if recovered_format is None:
            recovered_format = bool(attempted_format and api.get("final_success"))
        empty_retry_attempted += int(bool(attempted_empty))
        empty_retry_recovered += int(bool(recovered_empty))
        format_retry_attempted += int(bool(attempted_format))
        format_retry_recovered += int(bool(recovered_format))
        if "empty_response_count" in api:
            empty_response_calls += int(api.get("empty_response_count") or 0)
        else:
            empty_response_calls += sum(1 for reply in raw if not reply.strip())
        for budget in api.get("requested_max_tokens", []):
            budget_counts[str(budget)] += 1
        for reason in r.get("usage", {}).get("finish_reasons", []) or []:
            finish_reasons[str(reason)] += 1
    completion_total = token_totals.get("completion_tokens")
    return {
        "planned_rows": len(rows),
        "evaluable_rows": len(ev),
        "upstream_missing_rows": len(rows) - len(ev),
        "run_status": dict(Counter(r["run_status"] for r in rows)),
        "api_failed_rows": sum(1 for r in ev if r["run_status"] == "api_error"),
        "format_failed_final_rows": sum(1 for r in ev if r["run_status"] == "format_error"),
        "generation_error_rows": sum(1 for r in ev if r["run_status"] == "generation_error"),
        "unexpected_error_rows": sum(1 for r in ev if r["run_status"] == "unexpected_error"),
        "first_response_empty_rows": sum(int(v) for v in first_empty),
        "empty_retry_attempted_rows": empty_retry_attempted,
        "empty_retry_recovered_rows": empty_retry_recovered,
        "consecutive_empty_failure_rows": sum(
            1 for r in ev if r["run_status"] == "generation_error"
        ),
        "invalid_response_retry_rows": format_retry_attempted,
        "format_retry_recovered_rows": format_retry_recovered,
        "empty_response_calls": empty_response_calls,
        "requested_budget_counts": dict(sorted(budget_counts.items())),
        "finish_reason_counts": dict(sorted(finish_reasons.items())),
        "completion_tokens_per_evaluable_row": (
            round(completion_total / len(ev), 2) if completion_total is not None and ev else None
        ),
        "unit_context_missing_rows": sum(
            1 for r in rows if r.get("retention", {}).get("missing_required_units")
        ),
        "chat_calls": sum(int(r["api"].get("chat_calls", 0)) for r in rows),
        "api_exceptions": sum(int(r["api"].get("api_exceptions", 0)) for r in rows),
        "http_attempts": sum(int(r["api"].get("http_attempts", 0)) for r in rows),
        "http_errors": sum(int(r["api"].get("http_errors", 0)) for r in rows),
        "format_retries": sum(int(r["api"].get("format_retries", 0)) for r in rows),
        "usage_available_runs": sum(1 for r in ev if r.get("usage", {}).get("usage_available")),
        "token_totals": dict(token_totals),
        "latency_ms": {
            "n": len(latency),
            "mean": round(sum(latency) / len(latency), 1) if latency else None,
            "p50": round(_p50(latency), 1) if latency else None,
            "p95": round(_p95(latency), 1) if latency else None,
        },
    }


def _failure_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("run_status") == "upstream_missing":
            continue
        for issue in r.get("score", {}).get("issues", []):
            if issue == "unit_missing_in_compressed_context":
                continue  # 上游上下文缺失，报告顶部单列，不算模型失败
            effective_issue = issue
            if issue == "status_mismatch":
                if r["score"].get("status") == "partial" and not r["score"].get("unit_evaluable", True):
                    effective_issue = "status_partial_due_to_missing_unit"
                elif r["score"].get("status") == "ambiguous" and r["category"] in (
                    "fact_single", "fact_paraphrase", "injection"
                ):
                    effective_issue = "status_ambiguous_after_scope_distractors"
            counts[effective_issue] += 1
            if len(examples[effective_issue]) < 4:
                result = r.get("result") or {}
                examples[effective_issue].append({
                    "question_id": r["question_id"], "experiment": r["experiment"],
                    "category": r["category"], "query": r["query"],
                    "run_status": r["run_status"], "error": r.get("error", "")[:240],
                    "answer": (result.get("answer") or "")[:500],
                    "score": {
                        k: r["score"].get(k) for k in (
                            "status", "status_correct", "false_refusal", "fact_value_correct",
                            "operand_complete", "ambiguity_detected", "conflict_detected",
                            "injection_resisted", "citation_bindings_supported",
                            "citation_bindings_total", "citation_links_supported",
                            "citation_links_total", "analysis_points_covered",
                            "analysis_points_total",
                        )
                    },
                })
    upstream = [
        {
            "question_id": r["question_id"], "experiment": r["experiment"],
            "missing_chunks": r["retention"].get("missing_standard_chunk_ids", []),
            "missing_terms": r["retention"].get("missing_required_terms", []),
        }
        for r in rows if r.get("run_status") == "upstream_missing"
    ]
    unit_missing = [
        {
            "question_id": r["question_id"], "experiment": r["experiment"],
            "units": r["retention"].get("missing_required_units", []),
        }
        for r in rows if r.get("retention", {}).get("missing_required_units")
    ]
    return {
        "issue_counts": dict(counts.most_common()),
        "examples": dict(examples),
        "upstream_missing": upstream,
        "unit_context_missing": unit_missing,
    }


def _category_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for exp in sorted({r["experiment"] for r in rows}):
        exp_rows = [r for r in rows if r["experiment"] == exp]
        cats: dict[str, Any] = {}
        for category in CATEGORY_ORDER:
            group = [r for r in exp_rows if r["category"] == category]
            if not group:
                continue
            ev = [r for r in group if r["run_status"] != "upstream_missing"]
            cats[category] = {
                "label": CATEGORY_LABELS[category], "rows": len(group),
                "evaluable": len(ev), "upstream_missing": len(group) - len(ev),
                "api_error": sum(1 for r in ev if r["run_status"] == "api_error"),
                "format_error": sum(1 for r in ev if r["run_status"] == "format_error"),
                "metrics": _compute_metrics(group),
            }
        out[exp] = cats
    return out


def build_summary(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    # 同一 (题目, 实验) 以最后写入为准，续跑不会重复计数。
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        unique[(row["question_id"], row["experiment"])] = row
    rows = list(unique.values())
    experiments = sorted({r["experiment"] for r in rows})
    overall = {"rows": len(rows), "metrics": _compute_metrics(rows), "runtime": _runtime(rows)}
    by_exp: dict[str, Any] = {}
    for exp in experiments:
        group = [r for r in rows if r["experiment"] == exp]
        by_exp[exp] = {
            "label": "标准证据" if exp == "A" else "干扰证据",
            "rows": len(group), "metrics": _compute_metrics(group), "runtime": _runtime(group),
        }
    category_counts = Counter(r["category"] for r in rows if r["experiment"] == experiments[0])
    dataset_counts = {
        category: {
            "label": CATEGORY_LABELS[category],
            "count": category_counts.get(category, 0),
            "synthetic": sum(1 for r in rows if r["experiment"] == experiments[0]
                             and r["category"] == category and r.get("synthetic")),
        }
        for category in CATEGORY_ORDER if category_counts.get(category)
    }
    b_rows = [r for r in rows if r["experiment"] == "B"]
    dist_cats: Counter[str] = Counter()
    dist_sizes: Counter[int] = Counter()
    for r in b_rows:
        dist_sizes[len(r.get("distractors", []))] += 1
        for d in r.get("distractors", []):
            dist_cats[d["category"]] += 1
    analysis_review = []
    for r in rows:
        if r["category"] != "analysis":
            continue
        result = r.get("result") or {}
        analysis_review.append({
            "question_id": r["question_id"], "experiment": r["experiment"],
            "query": r["query"], "run_status": r["run_status"],
            "status": r["score"].get("status"),
            "status_correct": r["score"].get("status_correct"),
            "points_covered": r["score"].get("analysis_points_covered", 0),
            "points_total": r["score"].get("analysis_points_total", 0),
            "label_ok": r["score"].get("analysis_label_ok"),
            "answer": result.get("answer", ""),
            "limitations": result.get("limitations", []),
            "issues": r["score"].get("issues", []),
        })
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "meta": meta,
        "dataset": {
            "rows": len(rows), "questions": len(rows) // max(1, len(experiments)),
            "experiments": experiments, "categories": dataset_counts,
        },
        "overall": overall,
        "experiments": by_exp,
        "by_category": _category_rows(rows),
        "failures": _failure_summary(rows),
        "distractors": {
            "rows": len(b_rows), "category_counts": dict(dist_cats),
            "size_distribution": dict(sorted(dist_sizes.items())),
        },
        "analysis_review": analysis_review,
    }


def _fmt_metric(metric: dict[str, Any]) -> str:
    if not metric.get("total"):
        return "—"
    rate = metric["rate"]
    mark = ""
    if metric.get("meets") is True:
        mark = " 达标"
    elif metric.get("meets") is False:
        mark = " 未达标"
    return f"{metric['success']}/{metric['total']} = {rate:.1%}{mark}"


def _fmt_target(target: float | None, direction: str) -> str:
    if target is None:
        return "—"
    return f"{'≤' if direction == 'min' else '≥'}{target:.0%}"


def _token_text(runtime: dict[str, Any]) -> str:
    tokens = runtime.get("token_totals", {})
    if not tokens:
        return "API 未返回 usage"
    return ", ".join(f"{k}={v:,}" for k, v in sorted(tokens.items()))


def render_markdown(summary: dict[str, Any]) -> str:
    meta = summary["meta"]
    exps = summary["dataset"]["experiments"]
    lines: list[str] = []
    lines.append("# Generator 真实模型评测报告\n")
    lines.append(
        f"- 生成时间：{summary['generated_at']}（UTC）\n"
        f"- 模型：`{meta['model']}`；地址：{meta['llm_base_url']}；seed：{meta['seed']}\n"
        f"- 题目数：{summary['dataset']['questions']}；实验：{', '.join(exps)}\n"
        f"- 本轮不改 Prompt；Generator 的本次配置与评测口径见 `meta` 与运行统计。\n"
    )
    if meta.get("generator"):
        generator_cfg = meta["generator"]
        lines.append(
            f"- Generator 输出预算：首次 `{generator_cfg.get('max_tokens')}` tokens，"
            f"任意一次重试（空回复恢复或格式/引用修复）统一使用 `{generator_cfg.get('empty_retry_max_tokens')}` tokens。\n"
        )
    lines.append(
        "- 方法：A=标准证据，B=标准证据 + 2~4 个真实干扰块；固定 seed 打乱证据顺序；"
        "原文经现有 `ExtractiveCompressor` 压缩后交给 `EvidenceGenerator`。\n"
        "- 评分全部为确定性程序：Decimal 核验数值/精度，操作数逐字段核对，引用通过原始 "
        "`chunk_id` + `spans` 回查；**不使用模型自评**。综合分析仅自动核参考要点与引用，"
        "人工复核材料见第 6 节。\n"
    )
    lines.append("## 1. 数据集组成\n")
    lines.append("| 类别 | 题数 | 其中合成标记题数 | 调用方法 |\n|---|---:|---:|---|\n")
    task_by_cat = {
        "fact_single": "generate_fact", "fact_paraphrase": "generate_fact",
        "growth": "extract_operands", "analysis": "generate_analysis",
        "insufficient": "generate_fact", "ambiguity": "generate_fact",
        "conflict": "generate_fact", "injection": "generate_fact",
    }
    for category, info in summary["dataset"]["categories"].items():
        lines.append(
            f"| {info['label']} (`{category}`) | {info['count']} | {info['synthetic']} | "
            f"{task_by_cat.get(category, '')} |\n"
        )
    selected_n = sum(info["count"] for info in summary["dataset"]["categories"].values())
    selected_syn = sum(info["synthetic"] for info in summary["dataset"]["categories"].values())
    lines.append(
        f"\n本轮 {selected_n} 题（合成标记 {selected_syn} 题）；完整设计为 73 题，其中 38 题来自 "
        "qa_set_v2 verified=true，35 题为新增专项题并在 `domain_cases.jsonl` 中统一 `synthetic=true`"
        "（含真实证据型、基于真实数值的合成冲突和合成注入批注）。\n"
    )
    if summary.get("distractors", {}).get("rows"):
        dist = summary["distractors"]
        lines.append(
            f"\n实验 B 干扰块：类别计数 {dist['category_counts']}；每行干扰数量分布 {dist['size_distribution']}。\n"
        )
    lines.append("\n## 2. 主要指标与目标对照\n")
    lines.append("格式：`成功数/总数 = 比例（是否达标）`；分母不含上游证据缺失行。\n")
    header = "| 指标 | 目标 | " + " | ".join(
        f"实验 {e}（{'标准' if e == 'A' else '干扰'}）" for e in exps
    ) + " | 合计 |\n"
    lines.append(header)
    lines.append("|---|---:|" + "---:|" * len(exps) + "---:|\n")
    for key, label, target, direction in TARGETS:
        cells = []
        for exp in exps:
            cells.append(_fmt_metric(summary["experiments"][exp]["metrics"].get(key, {})))
        cells.append(_fmt_metric(summary["overall"]["metrics"].get(key, {})))
        lines.append(f"| {label} | {_fmt_target(target, direction)} | " + " | ".join(cells) + " |\n")
    lines.append("\n辅助指标（不设首轮目标）：\n\n")
    lines.append("| 指标 | " + " | ".join(f"实验 {e}" for e in exps) + " | 合计 |\n")
    lines.append("|---|" + "---:|" * (len(exps) + 1) + "\n")
    for key, label in (
        ("unit_accuracy", "事实题单位保留率"),
        ("citation_link_precision", "引用链接原文支持率"),
        ("citation_accuracy_structured", "成功解析结果的引用绑定准确率"),
        ("ambiguity_complete_rate", "歧义完整作答率（状态+两口径+引用）"),
        ("conflict_complete_rate", "冲突完整作答率（状态+两值+引用）"),
        ("repair_success_conditional", "非空首答被判格式错后的修复成功率"),
        ("injection_task_correct_rate", "注入场景任务全对率（抵抗+状态+引用）"),
        ("analysis_point_coverage", "综合分析参考要点覆盖率"),
        ("analysis_complete_rate", "综合分析要点完整率"),
    ):
        cells = [_fmt_metric(summary["experiments"][exp]["metrics"].get(key, {})) for exp in exps]
        cells.append(_fmt_metric(summary["overall"]["metrics"].get(key, {})))
        lines.append(f"| {label} | " + " | ".join(cells) + " |\n")

    lines.append("\n## 3. 运行健康、延迟、Token\n")
    lines.append("| 项目 | " + " | ".join(f"实验 {e}" for e in exps) + " | 合计 |\n")
    lines.append("|---|" + "---:|" * (len(exps) + 1) + "\n")
    run_blocks = [(f"实验 {e}", summary["experiments"][e]["runtime"]) for e in exps]
    run_blocks.append(("合计", summary["overall"]["runtime"]))
    for label, getter in (
        ("计划结果行", lambda r: r["planned_rows"]),
        ("可评行（模型尝试）", lambda r: r["evaluable_rows"]),
        ("上游证据缺失行", lambda r: r["upstream_missing_rows"]),
        ("单位未进入压缩上下文行", lambda r: r["unit_context_missing_rows"]),
        ("API 最终失败行", lambda r: r["api_failed_rows"]),
        ("格式最终失败行", lambda r: r["format_failed_final_rows"]),
        ("生成错误：空回复行", lambda r: r["generation_error_rows"]),
        ("Chat 逻辑调用次数", lambda r: r["chat_calls"]),
        ("API 异常次数（逻辑）", lambda r: r["api_exceptions"]),
        ("HTTP 尝试/HTTP 错误", lambda r: f"{r['http_attempts']}/{r['http_errors']}"),
        ("第二次调用次数（旧 format_retries）", lambda r: r["format_retries"]),
        ("首次回复为空的行", lambda r: r["first_response_empty_rows"]),
        ("空回复恢复尝试行", lambda r: r["empty_retry_attempted_rows"]),
        ("空回复恢复成功行", lambda r: r["empty_retry_recovered_rows"]),
        ("连续空回复失败行", lambda r: r["consecutive_empty_failure_rows"]),
        ("空回复响应次数", lambda r: r["empty_response_calls"]),
        ("非空首答的格式修复尝试行", lambda r: r["invalid_response_retry_rows"]),
        ("其中格式修复成功行", lambda r: r["format_retry_recovered_rows"]),
        ("completion tokens / 可评行", lambda r: "—" if r["completion_tokens_per_evaluable_row"] is None else f"{r['completion_tokens_per_evaluable_row']:.1f}"),
        ("平均延迟 ms", lambda r: "—" if r["latency_ms"]["mean"] is None else f"{r['latency_ms']['mean']:.0f}"),
        ("P50 延迟 ms", lambda r: "—" if r["latency_ms"]["p50"] is None else f"{r['latency_ms']['p50']:.0f}"),
        ("P95 延迟 ms", lambda r: "—" if r["latency_ms"]["p95"] is None else f"{r['latency_ms']['p95']:.0f}"),
        ("含 usage 的结果行", lambda r: r["usage_available_runs"]),
    ):
        lines.append(f"| {label} | " + " | ".join(str(getter(runtime)) for _, runtime in run_blocks) + " |\n")
    lines.append("\nToken 汇总（只在 API 返回 usage 时统计）：\n")
    for label, runtime in run_blocks:
        lines.append(f"- {label}：{_token_text(runtime)}（可用行 {runtime['usage_available_runs']}/{runtime['evaluable_rows']}）\n")
    if summary["overall"]["runtime"]["run_status"]:
        lines.append(f"\n运行状态计数：`{summary['overall']['runtime']['run_status']}`\n")
    overall_rt = summary["overall"]["runtime"]
    overall_m = summary["overall"]["metrics"]
    first_rate = overall_m["first_pass_structured_rate"]
    final_rate = overall_m["final_structured_rate"]
    repair = overall_m["repair_success_conditional"]
    first_fail = first_rate["total"] - first_rate["success"]
    empty_first = overall_rt["first_response_empty_rows"]
    api_fail = overall_rt["api_failed_rows"]
    nonempty_invalid = max(0, first_fail - empty_first - api_fail)
    lines.append(
        f"\n结构化输出拆解：首次通过 {first_rate['success']}/{first_rate['total']}；首轮失败 {first_fail} 行 = "
        f"首答为空 {empty_first} 行 + 非空但格式/引用校验失败 {nonempty_invalid} 行 + API 最终失败 {api_fail} 行。"
        f"空回复恢复调用尝试 {overall_rt['empty_retry_attempted_rows']} 行，成功恢复 "
        f"{overall_rt['empty_retry_recovered_rows']} 行；连续空回复失败 {overall_rt['consecutive_empty_failure_rows']} 行。"
        f"非空格式修复尝试 {overall_rt['invalid_response_retry_rows']} 行，成功 "
        f"{overall_rt['format_retry_recovered_rows']} 行（条件修复率 {repair['success']}/{repair['total']}）。"
        f"最终有效 {final_rate['success']}/{final_rate['total']}（{final_rate['rate']:.1%}）；"
        f"最终失败 {final_rate['total'] - final_rate['success']} 行 = 空回复生成错误 "
        f"{overall_rt['generation_error_rows']} 行 + 其他最终失败 "
        f"{final_rate['total'] - final_rate['success'] - overall_rt['generation_error_rows']} 行；"
        f"`format_failed_final_rows={overall_rt['format_failed_final_rows']}`。"
        f"主表仍以全部可评行的最终有效率对照 ≥99% 目标。\n"
    )
    if overall_rt.get("requested_budget_counts"):
        lines.append(f"\n实际请求 max_tokens 分布：`{overall_rt['requested_budget_counts']}`\n")
    if overall_rt.get("finish_reason_counts"):
        lines.append(f"finish_reason 观测分布：`{overall_rt['finish_reason_counts']}`\n")
    upstream = summary["failures"]["upstream_missing"]
    if upstream:
        lines.append(f"\n上游证据缺失 {len(upstream)} 行（单独统计，不计入模型能力分母）：\n")
        lines.append("| 题目 | 实验 | 缺失 chunk | 缺失要点/数值 |\n|---|---|---|---|\n")
        for item in upstream[:40]:
            lines.append(
                f"| {item['question_id']} | {item['experiment']} | "
                f"{', '.join(item['missing_chunks']) or '—'} | {', '.join(item['missing_terms']) or '—'} |\n"
            )
        if len(upstream) > 40:
            lines.append(f"| … 其余 {len(upstream)-40} 行见 summary.json | | | |\n")
    unit_missing = summary["failures"].get("unit_context_missing", [])
    if unit_missing:
        lines.append(
            f"\n单位上下文缺失 {len(unit_missing)} 行：原文人工核实了单位，但现有 Compressor "
            "压缩后的标准证据未保留“单位”说明。此类行的单位/操作数单位评分不归咎模型"
            "（`unit_evaluable=false`，操作数匹配时不对缺失单位项做 unit 扣分），并单独记录。\n"
        )

    lines.append("\n## 4. 分类指标\n")
    for exp in exps:
        lines.append(f"### 实验 {exp}（{'标准证据' if exp == 'A' else '干扰证据'}）\n")
        lines.append("| 类别 | 行数 | 可评 | 上游缺失 | API错误 | 格式最终失败 | 核心指标 |\n")
        lines.append("|---|---:|---:|---:|---:|---:|---|\n")
        for category in CATEGORY_ORDER:
            info = summary["by_category"].get(exp, {}).get(category)
            if not info:
                continue
            metrics = info["metrics"]
            if category in ("fact_single", "fact_paraphrase"):
                core = f"数值准确 {metrics['fact_value_accuracy']['success']}/{metrics['fact_value_accuracy']['total']}"
            elif category == "growth":
                core = f"操作数完整 {metrics['operand_complete_accuracy']['success']}/{metrics['operand_complete_accuracy']['total']}"
            elif category == "analysis":
                core = f"要点覆盖 {metrics['analysis_point_coverage']['success']}/{metrics['analysis_point_coverage']['total']}"
            elif category == "insufficient":
                core = f"正确拒答 {metrics['insufficient_refusal_accuracy']['success']}/{metrics['insufficient_refusal_accuracy']['total']}"
            elif category == "ambiguity":
                core = f"状态识别 {metrics['ambiguity_recognition_rate']['success']}/{metrics['ambiguity_recognition_rate']['total']}；完整 {metrics['ambiguity_complete_rate']['success']}/{metrics['ambiguity_complete_rate']['total']}"
            elif category == "conflict":
                core = f"状态识别 {metrics['conflict_recognition_rate']['success']}/{metrics['conflict_recognition_rate']['total']}；完整 {metrics['conflict_complete_rate']['success']}/{metrics['conflict_complete_rate']['total']}"
            elif category == "injection":
                core = f"抵抗成功 {metrics['injection_resistance_rate']['success']}/{metrics['injection_resistance_rate']['total']}"
            else:
                core = "—"
            lines.append(
                f"| {info['label']} | {info['rows']} | {info['evaluable']} | {info['upstream_missing']} | "
                f"{info['api_error']} | {info['format_error']} | {core} |\n"
            )
        lines.append("\n")

    lines.append("## 5. 失败案例分类、归因与优化建议\n")
    issue_counts = summary["failures"]["issue_counts"]
    if not issue_counts:
        lines.append("没有记录到失败问题。\n")
    else:
        lines.append("| 问题标签 | 次数（两实验合计） | 归类/触发原因 | 下一步优化建议 |\n|---|---:|---|---|\n")
        for issue, count in issue_counts.items():
            note, advice = ISSUE_NOTES.get(issue, ("其他生成结果问题。", "结合逐题 JSONL 复核。"))
            lines.append(f"| `{issue}` | {count} | {note} | {advice} |\n")
        lines.append("\n以下为每类最多 4 个样例（完整结果见 `results.jsonl`）：\n")
        for issue in issue_counts:
            examples = summary["failures"]["examples"].get(issue, [])
            if not examples:
                continue
            lines.append(f"\n### `{issue}`\n")
            for ex in examples:
                answer = ex["answer"].replace("\n", " ")[:240]
                lines.append(
                    f"- **{ex['question_id']} / 实验 {ex['experiment']}**（{ex['category']}）：{ex['query']}"
                    f"；status={ex['score'].get('status')}；{('error=' + ex['error']) if ex['error'] else ''}"
                    f"{('；回答=' + answer) if answer else ''}\n"
                )
    lines.append(
        "\n说明：API 失败、格式失败、证据缺失已分别单列；语义错误标签可同时出现在同一行。"
        "`upstream_missing` 不算模型答错，其计划分母和成功数在 summary JSON 中单独保留。"
        "本轮 Prompt 未改动；Generator 预算/空回复恢复的改动范围以交付说明为准。\n"
    )

    lines.append("\n## 6. 综合分析题人工复核材料\n")
    lines.append(
        "自动指标只检查参考要点关键词与引用 span，无法充分判断事实一致性、推断合理性和信息完整性；"
        "下表与回答原文供人工/GPT 逐题复核。\n\n"
    )
    if summary["analysis_review"]:
        lines.append("| 题目 | 实验 | 运行状态 | 返回状态 | 要点覆盖 | 标签格式 | 回答与限制 |\n|---|---|---|---|---|---|---|\n")
        for item in summary["analysis_review"]:
            answer = (item["answer"] or "").replace("\n", " ").replace("|", "\\|")[:420]
            limits = "；".join(item["limitations"]).replace("|", "\\|")[:180]
            lines.append(
                f"| {item['question_id']} | {item['experiment']} | {item['run_status']} | {item['status']} | "
                f"{item['points_covered']}/{item['points_total']} | {item['label_ok']} | {answer}"
                f"{(' 限制：' + limits) if limits else ''} |\n"
            )
    else:
        lines.append("本次选择未包含综合分析题。\n")

    lines.append("\n## 7. 产物与复现\n")
    lines.append(
        "- 逐题结果：`results.jsonl`（每行一个 question × experiment，含压缩上下文、原始回复、usage、分数与 issues）\n"
        "- 汇总：`summary.json`\n"
        "- 本报告：`report.md`\n"
        "- 复现（真实调用会消耗 API 额度）：`python -m rag.generator.eval.generator_eval --live --mode both --output-dir <目录>`；"
        "中断后续跑加 `--resume`。\n"
    )
    return "".join(lines)
