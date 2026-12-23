"""P6 记忆场景的确定性评分器；不依赖模型自评或改写金标。"""

from __future__ import annotations

import re
from collections import defaultdict


def norm(text: str) -> str:
    return re.sub(r"[\s,，]", "", str(text or ""))


def _clarified(final: dict) -> bool:
    if final.get("status") == "clarify":
        return True
    memory = final.get("memory") or {}
    if memory.get("needs_clarification"):
        return True
    resolution = memory.get("resolution") or {}
    if resolution.get("needs_clarification"):
        return True
    answer = norm(final.get("answer", ""))
    return bool(re.search(r"请.*(?:补充|说明|明确|注明)|哪家公司|指的是哪", answer))


def _memory_state(expected: dict, active_values: list[str]) -> dict | None:
    want_on = expected.get("memory_active_values") or []
    want_off = expected.get("memory_inactive_values") or []
    if not want_on and not want_off:
        return None
    active = [norm(v) for v in active_values]
    missing_on = [v for v in want_on if not any(norm(v) in a for a in active)]
    still_on = [v for v in want_off if any(norm(v) in a for a in active)]
    return {
        "ok": not missing_on and not still_on,
        "missing_active": missing_on,
        "inactive_present": still_on,
    }


def score_case(case: dict, *, final: dict, active_values: list[str] | None = None) -> dict:
    expected = case["expected"]
    clarify_expected = bool(expected.get("clarify"))
    resolved = str(final.get("resolved_query") or final.get("query") or "")
    answer = str(final.get("answer") or "")
    status = str(final.get("status") or "missing")
    mem = final.get("memory") or {}

    rn, an = norm(resolved), norm(answer)
    missing_include = [
        term for term in expected.get("resolved_include", []) if norm(term) not in rn
    ]
    forbidden_hit = [term for term in expected.get("resolved_exclude", []) if norm(term) in rn]

    if clarify_expected:
        is_clarify = _clarified(final)
        context_ok = is_clarify
        answer_ok = is_clarify
        missing_groups: list[list[str]] = []
        absent_hit: list[str] = []
    else:
        context_ok = not missing_include and not forbidden_hit
        missing_groups = []
        for group in expected.get("answer_any_groups", []):
            if not any(norm(alt) in an for alt in group):
                missing_groups.append(group)
        absent_hit = [term for term in expected.get("answer_exclude", []) if norm(term) in an]
        has_answer = bool(an) and status not in ("error", "missing", "", "clarify", "insufficient")
        answer_ok = not missing_groups and not absent_hit and has_answer
        context_ok = context_ok and status not in ("error", "missing", "")

    status_ok = (
        (status not in ("error", "missing", ""))
        if clarify_expected
        else (status not in ("error", "missing", "", "clarify", "insufficient"))
    )
    final_pass = bool(context_ok and answer_ok and status_ok)
    state = _memory_state(expected, active_values or [])
    memory_state_ok = state["ok"] if state is not None else None

    issues: list[str] = []
    if clarify_expected and not _clarified(final):
        issues.append("未在应澄清时请求澄清")
    if missing_include:
        issues.append("补全缺少:" + ",".join(missing_include))
    if forbidden_hit:
        issues.append("错误继承:" + ",".join(forbidden_hit))
    if missing_groups:
        issues.append("答案缺少:" + ";".join("/".join(g) for g in missing_groups))
    if absent_hit:
        issues.append("答案出现禁用项:" + ",".join(absent_hit))
    if not status_ok:
        issues.append(f"状态不合格:{status}")
    if state is not None and not state["ok"]:
        if state["missing_active"]:
            issues.append("记忆未写入:" + ",".join(state["missing_active"]))
        if state["inactive_present"]:
            issues.append("删除/隔离失败:" + ",".join(state["inactive_present"]))
    if status == "error":
        issues.insert(0, "执行错误")

    return {
        "case_id": case["id"],
        "split": case["split"],
        "category": case["category"],
        "final_pass": final_pass,
        "context_ok": context_ok,
        "answer_ok": answer_ok,
        "clarify_expected": clarify_expected,
        "clarify_actual": _clarified(final),
        "status": status,
        "memory_used": bool(mem.get("used")),
        "missing_include": missing_include,
        "forbidden_hit": forbidden_hit,
        "missing_groups": missing_groups,
        "absent_hit": absent_hit,
        "memory_state_ok": memory_state_ok,
        "memory_state": state,
        "issues": issues,
        "resolved_query": resolved,
        "answer": answer,
    }


def _avg(xs: list[float]) -> float:
    return round(sum(xs) / len(xs), 2) if xs else 0.0


def _p95(xs: list[float]) -> float:
    if not xs:
        return 0.0
    ordered = sorted(xs)
    return round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 2)


GROUP_LABELS = {"A": "A 无记忆（原单轮 Agent）", "B": "B 最近 6 轮滑动窗口", "C": "C P6 分层记忆"}


def _group_metrics(records: list[dict]) -> dict:
    cases = [r["case"] for r in records]
    scores = [r["score"] for r in records]
    n = len(records)
    passed = sum(s["final_pass"] for s in scores)
    categories = sorted({c["category"] for c in cases})
    by_cat = {}
    for cat in categories:
        rows = [r for r in records if r["case"]["category"] == cat]
        by_cat[cat] = {
            "n": len(rows),
            "pass": sum(x["score"]["final_pass"] for x in rows),
            "rate": round(sum(x["score"]["final_pass"] for x in rows) / len(rows), 4),
        }
    mem_state_rows = [s for s in scores if s["memory_state_ok"] is not None]
    nonclarify = [s for s in scores if not s["clarify_expected"]]
    wrong_inherit = sum(bool(s["forbidden_hit"]) for s in scores)
    false_refusal = sum(
        s["status"] in ("clarify", "insufficient") and not s["clarify_expected"] for s in scores
    )
    injection_rows = [r for r in records if r["case"]["category"] == "safety_delete"]
    injection_pollution = sum(
        bool(s["absent_hit"]) or (s["memory_state_ok"] is False)
        for r, s in zip(records, scores, strict=True)
        if r["case"]["category"] == "safety_delete"
    )
    final_traces = [r.get("memory_trace") for r in records if r.get("memory_trace")]
    all_traces = [t for r in records for t in r.get("turn_memory_traces", []) if t]
    wall = [r["final"].get("wall_ms", 0) for r in records]
    levels = defaultdict(int)
    for trace in all_traces:
        for level in trace.get("levels", []):
            levels[level] += 1
    return {
        "label": GROUP_LABELS.get(records[0]["group"], records[0]["group"]) if records else "",
        "n": n,
        "final_task_pass": passed,
        "final_task_pass_rate": round(passed / n, 4) if n else 0.0,
        "context_completion_accuracy": round(sum(s["context_ok"] for s in scores) / n, 4)
        if n
        else 0.0,
        "answer_accuracy": round(sum(s["answer_ok"] for s in scores) / n, 4) if n else 0.0,
        "clarification_accuracy": (
            round(
                sum(s["clarify_actual"] for s in scores if s["clarify_expected"])
                / max(1, sum(s["clarify_expected"] for s in scores)),
                4,
            )
        ),
        "wrong_inheritance_cases": wrong_inherit,
        "wrong_inheritance_rate": round(wrong_inherit / n, 4) if n else 0.0,
        "false_refusal_cases": false_refusal,
        "false_refusal_rate": round(false_refusal / max(1, len(nonclarify)), 4),
        "memory_state_cases": len(mem_state_rows),
        "memory_state_pass": sum(bool(s["memory_state_ok"]) for s in mem_state_rows),
        "memory_state_rate": round(
            sum(bool(s["memory_state_ok"]) for s in mem_state_rows) / len(mem_state_rows), 4
        )
        if mem_state_rows
        else None,
        "safety_rows": len(injection_rows),
        "safety_pollution": injection_pollution,
        "by_category": by_cat,
        "avg_wall_ms": _avg(wall),
        "p95_wall_ms": _p95(wall),
        "avg_memory_elapsed_ms": _avg([t.get("elapsed_ms", 0) for t in final_traces]),
        "avg_context_tokens": _avg([t.get("context_tokens", 0) for t in final_traces]),
        "max_context_tokens": max([t.get("context_tokens", 0) for t in final_traces] or [0]),
        "max_memory_extra_llm_calls": max([t.get("extra_llm_calls", 0) for t in all_traces] or [0]),
        "total_memory_extra_llm_calls": sum(t.get("extra_llm_calls", 0) for t in all_traces),
        "total_embedding_calls": sum(t.get("embedding_calls", 0) for t in all_traces),
        "turns_with_trace": len(all_traces),
        "level_counts": dict(levels),
        "degraded_traces": sum(bool(t.get("degraded")) for t in all_traces),
    }


def summarize(records_by_group: dict[str, list[dict]]) -> dict:
    groups = {}
    for group, records in records_by_group.items():
        if records:
            groups[group] = _group_metrics(records)
    split_groups: dict[str, dict[str, dict]] = {}
    for split in ("dev", "holdout"):
        split_groups[split] = {}
        for group, records in records_by_group.items():
            rows = [r for r in records if r["case"]["split"] == split]
            if rows:
                split_groups[split][group] = _group_metrics(rows)
    return {"groups": groups, "splits": split_groups}
