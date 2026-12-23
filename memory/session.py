"""短期会话上下文与中文省略/代词/换公司的规则补全。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from memory.extractor import ParsedQuery, is_financial_question, parse_query
from memory.schema import Episode, Message, SessionContext

CLARIFY_COMPANY = "您指的是哪家公司？请补充公司名称或文档。"
CLARIFY_FIELD = "请补充公司、期间和想了解的指标。"


@dataclass
class QueryResolution:
    original_query: str
    resolved_query: str
    is_followup: bool = False
    inherited_fields: list[str] = field(default_factory=list)
    overridden_fields: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    clarification: str = ""
    fields: dict[str, Any] = field(default_factory=dict)
    preferences_applied: list[dict[str, Any]] = field(default_factory=list)


def build_session_context(
    recent_messages: list[Message],
    *,
    latest_episode: Episode | None = None,
    recent_episodes: list[Episode] | None = None,
    window_turns: int = 6,
) -> SessionContext:
    """最近窗口内的原始消息 + 最近研究事件生成结构化 SessionContext。"""
    recent = recent_messages[-window_turns * 2 :]
    user_messages = [m for m in recent if m.role == "user"]
    candidates: list[str] = []
    for e in recent_episodes or []:
        for company in e.companies:
            if company not in candidates:
                candidates.append(company)
    for m in user_messages:
        parsed = parse_query(m.content)
        for company in parsed.companies:
            if company not in candidates:
                candidates.append(company)

    current = latest_episode or (recent_episodes[0] if recent_episodes else None)
    if current:
        companies = list(current.companies)
        periods = list(current.periods)
        metrics = list(current.metrics)
        dimensions = list(current.dimensions)
        scopes = list(current.scope)
        document_ids = list(current.document_ids)
    else:
        companies, periods, metrics, dimensions, scopes, document_ids = [], [], [], [], [], []
        parsed = parse_query(user_messages[-1].content) if user_messages else None
        if parsed:
            companies = list(parsed.companies)
            periods = list(parsed.periods)
            metrics = list(parsed.metrics)
            dimensions = list(parsed.dimensions)
            scopes = [parsed.scope] if parsed.scope else []
            document_ids = []
    scope = next((s for s in scopes if s in ("合并", "母公司")), "")
    if "合并" in scopes and "母公司" in scopes and not scope:
        scope = ""
    pending = ""
    if recent and recent[-1].role == "assistant" and "请补充" in recent[-1].content:
        pending = recent[-1].content
    return SessionContext(
        current_companies=companies,
        current_periods=periods,
        current_metrics=metrics,
        current_dimensions=dimensions,
        current_scope=scope,
        current_document_ids=document_ids,
        pending_clarification=pending,
        recent_messages=[{"role": m.role, "content": m.content} for m in recent],
        company_candidates=candidates,
    )


def _alias_company(company: str) -> str:
    if "茅台" in company:
        return "贵州茅台"
    if "中芯" in company:
        return "中芯国际"
    return company


def _inject_scope(query: str, scope: str) -> str:
    if not scope or any(s in query for s in ("合并", "母公司")):
        return query
    match = re.search(r"(?:19|20)\d{2}年(?:和(?:19|20)\d{2}年)*(?:度)?", query)
    if match:
        end = match.end()
        suffix = query[end:]
        if suffix.startswith("的"):
            return query[:end] + f"{scope}口径" + suffix
        return query[:end] + f"{scope}口径的" + suffix
    return query.rstrip("？?。 ") + f"（{scope}口径）？"


def _previous_style(context: SessionContext) -> tuple[str, str]:
    """返回 (上一条用户问题, 上一条助手回答) 供省略问法选择。"""
    msgs = context.recent_messages
    last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
    last_assistant = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
    return last_user, last_assistant


def _recent_unit(context: SessionContext) -> str:
    for message in reversed(context.recent_messages):
        if message.get("role") != "user":
            continue
        text = message.get("content", "")
        unit = next((u for u in ("万元", "亿元", "千元", "元") if u in text), "")
        if unit:
            return unit
    return ""


def _relative_period(token: str, context: SessionContext) -> str:
    base = next((int(p) for p in context.current_periods if p.isdigit()), None)
    if base is None:
        return ""
    if token == "去年":
        return str(base - 1)
    if token == "前年":
        return str(base - 2)
    if token == "明年":
        return str(base + 1)
    return str(base)


def _choose_scope(
    parsed: ParsedQuery,
    context: SessionContext,
    session_override: dict[str, str],
    preferences: dict[str, Any],
) -> tuple[str, str, str]:
    """返回 scope, 来源, 来源记忆 key。优先级：当前明确 > 会话 > 会话覆盖 > 长期偏好。"""
    if parsed.scope:
        return parsed.scope, "explicit", ""
    if session_override.get("report_scope") in ("合并", "母公司"):
        return session_override["report_scope"], "session_override", ""
    if context.current_scope in ("合并", "母公司") and (
        not parsed.companies or set(parsed.companies) == set(context.current_companies)
    ):
        return context.current_scope, "session", ""
    pref = preferences.get("report_scope")
    if isinstance(pref, dict) and pref.get("value") in ("合并", "母公司"):
        return pref["value"], "longterm_preference", pref.get("memory_id", "")
    return "", "", ""


def _focus_preferences(preferences: dict[str, Any], query: str) -> list[dict[str, Any]]:
    focus = preferences.get("focus", [])
    if isinstance(focus, dict):
        focus = [focus]
    out = []
    for item in focus or []:
        if not isinstance(item, dict):
            continue
        value = str(item.get("value", "")).strip()
        if value and value not in query:
            out.append(item)
    return out


_OUTPUT_LABELS = {
    "conclusion_first": "先给结论，再列依据",
    "table": "用表格展示关键数据",
    "keep": "保留原文引用",
    "concise": "简明回答",
    "no_long_report": "不生成冗长报告",
}


def _apply_output_preferences(
    resolved: str,
    preferences: dict[str, Any],
    *,
    enabled: bool,
) -> tuple[str, list[dict[str, Any]]]:
    if not enabled:
        return resolved, []
    applied: list[dict[str, Any]] = []
    labels: list[str] = []
    for item in preferences.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        label = _OUTPUT_LABELS.get(str(item.get("value", "")))
        if label:
            labels.append(label)
            applied.append(
                {
                    "key": f"output:{item.get('key', '')}",
                    "value": item.get("value", ""),
                    "source": "longterm_preference",
                    "memory_id": item.get("memory_id", ""),
                }
            )
    if labels:
        resolved = (
            resolved.rstrip("。？? ") + "。输出要求：" + "；".join(dict.fromkeys(labels)) + "。"
        )
    return resolved, applied


def resolve_query(
    query: str,
    context: SessionContext,
    *,
    preferences: dict[str, Any] | None = None,
    session_override: dict[str, str] | None = None,
    history_used: bool = False,
) -> QueryResolution:
    """按当前问题 > 会话上下文 > 长期偏好补全省略字段，生成可执行问题。"""
    parsed = parse_query(query)
    preferences = preferences or {}
    session_override = session_override or {}
    inherited: list[str] = []
    overridden: list[str] = []
    applied: list[dict[str, Any]] = []
    fields: dict[str, Any] = {
        "companies": list(parsed.companies),
        "periods": list(parsed.periods),
        "metrics": list(parsed.metrics),
        "dimensions": list(parsed.dimensions),
    }
    if not parsed.is_followup:
        # 独立完整问题不继承无关上下文；仍应用不冲突的长期偏好。
        resolved = query
        scope, source, mid = "", "", ""
        # 独立问题不接受上一条会话主题，但仍允许当前会话临时口径与长期偏好。
        if not parsed.scope:
            if session_override.get("report_scope") in ("合并", "母公司"):
                scope = session_override["report_scope"]
                source = "session_override"
            else:
                pref = preferences.get("report_scope")
                if isinstance(pref, dict) and pref.get("value") in ("合并", "母公司"):
                    scope, source, mid = (
                        pref["value"],
                        "longterm_preference",
                        pref.get("memory_id", ""),
                    )
                    applied.append(
                        {"key": "report_scope", "value": scope, "source": source, "memory_id": mid}
                    )
        if scope and is_financial_question(query):
            resolved = _inject_scope(resolved, scope)
            fields["scope"] = scope
        focus = _focus_preferences(preferences, resolved) if is_financial_question(query) else []
        if parsed.ask_analysis and focus:
            focus_values = "、".join(str(p["value"]) for p in focus)
            resolved = resolved.rstrip("。？? ") + f"，重点关注{focus_values}。"
            for item in focus:
                applied.append(
                    {
                        "key": "focus",
                        "value": item["value"],
                        "source": "longterm_preference",
                        "memory_id": item.get("memory_id", ""),
                    }
                )
        resolved, output_applied = _apply_output_preferences(
            resolved, preferences, enabled=parsed.ask_analysis or "报告" in query
        )
        applied.extend(output_applied)
        return QueryResolution(query, resolved, False, [], [], False, "", fields, applied)

    # ---- followup: inherit only omitted fields ---------------------------------
    companies = list(parsed.companies)
    if not companies:
        if parsed.pronoun:
            candidates = list(
                dict.fromkeys(context.company_candidates or context.current_companies)
            )
            if len(candidates) > 1:
                return QueryResolution(
                    query, query, True, [], [], True, CLARIFY_COMPANY, fields, applied
                )
            if candidates:
                companies = candidates
                inherited.append("company")
            elif context.pending_clarification:
                return QueryResolution(
                    query, query, True, [], [], True, context.pending_clarification, fields, applied
                )
            else:
                return QueryResolution(
                    query, query, True, [], [], True, CLARIFY_COMPANY, fields, applied
                )
        elif context.current_companies:
            companies = list(context.current_companies)
            inherited.append("company")
        elif len(set(context.company_candidates)) == 1:
            companies = list(context.company_candidates)
            inherited.append("company")
        elif len(set(context.company_candidates)) > 1:
            return QueryResolution(
                query, query, True, [], [], True, CLARIFY_COMPANY, fields, applied
            )
        else:
            return QueryResolution(query, query, True, [], [], True, CLARIFY_FIELD, fields, applied)
    elif context.current_companies and set(companies) != set(context.current_companies):
        overridden.append("company")
        fields["document_ids"] = []  # 换公司时不沿用上一家公司的文档限制
    if (
        context.current_companies
        and set(companies) == set(context.current_companies)
        and parsed.companies
    ):
        overridden.append("company")

    periods = list(parsed.periods)
    if not periods:
        relative = next((w for w in ("去年", "前年", "明年", "今年") if w in query), "")
        if relative:
            value = _relative_period(relative, context)
            if value:
                periods = [value]
                inherited.append("period")
    if not periods and context.current_periods:
        periods = list(context.current_periods)
        inherited.append("period")
    if "这两年" in query or "那两年" in query:
        if len(periods) != 2:
            return QueryResolution(
                query, query, True, inherited, overridden, True,
                "请说明需要对比哪两个年度。", fields, applied,
            )
    if parsed.periods and context.current_periods and set(periods) != set(context.current_periods):
        overridden.append("period")

    # 指标/维度：明确的新维度优先于旧指标；省略则继承。
    metrics = list(parsed.metrics)
    dimensions = list(parsed.dimensions)
    if parsed.growth and not metrics:
        if context.current_metrics:
            metrics = list(context.current_metrics)
            inherited.append("metrics")
        elif len(context.current_dimensions) == 1:
            metrics = list(context.current_dimensions)
            inherited.append("metrics")
    elif not metrics and not dimensions:
        if context.current_metrics:
            metrics = list(context.current_metrics)
            inherited.append("metrics")
        elif context.current_dimensions:
            dimensions = list(context.current_dimensions)
            inherited.append("dimensions")
    elif dimensions and not parsed.metrics:
        # "它的现金流呢"切换维度，不再沿用上一轮的全部指标。
        if context.current_metrics or context.current_dimensions:
            overridden.append("metrics")
    elif metrics and context.current_metrics and set(metrics) != set(context.current_metrics):
        overridden.append("metrics")
    if metrics and not parsed.metrics:
        inherited.append("metrics") if "metrics" not in inherited else None
    if dimensions and "dimensions" not in inherited and not parsed.dimensions:
        inherited.append("dimensions")

    company = _alias_company(companies[0]) if len(companies) == 1 else "、".join(companies)
    company_changed = bool(
        parsed.companies
        and context.current_companies
        and set(parsed.companies) != set(context.current_companies)
    )
    period = "年和".join(periods)
    if not period:
        return QueryResolution(
            query, query, True, inherited, overridden, True,
            "请说明需要查询的年度。", fields, applied,
        )
    new_scope, scope_source, memory_id = _choose_scope(
        parsed, context, session_override, preferences
    )
    if parsed.scope and context.current_scope and parsed.scope != context.current_scope:
        overridden.append("scope")
    if new_scope:
        fields["scope"] = new_scope
        if scope_source == "longterm_preference":
            applied.append(
                {
                    "key": "report_scope",
                    "value": new_scope,
                    "source": scope_source,
                    "memory_id": memory_id,
                }
            )
        elif scope_source == "session":
            inherited.append("scope")

    # ---- growth questions: resolve to the existing calculation question form ----
    if parsed.growth and len(periods) == 1 and len(metrics) <= 1:
        if not metrics:
            return QueryResolution(
                query,
                query,
                True,
                inherited,
                overridden,
                True,
                "请说明需要计算哪个指标的同比增长率。",
                fields,
                applied,
            )
        base = metrics[0]
        if not period or not period.isdigit():
            return QueryResolution(
                query,
                query,
                True,
                inherited,
                overridden,
                True,
                "请说明要比较哪一年和哪一年的同比增长率。",
                fields,
                applied,
            )
        year = int(period)
        resolved = f"{company}{year}年{base}较{year - 1}年同比增长率是多少？"
        resolved = _inject_scope(resolved, new_scope)
        return QueryResolution(
            query, resolved, True, inherited, overridden, False, "", fields, applied
        )

    if not metrics and not dimensions:
        return QueryResolution(
            query, query, True, inherited, overridden, True, CLARIFY_FIELD, fields, applied
        )

    # 组织为可执行中文问题。
    if dimensions and not metrics:
        topic = "、".join(dimensions)
        resolved = f"分析{company}{period}年的{topic}"
    else:
        topic = "、".join(metrics)
        prev_user, _ = _previous_style(context)
        unit = next((u for u in ("万元", "亿元", "千元", "元") if u in query), "")
        non_money = bool(re.search(r"率|周转天数|周转次数|占比|倍数|ROE|ROA", topic, re.I))
        if not unit and not company_changed and not non_money:
            unit = _recent_unit(context) or (
                "元" if re.search(r"多少元|是多少元|金额", prev_user) and "率" not in topic else ""
            )
        if parsed.ask_analysis:
            resolved = f"分析{company}{period}年的{topic}"
        elif len(metrics) == 1:
            resolved = f"{company}{period}年{topic}是多少{unit}？"
        else:
            resolved = f"{company}{period}年{topic}分别是多少{unit}？"
        if dimensions:
            resolved += f"，并关注{'、'.join(dimensions)}"
    if len(periods) > 1 or (parsed.growth and len(metrics) > 1):
        if parsed.growth:
            resolved = f"分析{company}{period}年{topic}的同比增长率"
        elif re.search(r"对比|比较|变化|趋势", query):
            resolved = f"对比{company}{period}年{topic}的变化"
        elif metrics:
            resolved = f"{company}{period}年{topic}分别是多少{unit}？"
    if "报告" in query and "报告" not in resolved:
        resolved = resolved.rstrip("？?") + "，生成研究报告"
    resolved = _inject_scope(resolved, new_scope)
    focus = _focus_preferences(preferences, resolved) if parsed.ask_analysis else []
    if focus:
        focus_values = "、".join(str(p["value"]) for p in focus)
        resolved = resolved.rstrip("。？? ") + f"，重点关注{focus_values}。"
        for item in focus:
            applied.append(
                {
                    "key": "focus",
                    "value": item["value"],
                    "source": "longterm_preference",
                    "memory_id": item.get("memory_id", ""),
                }
            )
    resolved, output_applied = _apply_output_preferences(
        resolved, preferences, enabled=parsed.ask_analysis or "报告" in query or bool(dimensions)
    )
    applied.extend(output_applied)
    fields["companies"] = companies
    fields["periods"] = periods
    fields["metrics"] = metrics
    fields["dimensions"] = dimensions
    return QueryResolution(query, resolved, True, inherited, overridden, False, "", fields, applied)
