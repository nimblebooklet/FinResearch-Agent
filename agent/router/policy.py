import re
from dataclasses import replace

from agent.router.rules import CLARIFY, DIMENSIONS
from agent.router.schema import Classification, RouteDecision


def validate(raw, query, tokens):
    result = Classification.model_validate_json(raw)
    kind = result.intent
    path = result.route or (kind if kind in ("chat", "clarify") else "fast")
    if kind in ("chat", "clarify"):
        if path != kind:
            raise ValueError("意图与路径冲突")
    elif path not in ("fast", "deep_research") or (path == "deep_research" and kind != "analysis"):
        raise ValueError("非法财报路径")

    def literal(values):
        return tuple(dict.fromkeys(v for v in values if v and v in query))

    return RouteDecision(kind, "model", path, "semantic_" + path,
                         CLARIFY if kind == "clarify" else "",
                         literal(result.companies), literal(result.periods),
                         literal(result.dimensions), 1, tokens)


def enrich(decision, query):
    def matches(pattern):
        return tuple(dict.fromkeys(re.findall(pattern, query)))

    return replace(
        decision,
        companies=decision.companies or matches(r"贵州茅台|中芯国际|茅台|中芯|[甲乙丙丁]公司"),
        periods=decision.periods or matches(r"(?:19|20)\d{2}年?|近[一二三四五六七八九十\d]+年"),
        dimensions=decision.dimensions or matches(DIMENSIONS),
    )
