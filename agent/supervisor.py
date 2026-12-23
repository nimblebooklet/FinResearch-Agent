"""自动分流。会话与记忆输入保留给后续阶段。"""

from http.client import HTTPException

from agent.router.llm_router import classify
from agent.router.policy import enrich, validate
from agent.router.rules import CLARIFY, rules
from agent.router.schema import RouteDecision, RouterInput


def decide(req: RouterInput, factory, temperature=0, max_tokens=512) -> RouteDecision:
    if req.mode not in ("auto", "fast", "deep"):
        raise ValueError("不支持的执行模式")
    decision = rules(req)
    if decision:
        return enrich(decision, req.query)
    calls, tokens = 0, 0
    try:
        client = factory()
        calls, tokens = 1, None
        raw, tokens = classify(client, req.query, temperature, max_tokens,
                               memory_context=req.memory_context)
        return enrich(validate(raw, req.query, tokens), req.query)
    except (ValueError, TypeError, RuntimeError, OSError, HTTPException):
        return RouteDecision("clarify", "fallback", "clarify", "classification_failed",
                             "暂时无法识别问题类型。" + CLARIFY, calls=calls, tokens=tokens)
