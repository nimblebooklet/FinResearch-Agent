"""逐句核对候选及其完整证据集合。禁止由模型重写数字、口径、方向和归因。"""
from agent.report.prompt import options
from agent.report.renderer import fallback
from agent.report.schema import Draft


def validate(pack, draft):
    if not draft:
        return fallback(pack), "fallback", 0
    allowed = {(c.text, tuple(c.ids)): task for task, c in options(pack)}
    rejected = 0

    def check(claims, task=None):
        nonlocal rejected
        accepted = []
        for c in claims:
            owner = allowed.get((c.text, tuple(c.ids)))
            if not owner or task is not None and task != owner:
                rejected += 1
            elif c not in accepted:
                accepted.append(c)
        return accepted

    summary = check(draft.summary)
    sections = {t: check(cs, t) for t, cs in draft.sections.items()}
    if not summary:
        return fallback(pack), "fallback", rejected
    return Draft(summary=summary, sections=sections), "filtered" if rejected else "llm", rejected
