from dataclasses import asdict
from time import monotonic

from agent.executor.aggregate import aggregate, validate
from agent.executor.budget import Budget
from agent.executor.evidence_pool import EvidencePool
from agent.executor.scheduler import schedule
from agent.executor.worker import make_worker


def execute_plan(plan, pipeline, limits, *, prior_calls=0, prior_tokens=0, elapsed=0):
    start = monotonic()
    budget = Budget(limits, prior_calls=prior_calls, prior_tokens=prior_tokens, elapsed=elapsed)
    worker = make_worker(plan, pipeline, EvidencePool())
    results = schedule(plan.tasks, worker, budget)
    summary = dict(workers=limits.workers, limits=asdict(limits), usage=asdict(budget.total),
                   prior_calls=prior_calls, elapsed_ms=round(1000*(monotonic()-start)))
    result = aggregate(plan, results, summary)
    if not validate(result, plan):
        raise ValueError("全局引用校验失败")
    return result
