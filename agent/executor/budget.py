"""以逻辑调用为单位，提交前扣减，返回后合并实际 Token。"""

from dataclasses import dataclass, fields
from math import isfinite
from threading import Lock
from time import monotonic

from agent.executor.schema import Usage


class StopWork(Exception):
    """预算与超时必须穿过 RAG 和工具的异常回退路径。"""


@dataclass(frozen=True)
class Limits:
    workers: int = 3
    calls: int = 24
    tools: int = 18
    searches: int = 12
    tokens: int = 80000
    task_timeout: float = 90
    timeout: float = 240

    def __post_init__(self):
        if any(not isfinite(getattr(self, f.name)) or getattr(self, f.name) <= 0
               for f in fields(self)) or self.workers > 6:
            raise ValueError("执行预算须为正数，并发数不能超过 6")


class Budget:
    def __init__(self, limits, *, prior_calls=0, prior_tokens=0, elapsed=0):
        self.limits = limits
        self.total = Usage(calls=prior_calls, tokens=prior_tokens)
        self.lock = Lock()
        self.deadline = monotonic() + limits.timeout - elapsed
        self.pending = {}

    def protect(self, tasks):
        """保护尚未完成首检的分支，补检只能动用余量。"""
        with self.lock:
            for task in tasks:
                n = min(2, len(getattr(task, "queries", ())))
                self.pending[task.task_id] = {"searches": n, "tools": n}

    def release(self, task_id):
        with self.lock:
            self.pending.pop(task_id, None)

    def meter(self, task_id=None):
        return Meter(self, task_id)


class Meter:
    def __init__(self, budget, task_id=None):
        self.budget = budget
        self.task_id = task_id
        self.supplementing = False
        self.deadline = min(budget.deadline, monotonic()+budget.limits.task_timeout)
        self.usage = Usage()
        self.events = []

    def check(self):
        if monotonic() >= self.deadline:
            raise StopWork("达到研究或子任务截止时间")

    def recovery_round(self):
        if self.supplementing:
            raise StopWork("单轮补检已执行")
        self.budget.release(self.task_id)
        self.supplementing = True

    def reserve(self, event, *, calls=0, tools=0, searches=0):
        costs = {"calls": calls, "tools": tools, "searches": searches}
        b = self.budget
        with b.lock:
            self.check()
            if b.total.tokens >= b.limits.tokens:
                raise StopWork("达到 Token 软预算")
            cap = 4 if self.supplementing else 2
            if self.usage.searches+searches > cap:
                raise StopWork("达到子任务检索上限")
            # 确定性计算不再占用检索/普通工具的子任务上限；仍计入全局 tools 预算。
            if tools and event != "calculate_financial" and self.usage.tools+tools > 4:
                raise StopWork("达到子任务工具上限")
            if self.supplementing:
                for k, n in (("searches", searches), ("tools", tools)):
                    held = sum(v[k] for v in b.pending.values())
                    if n and getattr(b.total, k)+n+held > getattr(b.limits, k):
                        raise StopWork("为其他任务保留首检预算 " + k)
            for k, n in costs.items():
                if n and getattr(b.total, k)+n > getattr(b.limits, k):
                    raise StopWork("达到全局预算 " + k)
            if self.task_id in b.pending:
                for k in ("searches", "tools"):
                    slot = b.pending[self.task_id]
                    slot[k] = max(0, slot[k]-costs[k])
            for u in (self.usage, b.total):
                for k, n in costs.items():
                    setattr(u, k, getattr(u, k)+n)
            self.events.append(event)
        from agent.progress import emit
        emit("tool_started", tool=str(event))

    def account(self, *, tokens=None, reused=0):
        with self.budget.lock:
            for u in (self.usage, self.budget.total):
                u.reused += reused
                if not reused:
                    u.tokens += tokens or 0
                    u.unknown_usage += int(tokens is None)
