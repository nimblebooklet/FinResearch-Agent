from concurrent.futures import Future, TimeoutError
from copy import deepcopy
from threading import Lock
from time import monotonic

from agent.executor.budget import StopWork


class EvidencePool:
    """生命周期限于一个计划。仅缓存不可变压缩上下文，追踪信息按使用方复制。"""

    def __init__(self):
        self.lock = Lock()
        self.entries = {}

    def get(self, key, retrieve, meter):
        meter.check()
        with self.lock:
            owner = key not in self.entries
            if owner:
                self.entries[key] = Future()
            future = self.entries[key]
        if owner:
            try:
                meter.reserve("retrieve", searches=1)
                future.set_result(retrieve())
            except BaseException as exc:
                future.set_exception(exc)
                with self.lock:
                    del self.entries[key]
                raise
        else:
            meter.account(reused=1)
            meter.events.append("shared_retrieval")
        try:
            context, trace = future.result(timeout=max(0, meter.deadline-monotonic()))
        except TimeoutError as exc:
            raise StopWork("共享检索等待超时") from exc
        meter.check()
        return context, deepcopy(trace)
