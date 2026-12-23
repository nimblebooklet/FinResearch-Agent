"""依赖与终态由调度线程维护，工作线程只接收已完成前驱的快照。"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from time import monotonic

from agent.executor.budget import StopWork
from agent.executor.schema import TaskResult
from agent.planner.dependency import batches
from agent.progress import emit


def schedule(tasks, worker, budget):
    batches(tasks)
    budget.protect(tasks)
    start = monotonic()
    pending = {t.task_id: t for t in tasks}
    completed = {}
    running = {}

    def millis():
        return round((monotonic()-start)*1000)

    def run(task, parents):
        emit("task_started", task=task.task_id, title=getattr(task, "title", task.task_id))
        meter = budget.meter(task.task_id)
        begin = millis()
        try:
            meter.check()
            result = worker(task, parents, meter)
            meter.check()
            if result.task_id != task.task_id:
                raise ValueError("任务编号不一致")
        except StopWork as exc:
            result = TaskResult(task.task_id, "cancelled", notes=[str(exc)])
        except Exception as exc:
            result = TaskResult(task.task_id, "failed", notes=[type(exc).__name__])
        finally:
            budget.release(task.task_id)
        result.usage, result.events = meter.usage, meter.events
        result.start_ms, result.end_ms = begin, millis()
        emit("task_completed", task=task.task_id, status=result.status, elapsed=result.end_ms-begin)
        return result

    with ThreadPoolExecutor(budget.limits.workers, thread_name_prefix="research") as pool:
        while pending or running:
            for key, task in list(pending.items()):
                if len(running) >= budget.limits.workers:
                    break
                if monotonic() >= budget.deadline:
                    completed[key] = TaskResult(key, "cancelled", notes=["全局超时"])
                elif not all(d in completed for d in task.depends_on):
                    continue
                else:
                    parents = [completed[d] for d in task.depends_on]
                    bad = [p.task_id for p in parents if not p.useful]
                    if bad:
                        completed[key] = TaskResult(key, "blocked",
                                                    notes=["缺少前置结果 " + ",".join(bad)])
                    else:
                        running[pool.submit(copy_context().run, run, task, parents)] = key
                if key in completed:
                    budget.release(key)
                del pending[key]
            if running:
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    completed[running.pop(future)] = future.result()
    return [completed[t.task_id] for t in tasks]
