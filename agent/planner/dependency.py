from graphlib import CycleError, TopologicalSorter

from agent.planner.schema import DraftTask


def batches(tasks: list[DraftTask]) -> list[list[str]]:
    graph = {t.task_id: set(t.depends_on) for t in tasks}
    if len(graph) != len(tasks):
        raise ValueError("任务编号重复")
    for key, deps in graph.items():
        if key in deps or deps.difference(graph):
            raise ValueError(f"{key} 有自引用或未知依赖")
    sorter = TopologicalSorter(graph)
    try:
        sorter.prepare()
    except CycleError as exc:
        raise ValueError("任务存在循环依赖") from exc
    levels = []
    while sorter.is_active():
        ready = sorted(sorter.get_ready())
        levels.append(ready)
        sorter.done(*ready)
    if len(levels) > 3:
        raise ValueError("任务依赖超过三层")
    return levels
