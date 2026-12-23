"""并发约束、共享请求及局部失败，不访问网络。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event, Lock
from time import sleep
from types import SimpleNamespace

import pytest

from agent.executor.aggregate import aggregate, validate
from agent.executor.budget import Budget, Limits, StopWork
from agent.executor.evidence_pool import EvidencePool
from agent.executor.scheduler import schedule
from agent.executor.schema import TaskResult
from agent.executor.scope import guard, label, title_index
from agent.executor.worker import completion_status, merge_context
from graph.builder import SingleAgent
from graph.deps import Dependencies
from rag.compressor import CompressedEvidence, EvidenceSpan
from rag.generator import Claim, GeneratedAnswer, Status
from rag.result import RAGResult, RAGTrace
from rag.router import Task
from rag.schema import Chunk, make_chunk_id


def task(i, *deps):
    return SimpleNamespace(task_id=i, title=i, depends_on=list(deps), evidence_ids=[])


def done(t):
    return TaskResult(t.task_id, "completed", parts=[SimpleNamespace(citations=("verified",))])


def test_release_dependent_while_independent_sibling_running():
    waiting = Event()
    started = Event()
    active = peak = 0
    lock = Lock()

    def worker(t, parents, meter):
        nonlocal peak, active
        with lock:
            active += 1
            peak = max(peak, active)
        if t.task_id == "T1":
            waiting.set()
            assert started.wait(2)
        if t.task_id == "T2":
            assert waiting.wait(2)
        if t.task_id == "T3":
            assert [p.task_id for p in parents] == ["T2"]
            started.set()
        with lock:
            active -= 1
        return done(t)

    data = schedule([task("T3", "T2"), task("T2"), task("T1")], worker, Budget(Limits(workers=2)))
    assert [t.task_id for t in data] == ["T3", "T2", "T1"]
    assert all(t.useful for t in data) and peak == 2
    assert data[0].start_ms >= data[1].end_ms


def test_failures_block_only_required_dependents():
    seen = []

    def run(t, parents, meter):
        seen.append(t.task_id)
        if t.task_id == "T1":
            raise RuntimeError("private")
        return done(t)

    results = schedule([task("T1"), task("T2", "T1"), task("T3"), task("T4", "T2")],
                       run, Budget(Limits()))
    assert [r.status for r in results] == ["failed", "blocked", "completed", "blocked"]
    assert sorted(seen) == ["T1", "T3"] and "private" not in str(results)


def test_reject_cycle_before_launch():
    with pytest.raises(ValueError):
        schedule([task("T1", "T2"), task("T2", "T1")], None, Budget(Limits()))


def test_task_deadline_discards_late_result():
    def run(t, parents, meter):
        sleep(0.02)
        return done(t)

    results = schedule([task("a"), task("b", "a")], run, Budget(Limits(task_timeout=.005)))
    assert [r.status for r in results] == ["cancelled", "blocked"] and not results[0].parts


def test_no_schedule_after_global_deadline():
    results = schedule([task("a")], None, Budget(Limits(timeout=1), elapsed=2))
    assert results[0].status == "cancelled" and results[0].start_ms is None


@pytest.mark.parametrize("field", ["calls", "tools", "searches"])
def test_worker_cannot_overspend(field):
    b = Budget(replace(Limits(), **{field: 3}))
    barrier = Barrier(10)

    def request(_):
        barrier.wait(timeout=3)
        try:
            b.meter().reserve("try", **{field: 1})
            return 1
        except StopWork:
            return 0

    with ThreadPoolExecutor(10) as pool:
        assert sum(pool.map(request, range(10))) == getattr(b.total, field) == 3


def test_include_upstream_and_soft_tokens():
    b = Budget(Limits(calls=4, tokens=10), prior_calls=3, prior_tokens=9)
    meter = b.meter()
    meter.reserve("generate", calls=1)
    with pytest.raises(StopWork):
        b.meter().reserve("generate", calls=1)
    meter.account(tokens=2)
    with pytest.raises(StopWork):
        b.meter().reserve("search", tools=1)
    assert b.total.tokens == 11 and b.total.tools == 0


@pytest.mark.parametrize("field,n", [("searches", 2), ("tools", 4)])
def test_task_limits(field, n):
    meter = Budget(Limits()).meter()
    meter.reserve("allowed", **{field: n})
    with pytest.raises(StopWork):
        meter.reserve("rejected", **{field: 1})


def test_calculation_tool_is_exempt_from_subtask_search_cap_but_not_global():
    meter = Budget(Limits()).meter("one")
    meter.reserve("search_documents", tools=1)
    meter.reserve("retrieve", searches=1)
    meter.reserve("search_documents", tools=1)
    meter.reserve("retrieve", searches=1)
    meter.recovery_round()
    meter.reserve("search_documents", tools=1)
    meter.reserve("retrieve", searches=1)
    meter.reserve("search_documents", tools=1)
    meter.reserve("retrieve", searches=1)
    meter.reserve("calculate_financial", tools=1)
    meter.reserve("calculate_financial", tools=1)
    meter.reserve("chat", calls=1)  # 计算后的生成调用不能被工具子上限误伤
    assert meter.usage.searches == 4 and meter.usage.tools == 6
    assert meter.usage.calls == 1
    with pytest.raises(StopWork):
        meter.reserve("retrieve", searches=1)

    capped = Budget(Limits(tools=2)).meter("two")
    capped.reserve("calculate_financial", tools=1)
    capped.reserve("calculate_financial", tools=1)
    with pytest.raises(StopWork):
        capped.reserve("calculate_financial", tools=1)


def test_completion_status_uses_blocking_gaps_only():
    assert completion_status(blocking_gaps=[], cited={"a"}, docs={"a"},
                             missing_documents=[]) == "completed"
    assert completion_status(blocking_gaps=["净利率"], cited={"a"}, docs={"a"},
                             missing_documents=[]) == "partial"
    assert completion_status(blocking_gaps=[], cited={"a"}, docs={"a"},
                             missing_documents=["五粮液"]) == "partial"
    assert completion_status(blocking_gaps=[], cited=set(), docs={"a"},
                             missing_documents=[]) == "insufficient"


def test_identical_concurrent_retrieval_and_request_isolation():
    shared = EvidencePool()
    start = Barrier(4)
    calls = []
    b = Budget(Limits())

    def retrieve():
        calls.append(1)
        sleep(.03)
        return object(), RAGTrace()

    def run(_):
        start.wait(timeout=3)
        return shared.get(("a", "question", "analysis", ""), retrieve, b.meter())

    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(run, range(4)))
    assert len(calls) == b.total.searches == 1 and b.total.reused == 3
    assert len({id(p[1]) for p in parts}) == 4
    shared.get(("b", "question", "analysis", ""), retrieve, b.meter())
    shared.get(("a", "question", "analysis", "extra"), retrieve, b.meter())
    EvidencePool().get(("a", "question", "analysis", ""), retrieve, b.meter())
    assert len(calls) == 4


def test_failure_is_not_cached():
    pool = EvidencePool()
    b = Budget(Limits())
    with pytest.raises(ValueError):
        pool.get("key", lambda: int("broken"), b.meter())
    assert pool.get("key", lambda: ("ctx", RAGTrace()), b.meter())[0] == "ctx"


def chunk(text, start, page=1, doc="a", section="财务报表"):
    return Chunk(make_chunk_id(doc, start, text), doc, text, start, start+len(text),
                 page, section, kind="table")


def ref(c):
    return CompressedEvidence("E1", c.chunk_id, c.doc_id, c.doc_id, c.page, c.section,
                              "table", "[E1] "+c.text, (EvidenceSpan.take(c),), 1, 1., "test", 10)


def answer(e, text):
    value = GeneratedAnswer(Status.ANSWERED, (Claim(text, ("E1",)),), citations=(e,))
    return RAGResult("query", Task.ANALYSIS, value, RAGTrace())


def test_reject_wrong_scope_and_preserve_title_offset():
    a = chunk("母公司利润表", 0)
    b = chunk("| 净利润 | 42 |", a.end+1, 2)
    e = label(ref(b), title_index([b, a]))
    assert e.spans[0].chunk_id == a.chunk_id and e.spans[0].text == "母公司利润表"
    ctx = merge_context("query", [[e]])
    assert not guard(answer(e, "合并净利润"), ctx, set()).citations
    assert not guard(answer(e, "净利润"), ctx, {"合并"}).citations
    assert guard(answer(e, "母公司净利润"), ctx, {"母公司"}).citations == (e,)


def test_narrative_does_not_prove_scope_without_text():
    e = ref(chunk("经营活动现金流量净额为42元", 0, section="经营情况"))
    ctx = merge_context("query", [[e]])
    assert not guard(answer(e, "合并口径经营现金流为42元"), ctx, set()).citations
    assert guard(answer(e, "现金流为42元，未标明母公司或合并口径"), ctx, set()).citations


@pytest.mark.parametrize("claim", ["推断净现比约为1.21倍", "推断净现比由上述两项计算得出"])
def test_disallow_unverified_model_arithmetic(claim):
    e = ref(chunk("经营活动现金流量净额为42元", 0, section="经营情况"))
    ctx = merge_context("query", [[e]])
    assert not guard(answer(e, claim), ctx, set()).citations


@pytest.mark.parametrize("change", [
    {"doc": "b"}, {"section": "附注"}, {"page": 3}, {"start": 80},
])
def test_no_title_inheritance_across_boundary(change):
    a = chunk("母公司利润表", 0)
    b = chunk("| 净利润 | 42 |", **{"start": a.end+1, **change})
    assert label(ref(b), title_index([a, b])).spans == (EvidenceSpan.take(b),)


def test_global_reference_identity_and_local_number_collision():
    a = ref(chunk("line", 0))
    b = ref(chunk("line", 0, doc="b"))
    data = [TaskResult(k, "completed", parts=[answer(e, "披露")])
            for k, e in zip(["T1", "T2", "T3"], [a, b, a], strict=True)]
    plan = SimpleNamespace(tasks=[task(r.task_id) for r in data], plan_id="plan",
                           limitations=[], document_ids={"甲": ["a"], "乙": ["b"]})
    result = aggregate(plan, data, {})
    assert validate(result, plan)
    assert [e.evidence_id for e in result.citations] == ["G1", "G2"]
    assert result.citations[1].text.startswith("[G2]")
    assert result.answer.count("[G1]") == 2 and result.answer.count("[G2]") == 1
    result.tasks[1]["results"][0]["claims"][0]["evidence_ids"] = ["G404"]
    assert not validate(result, plan)


@pytest.mark.parametrize("n", [0, -1, 4, True])
def test_workers_validation(n):
    with pytest.raises(ValueError):
        SingleAgent(Dependencies(None, None)).ask("你好", workers=n)
