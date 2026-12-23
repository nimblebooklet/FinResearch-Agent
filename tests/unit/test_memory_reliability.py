"""P6.7 独立对话回归。所有数据均在隔离的 SQLite 内存库中。"""
from types import SimpleNamespace

import pytest

from memory.resolver import MemoryService
from memory.store import MemoryStore


@pytest.fixture
def svc():
    db = MemoryStore(":memory:")
    try:
        yield MemoryService(db, "alice", use_embeddings=False)
    finally:
        db.close()


def turn(svc, query, session="s1"):
    r = svc.resolve(query, session_id=session)
    assert not r.handled_direct and not r.needs_clarification
    result = SimpleNamespace(
        answer="ok", status="answered", decision=SimpleNamespace(intent="fact")
    )
    svc.record_turn(query, r.resolved_query, result, session_id=session, resolution=r)
    return r


@pytest.mark.parametrize("query", [
    "不要删除我的全部记忆", "可以删除所有记忆吗？", "忘掉我的股息率偏好",
])
def test_safe_delete(svc, query):
    svc.resolve("以后默认使用合并报表")
    svc.resolve("以后重点关注现金流")
    svc.resolve(query)
    svc.recall("删除所有记忆")
    assert {m["value"] for m in svc.list_memories()} == {"现金流", "合并"}


def test_delete_history(svc):
    bob = MemoryService(svc.store, "bob", use_embeddings=False)
    for user in (svc, bob):
        turn(user, "贵州茅台2024年净利润是多少元？")
    svc.resolve("以后默认使用合并报表")
    svc.resolve("之前我研究过哪家公司？")
    svc.resolve("忘掉我的研究历史")
    assert "贵州茅台" not in str(svc.resolve("你好").memory_context.session_context)
    assert not svc.list_episodes()
    assert bob.list_episodes()
    assert not svc.store.recent_messages("alice", "s1")
    assert "贵州茅台" not in svc.resolve("之前我研究过哪家公司？").direct_answer
    assert "2024" not in svc.resolve("继续之前贵州茅台的净利润查询").resolved_query
    assert [m["value"] for m in svc.list_memories()] == ["合并"]


def test_delete_specific(svc):
    svc.resolve("以后默认使用母公司报表")
    svc.resolve("以后重点关注现金流")
    svc.resolve("删除合并报表的偏好")
    assert len(svc.list_memories()) == 2
    svc.resolve("忘掉我的现金流偏好")
    assert [m["value"] for m in svc.list_memories()] == ["母公司"]

LOOKUP = "贵州茅台2024年净利润是多少元？"


def test_company_and_global(svc):
    svc.resolve("以后分析贵州茅台时默认使用母公司报表")
    svc.resolve("以后默认使用合并报表")
    assert "母公司" in svc.resolve(LOOKUP).resolved_query
    assert "合并" in svc.resolve("中芯国际2019年净利润是多少万元？").resolved_query
    svc.resolve("以后分析贵州茅台时默认使用合并报表")
    assert len(svc.list_memories()) == 2
    svc.resolve("以后分析贵州茅台时默认使用母公司报表")
    assert "合并" in svc.resolve("中芯国际2019年净利润是多少万元？").resolved_query


def test_scope_switch(svc):
    svc.resolve("以后分析贵州茅台时默认使用母公司报表")
    turn(svc, LOOKUP)
    q = svc.resolve("换成中芯国际2019年呢？", session_id="s1").resolved_query
    assert "母公司" not in q and "净利润" in q and "2019" in q


def test_scope_one_turn(svc):
    svc.resolve("以后默认使用合并报表")
    svc.resolve("这次只使用母公司报表", session_id="s1")
    assert "母公司" in turn(svc, LOOKUP).resolved_query
    assert "合并" in turn(svc, "那2023年呢？").resolved_query


def test_scope_mixed(svc):
    svc.resolve("以后默认使用合并报表")
    q = "这次请用母公司报表查询贵州茅台2024年的净利润是多少元？"
    assert "母公司" in turn(svc, q).resolved_query
    assert "合并" in turn(svc, LOOKUP).resolved_query


def test_scope_session(svc):
    svc.resolve("以后默认使用合并报表")
    svc.resolve("本次会话使用母公司报表", session_id="s1")
    for _ in range(2):
        assert "母公司" in turn(svc, LOOKUP).resolved_query
    assert "合并" in turn(svc, LOOKUP, "s2").resolved_query

REVENUE = "贵州茅台2024年合并口径的营业收入是多少元？"
STOCK = "中芯国际2019年存货是多少万元？"


@pytest.mark.parametrize("query", [
    "对比一下这两年。", "对比一下这两年的营业收入", "它2023年和2024年的营业收入分别是多少？",
])
def test_comparison(svc, query):
    turn(svc, REVENUE)
    turn(svc, "那2023年呢？")
    q = turn(svc, query).resolved_query
    assert all(k in q for k in ("贵州茅台", "2023年", "2024年", "营业收入", "合并"))
    if "对比" in query:
        assert "对比" in q


def test_comparison_missing(svc):
    turn(svc, REVENUE)
    assert svc.resolve("对比一下这两年", session_id="s1").needs_clarification


def test_ratio_unit(svc):
    turn(svc, REVENUE)
    q = turn(svc, "它的毛利率和净利率分别是多少？").resolved_query
    assert "元" not in q and "毛利率" in q and "净利率" in q


@pytest.mark.parametrize("query", ["继续之前贵州茅台的研究", "继续上次贵州茅台的营业收入查询"])
def test_resume_prior_company_after_window(svc, query):
    turn(svc, REVENUE)
    for _ in range(7):
        turn(svc, STOCK)
    r = turn(svc, query)
    assert "theme" in r.memory_trace.levels and "episode" in r.memory_trace.levels
    assert "贵州茅台" in r.resolved_query and "2024" in r.resolved_query
    assert "营业收入" in r.resolved_query and "2019" not in r.resolved_query
    assert "存货" not in r.resolved_query


def test_history_list(svc):
    turn(svc, REVENUE)
    turn(svc, STOCK, "s2")
    r = svc.resolve("上次我们研究了哪些公司？", session_id="s2")
    assert r.handled_direct and "贵州茅台" in r.direct_answer and "中芯国际" in r.direct_answer


def test_missing_history(svc):
    turn(svc, STOCK)
    r = svc.resolve("继续之前贵州茅台的研究", session_id="s1")
    assert r.needs_clarification
    assert not r.memory_context.episodes


def test_resume_for_report(svc):
    turn(svc, REVENUE)
    turn(svc, STOCK, "s2")
    r = turn(svc, "继续上次贵州茅台的研究，综合分析盈利能力和现金流，生成研究报告", "s2")
    assert all(k in r.resolved_query for k in ("2024", "盈利能力", "现金流", "报告"))
    assert r.memory_context.research_context["history_used"]
    assert r.memory_context.session_context["current_companies"] == ["贵州茅台"]
