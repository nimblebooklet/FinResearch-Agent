"""精排组合与对照评测。单测不访问外部模型。"""

from __future__ import annotations

import io
import json
from unittest.mock import Mock

import pytest

from config.settings import Settings
from rag.eval.rerank_eval import Question, evaluate, load_questions
from rag.indexer.base import build_index_text
from rag.reranker import CrossEncoderReranker, RerankedRetriever
from rag.retriever import HybridRetriever, IndexedChunk
from rag.schema import Chunk, Hit, make_chunk_id
from storage.vector_store.numpy_store import NumpyVectorStore


def make_hit(index: int) -> Hit:
    start = 100 * index
    text = f"| 营业收入 | {index} |"
    chunk = Chunk(
        chunk_id=make_chunk_id("doc", start, text),
        doc_id="doc",
        text=text,
        start=start,
        end=start + len(text),
        section="主要会计数据",
        page=index + 1,
        kind="table",
        meta={"table_part": 2, "table_header": "| 指标 | 2022年 |\n| --- | --- |"},
    )
    return Hit(chunk, 1 / (index + 60), "hybrid")


def make_pipeline(count=6, *, fallback=True):
    hits = [make_hit(i) for i in range(count)]
    retriever = Mock(settings=Settings())
    retriever.by_id = {
        h.chunk.chunk_id: IndexedChunk(h.chunk, "茅台年报", build_index_text(h.chunk, "茅台年报"))
        for h in hits
    }
    retriever.search.return_value = hits
    reranker = Mock()
    reranker.rerank.return_value = [
        (h.chunk.chunk_id, float(h.chunk.page)) for h in reversed(hits)
    ]
    return RerankedRetriever(retriever, reranker, fallback=fallback)


def test_default_uses_full_index_text_and_returns_original_evidence():
    pipe = make_pipeline(30)
    original = pipe.retriever.search.return_value
    result = pipe.search("2022年营收？")
    pipe.retriever.search.assert_called_once_with(
        "2022年营收？", k=30, doc_id=None, auto_route=False
    )
    pipe.reranker.rerank.assert_called_once()
    args, kwargs = pipe.reranker.rerank.call_args
    assert args[0] == "2022年营收？"
    assert kwargs == {"top_k": None}
    candidates = args[1]
    assert [c.id for c in candidates] == [h.chunk.chunk_id for h in original]
    assert candidates[0].text == (
        "茅台年报\n主要会计数据\n| 指标 | 2022年 |\n| --- | --- |\n| 营业收入 | 0 |"
    )
    assert [h.score for h in result] == [30, 29, 28, 27, 26]
    for i, hit in enumerate(result):
        assert hit.source == "rerank"
        assert hit.chunk is original[-1 - i].chunk
        assert "2022年" not in hit.chunk.text
    assert all(h.source == "hybrid" for h in original)


def test_tied_scores_keep_rrf_order_across_cutoff():
    pipe = make_pipeline(3)
    original = pipe.retriever.search.return_value
    a, b, c = [h.chunk.chunk_id for h in original]
    pipe.reranker.rerank.return_value = [(c, -0.1), (b, -0.1), (a, -1.0)]
    assert pipe.search("营业收入", k=1) == [Hit(original[1].chunk, -0.1, "rerank")]


def test_candidate_override_grows_with_k_and_passes_filters():
    pipe = make_pipeline(2)
    pipe = RerankedRetriever(pipe.retriever, pipe.reranker, candidate_k=3)
    assert len(pipe.search("问题", k=8, doc_id="doc", auto_route=True)) == 2
    pipe.retriever.search.assert_called_once_with("问题", k=8, doc_id="doc", auto_route=True)


def test_empty_or_unrelated_results_never_reach_reranker():
    for pipe in [make_pipeline(0), make_pipeline(2)]:
        assert pipe.search("问题", doc_id="unknown") == []
        pipe.reranker.rerank.assert_not_called()


def test_invalid_input_and_zero_k_avoid_both_requests():
    pipe = make_pipeline()
    with pytest.raises(ValueError, match="candidate_k"):
        RerankedRetriever(pipe.retriever, pipe.reranker, candidate_k=0)
    with pytest.raises(ValueError, match="query"):
        pipe.search("  ")
    with pytest.raises(ValueError, match="k"):
        pipe.search("问题", -1)
    assert pipe.search("问题", 0) == []
    pipe.retriever.search.assert_not_called()
    pipe.reranker.rerank.assert_not_called()


@pytest.mark.parametrize("error", [RuntimeError("服务异常"), TimeoutError()])
def test_fallback_returns_original_top_k_but_strict_mode_raises(error, caplog):
    pipe = make_pipeline()
    pipe.reranker.rerank.side_effect = error
    result = pipe.search("不会被记录的问题", k=2)
    assert result == pipe.retriever.search.return_value[:2]
    assert "保留混合检索" in caplog.text and "不会被记录的问题" not in caplog.text
    strict = RerankedRetriever(pipe.retriever, pipe.reranker, fallback=False)
    with pytest.raises(type(error)):
        strict.search("问题")


def test_local_and_retrieval_errors_do_not_trigger_fallback():
    pipe = make_pipeline()
    pipe.reranker.rerank.side_effect = ValueError("参数错误")
    with pytest.raises(ValueError, match="参数错误"):
        pipe.search("问题")
    pipe.retriever.search.side_effect = RuntimeError("召回失败")
    with pytest.raises(RuntimeError, match="召回失败"):
        pipe.search("问题")


def test_invalid_rankings_never_replace_original_evidence():
    pipe = make_pipeline(2)
    hits = pipe.retriever.search.return_value
    a, b = [h.chunk.chunk_id for h in hits]
    for response in (
        [(a, 1.0)],
        [(a, 1.0), (a, 0.1)],
        [(a, 1.0), ("unknown", 0.1)],
        [(a, 1.0), (b, float("nan"))],
    ):
        pipe.reranker.rerank.return_value = response
        assert pipe.search("问题") == hits


def test_real_hybrid_and_http_client_route_to_correct_doc(tmp_path, monkeypatch):
    """只替换网络边界，使用真实 RRF、余弦检索、文档路由、请求构造和解析。"""
    settings = Settings(index_dir=tmp_path, embedding_api_key="test-key")
    rows = []
    for doc in ("茅台", "中芯"):
        text = f"{doc}收入"
        rows.append({
            "chunk_id": make_chunk_id(doc, 0, text),
            "doc_id": doc,
            "text": text,
            "index_text": f"年报\n{text}",
        })
    (tmp_path / "chunks.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    store = NumpyVectorStore()
    store.add([row["chunk_id"] for row in rows], [[1, 0], [0, 1]])
    store.save(tmp_path)
    hybrid = HybridRetriever(settings)
    monkeypatch.setattr(hybrid.dense, "encode", lambda query: [1.0, 0.0])
    requests = []

    def respond(request, timeout):
        body = json.loads(request.data)
        requests.append(body["documents"])
        return io.BytesIO(b'{"results":[{"index":0,"relevance_score":0.8}]}')

    monkeypatch.setattr("rag.reranker.cross_encoder.urllib.request.urlopen", respond)
    pipe = RerankedRetriever(hybrid, CrossEncoderReranker(settings), fallback=False)
    assert pipe.search("收入", auto_route=True)[0].chunk.doc_id == "茅台"
    assert pipe.search("收入", doc_id="中芯", auto_route=True)[0].chunk.doc_id == "中芯"
    assert pipe.search("收入", doc_id="未知文档") == []
    assert requests == [["年报\n茅台收入"], ["年报\n中芯收入"]]


def test_eval_pairs_only_successes_and_records_failures(capsys):
    pipe = make_pipeline(3, fallback=False)
    gold = [pipe.retriever.search.return_value[2].chunk.chunk_id]
    questions = [Question("1", "营收", "doc", gold), Question("2", "收入", "doc", gold)]
    pipe.reranker.rerank.side_effect = [pipe.reranker.rerank.return_value, RuntimeError("超时")]
    assert evaluate(pipe, questions, mode="explicit") == 1
    assert pipe.retriever.search.call_count == 2
    assert pipe.retriever.search.call_args.kwargs["doc_id"] == "doc"
    output = capsys.readouterr().out
    assert "排名 3 -> 1" in output
    assert "精排失败 1/2" in output
    assert "成功配对 1 题" in output
    assert "recall@1 0.0000 1.0000 +1.0000" in " ".join(output.split())


def test_eval_rejects_silent_fallback():
    with pytest.raises(ValueError, match="fallback=False"):
        evaluate(make_pipeline(), [Question("1", "问题", "doc", ["id"])])


def test_eval_matches_verified_evidence_and_detects_stale_ids(tmp_path, monkeypatch):
    monkeypatch.setattr("rag.eval.rerank_eval.FIXTURES", tmp_path)
    hybrid = make_pipeline(2).retriever
    hybrid.settings = Settings(index_dir=tmp_path)
    hybrid.chunks = list(hybrid.by_id.values())
    manifest = {"docs": [{"source": "茅台.pdf", "doc_id": "doc"}]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    row = {"id": "q", "question": "营收？", "doc": "茅台.pdf", "needle": "营业收入"}
    (tmp_path / "qa_set.jsonl").write_text(json.dumps(row), encoding="utf-8")
    assert load_questions(hybrid, "v1")[0].gold == list(hybrid.by_id)

    target = hybrid.chunks[1].chunk.chunk_id
    row.update(verified=True, evidence={"chunk_id": target})
    unverified = {**row, "id": "q2", "verified": False}
    path = tmp_path / "qa_set_v2.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps(unverified), encoding="utf-8")
    assert load_questions(hybrid, "v2") == [Question("q", "营收？", "doc", [target])]
    assert len(load_questions(hybrid, "v2", include_unverified=True)) == 2

    hybrid.chunks.pop()
    with pytest.raises(ValueError, match="标注无法匹配"):
        load_questions(hybrid, "v2")
