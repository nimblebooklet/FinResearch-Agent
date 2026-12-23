"""远程 reranker 的单元测试：不调真实 API。"""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from config.settings import Settings, load_settings
from rag.reranker import CrossEncoderReranker, RerankCandidate, Reranker


def make_settings(**overrides) -> Settings:
    base = dict(
        embedding_base_url="https://embed.example/v1/",
        embedding_api_key="embed-key",
    )
    base.update(overrides)
    return Settings(**base)


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_exc) -> bool:
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload, ensure_ascii=False).encode("utf-8")


class StubReranker(CrossEncoderReranker):
    """替换 _post，只测 rerank 的映射、排序和截断。"""

    def __init__(self, response: list[tuple[int, float]]) -> None:
        super().__init__(make_settings())
        self.response = response
        self.calls: list[tuple[str, list[str], int]] = []

    def _post(self, query, documents, top_n):  # noqa: ANN001
        self.calls.append((query, list(documents), top_n))
        return list(self.response)


def candidates(*ids: str) -> list[RerankCandidate]:
    return [RerankCandidate(cid, f"index_text-{cid}") for cid in ids]


def test_rerank_config_falls_back_to_embedding_service() -> None:
    settings = make_settings()
    assert settings.rerank_base_url == "https://embed.example/v1/"
    assert settings.rerank_api_key == "embed-key"
    assert settings.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert settings.rerank_candidate_k == 30
    assert settings.rerank_timeout == 10.0
    assert settings.rerank_max_retries == 2
    assert settings.has_rerank_key


def test_rerank_config_can_be_overridden() -> None:
    settings = make_settings(
        rerank_base_url="https://rerank.example/v1",
        rerank_api_key="rerank-key",
        rerank_model="Qwen/Qwen3-Reranker-4B",
        rerank_candidate_k=20,
    )
    assert settings.rerank_base_url == "https://rerank.example/v1"
    assert settings.rerank_api_key == "rerank-key"
    assert settings.rerank_model == "Qwen/Qwen3-Reranker-4B"
    assert settings.rerank_candidate_k == 20


def test_rerank_candidate_k_must_be_positive() -> None:
    with pytest.raises(ValueError, match="rerank_candidate_k"):
        Settings(rerank_candidate_k=0)


def test_load_settings_reads_rerank_env_and_defaults(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    for key in (
        "RERANK_BASE_URL",
        "RERANK_API_KEY",
        "RERANK_MODEL",
        "RERANK_CANDIDATE_K",
        "RERANK_TIMEOUT",
        "RERANK_MAX_RETRIES",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://embed.env/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "embed-env-key")

    settings = load_settings(root=tmp_path)
    assert settings.rerank_base_url == "https://embed.env/v1"
    assert settings.rerank_api_key == "embed-env-key"
    assert settings.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert settings.rerank_candidate_k == 30

    monkeypatch.setenv("RERANK_BASE_URL", "https://rerank.env/v1")
    monkeypatch.setenv("RERANK_API_KEY", "rerank-env-key")
    monkeypatch.setenv("RERANK_MODEL", "Qwen/Qwen3-Reranker-0.6B")
    monkeypatch.setenv("RERANK_CANDIDATE_K", "12")
    monkeypatch.setenv("RERANK_TIMEOUT", "2.5")
    monkeypatch.setenv("RERANK_MAX_RETRIES", "3")
    settings = load_settings(root=tmp_path)
    assert settings.rerank_base_url == "https://rerank.env/v1"
    assert settings.rerank_api_key == "rerank-env-key"
    assert settings.rerank_model == "Qwen/Qwen3-Reranker-0.6B"
    assert settings.rerank_candidate_k == 12
    client = CrossEncoderReranker(settings)
    assert client.timeout == 2.5
    assert client.max_retries == 3


def test_missing_rerank_key_raises() -> None:
    settings = Settings(embedding_api_key="", rerank_api_key="")
    with pytest.raises(ValueError, match="RERANK_API_KEY"):
        CrossEncoderReranker(settings)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_rejects_invalid_timeout(value):
    with pytest.raises(ValueError, match="timeout"):
        make_settings(rerank_timeout=value)
    with pytest.raises(ValueError, match="timeout"):
        CrossEncoderReranker(make_settings(), timeout=value)


def test_rejects_empty_attempt_budget():
    with pytest.raises(ValueError, match="max_retries"):
        make_settings(rerank_max_retries=0)
    with pytest.raises(ValueError, match="max_retries"):
        CrossEncoderReranker(make_settings(), max_retries=0)


def test_rerank_sorts_by_new_score_and_returns_top_k() -> None:
    reranker = StubReranker([(2, 0.6), (0, 0.9)])
    result = reranker.rerank("茅台的营业收入是多少？", candidates("a", "b", "c"), top_k=2)

    assert result == [("a", 0.9), ("c", 0.6)]
    # 仍然把所有候选的 index_text 都送去打分，只是要求 API 返回前 top_n 条
    assert reranker.calls == [
        (
            "茅台的营业收入是多少？",
            ["index_text-a", "index_text-b", "index_text-c"],
            2,
        )
    ]


def test_rerank_without_top_k_returns_all_sorted() -> None:
    reranker = StubReranker([(2, 0.1), (0, 0.8), (1, 0.4)])
    result = reranker.rerank("问题", candidates("a", "b", "c"))
    assert result == [("a", 0.8), ("b", 0.4), ("c", 0.1)]
    assert reranker.calls[0][2] == 3


def test_rerank_ties_keep_original_candidate_order() -> None:
    reranker = StubReranker([(1, 0.5), (0, 0.5)])
    result = reranker.rerank("问题", candidates("z", "a"), top_k=2)
    assert [cid for cid, _ in result] == ["z", "a"]


def test_rerank_top_k_larger_than_candidates_is_clamped() -> None:
    reranker = StubReranker([(1, 0.4), (0, 0.9)])
    result = reranker.rerank("问题", candidates("a", "b"), top_k=99)
    assert [cid for cid, _ in result] == ["a", "b"]
    assert reranker.calls[0][2] == 2


def test_rerank_empty_candidates_and_zero_top_k_do_not_call_api() -> None:
    reranker = StubReranker([])
    assert reranker.rerank("问题", []) == []
    assert reranker.rerank("问题", candidates("a"), top_k=0) == []
    assert reranker.calls == []


def test_rerank_rejects_invalid_arguments_before_api_call() -> None:
    reranker = StubReranker([])
    with pytest.raises(ValueError, match="top_k"):
        reranker.rerank("问题", candidates("a"), top_k=-1)
    with pytest.raises(ValueError, match="query"):
        reranker.rerank("   ", candidates("a"))
    with pytest.raises(ValueError, match="重复"):
        reranker.rerank("问题", candidates("a", "a"))
    with pytest.raises(ValueError, match="不能为空"):
        reranker.rerank("问题", [RerankCandidate("", "正文")])
    assert reranker.calls == []


def test_reranker_satisfies_protocol() -> None:
    assert isinstance(StubReranker([]), Reranker)


def test_post_builds_request_and_maps_response(monkeypatch) -> None:  # noqa: ANN001
    captured = {}

    def fake_urlopen(request, timeout):  # noqa: ANN001
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse({
            "results": [
                {"index": 1, "relevance_score": 0.8},
                {"index": 0, "relevance_score": 0.2},
            ]
        })

    monkeypatch.setattr("rag.reranker.cross_encoder.urllib.request.urlopen", fake_urlopen)
    reranker = CrossEncoderReranker(make_settings(), timeout=12.5)
    result = reranker.rerank("问题", candidates("a", "b"))

    assert result == [("b", 0.8), ("a", 0.2)]
    request = captured["request"]
    assert captured["timeout"] == 12.5
    assert request.full_url == "https://embed.example/v1/rerank"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer embed-key"
    body = json.loads(request.data.decode("utf-8"))
    assert body == {
        "model": "BAAI/bge-reranker-v2-m3",
        "query": "问题",
        "documents": ["index_text-a", "index_text-b"],
        "top_n": 2,
        "return_documents": False,
    }


def test_post_includes_instruction_only_when_configured(monkeypatch) -> None:  # noqa: ANN001
    bodies: list[dict] = []

    def fake_urlopen(request, timeout):  # noqa: ANN001
        bodies.append(json.loads(request.data.decode("utf-8")))
        return FakeResponse({"results": [{"index": 0, "relevance_score": 0.9}]})

    monkeypatch.setattr("rag.reranker.cross_encoder.urllib.request.urlopen", fake_urlopen)
    reranker = CrossEncoderReranker(make_settings(), instruction="Rank financial evidence.")
    reranker.rerank("问题", candidates("a"))
    assert bodies[0]["instruction"] == "Rank financial evidence."


def test_post_retries_transient_error(monkeypatch) -> None:  # noqa: ANN001
    attempts = 0

    def flaky_urlopen(request, timeout):  # noqa: ANN001
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.URLError("temporary")
        return FakeResponse({"results": [{"index": 0, "relevance_score": 0.9}]})

    monkeypatch.setattr("rag.reranker.cross_encoder.urllib.request.urlopen", flaky_urlopen)
    monkeypatch.setattr("rag.reranker.cross_encoder.time.sleep", lambda _seconds: None)
    reranker = CrossEncoderReranker(make_settings(), max_retries=2)
    assert reranker.rerank("问题", candidates("a")) == [("a", 0.9)]
    assert attempts == 2


def test_post_does_not_retry_bad_request(monkeypatch) -> None:  # noqa: ANN001
    attempts = 0

    def bad_request(request, timeout):  # noqa: ANN001
        nonlocal attempts
        attempts += 1
        raise urllib.error.HTTPError(
            request.full_url, 400, "Bad Request", {}, io.BytesIO(b"bad input")
        )

    monkeypatch.setattr("rag.reranker.cross_encoder.urllib.request.urlopen", bad_request)
    reranker = CrossEncoderReranker(make_settings(), max_retries=3)
    with pytest.raises(RuntimeError, match="HTTP 400"):
        reranker.rerank("问题", candidates("a"))
    assert attempts == 1


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "缺少 results"),
        ({"results": [{"index": 0, "relevance_score": 0.5}]}, "条数不符"),
        (
            {"results": [
                {"index": 0, "relevance_score": 0.5},
                {"index": 0, "relevance_score": 0.4},
            ]},
            "重复",
        ),
        (
            {"results": [
                {"index": 0, "relevance_score": 0.5},
                {"index": 2, "relevance_score": 0.4},
            ]},
            "越界",
        ),
        (
            {"results": [
                {"index": 0, "relevance_score": 0.5},
                {"index": 1, "relevance_score": None},
            ]},
            "分数无效",
        ),
    ],
)
def test_post_rejects_malformed_results(monkeypatch, payload, message) -> None:  # noqa: ANN001
    monkeypatch.setattr(
        "rag.reranker.cross_encoder.urllib.request.urlopen",
        lambda request, timeout: FakeResponse(payload),
    )
    reranker = CrossEncoderReranker(make_settings(), max_retries=1)
    with pytest.raises(RuntimeError, match=message):
        reranker.rerank("问题", candidates("a", "b"))


@pytest.mark.parametrize("status", [429, 500, 503, 504, None])
def test_transient_failure_exhausts_two_attempts(monkeypatch, status):
    calls = []
    sleeps = []

    def unavailable(request, timeout):
        calls.append(timeout)
        if status is None:
            raise TimeoutError()
        raise urllib.error.HTTPError(request.full_url, status, "Busy", {}, io.BytesIO())

    monkeypatch.setattr("rag.reranker.cross_encoder.urllib.request.urlopen", unavailable)
    monkeypatch.setattr("rag.reranker.cross_encoder.time.sleep", sleeps.append)
    with pytest.raises(RuntimeError, match="重排请求失败"):
        CrossEncoderReranker(make_settings()).rerank("问题", candidates("a"))
    assert calls == [10, 10]
    assert sleeps == [1]


@pytest.mark.parametrize("score", [True, float("nan"), float("inf"), "abc"])
def test_invalid_scores_do_not_retry(monkeypatch, score):
    calls = []

    def malformed(request, timeout):
        calls.append(request)
        return FakeResponse({"results": [{"index": 0, "relevance_score": score}]})

    monkeypatch.setattr("rag.reranker.cross_encoder.urllib.request.urlopen", malformed)
    with pytest.raises(RuntimeError, match="分数无效"):
        CrossEncoderReranker(make_settings()).rerank("问题", candidates("a"))
    assert len(calls) == 1


def test_non_json_is_a_service_failure(monkeypatch):
    monkeypatch.setattr(
        "rag.reranker.cross_encoder.urllib.request.urlopen",
        lambda request, timeout: io.BytesIO(b"<html>busy</html>"),
    )
    with pytest.raises(RuntimeError, match="JSON"):
        CrossEncoderReranker(make_settings()).rerank("问题", candidates("a"))
