"""远程精排客户端：调用重排 API，对 query 与候选文档逐对打分。

默认适配硅基流动的 ``POST {base_url}/rerank``：
  - 默认模型 BAAI/bge-reranker-v2-m3，与项目现有 bge-m3 嵌入配套；
  - 配置 RERANK_MODEL 也可切 Qwen3-Reranker；它额外支持 instruction；
  - 只对 RRF 后的少量候选打分，不碰全量向量索引。

接口只约定了重排这一件事：发送候选原文、校验返回下标、映射回原 id，
再按分数降序（同分保持原候选顺序）。这里不混入 RRF 分数，也不设阈值。
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from http.client import HTTPException
from typing import Any

from config.settings import Settings
from rag.reranker.base import RerankCandidate

__all__ = ["CrossEncoderReranker"]

_RETRYABLE_STATUS = (429, 500, 502, 503, 504)


class CrossEncoderReranker:
    """调用兼容 ``/rerank`` 接口的 cross-encoder 精排器。"""

    def __init__(
        self,
        settings: Settings,
        *,
        instruction: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        if not settings.rerank_api_key.strip():
            raise ValueError(
                "缺少 RERANK_API_KEY（也可回退到 EMBEDDING_API_KEY），请在 .env 里填写"
            )
        self.base_url = settings.rerank_base_url.rstrip("/")
        self.model = settings.rerank_model
        self.api_key = settings.rerank_api_key
        self.instruction = instruction.strip() if instruction and instruction.strip() else None
        self.timeout = settings.rerank_timeout if timeout is None else timeout
        self.max_retries = settings.rerank_max_retries if max_retries is None else max_retries
        if not math.isfinite(self.timeout) or self.timeout <= 0 or self.max_retries < 1:
            raise ValueError("timeout 必须是有限正数，max_retries 至少为 1（含首次请求）")

    @property
    def name(self) -> str:
        return self.model

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_k: int | None = None,
    ) -> list[tuple[str, float]]:
        """重排候选并返回前 top_k 个 ``(id, score)``。

        top_k=None 时返回全部候选的重排结果。候选为空或 top_k=0 时不发请求。
        """
        if not candidates:
            return []
        if not query.strip():
            raise ValueError("重排 query 不能为空")
        if top_k is not None and top_k < 0:
            raise ValueError(f"top_k 不能为负数，当前 {top_k}")
        if top_k == 0:
            return []

        ids = [candidate.id for candidate in candidates]
        if any(not candidate_id for candidate_id in ids):
            raise ValueError("候选 id 不能为空")
        if len(set(ids)) != len(ids):
            raise ValueError("候选 id 不能重复")

        limit = len(candidates) if top_k is None else min(top_k, len(candidates))
        documents = [candidate.text for candidate in candidates]
        raw_results = self._post(query, documents, limit)

        # API 文档说 results 已按分数排序，但本地仍自己排序，不依赖服务端顺序。
        scored = [
            (candidates[index].id, score, index)
            for index, score in raw_results
        ]
        scored.sort(key=lambda item: (-item[1], item[2]))
        return [(candidate_id, score) for candidate_id, score, _index in scored[:limit]]

    def _post(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int,
    ) -> list[tuple[int, float]]:
        """发一次重排请求并返回经过校验的 (原始下标, 分数)。"""
        payload: dict[str, Any] = {
            "model": self.model,
            "query": query,
            "documents": list(documents),
            "top_n": top_n,
            "return_documents": False,
        }
        if self.instruction:
            # instruction 只给支持它的模型（例如 Qwen3-Reranker）传。
            payload["instruction"] = self.instruction

        request = urllib.request.Request(
            f"{self.base_url}/rerank",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = response.read()
                break
            except urllib.error.HTTPError as exc:
                exc.close()
                if exc.code not in _RETRYABLE_STATUS or attempt + 1 == self.max_retries:
                    raise RuntimeError(f"重排请求失败：HTTP {exc.code}") from exc
            except (OSError, HTTPException) as exc:
                if attempt + 1 == self.max_retries:
                    raise RuntimeError(f"重排请求失败：{type(exc).__name__}") from exc
            time.sleep(2**attempt)

        # 结构错误直接交给上层决定是否降级，避免对同一批候选重复计费。
        try:
            data = json.loads(body.decode("utf-8"))
        except ValueError as exc:
            raise RuntimeError("重排返回无效 JSON") from exc
        return self._parse_results(data, len(documents), top_n)

    @staticmethod
    def _parse_results(data: Any, candidate_count: int, top_n: int) -> list[tuple[int, float]]:
        """校验 API 返回：条数、index 是否合法且不重复、分数是否为有限数。"""
        if not isinstance(data, dict):
            raise RuntimeError("重排返回不是 JSON 对象")
        items = data.get("results")
        if not isinstance(items, list):
            raise RuntimeError("重排返回缺少 results 列表")
        if len(items) != top_n:
            raise RuntimeError(f"重排返回条数不符：期望 {top_n}，实际 {len(items)}")

        parsed: list[tuple[int, float]] = []
        seen: set[int] = set()
        for item in items:
            if not isinstance(item, dict):
                raise RuntimeError("重排结果项不是对象")
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise RuntimeError(f"重排返回的 index 无效：{index!r}")
            if not 0 <= index < candidate_count:
                raise RuntimeError(f"重排返回的 index 越界：{index}")
            if index in seen:
                raise RuntimeError(f"重排返回的 index 重复：{index}")
            raw_score = item.get("relevance_score")
            if isinstance(raw_score, bool):
                raise RuntimeError("重排返回的分数无效：布尔值")
            try:
                score = float(raw_score)
            except (TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError("重排返回的分数无效") from exc
            if not math.isfinite(score):
                raise RuntimeError(f"重排返回的分数无效：{score!r}")
            seen.add(index)
            parsed.append((index, score))
        return parsed
