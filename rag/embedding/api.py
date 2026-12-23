"""OpenAI 兼容的嵌入 API 客户端。

用标准库 urllib 发请求，不引入 requests/httpx——部署环境越干净越好。
只依赖一个约定：`POST {base_url}/embeddings`，body 是 `{"model", "input": [...]}`，
返回 `{"data": [{"embedding": [...]}, ...]}`。硅基流动、阿里百炼、OpenAI、
OpenRouter 全都认这个形状，换服务商只改环境变量。

三个必须处理的实际问题：
  1. 分批：单次请求有行数上限（各家不同，默认 16 保守）
  2. 限流：429/5xx 要退避重试，不能直接崩
  3. 校验：返回条数必须和输入条数一致，否则后面全错位
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from typing import Callable, Sequence

from config.settings import Settings
from rag.embedding.base import Embedder

log = logging.getLogger(__name__)

__all__ = ["ApiEmbedder"]

ProgressFn = Callable[[int, int], None]


class ApiEmbedder(Embedder):
    """OpenAI 兼容接口的嵌入器。"""

    def __init__(self, settings: Settings, *, timeout: float = 90.0, max_retries: int = 4) -> None:
        if not settings.embedding_api_key:
            raise ValueError("缺少 EMBEDDING_API_KEY，请在 .env 里填写")
        self.base_url = settings.embedding_base_url.rstrip("/")
        self.model = settings.embedding_model
        self.api_key = settings.embedding_api_key
        self.dim = settings.embedding_dim
        self.batch_size = max(1, settings.embedding_batch_size)
        self.timeout = timeout
        self.max_retries = max_retries

    @property
    def name(self) -> str:
        return self.model

    def encode(self, texts: Sequence[str], progress: ProgressFn | None = None) -> list[list[float]]:
        """分批编码。progress(done, total) 每批回调一次。"""
        vectors: list[list[float]] = []
        total = len(texts)
        for start in range(0, total, self.batch_size):
            batch = list(texts[start:start + self.batch_size])
            if not batch:
                continue
            vectors.extend(self._post(batch))
            if progress:
                progress(min(start + len(batch), total), total)
        return vectors

    def encode_one(self, text: str) -> list[float]:
        return self._post([text])[0]

    def _post(self, batch: Sequence[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model, "input": list(batch)}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                items = data.get("data") or []
                if len(items) != len(batch):
                    raise RuntimeError(f"返回条数不符：期望 {len(batch)}，实际 {len(items)}")
                return [item["embedding"] for item in items]
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:200]
                last_error = RuntimeError(f"HTTP {exc.code}: {body}")
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise last_error from exc
            except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
                last_error = exc
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise

        raise RuntimeError(f"嵌入请求失败：{last_error}")
