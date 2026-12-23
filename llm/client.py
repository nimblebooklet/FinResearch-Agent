"""对话模型客户端（OpenAI 兼容）。

和 rag/embedding/api.py 同一套路：标准库 urllib + 退避重试 + 校验返回。
出题和校验用不同模型，防止「自己出题自己判」。
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence

__all__ = ["ChatClient", "Message"]

log = logging.getLogger(__name__)

Message = dict[str, str]


class ChatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 120.0,
        max_retries: int = 4,
    ) -> None:
        if not api_key:
            raise ValueError("缺少 API key")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.3,
        max_tokens: int = 800,
    ) -> str:
        return self.generate_text(messages, temperature=temperature, max_tokens=max_tokens)

    def generate_text(
        self, messages: Sequence[Message], *, temperature: float, max_tokens: int,
        direct: bool = False, stats: dict | None = None,
    ) -> str:
        """每次调用独立记录用量，不保存推理内容和原文。"""
        options = {}
        if (direct and urllib.parse.urlsplit(self.base_url).hostname == "api.deepseek.com"
                and self.model == "deepseek-flash"):
            options["thinking"] = {"type": "disabled"}
        if stats is not None:
            stats.update(max_tokens=max_tokens, thinking_disabled=bool(options))
        message, _ = self._request(messages, temperature, max_tokens, stats=stats, **options)
        content = message.get("content", "")
        if content is None and stats is not None and stats.get("finish_reason") == "length":
            return ""
        if not isinstance(content, str):
            raise ValueError("对话内容必须为文本")
        return content.strip()

    def chat_tools(self, messages: Sequence[dict], tools: list[dict]) -> dict:
        """保留原生工具调用 ID 和多轮协议要求的辅助字段。"""
        return self._request(messages, 0, 1024, tools=tools, tool_choice="auto")[0]

    def research_tools(self, messages: Sequence[dict], tools: list[dict]):
        """额外返回实际用量，供研究任务的全局预算使用。"""
        return self._request(messages, 0, 1024, tools=tools, tool_choice="auto")

    def classify(self, messages, *, temperature, max_tokens):
        message, usage = self._request(messages, temperature, max_tokens,
                                       response_format={"type": "json_object"})
        return message.get("content"), usage

    def _request(self, messages: Sequence[dict], temperature: float,
                 max_tokens: int, *, stats: dict | None = None, **options) -> tuple[dict, dict]:
        payload = json.dumps({
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            **options,
        }).encode("utf-8")

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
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
                choices = data.get("choices") if isinstance(data, dict) else None
                if not choices:
                    raise RuntimeError(f"返回没有 choices: {str(data)[:200]}")
                if not isinstance(choices, list) or not isinstance(choices[0], dict):
                    raise ValueError("对话响应格式错误")
                message = choices[0].get("message")
                if not isinstance(message, dict):
                    raise RuntimeError("对话响应缺少消息")
                if stats is not None:
                    usage = data.get("usage")
                    usage = usage if isinstance(usage, dict) else {}
                    details = usage.get("completion_tokens_details")
                    details = details if isinstance(details, dict) else {}
                    content = message.get("content")
                    stats.update(
                        finish_reason=choices[0].get("finish_reason"),
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                        reasoning_tokens=details.get("reasoning_tokens"),
                        content_chars=len(content.strip()) if isinstance(content, str) else 0,
                    )
                return message, data.get("usage") or {}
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

        raise RuntimeError(f"对话请求失败：{last_error}")
