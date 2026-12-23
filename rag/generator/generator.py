"""由调用方指定生成方法。本模块不做问题路由、计算或语义校验。"""

from __future__ import annotations

from http.client import HTTPException

from rag.compressor import CompressedContext
from rag.generator.base import (
    ChatBackend,
    GeneratedAnswer,
    GenerationError,
    InvalidResponse,
    Status,
)
from rag.generator.citation import bind_citations, evidence_index
from rag.generator.parser import parse_response
from rag.generator.prompt_builder import Task, build_messages


class EvidenceGenerator:
    def __init__(
        self,
        client: ChatBackend,
        *,
        temperature: float = 0.1,
        max_tokens: int = 3072,
        empty_retry_max_tokens: int | None = None,
    ) -> None:
        if not 0 <= temperature <= 2 or type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("temperature 须在 0 到 2 之间，max_tokens 须为正整数")
        if empty_retry_max_tokens is None:
            empty_retry_max_tokens = max(max_tokens, 4096)
        if type(empty_retry_max_tokens) is not int or empty_retry_max_tokens < 1:
            raise ValueError("empty_retry_max_tokens 须为正整数或 None")
        if empty_retry_max_tokens < max_tokens:
            raise ValueError("empty_retry_max_tokens 不能小于 max_tokens")
        self.client = client
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.empty_retry_max_tokens = empty_retry_max_tokens

    def generate_fact(self, query: str, context: CompressedContext) -> GeneratedAnswer:
        return self._generate("fact", query, context)

    def generate_analysis(self, query: str, context: CompressedContext) -> GeneratedAnswer:
        return self._generate("analysis", query, context)

    def extract_operands(self, query: str, context: CompressedContext) -> GeneratedAnswer:
        return self._generate("operands", query, context)

    @staticmethod
    def _is_blank(raw: object) -> bool:
        return isinstance(raw, str) and not raw.strip()

    def _call(self, messages: list[dict[str, str]], *, max_tokens: int) -> str:
        try:
            return self.client.chat(
                messages, temperature=self.temperature, max_tokens=max_tokens
            )
        except (RuntimeError, OSError, HTTPException, ValueError, AttributeError,
                TypeError, LookupError) as exc:
            # 传输重试由 ChatClient 完成，生成层不再触发额外模型调用。
            raise GenerationError("对话模型调用失败") from exc

    @staticmethod
    def _parse(
        raw: str, *, operands: bool, evidence: dict
    ) -> GeneratedAnswer:
        parsed = parse_response(raw, operands=operands)
        return bind_citations(parsed, evidence)

    def _generate(
        self, task: Task, query: str, context: CompressedContext
    ) -> GeneratedAnswer:
        if not query.strip():
            raise ValueError("query 不能为空")
        evidence = evidence_index(context)
        if not evidence:
            reason = ("上下文预算不足，未保留可用证据。" if context.budget_exhausted
                      else "提供的材料中没有可用于回答问题的证据。")
            return GeneratedAnswer(Status.INSUFFICIENT, limitations=(reason,))

        operands = task == "operands"
        messages = build_messages(
            task, query, evidence, budget_exhausted=context.budget_exhausted
        )
        raw = self._call(messages, max_tokens=self.max_tokens)

        if self._is_blank(raw):
            # 空回复不是 JSON 结构错：原 messages 重试一次，仅提高输出预算，不加纠错提示。
            raw = self._call(messages, max_tokens=self.empty_retry_max_tokens)
            if self._is_blank(raw):
                raise GenerationError("连续两次返回空回复，未生成有效结构化结果") from (
                    InvalidResponse("模型返回了空回复")
                )
            try:
                return self._parse(raw, operands=operands, evidence=evidence)
            except InvalidResponse as exc:
                # 最多两次逻辑调用：空回复恢复后仍非法，不再进入格式修复的第三次调用。
                raise GenerationError(f"空回复重试后仍未通过校验。{exc}") from exc

        try:
            return self._parse(raw, operands=operands, evidence=evidence)
        except InvalidResponse as exc:
            correction = str(exc)

        # 非空但格式/引用非法：沿用原有一次 correction 修复，并与其他重试统一使用重试预算。
        messages = build_messages(
            task, query, evidence, budget_exhausted=context.budget_exhausted,
            correction=correction,
        )
        raw = self._call(messages, max_tokens=self.empty_retry_max_tokens)
        if self._is_blank(raw):
            raise GenerationError("格式修复后返回空回复，未生成有效结构化结果") from (
                InvalidResponse("模型返回了空回复")
            )
        try:
            return self._parse(raw, operands=operands, evidence=evidence)
        except InvalidResponse as exc:
            raise GenerationError(f"修复一次后仍未通过校验。{exc}") from exc
