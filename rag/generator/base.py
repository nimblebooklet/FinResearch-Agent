"""生成结果、输入输出协议与错误类型。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from rag.compressor import CompressedContext, CompressedEvidence


class Status(StrEnum):
    ANSWERED = "answered"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"
    AMBIGUOUS = "ambiguous"
    CONFLICT = "conflict"


class GenerationError(RuntimeError):
    """模型接口调用失败或修复后仍未得到合法结果。"""


class InvalidResponse(ValueError):
    """可由模型修正的结构或引用错误，消息可安全放入修复提示。"""


class ChatBackend(Protocol):
    """兼容 llm.client.ChatClient，也支持离线注入测试客户端。"""

    def chat(
        self, messages: Sequence[dict[str, str]], *, temperature: float, max_tokens: int
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class Claim:
    text: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Operand:
    company: str
    metric: str
    period: str
    value: str
    unit: str
    scope: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    status: Status
    claims: tuple[Claim, ...] = ()
    operands: tuple[Operand, ...] = ()
    limitations: tuple[str, ...] = ()
    # 直接绑定上游对象，保留跨块表头、说明行及每段原始偏移。
    citations: tuple[CompressedEvidence, ...] = ()

    @property
    def answer(self) -> str:
        """每条陈述单独附引文。引用和页码由程序管理。"""
        lines = []
        for entry in (*self.claims, *self.operands):
            if isinstance(entry, Claim):
                text = entry.text
            else:
                fields = (entry.company, entry.scope, entry.period, entry.metric,
                          entry.value, entry.unit)
                text = " ".join(field for field in fields if field)
            refs = "".join(f"[{eid}]" for eid in entry.evidence_ids)
            lines.append(f"{text} {refs}")
        return "\n".join([*lines, *self.limitations])


class Generator(Protocol):
    def generate_fact(self, query: str, context: CompressedContext) -> GeneratedAnswer: ...

    def generate_analysis(self, query: str, context: CompressedContext) -> GeneratedAnswer: ...

    def extract_operands(self, query: str, context: CompressedContext) -> GeneratedAnswer: ...
