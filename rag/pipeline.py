"""单轮在线问答。复用已建索引，工作进程只需装配一次。"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPException
from time import perf_counter

from config.settings import Settings
from llm.client import ChatClient
from rag.calculator import CannotCalculate, calculate, scoped_growth
from rag.compressor import CompressedContext, Compressor, ExtractiveCompressor
from rag.generator import ChatBackend, EvidenceGenerator, GeneratedAnswer, Status
from rag.reranker import CrossEncoderReranker, RerankedRetriever
from rag.result import RAGResult, RAGTrace
from rag.retriever import HybridRetriever
from rag.router import Task, multi_document, route


class PipelineError(RuntimeError):
    """基础设施错误与证据不足分开处理。"""

    def __init__(self, stage: str, trace: RAGTrace):
        super().__init__(f"{stage}阶段失败，请检查索引、接口配置或网络。")
        self.stage = stage
        self.trace = trace


@contextmanager
def _stage(trace: RAGTrace, name: str) -> Iterator[None]:
    start = perf_counter()
    try:
        yield
    except (RuntimeError, OSError, HTTPException, ValueError) as exc:
        raise PipelineError(name, trace) from exc
    finally:
        trace.latency_ms[name] = round(1000 * (perf_counter() - start), 2)


class _CountedChat:
    """请求内单独计数，不共享计数器，也不改变重试策略。"""

    def __init__(self, client: ChatBackend, trace: RAGTrace, *, report: bool = False):
        self.client = client
        self.trace = trace
        self.report = report
        self.truncated = False

    def chat(self, messages, *, temperature: float, max_tokens: int) -> str:
        self.trace.chat_calls += 1
        if isinstance(self.client, ChatClient):
            info = {"attempt": self.trace.chat_calls}
            self.trace.generation_attempts.append(info)
            try:
                text = self.client.generate_text(
                    messages, temperature=temperature, max_tokens=max_tokens,
                    direct=self.report or self.truncated, stats=info,
                )
            except (RuntimeError, OSError, HTTPException, ValueError):
                info["outcome"] = "request_error"
                raise
            self.truncated = info.get("finish_reason") == "length"
            info["outcome"] = "empty" if not text else "truncated" if self.truncated else "text"
            return text
        return self.client.chat(messages, temperature=temperature, max_tokens=max_tokens)


class RAGPipeline:
    def __init__(
        self, searcher: RerankedRetriever, compressor: Compressor, client: ChatBackend,
        *, k: int = 5,
    ):
        if k < 1:
            raise ValueError("k 必须为正整数")
        self.searcher = searcher
        self.compressor = compressor
        self.client = client
        self.k = k

    @classmethod
    def from_settings(cls, settings: Settings, *, k: int = 5) -> "RAGPipeline":
        retriever = HybridRetriever(settings)
        return cls(
            RerankedRetriever(retriever, CrossEncoderReranker(settings)),
            ExtractiveCompressor(retriever.chunks),
            ChatClient(settings.llm_base_url, settings.api_key, settings.llm_model),
            k=k,
        )

    def ask(
        self, query: str, *, doc_id: str | None = None, task: str = "auto"
    ) -> RAGResult:
        result, _ = self.run(query, doc_id=doc_id, task=task)
        return result

    def run(
        self, query: str, *, doc_id: str | None = None, task: str = "auto"
    ) -> tuple[RAGResult, CompressedContext]:
        """与 ask 走同一路径，额外返回实际生成上下文，供离线审计。"""
        context, trace = self.retrieve(query, doc_id=doc_id, task=task)
        return self.answer_context(context, trace), context

    def retrieve(
        self, query: str, *, doc_id: str | None = None, task: str = "auto",
        hint: str = "",
    ) -> tuple[CompressedContext, RAGTrace]:
        """补充关键词仅改变召回与排序，原问题决定文档范围、压缩和生成。"""
        query = query.strip()
        search_query = f"{query} {hint}" if hint else query
        if not query:
            raise ValueError("问题不能为空")
        retriever = self.searcher.retriever
        if doc_id is not None and doc_id not in retriever.doc_titles:
            raise ValueError("指定文档不存在，请先查看 docs")
        kind = route(query, task)
        trace = RAGTrace(doc_id=doc_id, task=kind)
        with _stage(trace, "retrieve"):
            if doc_id is None and not multi_document(query):
                trace.doc_id, _ = retriever.route(query)
            candidates = retriever.search(
                search_query, k=max(self.k, self.searcher.candidate_k), doc_id=trace.doc_id
            )
            if trace.doc_id is not None:
                candidates = [h for h in candidates if h.chunk.doc_id == trace.doc_id]
            trace.candidate_ids = [h.chunk.chunk_id for h in candidates]
        with _stage(trace, "rerank"):
            hits = self.searcher.rerank_hits(search_query, candidates)[:self.k]
            trace.rerank_fallback = bool(hits and hits[0].source != "rerank")
            trace.ranked_ids = [h.chunk.chunk_id for h in hits]
        with _stage(trace, "compress"):
            context = self.compressor.compress(query, hits)
            trace.evidence_ids = {e.evidence_id: e.chunk_id for e in context.evidences}
            trace.span_chunk_ids = sorted({s.chunk_id for e in context.evidences for s in e.spans})
            trace.original_tokens = context.original_tokens
            trace.compressed_tokens = context.compressed_tokens
            trace.budget_exhausted = context.budget_exhausted
        return context, trace

    def answer_context(self, context: CompressedContext, trace: RAGTrace) -> RAGResult:
        query, kind = context.query, Task(trace.task)
        with _stage(trace, "generate"):
            settings = self.searcher.retriever.settings
            # 报告请求在 P2 仅生成短摘要。其他问题首次仍保持模型默认设置。
            report = kind == Task.ANALYSIS and bool(re.search(
                r"(?:生成|出具|撰写|写|制作|整理成|输出|给我).{0,60}(?:报告|研报)"
                r"|(?:分析报告|研究报告|研报)[。？！!?]?$", query
            ))
            generator = EvidenceGenerator(
                _CountedChat(self.client, trace, report=report),
                max_tokens=settings.generator_max_tokens,
                empty_retry_max_tokens=settings.generator_empty_retry_max_tokens,
            )
            method = {
                Task.FACT: generator.generate_fact,
                Task.ANALYSIS: generator.generate_analysis,
                Task.CALCULATION: generator.extract_operands,
            }[kind]
            generated: GeneratedAnswer = method(query, context)
        calculation = None
        alternatives = ()
        reason = ""
        if kind == Task.CALCULATION:
            with _stage(trace, "calculate"):
                if generated.status == Status.ANSWERED:
                    try:
                        calculation = calculate(query, generated)
                    except CannotCalculate as exc:
                        reason = str(exc)
                elif generated.status == Status.AMBIGUOUS:
                    alternatives = scoped_growth(query, generated)
        return RAGResult(query, kind, generated, trace, calculation, reason, alternatives)
