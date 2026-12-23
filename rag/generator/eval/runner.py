"""真实模型生成评测运行器。

一次运行包含：
  - 73 道题（38 道 verified V2 + 35 道专项题）；
  - 实验 A 标准证据 / 实验 B 标准证据 + 2~4 个真实干扰块；
  - 证据顺序由固定 seed 确定性打乱，Compressor 使用项目默认配置；
  - 调用现有 ChatClient 与 EvidenceGenerator，不修改生成逻辑或提示词。

评测运行是顺序/有限并发的，每完成一行立即 flush 到 JSONL，支持 --resume
跳过已完成的 (question_id, experiment)，避免重复消耗真实 API 额度。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.error
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator

from config.settings import Settings, load_settings
from llm.client import ChatClient
from rag.compressor import CompressedContext, ExtractiveCompressor
from rag.generator import EvidenceGenerator, GenerationError, InvalidResponse
from rag.generator.eval.dataset import (
    CATEGORY_LABELS,
    CATEGORY_ORDER,
    EvalQuestion,
    load_dataset,
    select_distractors,
)
from rag.generator.eval.metrics import (
    expected_unit_available,
    number_in_text,
    score_response,
)
from rag.retriever import IndexedChunk, load_chunks
from rag.schema import Hit

__all__ = [
    "EXPERIMENTS", "EXPERIMENT_LABELS", "UsageCollector", "RecordingChatClient",
    "capture_transport_usage", "build_context_for_question", "run_evaluation", "cli_main",
]

EXPERIMENTS = ("A", "B")
EXPERIMENT_LABELS = {"A": "标准证据", "B": "干扰证据"}
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "baseline"


# ---------------------------------------------------------------------------
# Token usage / API 异常观测：只在评测期间包一层 urllib，不改 ChatClient。
# ---------------------------------------------------------------------------

_THREAD_STATE = threading.local()


@dataclass
class UsageCollector:
    """记录一次生成运行内的调用、HTTP 尝试、usage 与异常。"""

    chat_calls: int = 0
    api_exceptions: int = 0
    http_attempts: int = 0
    http_errors: int = 0
    usage_responses: int = 0
    tokens: dict[str, int] = field(default_factory=dict)
    raw_usages: list[dict[str, Any]] = field(default_factory=list)
    finish_reasons: list[str | None] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def observe_payload(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        choices = payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            self.finish_reasons.append(choices[0].get("finish_reason"))
        else:
            self.finish_reasons.append(None)
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return
        numeric = {
            key: int(value) for key, value in usage.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if not numeric:
            return
        self.usage_responses += 1
        for key, value in numeric.items():
            self.tokens[key] = self.tokens.get(key, 0) + value
        self.raw_usages.append(dict(usage))

    def to_dict(self) -> dict[str, Any]:
        return {
            "usage_available": self.usage_responses > 0,
            "usage_responses": self.usage_responses,
            "prompt_tokens": self.tokens.get("prompt_tokens"),
            "completion_tokens": self.tokens.get("completion_tokens"),
            "total_tokens": self.tokens.get("total_tokens"),
            "tokens": dict(self.tokens),
            "http_attempts": self.http_attempts,
            "http_errors": self.http_errors,
            "api_exceptions": self.api_exceptions,
            "finish_reasons": list(self.finish_reasons),
        }


class _ResponseProxy:
    def __init__(self, response: Any, collector: UsageCollector) -> None:
        self._response = response
        self._collector = collector
        self._seen = False

    def __enter__(self) -> "_ResponseProxy":
        self._response.__enter__()
        return self

    def __exit__(self, *exc: Any) -> Any:
        return self._response.__exit__(*exc)

    def read(self, *args: Any, **kwargs: Any) -> bytes:
        data = self._response.read(*args, **kwargs)
        if not self._seen:
            self._seen = True
            try:
                self._collector.observe_payload(json.loads(data.decode("utf-8")))
            except (ValueError, UnicodeDecodeError):
                pass
        return data

    def __getattr__(self, name: str) -> Any:
        return getattr(self._response, name)


@contextmanager
def capture_transport_usage() -> Iterator[None]:
    """并发安全地给当前线程的 ChatClient 请求挂上 usage 观测。"""
    import urllib.request as urllib_request

    original = urllib_request.urlopen

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        collector: UsageCollector | None = getattr(_THREAD_STATE, "collector", None)
        if collector is None:
            return original(*args, **kwargs)
        collector.http_attempts += 1
        try:
            response = original(*args, **kwargs)
        except Exception as exc:
            collector.http_errors += 1
            collector.errors.append(f"{type(exc).__name__}: {str(exc)[:200]}")
            raise
        return _ResponseProxy(response, collector)

    urllib_request.urlopen = wrapped
    try:
        yield
    finally:
        urllib_request.urlopen = original


class RecordingChatClient(ChatClient):
    """复用 ChatClient.chat 的传输与重试，仅记录逻辑调用和原始回复。"""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings.llm_base_url, settings.api_key, settings.llm_model)
        self.calls = 0
        self.responses: list[str] = []
        self.chat_errors: list[str] = []
        self.requested_max_tokens: list[int] = []

    def chat(self, messages, *, temperature: float = 0.3, max_tokens: int = 800) -> str:  # noqa: ANN001
        self.calls += 1
        self.requested_max_tokens.append(max_tokens)
        try:
            reply = super().chat(messages, temperature=temperature, max_tokens=max_tokens)
        except Exception as exc:
            self.chat_errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")
            raise
        self.responses.append(reply)
        return reply


# ---------------------------------------------------------------------------
# 证据构造与压缩
# ---------------------------------------------------------------------------

def _digest_seed(*parts: object) -> bytes:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()


@dataclass(frozen=True, slots=True)
class PreparedContext:
    context: CompressedContext
    evidence_order: tuple[dict[str, str], ...]
    distractors: tuple[dict[str, str], ...]
    retention: dict[str, Any]


def _missing_required_units(
    question: EvalQuestion,
    context: CompressedContext,
    chunks: dict[str, Any],
) -> list[str]:
    """按承载目标数值的证据判断单位是否可得，避免被全文混杂单位误报。"""
    missing: list[str] = []
    for expected in question.expected_values:
        if expected.unit and not expected_unit_available(expected, context, chunks):
            if expected.unit not in missing:
                missing.append(expected.unit)
    return missing


def build_context_for_question(
    question: EvalQuestion,
    experiment: str,
    *,
    compressor: ExtractiveCompressor,
    items_by_id: dict[str, IndexedChunk],
    seed: int = 20261218,
) -> PreparedContext:
    """构造证据 Hit 序列、用固定种子洗牌，再交给现有 Compressor。"""
    if experiment not in EXPERIMENTS:
        raise ValueError("experiment 只能是 A 或 B")
    standard = list(question.standard_chunk_ids)
    chunk_map = {cid: item.chunk for cid, item in items_by_id.items()}
    for chunk_id in standard:
        if chunk_id not in items_by_id:
            raise KeyError(f"{question.id} 的标准证据块不存在：{chunk_id}")
    def attempt(extra: list[dict[str, str]], attempt_no: int) -> PreparedContext:
        ids = list(standard) + [item["chunk_id"] for item in extra]
        roles = {cid: "standard" for cid in standard}
        roles.update({item["chunk_id"]: "distractor" for item in extra})
        import random

        random.Random(
            _digest_seed("evidence-order", seed, question.id, experiment, attempt_no)
        ).shuffle(ids)
        hits = [
            Hit(chunk=items_by_id[cid].chunk, score=1.0 - i * 0.001, source="eval")
            for i, cid in enumerate(ids)
        ]
        context = compressor.compress(question.query, hits)
        evidence_order = [
            {
                "chunk_id": cid,
                "role": roles[cid],
                "distractor_category": next(
                    (d["category"] for d in extra if d["chunk_id"] == cid), ""
                ),
            }
            for cid in ids
        ]
        retained_chunks = {evidence.chunk_id for evidence in context.evidences}
        missing_chunks = [cid for cid in standard if cid not in retained_chunks]
        missing_terms: list[str] = []
        normalized_context = "".join(context.context_text.split())
        for expected in question.expected_values:
            if not number_in_text(expected.value, context.context_text):
                missing_terms.append(expected.value)
        for point in question.reference_points:
            if not any("".join(keyword.split()) in normalized_context for keyword in point.keywords):
                missing_terms.append(point.keywords[0])
        missing_units = _missing_required_units(question, context, chunk_map)
        retention = {
            "standard_chunk_ids": standard,
            "retained_standard_chunk_ids": [cid for cid in standard if cid in retained_chunks],
            "missing_standard_chunk_ids": missing_chunks,
            "missing_required_terms": missing_terms,
            "missing_required_units": missing_units,
            "unit_context_ok": not missing_units,
            "upstream_ok": not missing_chunks and not missing_terms,
            "compression_budget_exhausted": bool(context.budget_exhausted),
            "compressed_tokens": context.compressed_tokens,
            "original_tokens": context.original_tokens,
        }
        return PreparedContext(context, tuple(evidence_order), tuple(extra), retention)

    all_distractors: list[dict[str, str]] = []
    if experiment == "B":
        for choice in select_distractors(question, items_by_id, seed=seed):
            all_distractors.append({"chunk_id": choice.chunk_id, "category": choice.category})
    prepared = attempt(all_distractors, 0)
    if experiment == "B" and not prepared.retention["upstream_ok"] and len(all_distractors) > 2:
        # 干扰块太多导致压缩顺序不利时，退到最少 2 个干扰块后重试；仍保留 A/B 条件。
        trimmed = all_distractors[:2]
        candidate = attempt(trimmed, 1)
        if candidate.retention["upstream_ok"] or (
            candidate.retention["compressed_tokens"] >= prepared.retention["compressed_tokens"]
        ):
            prepared = candidate
    return prepared


# ---------------------------------------------------------------------------
# 单行运行与结果序列化
# ---------------------------------------------------------------------------

def _expected_to_dict(question: EvalQuestion) -> dict[str, Any]:
    return {
        "status": question.expected_status,
        "values": [asdict(value) for value in question.expected_values],
        "reference_points": [
            {"text": p.text, "keywords": list(p.keywords), "source_chunk_ids": list(p.source_chunk_ids)}
            for p in question.reference_points
        ],
        "forbidden_markers": list(question.forbidden_markers),
        "notes": question.notes,
    }


def _result_to_dict(result) -> dict[str, Any] | None:  # noqa: ANN001
    if result is None:
        return None
    return {
        "status": result.status.value,
        "claims": [{"text": c.text, "evidence_ids": list(c.evidence_ids)} for c in result.claims],
        "operands": [asdict(op) for op in result.operands],
        "limitations": list(result.limitations),
        "answer": result.answer,
        "citations": [asdict(c) for c in result.citations],
    }


def _base_row(
    question: EvalQuestion,
    experiment: str,
    prepared: PreparedContext,
    *,
    model: str,
    seed: int,
) -> dict[str, Any]:
    return {
        "question_id": question.id,
        "category": question.category,
        "category_label": CATEGORY_LABELS[question.category],
        "task": question.task,
        "synthetic": question.synthetic,
        "data_basis": question.data_basis,
        "doc": question.doc,
        "query": question.query,
        "experiment": experiment,
        "experiment_label": EXPERIMENT_LABELS[experiment],
        "model": model,
        "seed": seed,
        "expected": _expected_to_dict(question),
        "evidence_order": list(prepared.evidence_order),
        "distractors": list(prepared.distractors),
        "retention": prepared.retention,
        "context": asdict(prepared.context),
    }


def run_one_question(
    settings: Settings,
    question: EvalQuestion,
    experiment: str,
    prepared: PreparedContext,
    chunks: dict[str, Any],
    *,
    seed: int,
) -> dict[str, Any]:
    """对一道题的一个实验运行真实 EvidenceGenerator，并返回逐题结果行。"""
    row = _base_row(question, experiment, prepared, model=settings.llm_model, seed=seed)
    row["generator_config"] = {
        "max_tokens": settings.generator_max_tokens,
        "empty_retry_max_tokens": settings.generator_empty_retry_max_tokens,
    }
    if not prepared.retention["upstream_ok"]:
        row.update({
            "run_status": "upstream_missing", "error": "",
            "api": {
                "chat_calls": 0, "api_exceptions": 0, "http_attempts": 0, "http_errors": 0,
                "format_retries": 0, "first_pass_success": False, "final_success": False,
                "repaired_success": False,
                "requested_max_tokens": [], "retry_reason": None, "empty_response_count": 0,
                "empty_retry_attempted": False, "empty_retry_recovered": False,
                "format_retry_attempted": False, "format_retry_recovered": False,
            },
            "usage": UsageCollector().to_dict(),
            "raw_responses": [], "result": None, "latency_ms": 0.0,
            "score": score_response(question, None, prepared.context, chunks, run_status="upstream_missing"),
        })
        return row

    collector = UsageCollector()
    _THREAD_STATE.collector = collector
    client = RecordingChatClient(settings)
    generator = EvidenceGenerator(
        client,
        max_tokens=settings.generator_max_tokens,
        empty_retry_max_tokens=settings.generator_empty_retry_max_tokens,
    )
    result = None
    run_status = "ok"
    error = ""
    start = perf_counter()
    try:
        method = getattr(generator, question.task)
        result = method(question.query, prepared.context)
    except GenerationError as exc:
        cause = exc.__cause__
        if isinstance(cause, InvalidResponse):
            # 空 content 且 completion_tokens 用满是生成输出预算问题，不是 JSON 格式错。
            if client.responses and all(not reply.strip() for reply in client.responses):
                run_status = "generation_error"
            else:
                run_status = "format_error"
        else:
            run_status = "api_error"
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
        if cause is not None:
            error += f" | cause={type(cause).__name__}: {str(cause)[:300]}"
    except Exception as exc:  # 评测不隐藏意外异常，但记录为生成错误分类
        run_status = "unexpected_error"
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        latency_ms = (perf_counter() - start) * 1000.0
        _THREAD_STATE.collector = None

    chat_calls = client.calls
    api_exceptions = len(client.chat_errors)
    collector.chat_calls = chat_calls
    collector.api_exceptions = api_exceptions
    first_pass_success = bool(result is not None and chat_calls == 1)
    final_success = result is not None
    repaired_success = bool(result is not None and chat_calls >= 2)
    requested = list(client.requested_max_tokens)
    responses = list(client.responses)
    first_response_empty = bool(responses) and not responses[0].strip()
    retry_reason = None
    if chat_calls >= 2:
        retry_reason = "empty_response" if first_response_empty else "invalid_response"
    empty_response_count = sum(1 for reply in responses if not reply.strip())
    empty_retry_attempted = retry_reason == "empty_response"
    empty_retry_recovered = bool(empty_retry_attempted and result is not None)
    format_retry_attempted = retry_reason == "invalid_response"
    format_retry_recovered = bool(format_retry_attempted and result is not None)
    api = {
        "chat_calls": chat_calls,
        "api_exceptions": api_exceptions,
        "http_attempts": collector.http_attempts,
        "http_errors": collector.http_errors,
        "format_retries": max(0, chat_calls - 1),
        "first_pass_success": first_pass_success,
        "final_success": final_success,
        "repaired_success": repaired_success,
        "first_response_empty": first_response_empty,
        "requested_max_tokens": requested,
        "retry_reason": retry_reason,
        "empty_response_count": empty_response_count,
        "empty_retry_attempted": empty_retry_attempted,
        "empty_retry_recovered": empty_retry_recovered,
        "format_retry_attempted": format_retry_attempted,
        "format_retry_recovered": format_retry_recovered,
    }
    score = score_response(question, result, prepared.context, chunks, run_status=run_status)
    if run_status == "format_error":
        score["issues"] = list(dict.fromkeys([
            "format_error_final", *[i for i in score["issues"] if i != "format_error"]
        ]))
    elif run_status == "generation_error":
        score["issues"] = list(dict.fromkeys([
            "generation_error_empty", *[i for i in score["issues"] if i != "generation_error"]
        ]))
    row.update({
        "run_status": run_status,
        "error": error,
        "api": api,
        "usage": collector.to_dict(),
        "raw_responses": list(client.responses),
        "chat_errors": list(client.chat_errors),
        "http_errors": list(collector.errors),
        "result": _result_to_dict(result),
        "latency_ms": round(latency_ms, 2),
        "score": score,
    })
    return row


# ---------------------------------------------------------------------------
# 运行、续跑与 CLI
# ---------------------------------------------------------------------------

def _load_existing(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_evaluation(
    settings: Settings,
    *,
    modes: tuple[str, ...] = ("A", "B"),
    seed: int = 20261218,
    concurrency: int = 2,
    resume: bool = False,
    output_dir: Path | None = None,
    ids: set[str] | None = None,
    limit: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """执行真实模型评测并写出 results.jsonl / summary.json / report.md。"""
    if not settings.has_api_key:
        raise ValueError("缺少 DEEPSEEK_API_KEY 或 LLM_API_KEY，未发送任何请求")
    modes = tuple(modes)
    if not modes or any(mode not in EXPERIMENTS for mode in modes):
        raise ValueError("modes 必须包含 A 或 B")
    if concurrency < 1:
        raise ValueError("concurrency 必须 >= 1")
    if limit is not None and limit < 1:
        raise ValueError("limit 必须 >= 1")
    output_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    summary_path = output_dir / "summary.json"
    report_path = output_dir / "report.md"

    questions, extra_items = load_dataset()
    real_items = load_chunks(settings.index_dir)
    all_items = real_items + extra_items
    by_id = {item.chunk.chunk_id: item for item in all_items}
    if len(by_id) != len(all_items):
        raise ValueError("索引与合成证据中存在重复 chunk_id")
    chunks = {cid: item.chunk for cid, item in by_id.items()}
    if ids is not None:
        known = {q.id for q in questions}
        unknown = ids - known
        if unknown:
            raise ValueError(f"未知题目 id：{sorted(unknown)}")
        questions = [q for q in questions if q.id in ids]
    if limit is not None:
        questions = questions[:limit]
    if not questions:
        raise ValueError("没有可评测题目")
    for question in questions:
        for cid in question.standard_chunk_ids:
            if cid not in by_id:
                raise KeyError(f"{question.id} 引用了不存在的标准证据块 {cid}")
        for item in question.expected_values:
            if item.source_chunk_id not in by_id:
                raise KeyError(f"{question.id} 期望值引用了不存在的块 {item.source_chunk_id}")

    existing: list[dict[str, Any]] = []
    if resume:
        existing = _load_existing(results_path)
        for old in existing:
            if old.get("model") != settings.llm_model or old.get("seed") != seed:
                raise ValueError("已有结果与当前 model/seed 不一致，拒绝续跑以免混入不同运行")
            old_generator = old.get("generator_config")
            if old_generator is None:
                raise ValueError("已有结果是旧版评测记录（无 generator_config），请换新目录续跑")
            if (
                old_generator.get("max_tokens") != settings.generator_max_tokens
                or old_generator.get("empty_retry_max_tokens")
                != settings.generator_empty_retry_max_tokens
            ):
                raise ValueError("已有结果与当前 Generator 输出预算不一致，拒绝续跑")
    elif results_path.is_file() and results_path.stat().st_size > 0:
        raise FileExistsError(
            f"{results_path} 已存在且非空；续跑请加 --resume，或指定新的 --output-dir"
        )

    existing_map = {(r["question_id"], r["experiment"]): r for r in existing}
    planned = [(q, exp) for q in questions for exp in modes]
    missing = [(q, exp) for q, exp in planned if (q.id, exp) not in existing_map]
    if verbose:
        print(
            f"题目 {len(questions)} 道 | 实验 {modes} | 计划 {len(planned)} 行 | "
            f"已完成 {len(planned) - len(missing)} 行 | 模型 {settings.llm_model} | 并发 {concurrency} | "
            f"预算 {settings.generator_max_tokens}/{settings.generator_empty_retry_max_tokens}",
            flush=True,
        )

    compressor = ExtractiveCompressor(chunks=all_items)
    prepared_jobs = []
    immediate_rows: list[dict[str, Any]] = []
    for question, experiment in missing:
        prepared = build_context_for_question(
            question, experiment, compressor=compressor, items_by_id=by_id, seed=seed
        )
        if not prepared.retention["upstream_ok"]:
            immediate_rows.append(run_one_question(
                settings, question, experiment, prepared, chunks, seed=seed
            ))
        else:
            prepared_jobs.append((question, experiment, prepared))

    mode = "a" if resume else "w"
    with results_path.open(mode, encoding="utf-8") as sink:
        for row in immediate_rows:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            existing_map[(row["question_id"], row["experiment"])] = row
            if verbose:
                print(f"[{row['experiment']}] {row['question_id']} upstream_missing", flush=True)

        # 所有需要模型调用的任务都在 transport usage hook 下执行。
        with capture_transport_usage():
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = {
                    pool.submit(
                        run_one_question, settings, question, experiment, prepared, chunks, seed=seed
                    ): (question, experiment)
                    for question, experiment, prepared in prepared_jobs
                }
                done = 0
                for future in as_completed(futures):
                    question, experiment = futures[future]
                    try:
                        row = future.result()
                    except Exception as exc:  # 兜底：线程里意外失败也要留下可诊断行
                        prepared = next(p for q, e, p in prepared_jobs
                                        if q.id == question.id and e == experiment)
                        row = _base_row(question, experiment, prepared, model=settings.llm_model, seed=seed)
                        row["generator_config"] = {
                            "max_tokens": settings.generator_max_tokens,
                            "empty_retry_max_tokens": settings.generator_empty_retry_max_tokens,
                        }
                        row.update({
                            "run_status": "worker_error", "error": f"{type(exc).__name__}: {exc}",
                            "api": {"chat_calls": 0, "api_exceptions": 0, "http_attempts": 0,
                                    "http_errors": 0, "format_retries": 0,
                                    "first_pass_success": False, "final_success": False,
                                    "repaired_success": False, "requested_max_tokens": [],
                                    "retry_reason": None, "empty_response_count": 0,
                                    "empty_retry_attempted": False, "empty_retry_recovered": False,
                                    "format_retry_attempted": False, "format_retry_recovered": False},
                            "usage": UsageCollector().to_dict(), "raw_responses": [],
                            "result": None, "latency_ms": 0.0,
                            "score": score_response(question, None, prepared.context, chunks,
                                                    run_status="worker_error"),
                        })
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                    sink.flush()
                    existing_map[(row["question_id"], row["experiment"])] = row
                    done += 1
                    if verbose:
                        status = row["run_status"]
                        extra = f" {row['error'][:70]}" if status != "ok" else ""
                        print(
                            f"[{done}/{len(prepared_jobs)}] [{experiment}] {question.id} "
                            f"{status} {row['latency_ms']:.0f}ms{extra}", flush=True,
                        )
                    if done % 10 == 0 and verbose:
                        print(f"  进度 {done}/{len(prepared_jobs)}", flush=True)

    rows = list(existing_map.values())
    # 续跑时旧文件里可能包含本次 modes/ids 之外的已完成结果，一并汇总。
    from rag.generator.eval.report import build_summary, render_markdown

    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": settings.llm_model,
        "llm_base_url": settings.llm_base_url,
        "seed": seed,
        "question_count": len(questions),
        "selected_ids": sorted(ids) if ids is not None else None,
        "limit": limit,
        "modes": list(modes),
        "compressor": {"max_tokens": compressor.config.max_tokens,
                       "safety_margin": compressor.config.safety_margin},
        "generator": {"max_tokens": settings.generator_max_tokens,
                      "empty_retry_max_tokens": settings.generator_empty_retry_max_tokens},
        "result_path": str(results_path),
    }
    summary = build_summary(rows, meta)
    _write_json(summary_path, summary)
    report_path.write_text(render_markdown(summary), encoding="utf-8")
    if verbose:
        print(f"\n结果：{results_path}\n汇总：{summary_path}\n报告：{report_path}")
        print(json.dumps(summary.get("overall", {}).get("metrics", {}), ensure_ascii=False, indent=2))
    return summary


def _parse_ids(value: str | None) -> set[str] | None:
    if not value:
        return None
    ids = {part.strip() for part in value.split(",") if part.strip()}
    return ids or None


def cli_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m rag.generator.eval.generator_eval --live",
        description="Generator 真实模型评测（实验 A 标准证据 / 实验 B 干扰证据）",
    )
    parser.add_argument("--live", action="store_true", help="调用真实 DeepSeek 模型（会消耗 API 额度）")
    parser.add_argument("--mode", choices=["A", "B", "both"], default="both", help="实验模式")
    parser.add_argument("--limit", type=int, default=None, help="只取前 N 道题")
    parser.add_argument("--ids", default=None, help="逗号分隔的题目 id，用于 5 题冒烟")
    parser.add_argument("--resume", action="store_true", help="继续已有输出目录中未完成的题")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--concurrency", type=int, default=2, help="并发 API 请求数（默认 2）")
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args(argv)
    if not args.live:
        parser.error("真实评测必须显式加 --live，以免误耗 API 额度")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须 >= 1")
    if args.concurrency < 1:
        parser.error("--concurrency 必须 >= 1")
    settings = load_settings()
    try:
        run_evaluation(
            settings,
            modes=("A", "B") if args.mode == "both" else (args.mode,),
            seed=args.seed,
            concurrency=args.concurrency,
            resume=args.resume,
            output_dir=args.output_dir,
            ids=_parse_ids(args.ids),
            limit=args.limit,
        )
    except (ValueError, FileExistsError, FileNotFoundError, KeyError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    cli_main()
