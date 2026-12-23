"""操作数提取的报表口径语义专项评测。

复用 EvidenceGenerator / ExtractiveCompressor / ChatClient，只对
``tests/fixtures/operand_scope_cases.jsonl`` 的 12 个合成语义案例做检查。
它不修改通用 73 题评分，也不替代通用评测；用于验证本轮 Prompt 对
母公司/合并/未标注口径、冲突、重复披露、年份/公司干扰、负数和缺基期的行为。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

from config.settings import Settings, load_settings
from rag.compressor import CompressedContext, ExtractiveCompressor
from rag.generator import EvidenceGenerator, GenerationError, GeneratedAnswer
from rag.generator.eval.metrics import (
    company_matches,
    metric_matches,
    number_in_text,
    period_matches,
    scope_matches,
    unit_matches,
    validate_span,
)
from rag.generator.eval.runner import RecordingChatClient
from rag.indexer.base import build_index_text
from rag.retriever import IndexedChunk
from rag.schema import Chunk, Hit, make_chunk_id

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "rag" / "generator" / "tests" / "fixtures" / "operand_scope_cases.jsonl"
DEFAULT_OUTPUT = ROOT / "rag" / "generator" / "eval" / "results" / "operand_scope_v1" / "operand_scope_cases.json"
DOC_TITLE = "示例公司2024年年度报告（合成口径测例）"


def load_cases(path: Path = FIXTURE) -> list[dict[str, Any]]:
    cases = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(cases) != 12 or len({case["id"] for case in cases}) != 12:
        raise ValueError("操作数口径专项 fixture 应为 12 个 id 唯一的案例")
    return cases


def build_case_context(case: dict[str, Any]) -> tuple[CompressedContext, dict[str, str], dict[str, Chunk]]:
    """把 fixture 的短文档块装入现有 Compressor，返回上下文、key→chunk_id、chunk 表。"""
    items: list[IndexedChunk] = []
    by_key: dict[str, str] = {}
    chunks: dict[str, Chunk] = {}
    for spec in case["docs"]:
        key = spec["key"]
        doc_id = f"{case['id']}-{key}"
        text = spec["text"]
        chunk = Chunk(
            chunk_id=make_chunk_id(doc_id, 0, text),
            doc_id=doc_id,
            text=text,
            start=0,
            end=len(text),
            page=int(spec.get("page", 1)),
            section=spec.get("section", ""),
            kind="text",
        )
        items.append(IndexedChunk(chunk, DOC_TITLE, build_index_text(chunk, DOC_TITLE)))
        chunks[chunk.chunk_id] = chunk
        by_key[key] = chunk.chunk_id
    compressor = ExtractiveCompressor(chunks=items)
    hits = [Hit(item.chunk, 1.0 - index * 0.001, "scope_fixture") for index, item in enumerate(items)]
    context = compressor.compress(case["query"], hits)
    return context, by_key, chunks


def _scope_matches_strict(expected: str, actual: str) -> bool:
    if expected == "":
        return not actual.strip()
    return scope_matches(expected, actual)


def _operand_supported(
    op: Any,
    expected: dict[str, Any],
    allowed_chunk_ids: set[str],
    context_map: dict[str, Any],
    chunks: dict[str, Chunk],
) -> bool:
    for eid in op.evidence_ids:
        evidence = context_map.get(eid)
        if evidence is None:
            continue
        for span in evidence.spans:
            if (
                validate_span(span, chunks)
                and span.chunk_id in allowed_chunk_ids
                and number_in_text(expected["value"], span.text)
            ):
                return True
    return False


def _operand_matches(
    expected: dict[str, Any],
    actual: Any,
    allowed_chunk_ids: set[str],
    context_map: dict[str, Any],
    chunks: dict[str, Chunk],
) -> bool:
    # 专项规范化用例要求保留原文字面格式（千分位、负号/括号、精度、百分号）。
    value_ok = str(actual.value).strip() == expected["value"]
    return bool(
        value_ok
        and company_matches(expected.get("company", ""), actual.company)
        and metric_matches(expected.get("metric", ""), actual.metric)
        and period_matches(expected.get("period", ""), actual.period)
        and unit_matches(expected.get("unit", ""), actual.unit)
        and _scope_matches_strict(expected.get("scope", ""), actual.scope)
        and _operand_supported(actual, expected, allowed_chunk_ids, context_map, chunks)
    )


def _full_assignment(
    expected: Sequence[dict[str, Any]],
    actual: Sequence[Any],
    by_key: dict[str, str],
    context_map: dict[str, Any],
    chunks: dict[str, Chunk],
) -> bool:
    """检查每个期望操作数与实际操作数存在一一对应，且无额外操作数。"""
    if len(expected) != len(actual):
        return False
    options: list[list[int]] = []
    for exp in expected:
        allowed = {by_key[key] for key in exp["evidence_keys"] if key in by_key}
        options.append([
            index for index, op in enumerate(actual)
            if _operand_matches(exp, op, allowed, context_map, chunks)
        ])
    used: set[int] = set()

    def dfs(i: int) -> bool:
        if i == len(options):
            return True
        for index in options[i]:
            if index not in used:
                used.add(index)
                if dfs(i + 1):
                    return True
                used.remove(index)
        return False

    return dfs(0)


def evaluate_case(
    case: dict[str, Any],
    result: GeneratedAnswer,
    context: CompressedContext,
    by_key: dict[str, str],
    chunks: dict[str, Chunk],
) -> dict[str, Any]:
    """确定性核验一个专项案例的状态、全部操作数、引用和限制说明。"""
    issues: list[str] = []
    status = result.status.value
    allowed_statuses = case["acceptable_statuses"]
    if status not in allowed_statuses:
        issues.append(f"状态 {status} 不在期望 {allowed_statuses} 内")

    context_map = {evidence.evidence_id: evidence for evidence in context.evidences}
    expected_ops = case["expected_operands"]
    actual_ops = list(result.operands)
    if status == "insufficient":
        if actual_ops:
            issues.append("insufficient 不应返回操作数")
    elif not _full_assignment(expected_ops, actual_ops, by_key, context_map, chunks):
        issues.append(
            f"操作数集合不匹配：期望 {len(expected_ops)} 项，实际 {len(actual_ops)} 项"
        )
        # 给出逐项缺口的可诊断信息，不用于放宽匹配。
        for exp in expected_ops:
            allowed = {by_key[key] for key in exp["evidence_keys"] if key in by_key}
            if not any(_operand_matches(exp, op, allowed, context_map, chunks) for op in actual_ops):
                issues.append(
                    f"缺少期望操作数：{exp.get('scope', '')!r} {exp.get('period', '')} "
                    f"{exp.get('metric', '')}={exp.get('value', '')}{exp.get('unit', '')}"
                )
    limitations_text = " ".join(result.limitations).lower()
    for group in case.get("limitation_keyword_groups", []):
        if not any(keyword.lower() in limitations_text for keyword in group):
            issues.append(f"limitations 未覆盖关键词组：{group}")
    return {
        "passed": not issues,
        "issues": issues,
        "actual_status": status,
        "expected_statuses": allowed_statuses,
        "actual_operand_count": len(actual_ops),
        "expected_operand_count": len(expected_ops),
    }


def dry_run_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """离线验证 fixture 可装配、所需证据与数值均在压缩上下文中。"""
    rows = []
    for case in cases:
        context, by_key, chunks = build_case_context(case)
        issues: list[str] = []
        for exp in case["expected_operands"]:
            allowed = {by_key[key] for key in exp["evidence_keys"] if key in by_key}
            if not any(
                span.chunk_id in allowed and number_in_text(exp["value"], span.text)
                for evidence in context.evidences for span in evidence.spans
            ):
                issues.append(f"压缩上下文未保留期望数值：{exp['value']} ({exp.get('scope', '')})")
        rows.append({"id": case["id"], "passed": not issues, "issues": issues,
                     "evidence_count": len(context.evidences)})
    return {"total": len(cases), "passed": sum(r["passed"] for r in rows), "cases": rows}


def run_live(
    settings: Settings,
    cases: list[dict[str, Any]],
    *,
    output: Path = DEFAULT_OUTPUT,
    verbose: bool = True,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    overall_started = perf_counter()
    for index, case in enumerate(cases, start=1):
        context, by_key, chunks = build_case_context(case)
        client = RecordingChatClient(settings)
        generator = EvidenceGenerator(
            client,
            max_tokens=settings.generator_max_tokens,
            empty_retry_max_tokens=settings.generator_empty_retry_max_tokens,
        )
        result = None
        error = ""
        started = perf_counter()
        try:
            result = generator.extract_operands(case["query"], context)
        except GenerationError as exc:
            cause = exc.__cause__
            error = f"{type(exc).__name__}: {str(exc)[:240]}"
            if cause is not None:
                error += f" | cause={type(cause).__name__}: {str(cause)[:240]}"
        latency_ms = round((perf_counter() - started) * 1000.0, 2)
        if result is None:
            score = {"passed": False, "issues": ["未生成有效结构化结果"], "actual_status": None,
                     "expected_statuses": case["acceptable_statuses"],
                     "actual_operand_count": 0, "expected_operand_count": len(case["expected_operands"])}
        else:
            score = evaluate_case(case, result, context, by_key, chunks)
        record = {
            "id": case["id"], "query": case["query"], "notes": case.get("notes", ""),
            "passed": score["passed"], "issues": score["issues"], "error": error,
            "score": score,
            "result": None if result is None else {
                "status": result.status.value,
                "operands": [asdict(op) for op in result.operands],
                "limitations": list(result.limitations),
                "answer": result.answer,
            },
            "api": {
                "calls": client.calls,
                "requested_max_tokens": client.requested_max_tokens,
                "chat_errors": client.chat_errors,
            },
            "latency_ms": latency_ms,
        }
        records.append(record)
        if verbose:
            print(
                f"[{index}/{len(cases)}] {case['id']} {'PASS' if score['passed'] else 'FAIL'} "
                f"{score.get('actual_status')} calls={client.calls} latency={latency_ms:.0f}ms "
                f"{'; '.join(score['issues']) if score['issues'] else ''}",
                flush=True,
            )
    summary = {
        "fixture": str(FIXTURE),
        "model": settings.llm_model,
        "generator": {
            "max_tokens": settings.generator_max_tokens,
            "empty_retry_max_tokens": settings.generator_empty_retry_max_tokens,
        },
        "total": len(cases),
        "passed": sum(1 for r in records if r["passed"]),
        "elapsed_ms": round((perf_counter() - overall_started) * 1000.0, 1),
        "cases": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print(f"通过 {summary['passed']}/{summary['total']} -> {output}")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="操作数提取报表口径语义专项评测")
    parser.add_argument("--live", action="store_true", help="调用真实模型运行 12 个专项案例")
    parser.add_argument("--ids", default=None, help="逗号分隔的案例 id")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    cases = load_cases()
    if args.ids:
        selected = {part.strip() for part in args.ids.split(",") if part.strip()}
        unknown = selected - {case["id"] for case in cases}
        if unknown:
            parser.error(f"未知案例 id：{sorted(unknown)}")
        cases = [case for case in cases if case["id"] in selected]
    if not args.live:
        summary = dry_run_cases(cases)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if summary["passed"] != summary["total"]:
            raise SystemExit(1)
        return
    settings = load_settings()
    if not settings.has_api_key:
        parser.error("缺少 DEEPSEEK_API_KEY 或 LLM_API_KEY，未发送请求")
    summary = run_live(settings, cases, output=args.output)
    if summary["passed"] != summary["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
