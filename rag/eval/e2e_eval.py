"""真实单轮评测。只向 Pipeline 传 query，取回答后才使用金标。"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from config.settings import load_settings
from rag.generator.eval.dataset import EvalQuestion, load_dataset
from rag.generator.eval.metrics import parse_number, score_response
from rag.pipeline import PipelineError, RAGPipeline
from rag.router import Operation

_TASKS = {
    "generate_fact": "fact", "generate_analysis": "analysis", "extract_operands": "calculation",
}


def _expected_rate(q: EvalQuestion) -> str | None:
    before, after = sorted(q.expected_values, key=lambda v: v.period)
    base, current = (parse_number(v.value).value for v in (before, after))
    if base <= 0:
        return None
    return str(((current / base - 1) * 100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def evaluate(pipe: RAGPipeline, q: EvalQuestion, chunks: dict) -> dict:
    row = {"id": q.id, "category": q.category, "query": q.query,
           "gold_ids": list(q.standard_chunk_ids)}
    try:
        result, context = pipe.run(q.query)
    except PipelineError as exc:
        trace = exc.trace
        gold = set(q.standard_chunk_ids)
        return dict(
            row, issue="error_" + exc.stage, trace=asdict(trace), status="error",
            task_ok=trace.task == _TASKS[q.task], recall=gold <= set(trace.candidate_ids),
            ranked=gold <= set(trace.ranked_ids), retained=gold <= set(trace.span_chunk_ids),
            strict_success=False, error_type=type(exc.__cause__).__name__,
        )
    trace = result.trace
    gold = set(q.standard_chunk_ids)
    spans = {s.chunk_id for e in context.evidences for s in e.spans}
    score = score_response(q, result.generated, context, chunks)
    row.update(result.to_dict())
    row.update(
        score=score, task_ok=result.task == _TASKS[q.task],
        recall=gold <= set(trace.candidate_ids),
        ranked=gold <= set(trace.ranked_ids),
        retained=gold <= spans,
        cited=score["citation_bindings_supported"] == score["citation_bindings_total"],
    )
    if q.category == "growth":
        rate = _expected_rate(q)
        calc = result.calculation
        row["reference_growth_pct"] = rate
        row["calculation_correct"] = bool(
            rate is not None and calc and calc.operation == Operation.GROWTH
            and calc.value == rate and score["operand_complete"]
        )
        correct = row["calculation_correct"]
    elif q.category == "analysis":
        correct = (score["analysis_label_ok"] and
                   score["analysis_points_covered"] == score["analysis_points_total"])
    else:
        correct = score["fact_value_correct"] and score["unit_correct"]
    row["strict_success"] = bool(
        row["task_ok"] and correct and row["cited"] and result.status == q.expected_status
    )
    # 候选排名用于定位标准来源在哪一步丢失，不推断其他来源必定错误。
    if not row["task_ok"]:
        issue = "task"
    elif row["strict_success"]:
        issue = "ok"
    elif trace.doc_id and any(chunks[c].doc_id != trace.doc_id for c in gold):
        issue = "document"
    elif not row["retained"]:
        issue = "recall" if not row["recall"] else "rerank" if not row["ranked"] else "compress"
    elif result.status != q.expected_status:
        issue = result.status
    elif not row["cited"]:
        issue = "citation"
    elif q.category == "growth" and score["operand_complete"]:
        issue = "calculation"
    else:
        issue = "generation"
    return dict(row, issue=issue)


def summarize(rows: list[dict]) -> dict:
    facts = [r for r in rows if r["category"].startswith("fact")]
    growth = [r for r in rows if r["category"] == "growth"]
    analysis = [r for r in rows if r["category"] == "analysis"]

    def count(group, field):
        return sum(bool(r.get(field, r.get("score", {}).get(field))) for r in group)

    return {
        "rows": len(rows), "issues": dict(Counter(r["issue"] for r in rows)),
        "status": dict(Counter(r["status"] for r in rows)),
        "chat_calls": sum(r["trace"]["chat_calls"] for r in rows),
        "rerank_fallbacks": sum(r["trace"]["rerank_fallback"] for r in rows),
        "metrics": {k: count(rows, k) for k in (
            "task_ok", "recall", "ranked", "retained", "cited", "strict_success"
        )},
        "fact": {"rows": len(facts), "number": count(facts, "fact_value_correct"),
                 "unit": count(facts, "unit_correct"), "strict": count(facts, "strict_success")},
        "growth": {"rows": len(growth), "operands": count(growth, "operand_complete"),
                   "rate": count(growth, "calculation_correct"),
                   "strict": count(growth, "strict_success")},
        "analysis": {"rows": len(analysis), "strict": count(analysis, "strict_success")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="调用在线服务，实测 verified 问题及真实文档分析题")
    parser.add_argument("--out", type=Path, required=True, help="新目录，不覆盖旧结果")
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须为正数")
    settings = load_settings()
    pipe = RAGPipeline.from_settings(settings)
    chunks = {i.chunk.chunk_id: i.chunk for i in pipe.searcher.retriever.chunks}
    questions = [q for q in load_dataset()[0] if not q.synthetic or q.category == "analysis"]
    questions = questions[:args.limit]
    if any(c not in chunks for q in questions for c in q.standard_chunk_ids):
        parser.error("当前索引与评测题的标准来源不匹配")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with (args.out / "results.jsonl").open("x", encoding="utf8") as out:
        with ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(evaluate, pipe, q, chunks) for q in questions]
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                print(len(rows), row["id"], row["issue"], flush=True)
    summary = summarize(rows)
    summary.update(model=settings.llm_model, workers=args.workers, k=pipe.k,
                   candidate_k=pipe.searcher.candidate_k)
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    (args.out / "summary.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
