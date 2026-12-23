"""精排对照评测。真实请求嵌入和重排 API，默认只跑 V2 已验证题。

python -m rag.eval.rerank_eval
python -m rag.eval.rerank_eval --dataset v1 --mode explicit
python -m rag.eval.rerank_eval --candidate-k 20 --mode auto --limit 5
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from config.settings import load_settings
from rag.eval.metrics import hit_at_k, summarize
from rag.reranker import CrossEncoderReranker, RerankedRetriever
from rag.retriever import HybridRetriever

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
DATASETS = {"v1": "qa_set.jsonl", "v2": "qa_set_v2.jsonl"}


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    doc_id: str
    gold: list[str]


def load_questions(
    retriever: HybridRetriever, dataset: str, *, include_unverified: bool = False
) -> list[Question]:
    """V2 使用标注的原始块 ID，V1 仅在题目所属文档内匹配 needle。"""
    manifest = retriever.settings.index_dir / "manifest.json"
    docs = {d["source"]: d["doc_id"] for d in json.loads(manifest.read_text("utf-8"))["docs"]}
    path = FIXTURES / DATASETS[dataset]
    questions = []
    for line in path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if dataset == "v2" and not include_unverified and not row.get("verified"):
            continue
        doc_id = docs.get(row["doc"])
        evidence = row["evidence"]["chunk_id"] if dataset == "v2" else None
        gold = [
            item.chunk.chunk_id
            for item in retriever.chunks
            if item.doc_id == doc_id
            and (dataset == "v1" or item.chunk.chunk_id == evidence)
            and row["needle"] in item.chunk.text
        ]
        if not doc_id or not gold:
            raise ValueError(f"{row['id']} 的标注无法匹配当前索引，请检查题库和文档版本")
        questions.append(Question(row["id"], row["question"], doc_id, gold))
    return questions


def _rank(ids: list[str], gold: list[str]) -> int | None:
    return next((i for i, cid in enumerate(ids, start=1) if cid in gold), None)


def _latency(samples: list[float]) -> str:
    """单位为毫秒。P95 采用最近秩法。"""
    p95 = sorted(samples)[math.ceil(len(samples) * 0.95) - 1]
    return f"平均 {mean(samples):.0f} ms  P50 {median(samples):.0f} ms  P95 {p95:.0f} ms"


def evaluate(
    pipeline: RerankedRetriever, questions: list[Question], *, mode: str = "all"
) -> int:
    """每题只召回一次。失败的请求单独计数，两组指标只使用成功配对的题目。"""
    if pipeline.fallback:
        raise ValueError("评测需要 fallback=False，避免用降级结果代替精排结果")
    if not questions or mode not in ("all", "auto", "explicit"):
        raise ValueError("题集为空或文档过滤模式无效")

    before, after, golds = [], [], []
    recall_ms, rerank_ms = [], []
    covered = failures = requests = 0
    for q in questions:
        start = perf_counter()
        hits = pipeline.retriever.search(
            q.text, k=pipeline.candidate_k,
            doc_id=q.doc_id if mode == "explicit" else None,
            auto_route=mode == "auto",
        )
        elapsed = (perf_counter() - start) * 1000
        ids = [hit.chunk.chunk_id for hit in hits]
        covered += int(hit_at_k(ids, q.gold, len(ids)))
        requests += int(bool(hits))
        start = perf_counter()
        try:
            ranked = pipeline.rerank_hits(q.text, hits)
        except (RuntimeError, OSError) as exc:
            failures += 1
            print(f"精排失败 {q.id} {exc}", flush=True)
            continue
        cost = (perf_counter() - start) * 1000
        ordered = [hit.chunk.chunk_id for hit in ranked]
        before.append(ids)
        after.append(ordered)
        golds.append(q.gold)
        recall_ms.append(elapsed)
        rerank_ms.append(cost)
        old, new = _rank(ids, q.gold), _rank(ordered, q.gold)
        if old is None:
            print(f"未召回 {q.id} {q.text}", flush=True)
        elif old != new:
            print(f"{q.id} 排名 {old} -> {new}  {q.text}", flush=True)

    print(f"候选 R@{pipeline.candidate_k} {covered}/{len(questions)} "
          f"({covered / len(questions):.2%})，成功配对 {len(golds)} 题")
    if requests:
        print(f"精排失败 {failures}/{requests} ({failures / requests:.2%})")
    if not golds:
        return failures
    baseline = summarize(before, golds, ks=(1, 3, 5, 10))
    reranked = summarize(after, golds, ks=(1, 3, 5, 10))
    print("指标            Hybrid   +Reranker      变化")
    for key, value in baseline.items():
        score = reranked[key]
        print(f"{key:<12} {value:>9.4f} {score:>11.4f} {score - value:>+9.4f}")
    print("混合检索", _latency(recall_ms))
    print("精排增量", _latency(rerank_ms))
    print("两阶段总计", _latency([a + b for a, b in zip(recall_ms, rerank_ms, strict=True)]))
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="混合检索与精排对照评测（调用真实 API）")
    parser.add_argument("--dataset", choices=DATASETS, default="v2")
    parser.add_argument("--include-unverified", action="store_true", help="包含 V2 未验证题")
    parser.add_argument("--mode", choices=["all", "auto", "explicit"], default="all")
    parser.add_argument("--candidate-k", type=int, help="候选数量，默认读取 RERANK_CANDIDATE_K")
    parser.add_argument("--limit", type=int, help="只评测前 N 题")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须 >= 1")
    if args.candidate_k is not None and args.candidate_k < 1:
        parser.error("--candidate-k 必须 >= 1")

    settings = load_settings()
    hybrid = HybridRetriever(settings)
    pipeline = RerankedRetriever(
        hybrid, CrossEncoderReranker(settings), candidate_k=args.candidate_k, fallback=False
    )
    questions = load_questions(
        hybrid, args.dataset, include_unverified=args.include_unverified
    )[:args.limit]
    print(f"{args.dataset} {len(questions)} 题 | 过滤 {args.mode} | 候选 {pipeline.candidate_k} "
          f"| {pipeline.reranker.name}", flush=True)
    if evaluate(pipeline, questions, mode=args.mode):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
