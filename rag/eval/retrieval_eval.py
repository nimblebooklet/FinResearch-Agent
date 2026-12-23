"""检索评测：BM25 / Dense / Hybrid × 不过滤 / 显式过滤 / 自动路由。

为什么要三种过滤模式：
  不过滤        —— 现在的真实情况，跨文档噪声最大
  显式过滤      —— 用户选了文档，或者 agent 已经知道是哪份，这是上限
  自动路由      —— 从问题猜文档，这是产品里实际会发生的事

指标：recall@1/5/10、MRR@10。gold 由 needle 现场解析，不写死。

用法：python -m rag.eval.retrieval_eval
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from config.settings import load_settings
from rag.eval.metrics import mrr_at_k
from rag.retriever.fusion import rrf
from rag.retriever.hybrid import HybridRetriever

ROOT = Path(__file__).resolve().parents[2]
QA_PATH = ROOT / "tests" / "fixtures" / "qa_set.jsonl"


def load_questions() -> list[dict]:
    with QA_PATH.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def doc_map_from_manifest(index_dir: Path) -> dict[str, str]:
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    return {doc["source"]: doc["doc_id"] for doc in manifest["docs"]}


def gold_ids(retriever: HybridRetriever, needle: str) -> set[str]:
    return {item.chunk.chunk_id for item in retriever.chunks if needle in item.chunk.text}


def rank_of(ranked: list[str], gold: set[str]) -> int | None:
    return next((i + 1 for i, cid in enumerate(ranked) if cid in gold), None)


def summarize(name: str, ranks: list[int | None]) -> dict:
    total = len(ranks)
    return {
        "name": name,
        "recall@1": sum(1 for r in ranks if r == 1) / total,
        "recall@5": sum(1 for r in ranks if r and r <= 5) / total,
        "recall@10": sum(1 for r in ranks if r and r <= 10) / total,
        "mrr": mean(1.0 / r if r else 0.0 for r in ranks),
    }


def main() -> None:
    settings = load_settings()
    retriever = HybridRetriever(settings)
    questions = load_questions()
    doc_of_source = doc_map_from_manifest(settings.index_dir)

    # 自动路由准确率
    routed_ok = 0
    margins: list[float] = []
    for question in questions:
        guess, margin = retriever.route(question["question"])
        margins.append(margin)
        if guess is not None and guess == doc_of_source.get(question["doc"]):
            routed_ok += 1

    modes = {
        "不过滤": lambda q: None,
        "显式过滤": lambda q: doc_of_source.get(q["doc"]),
        "自动路由": lambda q: retriever.route(q["question"])[0],
    }

    rows: dict[str, dict[str, list[int | None]]] = defaultdict(lambda: defaultdict(list))
    for question in questions:
        gold = gold_ids(retriever, question["needle"])
        if not gold:
            continue
        for mode_name, resolver in modes.items():
            doc_id = resolver(question)
            bm25_hits, dense_hits = retriever.channels(question["question"], doc_id=doc_id)
            fused = rrf([bm25_hits, dense_hits], k=retriever.rrf_k)[:10]

            rows[mode_name]["BM25"].append(rank_of([c for c, _ in bm25_hits], gold))
            rows[mode_name]["Dense"].append(rank_of([c for c, _ in dense_hits], gold))
            rows[mode_name]["Hybrid"].append(rank_of([c for c, _ in fused], gold))

    print(f"题目 {len(questions)} 道 | 索引 {len(retriever.chunks)} 块 | 自动路由命中 {routed_ok}/{len(questions)}")
    print(f"路由间距 min={min(margins):.3f} 中位={sorted(margins)[len(margins)//2]:.3f} max={max(margins):.3f}")
    print()
    header = f"{'过滤模式':<10}{'检索方式':<10}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'MRR':>8}"
    print(header)
    print("-" * len(header.encode("gbk", "ignore")))
    for mode_name in modes:
        for method in ("BM25", "Dense", "Hybrid"):
            stats = summarize(method, rows[mode_name][method])
            print(f"{mode_name:<10}{method:<10}{stats['recall@1']:>7.2f}{stats['recall@5']:>7.2f}"
                  f"{stats['recall@10']:>7.2f}{stats['mrr']:>8.3f}")
        print()


if __name__ == "__main__":
    main()
