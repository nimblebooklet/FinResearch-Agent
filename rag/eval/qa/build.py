"""组装题目集：挖候选 -> 出题 -> 校验 -> 写 jsonl。

用法：
  python -m rag.eval.qa.build --dry-run     # 只挖候选，不出题
  python -m rag.eval.qa.build               # 完整跑一遍
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from config.settings import load_settings
from llm.client import ChatClient
from rag.eval.qa.generate import answer_of, generate_growth, generate_single, paraphrase
from rag.eval.qa.harvest import Candidate, harvest
from rag.eval.qa.validate import build_global_counts, check, cross_check
from rag.retriever.base import load_chunks

__all__ = ["build"]

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "qa_set_v2.jsonl"


def _clients(settings):  # noqa: ANN001
    gen = ChatClient(settings.embedding_base_url, settings.embedding_api_key, settings.qa_gen_model)
    chk = ChatClient(settings.embedding_base_url, settings.embedding_api_key, settings.qa_check_model)
    return gen, chk


def build(*, dry_run: bool = False, verbose: bool = True) -> list[dict]:
    settings = load_settings()
    chunks = load_chunks(settings.index_dir)
    by_id = {item.chunk.chunk_id: item for item in chunks}
    counts = build_global_counts(chunks)

    manifest = json.loads((settings.index_dir / "manifest.json").read_text(encoding="utf-8"))
    source_of = {doc["doc_id"]: doc["source"] for doc in manifest["docs"]}

    candidates = harvest(chunks, per_doc_single=12, per_doc_growth=8)
    if verbose:
        print(f"候选 {len(candidates)} 个：{Counter(c.kind for c in candidates)}")
    if dry_run:
        return []

    gen, chk = _clients(settings)
    records: list[dict] = []
    dropped: Counter[str] = Counter()
    seen_questions: set[str] = set()
    counters = Counter()

    for cand in candidates:
        item = by_id.get(cand.chunk_id)
        if item is None:
            dropped["块已不存在"] += 1
            continue

        # 句式不对就重写一次，两次都不过才丢
        question = ""
        reason = ""
        for _attempt in range(2):
            try:
                candidate_question = (
                    generate_single(gen, cand) if cand.kind == "single" else generate_growth(gen, cand)
                )
            except Exception as exc:  # 单题失败不影响整批
                reason = f"生成失败 {type(exc).__name__}"
                continue
            result = check(candidate_question, cand.needle, item.chunk.text, counts, kind=cand.kind)
            if result.ok:
                question = candidate_question
                break
            reason = result.reason

        if not question:
            dropped[reason or "生成失败"] += 1
            continue

        if question in seen_questions:
            dropped["题目重复"] += 1
            continue

        answer_text, expected = answer_of(cand)
        verified = cross_check(chk, question, expected, item.chunk.text)
        counters["single" if cand.kind == "single" else "growth"] += 1
        record = {
            "id": f"v2_{cand.kind[0]}{counters['single' if cand.kind == 'single' else 'growth']:03d}",
            "type": cand.kind,
            "doc": source_of.get(item.chunk.doc_id, ""),
            "doc_title": item.doc_title,
            "question": question,
            "needle": cand.needle,
            "answer": answer_text,
            "expected": expected,
            "unit": cand.unit,
            "verified": verified,
            "evidence": {
                "chunk_id": cand.chunk_id,
                "page": cand.page,
                "section": cand.section,
                "metric": cand.metric,
                "company": cand.company,
                "year": cand.year,
                "value": cand.value,
                "value_old": cand.value_old,
                "year_old": cand.year_old,
            },
        }
        seen_questions.add(question)
        records.append(record)
        if verbose:
            mark = "✓" if verified else "?"
            print(f"  {mark} [{cand.kind}] {question}")

    # F 类：挑 4 道单点题改写成口语问法
    singles = [r for r in records if r["type"] == "single"][:4]
    for index, base in enumerate(singles, start=1):
        try:
            new_question = paraphrase(gen, base["question"])
        except Exception:
            continue
        if new_question == base["question"] or new_question in seen_questions:
            continue
        item = by_id[base["evidence"]["chunk_id"]]
        result = check(new_question, base["needle"], item.chunk.text, counts, kind="paraphrase")
        if not result.ok:
            dropped[f"改写:{result.reason}"] += 1
            continue
        verified = cross_check(chk, new_question, base["expected"], item.chunk.text)
        records.append({**base, "id": f"v2_p{index:03d}", "type": "paraphrase",
                        "question": new_question, "verified": verified})
        seen_questions.add(new_question)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    if verbose:
        print()
        print(f"写入 {len(records)} 题 -> {OUT_PATH}")
        print("按类型:", dict(Counter(r["type"] for r in records)))
        print("交叉验证通过:", sum(1 for r in records if r["verified"]), "/", len(records))
        if dropped:
            print("丢弃原因:", dict(dropped))
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    build(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
