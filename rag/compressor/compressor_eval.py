"""离线评测。每题只跑一次 BM25，四组实验共享 Top5。--gold 单独检查已知证据。"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

from rag.compressor import CompressedContext, ExtractiveCompressor
from rag.compressor.context import STATEMENT, UNIT
from rag.retriever import IndexedChunk, load_chunks
from rag.retriever.bm25 import BM25
from rag.schema import Chunk, Hit

ROOT = Path(__file__).resolve().parents[2]
NUMBER = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?")


def cases(chunks: list[IndexedChunk], *, gold_only: bool):
    docs = json.loads((ROOT / "data/index/manifest.json").read_text(encoding="utf-8"))["docs"]
    doc_ids = {d["source"]: d["doc_id"] for d in docs}
    bm25 = BM25([x.index_text for x in chunks]) if not gold_only else None
    for name in ("qa_set", "qa_set_v2"):
        path = ROOT / "tests/fixtures" / f"{name}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q = json.loads(line)
            if not q.get("verified", True):
                continue
            label = q.get("evidence", {})
            values = [q["needle"]]
            if label.get("value_old"):
                values.append(label["value_old"])
            targets = [
                item.chunk for item in chunks
                if item.doc_id == doc_ids[q["doc"]]
                and (not label or label["chunk_id"] == item.chunk.chunk_id)
                and all(v in item.chunk.text for v in values)
            ]
            if not targets:
                raise ValueError(f"{q['id']} 的标注与索引不一致")
            if bm25 is None:
                hits = [Hit(targets[0], 1, "gold")]
            else:
                hits = [Hit(chunks[i].chunk, score, "bm25")
                        for i, score in bm25.search(q["question"], k=5)]
            targets = {c.chunk_id for c in targets}
            yield q, hits, targets, values


def retained(result: CompressedContext, targets: set[str], values: list[str]) -> bool:
    """按证据块匹配。增长题的两个值都要保留在同一条证据中。"""
    for evidence in result.evidences:
        for cid in targets.intersection(s.chunk_id for s in evidence.spans):
            text = "\n".join(s.text for s in evidence.spans if s.chunk_id == cid)
            if all(
                (v in NUMBER.findall(text) and v in NUMBER.findall(evidence.text))
                if NUMBER.fullmatch(v) else (v in text and v in evidence.text)
                for v in values
            ):
                return True
    return False


def audit(result: CompressedContext, by_id: dict[str, Chunk]) -> Counter:
    stats = Counter()
    for e in result.evidences:
        c = by_id[e.chunk_id]
        # 显示标签的页码和 ID 不参与财务数字检查。文本必须逐段可追溯。
        body = e.text.partition("\n")[2]
        originals = "\n".join([e.metadata_header, *(s.text for s in e.spans)])
        original_values = set(NUMBER.findall(originals))
        for value in NUMBER.findall(body):
            stats["numbers"] += 1
            if value not in original_values:
                stats["invalid_number"] += 1
        for s in e.spans:
            src = by_id[s.chunk_id]
            stats["spans"] += 1
            if (s.doc_id != src.doc_id or s.page != src.page or not
                    src.start <= s.start < s.end <= src.end or
                    src.text[s.start - src.start:s.end - src.start] != s.text or
                    s.text not in e.text):
                stats["invalid"] += 1
        if c.kind == "table":
            header = c.meta.get("table_header") or next(
                (line for line in c.text.splitlines() if line.startswith("|")), ""
            )
            if header:
                stats["headers"] += 1
                stats["missing_header"] += int(header not in e.text)
            for line in c.text.splitlines():
                if UNIT.match(line.strip()) or STATEMENT.match(line.strip()):
                    stats["labels"] += 1
                    stats["missing_label"] += int(line not in e.text)
    return stats


def audit_index(pipe: ExtractiveCompressor, by_id: dict[str, Chunk]) -> None:
    """固定探针逐块检查，覆盖题库没有涉及的续表。"""
    stats = Counter()
    for chunk in by_id.values():
        result = pipe.compress("2024年营业收入是多少？", [Hit(chunk, 1.0, "audit")])
        stats.update(audit(result, by_id))
        stats["empty"] += int(not result.evidences)
        if chunk.meta.get("table_part", 1) > 1:
            stats["continuations"] += 1
            stats["orphan"] += int(any(e.metadata_header for e in result.evidences))
    print(f"索引 {len(by_id)} 块", dict(stats))
    if any(stats[key] for key in ("invalid", "invalid_number", "empty", "missing_header",
                                  "missing_label", "orphan")):
        raise AssertionError("全量检查发现异常，请检查索引和证据来源")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", action="store_true", help="每题只输入一个已标注证据块")
    parser.add_argument("--audit-index", action="store_true", help="逐块检查整个索引")
    parser.add_argument("--budgets", type=int, nargs="+", default=[500, 1000, 1500, 2000])
    args = parser.parse_args()
    chunks = load_chunks(ROOT / "data/index")
    by_id = {x.chunk.chunk_id: x.chunk for x in chunks}
    pipe = ExtractiveCompressor(chunks)
    if args.audit_index:
        audit_index(pipe, by_id)
        return
    samples = list(cases(chunks, gold_only=args.gold))
    matched = [bool(targets.intersection(h.chunk.chunk_id for h in hits))
               for _, hits, targets, _ in samples]
    print("标注单块" if args.gold else "BM25 Top5", f"压缩前命中 {sum(matched)}/{len(samples)}")
    print("模式  预算  平均估算Token  节省率  命中保留  P95(ms)  预算不足题数  丢失题号")
    runs = [("original", 0)] + [(m, b) for b in args.budgets for m in ("budget", "extract", "full")]
    for mode, budget in runs:
        costs, counts, lost = [], [], []
        stats = Counter()
        for (q, hits, targets, values), found in zip(samples, matched, strict=True):
            start = perf_counter()
            result = pipe.compress(q["question"], hits, max_tokens=budget, mode=mode)
            costs.append((perf_counter() - start) * 1000)
            counts.append(result.compressed_tokens)
            if mode != "original" and counts[-1] > budget:
                raise AssertionError("超出预算")
            stats.update(audit(result, by_id))
            stats["before"] += result.original_tokens
            stats["exhausted"] += result.budget_exhausted
            if found and not retained(result, targets, values):
                lost.append(q["id"])
        p95 = sorted(costs)[math.ceil(len(costs) * 0.95) - 1]
        ratio = 1 - sum(counts) / stats["before"]
        print(f"{mode:8} {budget:4} {mean(counts):7.1f} {ratio:7.2%} "
              f"{sum(matched)-len(lost)}/{sum(matched)} {p95:6.2f} "
              f"{stats['exhausted']:3} {','.join(lost)}")
        if mode == "full":
            print(f"  原文不符 {stats['invalid']}/{stats['spans']}，"
                  f"缺表头 {stats['missing_header']}/{stats['headers']}，"
                  f"缺块内口径/单位 {stats['missing_label']}/{stats['labels']}")
            if (stats["invalid"] or stats["invalid_number"] or stats["missing_header"]
                    or stats["missing_label"]):
                raise AssertionError("原文或表格信息检查失败")


if __name__ == "__main__":
    main()
