"""Generator 评测入口。

无参数：保留原有 9 条离线合成响应回放（不调模型，只验证流程）。
--live：运行 73 题 × A/B 实验的真实模型评测，参数见 runner.cli_main。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

from llm.client import ChatClient
from rag.compressor import ExtractiveCompressor
from rag.generator import EvidenceGenerator, GeneratedAnswer, GenerationError, Status
from rag.retriever import IndexedChunk
from rag.schema import Chunk, Hit, make_chunk_id

CASES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cases.jsonl"
_DECIMAL = r"\d+(?:,\d{3})*(?:\.\d+)?"
NUMBER = re.compile(rf"(?:[-+−]?{_DECIMAL}|\({_DECIMAL}\)|（{_DECIMAL}）)[％%]?")


def run_case(case: dict, client: ChatClient | None) -> GeneratedAnswer:
    items = []
    for i, text in enumerate(case["docs"], 1):
        doc_id = f"demo-{i}"
        chunk = Chunk(make_chunk_id(doc_id, 0, text), doc_id, text, 0, len(text), page=i)
        items.append(IndexedChunk(chunk, "示例公司年报", text))
    hits = [Hit(item.chunk, 1.0, "fixture") for item in items]
    context = ExtractiveCompressor(items).compress(case["query"], hits)
    if client is None:
        client = Mock()
        client.chat.return_value = json.dumps(case.get("reply"), ensure_ascii=False)
    generator = EvidenceGenerator(client)
    method = {
        "fact": generator.generate_fact,
        "analysis": generator.generate_analysis,
        "operands": generator.extract_operands,
    }[case["task"]]
    return method(case["query"], context)


def score(case: dict, result: GeneratedAnswer | None) -> Counter:
    """按预期数值的完整字面值和所属引用评分，额外统计正确拒答与误拒答。"""
    counts = Counter(total=1, status=int(result is not None and result.status == case["status"]))
    refused = result is not None and result.status == Status.INSUFFICIENT
    if case["status"] == "insufficient":
        counts["negative"] = 1
        counts["refused"] = int(refused)
    else:
        counts["positive"] = 1
        counts["false_refusal"] = int(refused)
    records = []
    if result is not None:
        records.extend((c.text, c.evidence_ids) for c in result.claims)
        records.extend((v.value, v.evidence_ids) for v in result.operands)
    for target, eid in case["expected"]:
        numeric = bool(NUMBER.fullmatch(target))
        refs = [ids for text, ids in records
                if (target in NUMBER.findall(text) if numeric else target in text)]
        if numeric:
            counts["numbers"] += 1
            counts["matched"] += int(bool(refs))
        counts["references"] += 1
        counts["bound"] += int(any(ids == (eid,) for ids in refs))
    return counts


def main() -> None:
    # 新的真实模型评测在 runner.py；保留原有公共函数与离线回放行为。
    if any(arg == "--live" for arg in sys.argv[1:]):
        from rag.generator.eval.runner import cli_main

        cli_main(sys.argv[1:])
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="调用真实模型运行完整评测")
    args = parser.parse_args()
    client = None
    print("离线固定响应回放，仅检查流程，不代表模型准确率")
    total = Counter()
    for line in CASES.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        try:
            result = run_case(case, client)
        except GenerationError as exc:
            print(case["id"], str(exc))
            total["errors"] += 1
            result = None
        row = score(case, result)
        total.update(row)
        if not row["status"] or row["bound"] != row["references"]:
            print(case["id"], "未匹配预期", dict(row))
    print(f"状态 {total['status']}/{total['total']}，数字 {total['matched']}/{total['numbers']}，"
          f"证据对应 {total['bound']}/{total['references']}，"
          f"拒答 {total['refused']}/{total['negative']}，"
          f"误拒 {total['false_refusal']}/{total['positive']}，异常 {total['errors']}")
    if total["errors"] or total["status"] != total["total"] or total["bound"] != total["references"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
