"""只回放确定性比较检查，原在线记录和已生成的下游文本保持原样。"""
import argparse
import json
from pathlib import Path

from agent.eval.score_evidence import read
from agent.evidence.recovery import contradicts
from rag.calculator import RATIOS
from rag.generator import Claim, Operand


def audit(folder):
    records = []
    for row in read(folder/"results.jsonl"):
        for task in row.get("tasks", []):
            pairs = [tuple(Operand(**x) for x in p["operands"]) for p in task["results"]
                     if p["calculation"] and p["calculation"]["operation"] in RATIOS]
            for index, part in enumerate(task["results"]):
                for n, claim in enumerate(part["claims"]):
                    if any(contradicts(Claim(**claim), ops) for ops in pairs):
                        records.append(dict(case=row["id"], workers=row["workers"],
                                            task=task["task_id"], part=index, claim=n,
                                            remove=claim, dependents=[
                                                t["task_id"] for t in row["tasks"]
                                                if task["task_id"] in t["depends_on"]]))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out
    with (path/"comparison_audit.json").open("x", encoding="utf8") as f:
        json.dump(audit(path), f, ensure_ascii=False, indent=2)
