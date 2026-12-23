"""固定 P3 计划，沿用原始 12 题和三组串行对照。"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from shutil import copyfile

from agent.eval.eval_executor import execute
from agent.executor.executor import execute_plan
from agent.planner.schema import PlanningResult
from config.settings import load_settings
from graph.deps import Dependencies

ROOT = Path(__file__).parent
BASE = ROOT/"results"/"execution_p3_v2"


def run_case(row):
    planning = PlanningResult.model_validate(row["planning"])
    records = []
    for n in ([3, 1] if row["benchmark"] else [3]):
        data = dict(id=row["id"], workers=n, status=planning.status)
        if planning.plan:
            deps = Dependencies.from_settings(load_settings())
            result = execute_plan(
                planning.plan, deps.pipeline(), replace(deps.limits, workers=n),
                prior_calls=planning.calls, prior_tokens=planning.tokens,
                elapsed=planning.elapsed_ms/1000)
            data.update(result.to_dict())
        records.append(data)
        print(row["id"], n, data["status"], [t["status"] for t in data.get("tasks", [])],
              flush=True)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    copyfile(BASE/"plans.jsonl", args.out/"plans.jsonl")
    copyfile(ROOT/"evidence_gold.json", args.out/"evidence_gold.json")
    if args.jobs == 1:
        execute(Dependencies.from_settings(load_settings()), args.out)
        return
    rows = (args.out/"plans.jsonl").read_text(encoding="utf8").splitlines()
    with (args.out/"results.jsonl").open("x", encoding="utf8") as f, ThreadPoolExecutor(2) as pool:
        for records in pool.map(run_case, map(json.loads, rows)):
            for data in records:
                print(json.dumps(data, ensure_ascii=False), file=f, flush=True)


if __name__ == "__main__":
    main()
