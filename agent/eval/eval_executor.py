"""分阶段评测，串行与并行使用同一份计划，独立的证据池。"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent.router.rules import rules
from agent.router.schema import RouterInput
from config.settings import load_settings
from graph.deps import Dependencies


def make_plans(deps, out):
    planner = deps.planner()

    def prepare(row):
        query = row["query"]
        result = planner.run(query, rules(RouterInput(query, mode="deep")))
        return dict(**row, planning=result.model_dump())

    cases = Path(__file__).with_name("execution_cases.jsonl").read_text(encoding="utf8")
    with (out/"plans.jsonl").open("x", encoding="utf8") as f, ThreadPoolExecutor(3) as pool:
        for r in pool.map(prepare, map(json.loads, cases.splitlines())):
            print(json.dumps(r, ensure_ascii=False), file=f, flush=True)
            print(r["id"], r["planning"]["status"], flush=True)


def execute(deps, out):
    from dataclasses import replace

    from agent.executor.executor import execute_plan
    from agent.planner.schema import PlanningResult

    plans = [json.loads(s) for s in (out/"plans.jsonl").read_text(encoding="utf8").splitlines()]
    with (out/"results.jsonl").open("x", encoding="utf8") as f:
        for row in plans:
            planning = PlanningResult.model_validate(row["planning"])
            for n in ([3, 1] if row["benchmark"] else [3]):
                data = dict(id=row["id"], workers=n, status=planning.status)
                if planning.plan:
                    pipeline = Dependencies.from_settings(load_settings()).pipeline()
                    result = execute_plan(
                        planning.plan, pipeline, replace(deps.limits, workers=n),
                        prior_calls=planning.calls, prior_tokens=planning.tokens,
                        elapsed=planning.elapsed_ms/1000)
                    data.update(result.to_dict())
                print(json.dumps(data, ensure_ascii=False), file=f, flush=True)
                print(row["id"], n, data["status"], [t["status"] for t in data.get("tasks", [])],
                      flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    deps = Dependencies.from_settings(load_settings())
    if args.prepare:
        args.out.mkdir(parents=True, exist_ok=False)
        make_plans(deps, args.out)
    else:
        execute(deps, args.out)


if __name__ == "__main__":
    main()
