"""只运行路由层。在线评测可能产生对话 API 费用。"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

from agent.router.schema import RouterInput
from agent.supervisor import decide
from config.settings import load_settings
from graph.deps import Dependencies


def evaluate(row, deps):
    start = perf_counter()
    d = decide(RouterInput(row["query"]), deps.router,
               deps.router_temperature, deps.router_max_tokens)
    return {**row, "route": d.route, "source": d.source, "intent": d.intent,
            "calls": d.calls, "tokens": d.tokens, "reason": d.reason_code,
            "ms": round(1000 * (perf_counter() - start), 2)}


def summarize(rows):
    deep = [r for r in rows if r["expected"] == "deep_research"]
    simple = [r for r in rows if r["group"] in ("chat", "fact", "calc")]
    reports = [r for r in rows if r["group"] == "report"]
    api = [r for r in rows if r["calls"]]
    wrong = [r for r in rows if r["expected"] != r["route"]]
    return {
        "total": len(rows), "correct": len(rows)-len(wrong),
        "accuracy": 1-len(wrong)/len(rows),
        "deep_recall": 1-sum(r in wrong for r in deep)/len(deep),
        "reports_correct": sum(r not in wrong for r in reports),
        "simple_to_deep": sum(r["route"] == "deep_research" for r in simple)/len(simple),
        "invalid": sum(r["route"] not in ("chat","fast","deep_research","clarify") for r in rows),
        "rule_hits": sum(r["source"] == "rule" for r in rows),
        "fallback": sum(r["source"] == "fallback" for r in rows),
        "calls": sum(r["calls"] for r in rows), "max_calls": max(r["calls"] for r in rows),
        "api_mean_ms": round(mean(r["ms"] for r in api), 2) if api else None,
        "known_tokens": sum(r["tokens"] or 0 for r in api),
        "unknown_usage": sum(r["tokens"] is None for r in api),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    cases = Path(__file__).with_name("routing_cases.jsonl").read_text(encoding="utf8")
    deps = Dependencies.from_settings(load_settings())
    out.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=2) as workers:
        rows = list(workers.map(lambda s: evaluate(json.loads(s), deps), cases.splitlines()))
    data = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows)
    (out / "results.jsonl").write_text(data, encoding="utf8")
    summary = json.dumps(summarize(rows), indent=2)
    (out / "summary.json").write_text(summary, encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
