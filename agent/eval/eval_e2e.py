"""按题独立写入，断点恢复永不重试已有结果。"""
import argparse
import hashlib
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from config.settings import load_settings
from graph.builder import SingleAgent

ROOT = Path(__file__).parent
OUT = ROOT/"results"/"agent_e2e_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    if path.exists():
        raise FileExistsError(path)
    temp.rename(path)


def cases():
    return [json.loads(s) for s in (ROOT/"e2e_cases.jsonl").read_text(encoding="utf8").splitlines()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["baseline", "holdout", "paired"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    folder = args.out/args.stage
    folder.mkdir(parents=True, exist_ok=True)
    manifest = args.out/"freeze.json"
    hashes = {n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
              for n in ("e2e_cases.jsonl", "e2e_gold.json",
                        "score_evidence.py", "score_executor.py")}
    if not manifest.exists():
        save(manifest, hashes)
    if read(manifest) != hashes:
        raise ValueError("题集或基准已改变")
    settings = load_settings()

    def run(case):
        name = f"{case['id']:02}.json"
        target = folder/name
        if target.exists() or (args.stage == "holdout" and not case["holdout"]):
            return
        start = perf_counter()
        try:
            if args.stage == "paired":
                from agent.report.writer import replay
                data = replay(read(args.out/"baseline"/name), settings)
            else:
                agent = SingleAgent.from_settings(settings)
                kwargs = ({"reports": args.stage != "baseline"}
                          if "reports" in inspect.signature(agent.ask).parameters else {})
                data = agent.ask(case["query"], **kwargs).to_dict()
        except Exception as exc:
            data = dict(query=case["query"], status="error", error=type(exc).__name__)
        data["wall_ms"] = round((perf_counter()-start)*1000)
        save(target, data)
        print(name, data["status"], data.get("trace", {}).get("route"), flush=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run, cases()))


if __name__ == "__main__":
    main()
