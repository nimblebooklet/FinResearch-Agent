"""在原始上游结果上核对优先级与局限提示修正，独立保存，绝不替换在线成绩。"""
import hashlib
from collections import Counter
from types import SimpleNamespace as NS

from agent.eval.eval_e2e import ROOT, SingleAgent, load_settings, read, save
from agent.eval.reliability import inputs, scope_match
from agent.eval.score_e2e import judge
from agent.eval.unseen import OUT
from agent.planner.priorities import classify
from agent.report.package import package
from agent.report.schema import Draft
from agent.report.writer import finish


def replay():
    output = OUT/"offline"
    output.mkdir(exist_ok=True)
    stats = Counter()
    changed = []
    gold = read(ROOT/"e2e_gold.json")["cases"]
    for i, spec in gold.items():
        row = read(OUT/"full"/f"{int(i):02}.json")
        if not row.get("report"):
            continue
        plan = row["research_plan"]
        requirements = [NS(**r) for r in plan["evidence_requirements"]]
        plan["requested_metrics"] = classify(row["query"], requirements)
        plan["evidence_requirements"] = [vars(r) for r in requirements]
        pack = package(row)
        old = row["report"]
        draft = Draft(summary=old["summary"], sections=old["sections"])
        report = finish(pack, draft, old["usage"])
        assert report["render_verified"] and report["evidence"].keys() == old["evidence"].keys()
        new = dict(row, report=report, answer=report["markdown"])
        for key in ("covered", "required", "automatic"):
            assert judge(new, spec)[key] == judge(row, spec)[key], (i, key)
        if old["coverage"] != report["coverage"] or old["limitations"] != report["limitations"]:
            changed.append(i)
        if i == "5":
            assert "相差0.01万元" in new["answer"] and "请补充2018年三列" not in new["answer"]
            example = output/"inventory.md"
            if not example.exists():
                example.write_text(new["answer"]+"\n", encoding="utf8")
        stats.update(c["status"] for c in report["coverage"])
    agent = SingleAgent.from_settings(load_settings())
    for c in inputs()+read(OUT/"unseen.json"):
        row = agent.ask(c["query"]).to_dict()
        assert row["trace"]["chat_calls"] == 0 and scope_match(c, row), c
        stats["scope_pass"] += 1
    data = dict(stats=dict(stats), changed=changed, hashes={
        f: hashlib.sha256((ROOT.parents[1]/f).read_bytes()).hexdigest()
        for f in read(OUT/"code_hashes.json")})
    print(stats, "changes", changed)
    if not (output/"audit.json").exists():
        save(output/"audit.json", data)
    assert read(output/"audit.json") == data


if __name__ == "__main__":
    replay()
