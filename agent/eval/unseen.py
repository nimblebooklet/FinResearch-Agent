"""在生产代码冻结后新增的独立问题。只保留首次执行结果。"""
import argparse
import hashlib
from pathlib import Path

from agent.eval.audit_accuracy import check_original
from agent.eval.eval_e2e import ROOT, SingleAgent, load_settings, read, save
from agent.eval.reliability import scope_match
from rag.retriever.base import load_chunks

OUT = ROOT/"results"/"reliability_v2"


def evaluate(run=False):
    for name, sha in read(OUT/"code_hashes.json").items():
        source = Path(name)
        snapshot = OUT/(source.name+".snapshot")
        if snapshot.exists():
            assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == sha
        if run or not snapshot.exists():
            assert hashlib.sha256(source.read_bytes()).hexdigest() == sha
    settings = load_settings()
    chunks = {item.chunk.chunk_id: item.chunk for item in load_chunks(settings.index_dir)}
    agent = SingleAgent.from_settings(settings) if run else None
    cases = read(OUT/"unseen.json")
    data = {}
    if run:
        (OUT/"unseen").mkdir(exist_ok=True)
    for i, case in enumerate(cases, 1):
        path = OUT/"unseen"/f"{i:02}.json"
        if not path.exists() and agent:
            try:
                result = agent.ask(case["query"]).to_dict()
            except Exception as exc:
                result = dict(query=case["query"], status="error", error=type(exc).__name__)
            save(path, result)
        row = read(path)
        check_original(row, chunks)
        data[str(i)] = scope_match(case, row)
        print(i, row["status"], data[str(i)])
    print(sum(data.values()), len(cases))
    result = OUT/"unseen_scores.json"
    if run and not result.exists():
        save(result, data)
    assert read(result) == data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    evaluate(parser.parse_args().run)
