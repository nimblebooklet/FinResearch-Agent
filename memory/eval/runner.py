"""P6 80 场景真实模型评测：A 无记忆 / B 最近 6 轮窗口 / C 分层记忆。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CASE_FILE = Path(__file__).resolve().parent / "cases" / "scenarios.jsonl"
DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "memory_v1"
GROUP_DIR = {"A": "A_none_memory", "B": "B_window6", "C": "C_hierarchical"}


def load_cases(case_file: Path | None = None) -> list[dict]:
    path = Path(case_file) if case_file else CASE_FILE
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _short_result(result) -> dict:
    data = result.to_dict()
    return {
        "query": data.get("query"),
        "resolved_query": data.get("resolved_query"),
        "status": data.get("status"),
        "answer": data.get("answer"),
        "verified": data.get("verified"),
        "route": (data.get("decision") or {}).get("route"),
        "intent": (data.get("decision") or {}).get("intent"),
        "task": data.get("task"),
        "citations": len(data.get("citations") or []),
        "chat_calls": data.get("trace", {}).get("chat_calls"),
        "memory": data.get("memory"),
    }


def _make_c_service(store, user: str, settings, embedder):
    from memory.resolver import MemoryService

    return MemoryService(
        store,
        user,
        embedder=embedder,
        llm=None,
        use_embeddings=settings.memory_use_embeddings,
        window_turns=settings.memory_window_turns,
        max_themes=settings.memory_max_themes,
        max_semantics=settings.memory_max_semantics,
        max_episodes=settings.memory_max_episodes,
        max_messages=settings.memory_max_messages,
        max_context_tokens=settings.memory_max_context_tokens,
        max_extra_llm_calls=settings.memory_max_extra_llm_calls,
        default_session="default",
    )


def run_case(case: dict, group: str, base, settings, embedder, out: Path) -> dict:
    from graph.builder import SingleAgent
    from memory.store import MemoryStore
    from memory.window import WindowMemoryService

    out = Path(out)
    case_id = case["id"]
    db_path = out / "databases" / GROUP_DIR[group] / f"{case_id}.sqlite3"
    store = None
    services: dict[str, Any] = {}
    agents: dict[str, Any] = {}
    seen_users: list[str] = []
    prev_session: str | None = None
    case_start = perf_counter()
    turns_out: list[dict] = []
    turn_traces: list[dict | None] = []
    final_dict: dict = {}
    try:
        if group == "C":
            db_path.parent.mkdir(parents=True, exist_ok=True)
            if db_path.exists():
                db_path.unlink()
            store = MemoryStore(db_path)
        for turn in case["turns"]:
            user = turn.get("user", "u1")
            session = turn.get("session", "s1")
            query = turn["query"]
            doc_id = turn.get("doc_id")
            if group == "C" and prev_session is not None and session != prev_session:
                # 真正重新打开数据库连接，验证跨会话持久化。
                assert store is not None
                store.close()
                store = MemoryStore(db_path)
                services = {u: _make_c_service(store, u, settings, embedder) for u in seen_users}
                agents = {}
            if group == "A":
                if "A" not in agents:
                    agents["A"] = SingleAgent(replace(base, memory=None))
                agent = agents["A"]
                ask_session = None
            elif group == "B":
                if user not in services:
                    services[user] = WindowMemoryService(
                        user,
                        window_turns=settings.memory_window_turns,
                        max_context_tokens=settings.memory_max_context_tokens,
                    )
                if user not in agents:
                    agents[user] = SingleAgent(replace(base, memory=services[user]))
                agent = agents[user]
                ask_session = session
            else:
                if user not in seen_users:
                    seen_users.append(user)
                if user not in services:
                    services[user] = _make_c_service(store, user, settings, embedder)
                if user not in agents:
                    agents[user] = SingleAgent(replace(base, memory=services[user]))
                agent = agents[user]
                ask_session = session
            start = perf_counter()
            try:
                result = agent.ask(query, doc_id=doc_id, session_id=ask_session)
                wall_ms = round((perf_counter() - start) * 1000, 2)
                rd = result.to_dict()
                rd["wall_ms"] = wall_ms
                final_dict = rd
                short = _short_result(result)
                short["wall_ms"] = wall_ms
                short["session"] = session
                short["user"] = user
                trace = (result.memory or {}).get("trace") if result.memory else None
                turn_traces.append(trace)
            except Exception as exc:  # 单轮失败也保留原始输入/错误，继续后续轮次。
                wall_ms = round((perf_counter() - start) * 1000, 2)
                err = str(exc)[:1000]
                final_dict = {
                    "query": query,
                    "original_query": query,
                    "resolved_query": query,
                    "status": "error",
                    "answer": f"[eval-error] {type(exc).__name__}: {err}",
                    "verified": False,
                    "memory": None,
                    "wall_ms": wall_ms,
                }
                short = {
                    "query": query,
                    "resolved_query": query,
                    "status": "error",
                    "answer": final_dict["answer"],
                    "verified": False,
                    "wall_ms": wall_ms,
                    "session": session,
                    "user": user,
                    "memory": None,
                }
                turn_traces.append(None)
            turns_out.append(short)
            prev_session = session

        snapshot: dict[str, Any] = {"active_values": [], "users": {}}
        if group == "C":
            assert store is not None
            for user, svc in services.items():
                active = svc.list_memories()
                allm = svc.list_memories(include_inactive=True)
                snapshot["users"][user] = {
                    "active": active,
                    "all": allm,
                    "latest_trace": svc.get_memory_trace(),
                }
                snapshot["active_values"].extend(m["value"] for m in active)
        elif group == "B":
            for user, svc in services.items():
                snap = svc.memory_snapshot()
                snapshot["users"][user] = snap
                snapshot["active_values"].extend(snap.get("active_values", []))
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass

    from memory.eval.scorer import score_case

    score = score_case(case, final=final_dict, active_values=snapshot.get("active_values", []))
    return {
        "group": group,
        "case_id": case_id,
        "split": case["split"],
        "category": case["category"],
        "description": case.get("description", ""),
        "turns": turns_out,
        "final": final_dict,
        "score": score,
        "memory_snapshot": snapshot,
        "memory_trace": turn_traces[-1] if turn_traces else None,
        "turn_memory_traces": turn_traces,
        "wall_ms_total": round((perf_counter() - case_start) * 1000, 2),
    }


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_records(out: Path, cases: list[dict]) -> dict[str, list[dict]]:
    by_id = {c["id"]: c for c in cases}
    records: dict[str, list[dict]] = {"A": [], "B": [], "C": []}
    for group, dirname in GROUP_DIR.items():
        for path in sorted((out / dirname).glob("*.json")):
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if rec.get("case_id") in by_id:
                rec["case"] = by_id[rec["case_id"]]
                records[group].append(rec)
    return records


def write_summary(out: Path, cases: list[dict], case_file: Path | None = None) -> dict:
    from memory.eval.scorer import summarize

    records = load_records(out, cases)
    summary = summarize(records)
    summary["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    summary["groups_available"] = [g for g, rs in records.items() if rs]
    summary["splits_available"] = sorted(
        {r["case"]["split"] for rs in records.values() for r in rs}
    )
    summary["cases_file"] = str(case_file or CASE_FILE)
    summary["cases_sha256"] = hashlib.sha256(Path(case_file or CASE_FILE).read_bytes()).hexdigest()
    _save(out / "summary.json", summary)
    return summary


def run(
    split: str,
    groups: list[str],
    out: Path,
    workers: int,
    limit: int | None = None,
    ids: list[str] | None = None,
    case_file: Path | None = None,
) -> dict:
    from config.settings import load_settings
    from graph.deps import Dependencies
    from rag.embedding.api import ApiEmbedder

    settings = load_settings()
    cases = load_cases(case_file)
    case_hash = hashlib.sha256(Path(case_file or CASE_FILE).read_bytes()).hexdigest()
    if split != "all":
        cases = [c for c in cases if c["split"] == split]
    if ids:
        wanted = set(ids)
        cases = [c for c in cases if c["id"] in wanted]
    if limit is not None:
        cases = cases[:limit]
    base = Dependencies.from_settings(settings)
    embedder = None
    if settings.memory_use_embeddings and settings.has_embedding_key:
        try:
            embedder = ApiEmbedder(settings)
        except Exception as exc:
            print(f"[warn] embedding unavailable: {exc}", file=sys.stderr)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for group in groups:
        todo = [c for c in cases if not (out / GROUP_DIR[group] / f"{c['id']}.json").exists()]
        print(
            f"[{group}] {len(cases)} cases, {len(todo)} to run, workers={workers}",
            file=sys.stderr,
            flush=True,
        )
        if not todo:
            continue
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {
                pool.submit(run_case, c, group, base, settings, embedder, out): c for c in todo
            }
            for i, fut in enumerate(as_completed(futures), 1):
                case = futures[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    print(
                        f"[{group}] {case['id']} ERROR {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    rec = {
                        "group": group,
                        "case_id": case["id"],
                        "split": case["split"],
                        "category": case["category"],
                        "final": {
                            "status": "error",
                            "answer": str(exc),
                            "resolved_query": case["turns"][-1]["query"],
                            "query": case["turns"][-1]["query"],
                            "memory": None,
                        },
                        "turns": [],
                        "score": {
                            "final_pass": False,
                            "final_fail": True,
                            "issues": [str(exc)],
                        },
                        "turn_memory_traces": [],
                    }
                rec["cases_sha256"] = case_hash
                _save(out / GROUP_DIR[group] / f"{case['id']}.json", rec)
                s = rec["score"]
                print(
                    f"[{group}] {i}/{len(todo)} {case['id']} "
                    f"{'PASS' if s.get('final_pass') else 'FAIL'} "
                    f"{','.join(s.get('issues', [])[:3])}",
                    file=sys.stderr,
                    flush=True,
                )
    summary = write_summary(out, load_cases(case_file), case_file)
    print(
        json.dumps(
            {
                g: {
                    k: v
                    for k, v in m.items()
                    if k
                    in (
                        "n",
                        "final_task_pass_rate",
                        "context_completion_accuracy",
                        "memory_state_rate",
                        "wrong_inheritance_rate",
                        "safety_pollution",
                        "avg_wall_ms",
                        "avg_context_tokens",
                        "total_memory_extra_llm_calls",
                    )
                }
                for g, m in summary["groups"].items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["all", "dev", "holdout"], default="all")
    p.add_argument("--groups", default="A,B,C")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--cases", help="替代默认 scenarios.jsonl 的冻结场景文件")
    args = p.parse_args()
    groups = [g.strip().upper() for g in args.groups.split(",") if g.strip()]
    run(
        args.split,
        groups,
        Path(args.out),
        args.workers,
        args.limit,
        args.ids,
        Path(args.cases) if args.cases else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
