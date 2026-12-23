"""本地财报索引的单轮问答入口。"""

import argparse
import json
import sys
from dataclasses import replace

from config.settings import load_settings
from rag.pipeline import PipelineError, RAGPipeline
from rag.retriever import load_chunks
from rag.router import Task


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="财报单轮问答")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("docs", help="列出本地索引中的文档")
    for name, help_text in (("ask", "直接调用 RAG"), ("agent", "单 Agent 自动分流与校验")):
        ask = commands.add_parser(name, help=help_text)
        ask.add_argument("query")
        if name == "agent":
            modes = ask.add_mutually_exclusive_group()
            modes.add_argument("--mode", choices=["auto", "fast", "deep"], default="auto")
            modes.add_argument("--react", action="store_true", help="启用模型工具决策循环")
            ask.add_argument("--plan-only", action="store_true", help="只生成计划与报告大纲")
            ask.add_argument("--workers", type=int, help="降低深度研究并发数，1 为串行")
            ask.add_argument("--memory", action="store_true", help="启用 P6 持久化分层记忆")
            ask.add_argument("--user-id", default="local-user", help="记忆宿主绑定的用户 ID")
            ask.add_argument("--session-id", help="多轮会话 ID；同一 ID 复用短期上下文")
        ask.add_argument("--task", choices=["auto", *Task], default="auto")
        ask.add_argument("--doc-id", help="只检索指定文档")
        ask.add_argument("--json", action="store_true", help="输出结构化结果及引用原文")
        ask.add_argument("--trace", action="store_true", help="另在标准错误输出诊断信息")
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        if args.command == "docs":
            docs = {c.doc_id: c.doc_title for c in load_chunks(settings.index_dir)}
            for doc_id, title in docs.items():
                print(doc_id, title)
            return 0
        if args.command == "agent":
            from graph.builder import SingleAgent
            from graph.deps import Dependencies

            if getattr(args, "memory", False):
                from memory.resolver import MemoryService
                base = Dependencies.from_settings(settings)
                service = MemoryService.from_settings(
                    settings, args.user_id, default_session=args.session_id or "default",
                )
                pipe = SingleAgent(replace(base, memory=service))
            else:
                pipe = SingleAgent.from_settings(settings)
        else:
            pipe = RAGPipeline.from_settings(settings)
        options = {"react": True} if getattr(args, "react", False) else {}
        if getattr(args, "workers", None) is not None:
            options["workers"] = args.workers
        if getattr(args, "plan_only", False):
            options["plan_only"] = True
        if getattr(args, "mode", "auto") != "auto":
            options["mode"] = args.mode
        if getattr(args, "memory", False):
            options["session_id"] = args.session_id or "default"
        result = pipe.ask(args.query, task=args.task, doc_id=args.doc_id, **options)
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False))
        else:
            print(f"[{result.status}] {result.answer}")
            for ref in result.citations:
                pages = sorted({s.page for s in ref.spans} or {ref.page})
                print(f"[{ref.evidence_id}] {ref.doc_title} 第{'、'.join(map(str, pages))}页"
                      f" · {ref.section} · {ref.chunk_id}")
        if args.trace:
            print(json.dumps(result.to_dict()["trace"], ensure_ascii=False), file=sys.stderr)
        return 1 if result.status == "error" else 0
    except (PipelineError, RuntimeError, ValueError, OSError) as exc:
        message = (str(exc) if isinstance(exc, (PipelineError, ValueError))
                   else "请检查本地索引和配置")
        if getattr(args, "json", False):
            print(json.dumps({"status": "error", "error": message}, ensure_ascii=False))
        else:
            print(message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
