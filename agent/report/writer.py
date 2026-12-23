import json
from copy import copy
from dataclasses import asdict
from time import monotonic

from pydantic import ValidationError

from agent.report.coverage import check_render
from agent.report.package import package
from agent.report.prompt import INPUT_LIMIT, OUTPUT_LIMIT, messages
from agent.report.renderer import fallback, render
from agent.report.schema import Claim, Draft, Selection
from agent.report.validator import validate
from llm.client import ChatClient


def generate(pack, factory, usage, limits, deadline):
    stats = dict(calls=0, tokens=0, unknown_usage=0, reason="")
    for i in range(2):
        prompt = messages(pack, repair=bool(i))
        size = sum(len(m["content"].encode()) for m in prompt)+128
        remaining = deadline-monotonic()
        if (remaining < 1 or usage["calls"]+i >= limits["calls"] or size > INPUT_LIMIT
                or usage["tokens"]+stats["tokens"]+size+OUTPUT_LIMIT > limits["tokens"]
                or usage.get("unknown_usage") or stats["unknown_usage"]):
            stats["reason"] = "budget"
            break
        info = {}
        try:
            client = copy(factory())
            if isinstance(client, ChatClient):
                client.max_retries = 1
                client.timeout = min(client.timeout, remaining)
            stats["calls"] += 1
            raw = client.generate_text(prompt, temperature=0, max_tokens=OUTPUT_LIMIT,
                                       direct=True, stats=info)
        except (ValueError, RuntimeError, OSError, TypeError, AttributeError):
            stats["reason"] = "api"
            break
        finally:
            if stats["calls"] > i:
                if None in (info.get("prompt_tokens"), info.get("completion_tokens")):
                    stats["unknown_usage"] += 1
                else:
                    stats["tokens"] += info["prompt_tokens"]+info["completion_tokens"]
        if monotonic() >= deadline:
            stats["reason"] = "timeout"
            break
        try:
            selection = Selection.model_validate_json(raw)
            choices = {c["index"]: Claim(text=c["text"], ids=c["ids"])
                       for c in json.loads(prompt[1]["content"])["candidates"]}
            draft = Draft(summary=[choices[n] for n in selection.summary],
                          sections={k: [choices[n] for n in ns]
                                    for k, ns in selection.sections.items()})
        except (ValidationError, KeyError):
            stats["reason"] = "format"
            continue
        stats["reason"] = ""
        return draft, stats
    return None, stats


def finish(pack, draft, stats, audit=False):
    approved, mode, rejected = validate(pack, draft)
    markdown = render(pack, approved, mode, rejected)
    if not check_render(pack, markdown):
        approved, mode = fallback(pack), "fallback"
        markdown = render(pack, approved, mode, rejected)
    result = dict(mode=mode, usage=stats, rejected=rejected,
                  coverage=pack.coverage, render_verified=check_render(pack, markdown),
                  evidence={k: asdict(v) for k, v in pack.items.items()},
                  limitations=pack.gaps, **approved.model_dump(),
                  markdown=markdown)
    if audit:
        result["draft_markdown"] = render(pack, draft or fallback(pack),
                                          "llm" if draft else "fallback")
    return result


def replay(row, settings):
    if not row.get("tasks") or not row["trace"]["verified"] or row["status"] == "error":
        return row
    pack = package(row)
    if not pack.items:
        return row
    trace = row["trace"]
    limits = row["summary"]["limits"]
    deadline = monotonic()+limits["timeout"]-sum(s["elapsed_ms"] for s in trace["steps"])/1000
    draft, stats = generate(pack, lambda: ChatClient(
        settings.llm_base_url, settings.api_key, settings.llm_model
    ), row["summary"]["usage"], limits, deadline)
    report = finish(pack, draft, stats, audit=True)
    trace["chat_calls"] += stats["calls"]
    trace["report"] = stats
    return dict(row, answer=report["markdown"], report=report)
