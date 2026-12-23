"""一次初始规划，最多一次带校验反馈的修复。"""

import json
from http.client import HTTPException
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from agent.planner.domain import Context, catalog
from agent.planner.schema import Draft, PlanningResult
from agent.planner.validator import compile_plan, subjects
from llm.client import ChatClient

PROMPT = (Path(__file__).parents[1] / "prompts/planner.md").read_text(encoding="utf8")


class Planner:
    def __init__(self, client, titles, *, temperature=0.1, max_tokens=3072):
        self.client = client
        self.titles = titles
        self.temperature = temperature
        self.max_tokens = max_tokens

    @classmethod
    def from_settings(cls, settings):
        client = ChatClient(
            settings.llm_base_url, settings.api_key, settings.planner_model or settings.llm_model,
            timeout=settings.planner_timeout, max_retries=1,
        )
        return cls(client, catalog(settings.index_dir),
                   temperature=settings.planner_temperature, max_tokens=settings.planner_max_tokens)

    def run(self, query, decision, doc_id=None, *, audit=None):
        start = perf_counter()
        result = PlanningResult(status="failed")
        try:
            ctx = Context.build(query, decision, self.titles, doc_id)
        except ValueError as exc:
            return PlanningResult(status="clarify", message=str(exc))
        if not ctx.titles:
            return PlanningResult(status="missing_documents", message="指定范围内没有文档。")
        messages = [{"role": "system", "content": PROMPT},
                    {"role": "user", "content": json.dumps(ctx.prompt_data(), ensure_ascii=False)}]
        for _ in range(2):
            result.calls += 1
            try:
                raw, usage = self.client.classify(
                    messages, temperature=self.temperature, max_tokens=self.max_tokens,
                )
            except (RuntimeError, ValueError, OSError, HTTPException):
                result.errors.append("规划服务请求失败")
                break
            if isinstance(usage, dict) and type(usage.get("total_tokens")) is int:
                result.tokens += usage["total_tokens"]
            if audit is not None:
                audit.append(raw)
            try:
                draft = Draft.model_validate_json(raw)
                companies, missing = subjects(ctx, draft)
                if not companies:
                    result.status = "clarify"
                    result.message = "请说明要研究的公司或指定文档。"
                elif companies == missing:
                    result.status = "missing_documents"
                    result.message = "当前目录未匹配到文档：" + "、".join(missing)
                else:
                    result.plan = compile_plan(ctx, draft, companies, missing)
                    result.status = "planned"
                break
            except ValidationError as exc:
                details = [f"{e['loc']} {e['type']}" for e in exc.errors()[:4]]
                error = "结构错误 " + "，".join(details)
            except ValueError as exc:
                error = str(exc)
            result.errors.append(error)
            messages = [*messages, {"role": "assistant", "content": str(raw)[:6000]},
                        {"role": "user", "content": "请按校验反馈修复并重发完整 JSON。" + error}]
        if result.status == "failed":
            result.message = "研究计划生成或校验失败。"
        result.elapsed_ms = round((perf_counter() - start)*1000, 2)
        return result
