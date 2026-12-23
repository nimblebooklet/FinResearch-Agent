"""解析单个 JSON 对象，仅负责格式与状态约束。"""

from __future__ import annotations

import json
import re
from typing import Any

from rag.generator.base import Claim, GeneratedAnswer, InvalidResponse, Operand, Status

_OPERAND_FIELDS = ("company", "metric", "period", "value", "unit", "scope")
_NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_VALUE = re.compile(rf"(?:[+\-−]?{_NUMBER}|\({_NUMBER}\)|（{_NUMBER}）)[%％]?")
_INLINE_ID = re.compile(r"[\[【［]\s*E\s*[0-9]", re.IGNORECASE)


def _object(pairs: list[tuple[str, Any]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise InvalidResponse("JSON 中存在重复字段")
    return fields


def _fields(data: Any, required: set[str]) -> None:
    if not isinstance(data, dict) or set(data) != required:
        raise InvalidResponse("对象须且仅须包含 " + ", ".join(sorted(required)))


def _text(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not value.strip() and not allow_empty):
        raise InvalidResponse(f"{name} 必须是字符串且必填内容不能为空")
    if _INLINE_ID.search(value):
        raise InvalidResponse("引用只能放在 evidence_ids，正文中不要写引用标记")
    return value.strip()


def _ids(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise InvalidResponse("每条结论或操作数必须含非空的 evidence_ids 数组")
    ids = tuple(_text(v, "evidence_id") for v in value)
    if len(set(ids)) != len(ids):
        raise InvalidResponse("同一个 evidence_ids 数组内存在重复编号")
    return ids


def _claim(row: Any) -> Claim:
    _fields(row, {"text", "evidence_ids"})
    return Claim(_text(row["text"], "text"), _ids(row["evidence_ids"]))


def _operand(row: Any) -> Operand:
    _fields(row, {*_OPERAND_FIELDS, "evidence_ids"})
    fields = {
        k: _text(row[k], k, allow_empty=k in ("company", "scope", "period", "unit"))
        for k in _OPERAND_FIELDS
    }
    if not _VALUE.fullmatch(fields["value"]):
        raise InvalidResponse("value 必须是原始十进制数值字符串，可含千分位、符号和百分号")
    return Operand(**fields, evidence_ids=_ids(row["evidence_ids"]))


def parse_response(raw: str, *, operands: bool = False) -> GeneratedAnswer:
    if not isinstance(raw, str):
        raise InvalidResponse("回复必须是 JSON 文本")
    try:
        data = json.loads(raw, object_pairs_hook=_object)
    except InvalidResponse:
        raise
    except (ValueError, RecursionError) as exc:
        raise InvalidResponse("请只返回一个合法的 JSON 对象，不要使用 Markdown 围栏") from exc
    key = "operands" if operands else "claims"
    _fields(data, {"status", key, "limitations"})
    try:
        status = Status(data["status"])
    except (TypeError, ValueError) as exc:
        raise InvalidResponse("status 不在允许的五种状态内") from exc
    rows = data[key]
    if not isinstance(rows, list) or not isinstance(data["limitations"], list):
        raise InvalidResponse(f"{key} 和 limitations 必须是数组")
    limitations = tuple(_text(v, "limitations") for v in data["limitations"])
    if status != Status.ANSWERED and not limitations:
        raise InvalidResponse("未完整作答时必须在 limitations 说明原因")
    if status in (Status.ANSWERED, Status.PARTIAL) and not rows:
        raise InvalidResponse(f"answered 或 partial 必须有 {key}")
    if status == Status.INSUFFICIENT and rows:
        raise InvalidResponse(f"insufficient 时 {key} 必须为空")
    if status == Status.CONFLICT and len(rows) < 2:
        raise InvalidResponse("conflict 须分别列出至少两项有引用的冲突内容")
    values = tuple(_operand(row) for row in rows) if operands else ()
    if not limitations and any(
        not all((v.company, v.period, v.unit, v.scope)) for v in values
    ):
        raise InvalidResponse("操作数的公司、期间、单位或口径缺失时，须在 limitations 中说明")
    return GeneratedAnswer(
        status=status,
        claims=() if operands else tuple(_claim(row) for row in rows),
        operands=values,
        limitations=limitations,
    )
