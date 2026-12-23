import json

import pytest

from rag.generator import InvalidResponse, Status
from rag.generator.parser import parse_response


@pytest.mark.parametrize("raw", [
    None, "null", "[]", "说明文字\n{}", '{"status":1,"status":2}', "9" * 5000,
])
def test_malformed_input(raw):
    with pytest.raises(InvalidResponse):
        parse_response(raw)


@pytest.mark.parametrize("patch", [
    {"status": "ok"}, {"claims": []}, {"limitations": "无"}, {"page": 1},
    {"status": "partial"}, {"status": "ambiguous"}, {"status": "insufficient"},
    {"status": "insufficient", "limitations": ["无"]},
    {"status": "conflict", "limitations": ["矛盾"]},
    {"claims": [{"text": "无出处"}]},
    {"claims": [{"text": "[E999]伪引用", "evidence_ids": ["E3"]}]},
    {"claims": [{"text": "金额", "evidence_ids": []}]},
    {"claims": [{"text": "金额", "evidence_ids": ["E3", "E3"]}]},
])
def test_reject_invalid_fields_and_states(reply, patch):
    with pytest.raises(InvalidResponse):
        parse_response(json.dumps(json.loads(reply) | patch))


def operand_response(value):
    row = dict(company="公司", metric="净利润", period="2024年", value=value,
               unit="元", scope="合并", evidence_ids=["E1"])
    return json.dumps(dict(status="answered", operands=[row], limitations=[]))


@pytest.mark.parametrize("value", ["0", "−1,234.000", "(78.20)", "（9.10）", "10.00%"])
def test_preserve_financial_literals(value):
    result = parse_response(operand_response(value), operands=True)
    assert result.status == Status.ANSWERED and not result.claims
    assert result.operands[0].value == value
    assert value in result.answer and result.answer.endswith("[E1]")


@pytest.mark.parametrize("value", [12.3, None, "-", "1+2", "1,23", "12万元", "1e3"])
def test_reject_unusable_operands(value):
    with pytest.raises(InvalidResponse):
        parse_response(operand_response(value), operands=True)


def test_wrong_response_type(reply):
    with pytest.raises(InvalidResponse):
        parse_response(reply, operands=True)
    with pytest.raises(InvalidResponse):
        parse_response(operand_response("0"))


def test_unknown_unit_requires_explanation():
    data = json.loads(operand_response("100"))
    data["operands"][0]["unit"] = ""
    with pytest.raises(InvalidResponse, match="单位"):
        parse_response(json.dumps(data), operands=True)
    data.update(status="partial", limitations=["缺少单位。"])
    result = parse_response(json.dumps(data), operands=True)
    assert result.operands[0].unit == "" and result.status == Status.PARTIAL
