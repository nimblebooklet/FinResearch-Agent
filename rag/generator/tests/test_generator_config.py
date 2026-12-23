"""Generator 输出预算、空回复恢复与有限重试的离线测试。"""

from __future__ import annotations

import io
import json
from unittest.mock import Mock

import pytest

from config.settings import Settings, load_settings
from llm.client import ChatClient
from rag.generator import EvidenceGenerator, GenerationError, InvalidResponse, Status


def _operand_reply() -> str:
    return json.dumps({
        "status": "answered",
        "operands": [{
            "company": "示例公司", "metric": "存货", "period": "2024年末",
            "value": "125.34", "unit": "万元", "scope": "合并", "evidence_ids": ["E3"],
        }],
        "limitations": [],
    }, ensure_ascii=False)


def test_settings_generator_budget_defaults_and_env(tmp_path, monkeypatch) -> None:
    assert Settings().generator_max_tokens == 3072
    assert Settings().generator_empty_retry_max_tokens == 4096
    monkeypatch.setenv("GENERATOR_MAX_TOKENS", "3000")
    monkeypatch.setenv("GENERATOR_EMPTY_RETRY_MAX_TOKENS", "5000")
    settings = load_settings(root=tmp_path)
    assert settings.generator_max_tokens == 3000
    assert settings.generator_empty_retry_max_tokens == 5000


@pytest.mark.parametrize("kwargs", [
    {"generator_max_tokens": 0},
    {"generator_max_tokens": True},
    {"generator_empty_retry_max_tokens": 0},
    {"generator_empty_retry_max_tokens": False},
    {"generator_max_tokens": 4096, "generator_empty_retry_max_tokens": 3072},
])
def test_settings_reject_invalid_generator_budgets(kwargs) -> None:
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_generator_defaults_and_custom_budgets() -> None:
    assert EvidenceGenerator(Mock()).empty_retry_max_tokens == 4096
    high = EvidenceGenerator(Mock(), max_tokens=5000)
    assert high.max_tokens == 5000 and high.empty_retry_max_tokens == 5000
    custom = EvidenceGenerator(Mock(), max_tokens=1000, empty_retry_max_tokens=1500)
    assert custom.max_tokens == 1000 and custom.empty_retry_max_tokens == 1500
    with pytest.raises(ValueError):
        EvidenceGenerator(Mock(), max_tokens=1000, empty_retry_max_tokens=999)
    with pytest.raises(ValueError):
        EvidenceGenerator(Mock(), empty_retry_max_tokens=True)


def test_default_budget_is_sent_to_client(context, reply) -> None:
    client = Mock()
    client.chat.return_value = reply
    result = EvidenceGenerator(client).generate_fact(context.query, context)
    assert result.status == Status.ANSWERED
    assert client.chat.call_args.kwargs["max_tokens"] == 3072


@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_empty_then_valid_uses_original_messages_and_higher_budget(context, reply, blank) -> None:
    client = Mock()
    client.chat.side_effect = [blank, reply]
    result = EvidenceGenerator(client).generate_fact(context.query, context)
    assert result.status == Status.ANSWERED
    assert client.chat.call_count == 2
    first, second = client.chat.call_args_list
    assert first.kwargs["max_tokens"] == 3072
    assert second.kwargs["max_tokens"] == 4096
    assert first.args[0] == second.args[0]
    assert "需要修正" not in str(second)


@pytest.mark.parametrize("blank", ["", " \n "])
def test_two_empty_replies_raise_without_third_call(context, blank) -> None:
    client = Mock()
    client.chat.return_value = blank
    with pytest.raises(GenerationError, match="连续两次") as excinfo:
        EvidenceGenerator(client).generate_fact(context.query, context)
    assert isinstance(excinfo.value.__cause__, InvalidResponse)
    assert client.chat.call_count == 2
    assert [c.kwargs["max_tokens"] for c in client.chat.call_args_list] == [3072, 4096]
    assert client.chat.call_args_list[0].args[0] == client.chat.call_args_list[1].args[0]


def test_empty_then_invalid_does_not_get_a_third_call(context) -> None:
    client = Mock()
    client.chat.side_effect = ["", "bad-json"]
    with pytest.raises(GenerationError, match="空回复重试后"):
        EvidenceGenerator(client).generate_fact(context.query, context)
    assert client.chat.call_count == 2
    assert [c.kwargs["max_tokens"] for c in client.chat.call_args_list] == [3072, 4096]
    assert "需要修正" not in str(client.chat.call_args_list[1])


def test_invalid_then_valid_uses_format_repair_with_retry_budget(context, reply) -> None:
    client = Mock()
    client.chat.side_effect = ["bad-json", reply]
    result = EvidenceGenerator(client).generate_fact(context.query, context)
    assert result.status == Status.ANSWERED
    first, second = client.chat.call_args_list
    assert first.kwargs["max_tokens"] == 3072
    assert second.kwargs["max_tokens"] == 4096
    assert "需要修正" in second.args[0][0]["content"]


def test_invalid_then_empty_fails_without_third_call(context) -> None:
    client = Mock()
    client.chat.side_effect = ["bad-json", ""]
    with pytest.raises(GenerationError, match="格式修复后返回空回复"):
        EvidenceGenerator(client).generate_fact(context.query, context)
    assert client.chat.call_count == 2
    assert [c.kwargs["max_tokens"] for c in client.chat.call_args_list] == [3072, 4096]


def test_missing_limitations_then_valid_repairs_with_retry_budget(context, reply) -> None:
    missing_limitations = json.dumps({
        "status": "answered",
        "claims": json.loads(reply)["claims"],
    }, ensure_ascii=False)
    client = Mock()
    client.chat.side_effect = [missing_limitations, reply]
    result = EvidenceGenerator(client).generate_fact(context.query, context)
    assert result.status == Status.ANSWERED
    first, second = client.chat.call_args_list
    assert first.kwargs["max_tokens"] == 3072
    assert second.kwargs["max_tokens"] == 4096
    assert "需要修正" in second.args[0][0]["content"]
    assert "limitations" in second.args[0][0]["content"]


def test_missing_limitations_then_empty_fails_with_two_calls(context, reply) -> None:
    """覆盖 dom_analysis_09/B 冒烟形态：首答合法 JSON 缺 limitations，第二次为空。"""
    missing_limitations = json.dumps({
        "status": "answered",
        "claims": json.loads(reply)["claims"],
    }, ensure_ascii=False)
    client = Mock()
    client.chat.side_effect = [missing_limitations, ""]
    with pytest.raises(GenerationError, match="格式修复后返回空回复") as excinfo:
        EvidenceGenerator(client).generate_fact(context.query, context)
    assert isinstance(excinfo.value.__cause__, InvalidResponse)
    assert client.chat.call_count == 2
    assert [c.kwargs["max_tokens"] for c in client.chat.call_args_list] == [3072, 4096]


def test_nonempty_invalid_twice_stops_at_two_calls(context) -> None:
    client = Mock()
    client.chat.side_effect = ["bad-json", "still-bad"]
    with pytest.raises(GenerationError, match="修复一次后"):
        EvidenceGenerator(client).generate_fact(context.query, context)
    assert client.chat.call_count == 2
    assert [c.kwargs["max_tokens"] for c in client.chat.call_args_list] == [3072, 4096]


def test_custom_format_repair_uses_configured_retry_budget(context, reply) -> None:
    client = Mock()
    client.chat.side_effect = ["bad-json", reply]
    generator = EvidenceGenerator(client, max_tokens=1200, empty_retry_max_tokens=2400)
    assert generator.generate_fact(context.query, context).status == Status.ANSWERED
    assert [c.kwargs["max_tokens"] for c in client.chat.call_args_list] == [1200, 2400]


def test_empty_then_transport_error_does_not_trigger_third_call(context) -> None:
    client = Mock()
    client.chat.side_effect = ["", TimeoutError()]
    with pytest.raises(GenerationError, match="调用失败") as excinfo:
        EvidenceGenerator(client).generate_fact(context.query, context)
    assert isinstance(excinfo.value.__cause__, TimeoutError)
    assert client.chat.call_count == 2
    assert [c.kwargs["max_tokens"] for c in client.chat.call_args_list] == [3072, 4096]


def test_transport_error_has_no_generation_retry(context) -> None:
    client = Mock()
    client.chat.side_effect = TimeoutError()
    with pytest.raises(GenerationError, match="调用失败"):
        EvidenceGenerator(client).generate_fact(context.query, context)
    assert client.chat.call_count == 1


@pytest.mark.parametrize("method,raw", [
    ("generate_fact", "reply"),
    ("generate_analysis", "reply"),
    ("extract_operands", "operands"),
])
def test_all_public_methods_share_empty_retry_policy(context, reply, method, raw) -> None:
    client = Mock()
    client.chat.side_effect = ["", reply if raw == "reply" else _operand_reply()]
    result = getattr(EvidenceGenerator(client), method)(context.query, context)
    assert result.status == Status.ANSWERED
    assert [c.kwargs["max_tokens"] for c in client.chat.call_args_list] == [3072, 4096]


def test_real_chatclient_payload_budgets_when_first_reply_blank(monkeypatch, context, reply) -> None:
    payloads = []

    def respond(request, timeout):
        payload = json.loads(request.data)
        payloads.append(payload)
        content = "" if len(payloads) == 1 else reply
        return io.BytesIO(json.dumps({
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }).encode())

    monkeypatch.setattr("llm.client.urllib.request.urlopen", respond)
    client = ChatClient("https://example.invalid/v1", "test", "mock", max_retries=1)
    generator = EvidenceGenerator(client, max_tokens=1200, empty_retry_max_tokens=2400)
    result = generator.generate_fact(context.query, context)
    assert result.status == Status.ANSWERED
    assert [p["max_tokens"] for p in payloads] == [1200, 2400]
    assert payloads[0]["messages"] == payloads[1]["messages"]
