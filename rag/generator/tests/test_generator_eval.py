import json

import pytest

from rag.generator import Claim, GeneratedAnswer, Status
from rag.generator.eval.generator_eval import CASES, run_case, score

CASES_DATA = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("case", CASES_DATA, ids=lambda case: case["id"])
def test_replay(case):
    result = run_case(case, None)
    counts = score(case, result)
    assert counts["status"] == 1
    assert counts["references"] == counts["bound"]
    assert counts["numbers"] == counts["matched"]
    assert counts["negative"] == counts["refused"]
    assert not counts["false_refusal"]
    for target, eid in case["expected"]:
        assert any(e.evidence_id == eid and target in e.text for e in result.citations)


@pytest.mark.parametrize("text", ["-110.00", "10.00", "-10.00%", "-10.000"])
def test_score_requires_exact_number(text):
    result = GeneratedAnswer(Status.ANSWERED, claims=(Claim(text, ("E1",)),))
    counts = score({"status": "answered", "expected": [["-10.00", "E1"]]}, result)
    assert not counts["matched"] and not counts["bound"]


def test_score_wrong_source():
    result = GeneratedAnswer(Status.ANSWERED, claims=(Claim("125.34万元", ("E1",)),))
    counts = score({"status": "answered", "expected": [["125.34", "E3"]]}, result)
    assert counts["matched"] == 1 and counts["bound"] == 0


def test_parenthesized_negative_is_not_positive():
    result = GeneratedAnswer(Status.ANSWERED, claims=(Claim("（125.34）万元", ("E1",)),))
    counts = score({"status": "answered", "expected": [["125.34", "E1"]]}, result)
    assert not counts["matched"]
