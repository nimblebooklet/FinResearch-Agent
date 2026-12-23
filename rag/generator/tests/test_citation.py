from dataclasses import replace

import pytest

from rag.generator import Claim, GeneratedAnswer, InvalidResponse, Status
from rag.generator.citation import bind_citations, evidence_index


def test_order_and_deduplication(context):
    index = evidence_index(context)
    assert list(index) == ["E1", "E3"]
    result = GeneratedAnswer(Status.ANSWERED, claims=(
        Claim("披露合并存货金额。", ("E3",)),
        Claim("披露存货包含原材料。", ("E1", "E3")),
    ))
    bound = bind_citations(result, index)
    assert bound.citations == (index["E3"], index["E1"])
    assert bound.answer.endswith("[E1][E3]")


def test_unknown_id_rejects_entire_claim(context):
    result = GeneratedAnswer(Status.ANSWERED, claims=(Claim("金额", ("E3", "E2")),))
    with pytest.raises(InvalidResponse):
        bind_citations(result, evidence_index(context))


@pytest.mark.parametrize("invalid", ["E1", "E0", "E01", "X3"])
def test_bad_input_id(context, invalid):
    a, b = context.evidences
    with pytest.raises(ValueError):
        evidence_index(replace(context, evidences=(a, replace(b, evidence_id=invalid))))
