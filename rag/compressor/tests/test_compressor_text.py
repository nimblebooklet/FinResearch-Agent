from rag.compressor import CompressionConfig, ExtractiveCompressor


def test_pdf_wrap_and_neighbor_sentences(corpus):
    hit = corpus.add("治理结构改善。上年有所调整。财务审计费\n用为125万元。包含差旅费。另有经营计划。")
    cfg = CompressionConfig(min_text_chars=0)
    body = ExtractiveCompressor(corpus.items, config=cfg).compress(
        "财务审计费用是多少？", [hit]
    ).context_text
    assert "上年有所调整。财务审计费\n用为125万元。包含差旅费。" in body
    assert "治理结构" not in body and "经营计划" not in body


def test_no_confident_match_and_broad_queries_keep_context(corpus):
    hit = corpus.add("行业需求增长。公司筹备新产品。公司下一年仍有较大开支。")
    pipe = ExtractiveCompressor(corpus.items, config=CompressionConfig(min_text_chars=0))
    for q in ["账上有多少钱", "为什么筹备新产品？", "行业需求趋势如何？"]:
        assert hit.chunk.text in pipe.compress(q, [hit]).context_text


def test_short_text_is_complete(corpus):
    hit = corpus.add("产量略有下降。研发费用增长至123.4万元。")
    assert hit.chunk.text in ExtractiveCompressor().compress("研发费用", [hit]).context_text
