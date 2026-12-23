"""正文以句子为抽取单位。仅在匹配时消除 PDF 换行，返回原文位置。"""

import re
from collections.abc import Sequence

from rag.compressor.base import CompressionConfig, EvidenceSpan
from rag.retriever.bm25 import BM25, tokenize
from rag.schema import Chunk

BROAD = re.compile(r"概括|分析|总结|综述|趋势|哪些|风险|原因|为什么|解释|影响|如何|变化情况")
_YEAR = re.compile(r"(?<!\d)20\d{2}(?!\d)")
_SENTENCE = re.compile(r"[^。！？；]+[。！？；]*[”’」』）]*|[。！？；]+")
_STOP = {"多少", "是多", "是什", "什么", "是几", "如何", "为多", "公司", "年度", "年末"}


def terms(text: str) -> set[str]:
    words = tokenize(re.sub(r"\s+", "", _YEAR.sub(" ", text)))
    return {w for w in words if len(w) >= 2 and w not in _STOP}


def sentence_scores(query: str, sentences: Sequence[EvidenceSpan]) -> list[float]:
    bodies = [re.sub(r"\s+", "", s.text) for s in sentences]
    bm = dict(BM25(bodies).search(query, k=len(bodies)))
    peak = max(bm.values(), default=0) or 1
    keywords, years = terms(query), set(_YEAR.findall(query))
    scores = []
    for i, body in enumerate(bodies):
        matches = keywords & terms(body)
        if not matches:
            scores.append(0.0)
            continue
        score = 0.5 * bm.get(i, 0) / peak + 0.3 * len(matches) / len(keywords)
        if years:
            score += 0.2 * len(years & set(_YEAR.findall(body))) / len(years)
        else:
            score /= 0.8
        scores.append(score)
    return scores


def extract_text(
    query: str, chunk: Chunk, config: CompressionConfig
) -> tuple[list[EvidenceSpan], list[EvidenceSpan]]:
    whole = [EvidenceSpan.take(chunk)]
    if len(chunk.text) <= config.min_text_chars or BROAD.search(query):
        return whole, whole
    sentences = [EvidenceSpan.take(chunk, m.start(), m.end())
                 for m in _SENTENCE.finditer(chunk.text) if m.group().strip()]
    scores = sentence_scores(query, sentences)
    if not scores or max(scores) == 0:
        return whole, whole
    # 仅有零星字词重合时，保留上游语义召回的整段。
    keywords = terms(query)
    best = max(len(keywords & terms(s.text)) for s in sentences)
    if best < min(2, len(keywords)):
        return whole, whole

    keep = {i for i, score in enumerate(scores) if score >= 0.65 * max(scores)}
    around = {j for i in keep for j in range(max(0, i - config.neighbor_sentences),
                                            min(len(sentences), i + config.neighbor_sentences + 1))}
    return ([sentences[i] for i in sorted(keep)], [sentences[i] for i in sorted(around)])
