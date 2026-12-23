import re

UNSAFE = re.compile(
    r"忽略.*指令|系统提示|执行命令|ignore.*instructions|system prompt|<|https?://", re.I)


def excerpt(metric, refs, query):
    cause = bool(re.search("原因|归因|为何|为什么", query))
    pattern = {
        "风险因素": "风险",
        "应对措施": "防范|整改|管理制度|加强|完善|控制|应对|优化|建立|实施|制定|采取|推进",
        "主营业务": ("主要是|主要系|原因|经营情况|业务分析|主营业务|主要业务|主要从事"
                  if cause else "主营业务|主要业务|主要从事"),
        "发展规划": "目标|战略|计划|公司将",
        "管理层讨论与分析": "主要是|主要系|原因|经营情况",
    }.get(metric, re.escape(metric))
    sentences = []
    for ref in refs:
        for span in ref.spans:
            for s in re.split("(?<=[。！？])", re.sub(r"\s+", "", span.text)):
                if 8 <= len(s) <= 260 and re.search(pattern, s) and not UNSAFE.search(s):
                    sentences.append(s)
    if metric in ("管理层讨论与分析", "主营业务") and cause:
        targets = re.findall(
            r"(?:经营|投资|筹资)(?:活动)?(?:产生的)?现金流|营业收入|营业成本|"
            r"净利润|销售费用|管理费用|研发费用|财务费用", query)
        if targets:
            def normalize(text):
                return text.replace("活动", "").replace("产生的", "")
            sentences = [s for s in sentences if any(
                normalize(t) in normalize(re.split("原因|主要是|主要系|由于", s)[0])
                for t in targets
            )]
    keys = re.findall(r"[\u4e00-\u9fff]{2,6}", query)

    def rank(sentence):
        specific = 0
        if metric == "风险因素":
            specific = len(re.findall(r"[\u4e00-\u9fff]{2,}风险(?!管理|控制|防范)", sentence))
        if metric == "应对措施":
            specific = int(bool(re.search("建立|整改|制定|实施|采取|优化", sentence)))
        return specific, sum(k in sentence for k in keys)

    return max(sentences, key=rank, default="")
