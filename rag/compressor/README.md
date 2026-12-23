# 财报证据压缩

复用现有混合检索器 `hybrid` 的索引。在应用初始化时构建一次压缩器，每次查询传入精排器或混合检索器返回的 `Hit` 序列。

```python
from rag.compressor import CompressionConfig, ExtractiveCompressor

compressor = ExtractiveCompressor(
    chunks=hybrid.chunks,
    config=CompressionConfig(max_tokens=2000),
)
query = "贵州茅台2022年营业收入是多少？"
hits = pipeline.search(query, k=5)
result = compressor.compress(query, hits)
print(result.context_text)
```

- 压缩阶段不联网。默认预算为 2000 个估算 Token，其中预留 15%。可用 `counter=` 注入目标模型的计数器，实现 `count(text) -> int` 后按其计数直接分配预算。
- `budget_exhausted` 表示至少一个核心片段或补充邻句未能放入。若没有可用证据，调用方应处理空结果。引用编号沿用输入排名，允许跳号。
- `result.evidences` 中的 `spans` 记录各片段的原始块、块起始页及绝对字符区间。相邻说明和续表表头可以来自其他块。缺少表首时，`metadata_header` 单独标明由元数据提供的表头。不能确认的单位或口径不予推断。
- 跨页续表在 `table_part` 元数据重置/缺失时仍可恢复单位：仅当同文档、相邻页、绝对字符连续、
  章节一致、表体首部重复同一完整多层逻辑表头（忽略纯空占位列差异，但空白列不得在数据行携带
  数值）、上一页末行仍是结构完整的数据行、当前表不存在本地单位/标题/注释干扰且从表头开始时，
  才把上一页表格当作单位回溯锚点（不重复拼入其表头/行），并从上一页表前的真实
  `EvidenceSpan` 取回单位。不会凭金额、公司常识或跨表标题补猜；`context_lookback=0` 时不带入
  更早页的单位。表内本地 `单位：xxx` 行优先，并作为必须保留的结构证据（不会被行裁剪丢掉）。
  元数据续片的每一段只允许同结构数据行、普通分组标题，或与首段**完整相同**的重复多层表头；
  后续分片出现新表题、变化表头、注释或额外数据列即停止整条续表继承。
  跨页继承链要求每个数据行可确认（至少含数值或 `-`）；仅同页普通分片保留空金额行兼容。
  表内单位/币种识别覆盖括号内写法（如 `母公司资产负债表（单位：元）`），但排除“编制单位”
  这一非金额语义；识别到的单位行会保留原 span 并阻断冲突的前页回溯。
  实际中芯招股书两个跨页续表已能带回第 315/326 页的 `单位：万元`，且 span 保留原 chunk、
  页码和字符位置。
- `compression_ratio` 是相对带引用标签的原始文本节省的比例。补充说明可能使短证据变长。结果只保留原文，不做财务计算或回答生成。

## 从项目根目录验证（PowerShell）

```powershell
.\.venv\Scripts\python.exe -m pytest tests rag/compressor/tests -p no:cacheprovider
.\.venv\Scripts\python.exe -m rag.compressor.compressor_eval
.\.venv\Scripts\python.exe -m rag.compressor.compressor_eval --gold
.\.venv\Scripts\python.exe -m rag.compressor.compressor_eval --audit-index
```

默认对同一组本地 BM25 Top5 比较原始输入、整块裁剪、结构抽取和完整压缩。保留率只统计召回已命中的问题。V1 按文档和标注片段核对，V2 按证据 ID 和原值核对，增长题同时检查两年数据。`--gold` 每题直接输入第一个标注块，`--audit-index` 用固定问题逐块检查原文、数字和表头。这些检查不衡量生成答案的正确率。
