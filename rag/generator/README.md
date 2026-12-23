# 财报证据生成器

调用方选择入口，三个方法均接收问题和 Compressor 返回的 `CompressedContext`，返回 `GeneratedAnswer`。本组件不做问题路由或计算。

| 方法 | 用途 | 结果 |
| --- | --- | --- |
| `generate_fact` | 查证原文事实，保留单位、口径和精度 | `claims` |
| `generate_analysis` | 综合材料，提示模型区分披露和推断 | `claims` |
| `extract_operands` | 提取原始数值及公司、指标、期间、单位、口径 | `operands`，数值为字符串 |

## 接入

沿用已有的 `pipeline` 和 `compressor`。以下示例会把问题与压缩证据发送到配置的对话模型。

```python
from config.settings import load_settings
from llm.client import ChatClient
from rag.generator import EvidenceGenerator

settings = load_settings()
client = ChatClient(settings.llm_base_url, settings.api_key, settings.llm_model)
generator = EvidenceGenerator(client)
query = "贵州茅台2022年营业收入是多少？"
context = compressor.compress(query, pipeline.search(query, k=5))
result = generator.generate_fact(query, context)
print(result.status, result.answer)
for citation in result.citations:
    print(citation.evidence_id, citation.doc_title, citation.page, citation.spans)
```

- `answered` 表示完整作答，`partial` 表示部分作答，`insufficient` 表示证据不足，`ambiguous` 表示需要澄清，`conflict` 表示披露冲突。未完整作答时查看 `limitations`。请先判断状态再使用提取值。
- `answer` 由程序拼接正文、逐项引用和限制说明。`citations` 按首次引用顺序去重，保留原证据编号及跨块原文位置。程序检查格式、状态约束和编号有效性，无法保证引用支持全部陈述。
- 无可用证据时直接返回 `insufficient`。每次生成最多两次逻辑模型调用：首次回复为空时用原始 messages 重试一次；首次回复非空但格式、必填字段或引用有误时，追加一次原有 correction 修复；**无论哪种重试，第二次调用统一使用重试预算**。空回复恢复与格式修复不能叠加成第三次调用；再次失败或模型接口故障会抛出 `GenerationError`（可通过 `__cause__` 查看原因）。网络重试由 `ChatClient` 处理。
- 输出预算通过 `Settings.generator_max_tokens`（默认 3072，仅首次调用）和 `Settings.generator_empty_retry_max_tokens`（默认 4096，必须不小于首次预算；同时用于空回复恢复和格式/引用修复的统一重试预算）配置；`EvidenceGenerator` 也支持显式传入同名关键字参数。环境变量见表 `.env.example`。
- **操作数口径规则**：`extract_operands` 只从证据原文确认 scope，不能凭章节名、金额方向或问题措辞推断。问题明确指定母公司/合并时只取对应口径；未指定口径且证据并存多组不同口径（含明确口径与未标注口径并存）时返回 `ambiguous`，逐组逐期列出并保留实际 scope，未标注组 scope 留空；同口径同指标同期间出现矛盾值才返回 `conflict`；重复披露不重复建组；缺基期等必要信息时返回 `partial`/`insufficient`，不得 `answered`。具体判断顺序以 `prompts/operands.md` 为准。

## 从项目根目录验证

```powershell
.\.venv\Scripts\python.exe -m pytest tests rag/compressor/tests rag/generator/tests -p no:cacheprovider
.\.venv\Scripts\python.exe -m rag.generator.eval.generator_eval
```

默认回放固定的合成响应，检查状态、数值原文、对应引用和拒答。此模式全程离线，不能用于估算模型准确率。评测命令加 `--live` 会调用已配置的模型并消耗额度，发送合成问题和合成证据。分析题按关键词与引用评分，仍需人工复核推断是否成立。

## 真实模型评测体系

`rag/generator/eval/` 还提供完整的 73 题真实模型基线：38 道 `qa_set_v2.jsonl` 中
`verified=true` 的题，加 35 道 `tests/fixtures/domain_cases.jsonl` 新增专项题
（10 分析、10 证据不足、5 报表口径歧义、5 合成冲突、5 Prompt 注入；新增题统一标记
`synthetic=true`）。原有离线回放不受影响；只有显式加 `--live` 才会调用真实 API。

```powershell
# 5 题代表题冒烟（A/B 两实验共 10 次生成）
.\.venv\Scripts\python.exe -m rag.generator.eval.generator_eval --live `
  --mode both --ids v2_s013,v2_g008,dom_analysis_01,dom_insufficient_01,dom_ambiguity_01 `
  --output-dir rag/generator/eval/results/smoke_5 --concurrency 1

# 完整 73 题 × A/B；中断后用 --resume 时不重复调用已完成题
.\.venv\Scripts\python.exe -m rag.generator.eval.generator_eval --live `
  --mode both --output-dir rag/generator/eval/results/baseline --concurrency 4
```

- `--mode A` 只跑标准证据，`--mode B` 只跑标准证据 + 2~4 个干扰块，`--mode both` 两者。
- 真实评测会按 Settings 中的 Generator 输出预算装配 `EvidenceGenerator`；逐题 `api` 记录实际
  `requested_max_tokens`、`retry_reason`、空回复恢复/格式修复是否尝试与成功，`usage` 记录
  `finish_reasons` 和 token 消耗。
- 输出目录固定写 `results.jsonl`（逐题×实验原始输出、压缩后证据、usage、评分与 issues）、
  `summary.json`（分层汇总指标、失败分类、人工复核材料）和 `report.md`（Markdown 报告）。
- 评分是确定性程序：Decimal 比较数值/精度/百分号，操作数逐字段匹配，引用必须映射回
  原始 `chunk_id` 的 span 原文；不使用模型自判。基准目标和实际成功数/总数同时报告。
- 若压缩后人工核实的单位没有进入上下文，会记为 `unit_context_missing`，单位项
  不归咎模型；标准证据整体缺失才记 `upstream_missing` 并从模型能力分母剔除。

## 操作数口径专项评测

`rag/generator/tests/fixtures/operand_scope_cases.jsonl` 用 12 个合成语义案例覆盖：明确母公司/合并、
双明确口径并存、明确口径与未标注口径并存、重复披露、同口径冲突、他公司/他年份干扰、相反变动方向、
已披露增长率与原始金额并存、缺基期、财务负数括号。

```powershell
# 只离线检查 fixture、压缩上下文与评测逻辑，不调用模型
.\.venv\Scripts\python.exe -m rag.generator.eval.operand_scope_eval

# 真实模型语义专项（12 条，会消耗 API 额度）；不传 --live 时绝不发请求
.\.venv\Scripts\python.exe -m rag.generator.eval.operand_scope_eval --live `
  --output rag/generator/eval/results/operand_scope_v1_smoke/operand_scope_cases.json
```

专项检查状态、操作数一一对应、scope 严格匹配（未标注组必须 `""`）、引用 span 原文支持、
`limitations` 关键字；它独立于 73 题通用评分。通用 10 道增长题用 `--ids` 单独跑
`generator_eval --live --mode both`，结果目录分别为 `operand_scope_v1_smoke/` 与 `operand_scope_v1/`。
