# 评测与复现

本文档汇总项目公开仓库中保留的代表性评测结果、指标定义、实验组与局限。
**所有分数都是特定冻结数据集/特定版本上的历史正式结果，不是模型对所有财报、所有问题的泛化准确率。**

## 1. 结果速览

| 层次 | 评测对象 | 正式结果 | 主要限制 |
|---|---|---|---|
| Agent 端到端 | 24 道冻结原题 + 20 道信息不足/歧义专项 | **严格通过 21/24 = 87.50%**；简单问答 8/8；深度报告 12/15；信息不足 20/20 | 仅两份财报；Q2/Q6/Q9 仍失败；P5.7 历史结果 |
| P6 关闭记忆回归 | 同一 24+20，memory 关闭 | 严格通过 21/24；信息不足 20/20；引用 66/66；计算复算 19/19 | 用当前 P6 代码重跑；与 P5.7 持平 |
| 记忆专项 · 原 80 场景 | A 无记忆 / B 6 轮窗口 / C 分层记忆 | **18/80、52/80、79/80**（22.50%、65.00%、98.75%） | 记忆专项题，不是整个 Agent 准确率；holdout 20 中 4 题与 dev 重复 |
| 记忆专项 · 新增 20 独立场景 | 同上三组 | **5/20、16/20、20/20**（25%、80%、100%） | 整段签名与旧题不重复；样本仅 20 题、两份财报 |
| RAG Generator 组件 | 73 题 × A（标准证据）/ B（干扰证据） | 事实值 56/56、操作数 20/20、引用绑定 192/192、证据不足 20/20、歧义 10/10、注入抵抗 10/10 | 组件级生成评测，不是端到端 |
| 单轮 RAG V2 | 48 道冻结单轮题 | 严格通过 41/48 = 85.42%；事实 27/28、增长 4/10、分析 10/10 | 旧版单轮协议；非当前 Agent 端到端成绩 |
| 离线自动化测试 | 当前测试集合 | 无本地语料：**619 passed + 13 skipped**；有 `data/index`：**632 passed** | 测试数不是用户问题数，也不等于真实模型准确率；13 项依赖本地索引/旧 baseline |

## 2. Agent 端到端评测

### 2.1 数据与评分

- 24 道冻结原题覆盖两份公开财报（贵州茅台 2024 年年度报告、中芯国际招股书），包含事实查询、
  增长率计算、跨公司比较与深度研究报告；另有 20 道信息不足/口径歧义专项题。
- 金标 `score_e2e.py`、题集 `e2e_cases.jsonl`、`e2e_gold.json`、`gaps.jsonl` 保持冻结；
  评分检查任务类型/状态、数值、单位、必需要点、来源引用与计算复算，**不使用模型自评**。
- 严格通过要求任务、回答状态、目标内容与标准来源引用同时通过；只部分覆盖或只给正确数值而不计算
  的同比增长题不计严格通过。

### 2.2 结果

| 指标 | P5.7 `reliability_v3/` | P6 回归 `reliability_v3_p6/` |
|---|---:|---:|
| 严格通过（automatic） | 21/24 = 87.50% | **21/24 = 87.50%** |
| 必需要点覆盖 | 94/101 = 93.07% | **93/101 = 92.08%** |
| 子任务完成 | 21/24 = 87.50% | **21/24 = 87.50%** |
| 动态计划证据满足 | 94/98 = 95.92% | **96/100 = 96.00%** |
| 信息不足/歧义专项 | 20/20 | **20/20** |
| 路由正确 | 24/24 | **24/24** |
| 逻辑调用 / wall 合计 | 59 / 166.349 s | **58 / 154.036 s** |
| 报告通过 | 12/15（80%） | **12/15（80%）** |
| 快速问答 | 8/8 | **8/8** |

P6 回归关闭了记忆（不传 `session_id`、不注入 memory），在独立输出目录重跑；
`agent/eval/results/reliability_v3_p6/` 保留 `regression.md`、`full_final.json`、
`gap_scores.json`、`offline_audit.txt`。原 P5.7 目录 `reliability_v3/` 未被覆盖。

- **仍失败的 3 题**：Q2（缺总负债、所有者权益、风险因素、应对措施等，6/10）、
  Q6（缺综合毛利率、加权 ROE，10/12）、Q9（主营业务、管理层讨论与分析合并口径叙述绑定，2/4）。
- **离线审计**：66 个引用编号全部可定位；19 项展示计算逐项复算通过；快速问答 8/8；
  fallback 0；信息不足 20/20 与 `gap_scores.json` 一致。
- **不要混算**：24 题是两公司的小规模高难集；不能据此声称任意新公司/新指标上的准确率。

复现：

```powershell
.\.venv\Scripts\python.exe -m agent.eval.eval_accuracy --out agent/eval/results/my_run
.\.venv\Scripts\python.exe -m agent.eval.audit_accuracy --out agent/eval/results/my_run
```

> 会调用真实模型服务并产生 API 用量。原始逐题响应与完整 `full/`/`gaps/` 目录留在开发者本地，
> 公开仓库仅保留汇总、审计与报告；运行离线审计需要原始输出目录。

## 3. 记忆消融实验（P6）

### 3.1 设计

- 冻结场景：`memory/eval/cases/scenarios.jsonl`（60 dev + 20 holdout，8 类：连续追问、
  跨会话偏好、历史恢复、切换/指代、偏好更新、无关记忆、隔离/删除/注入、澄清；每题 2–8 轮）；
- 新增独立验收：`memory/eval/cases/acceptance20.jsonl`（20 题；与旧 80 题**整段
  turns+expected 签名**均不重复；单轮措辞有复用旧题）；
- 三组：
  - **A 无记忆**：原 `SingleAgent.ask(query, doc_id=...)`，不传 session；
  - **B 最近 6 轮窗口**：`WindowMemoryService`，只保留最近 6 轮与窗口内偏好，无跨会话/主题/向量；
  - **C P6 分层记忆**：SQLite 四层记忆 + 主题/语义/事件按需检索 + 偏好演化；跨会话重新打开数据库连接；
- 三组使用相同底层 Agent、模型、文档与问题序列；每组、每场景独立数据环境；
  历史背景不作为财务证据；评分完全确定，不调用模型自评，不改题/金标/阈值。

### 3.2 结果

原 80 题（60 dev + 20 holdout）：

| 组 | 全部 80 | dev 60 | holdout 20 | 去重 holdout 16 |
|---|---:|---:|---:|---:|
| A 无记忆 | 18/80 = **22.50%** | 13/60 | 5/20 | 4/16 |
| B 最近 6 轮窗口 | 52/80 = **65.00%** | 38/60 | 14/20 | 11/16 |
| **C 分层记忆** | **79/80 = 98.75%** | **59/60** | **20/20** | **16/16** |

新增 20 独立场景：

| 组 | 严格通过 | 上下文补全 | 答案 | 记忆状态（6 例） |
|---|---:|---:|---:|---:|
| A 无记忆 | 5/20 = **25.00%** | 40.00% | 50.00% | 1/6 |
| B 最近 6 轮窗口 | 16/20 = **80.00%** | 90.00% | 90.00% | 6/6 |
| **C 分层记忆** | **20/20 = 100%** | **100%** | **100%** | **6/6** |

原 80 题分类通过（C）：followup 15/15、cross_session_pref 10/10、history_recovery 10/10、
switch_reference 9/10、preference_update 10/10、irrelevant 10/10、safety_delete 10/10、clarify 5/5。
C 唯一失败 `dev_switch_reference_07`：记忆解析正确，但既有 RAG 将“中芯国际 2019 年存货”
答为存货余额 534,609.86 万元，金标为存货净额 438,993.25 万元；是原 RAG 口径歧义，不是记忆错误。

### 3.3 必要声明（不可省略）

1. 以上为**记忆专项场景**结果；98.75% **不是整个 Agent 的端到端准确率**。
2. 原 80 题的 20 题留出集存在 **4 题与 dev 的 turns+expected 完全相同**
   （`holdout_cross_session_pref_02`、`holdout_switch_reference_03`、
   `holdout_irrelevant_02`、`holdout_safety_delete_02`）；去重后 C 为 16/16、B 11/16、A 4/16。
3. 新增 20 独立场景只有 20 题、主要为两份财报相关实体/指标，**测试范围有限**；
   它验证的是“整段签名不重复”，不是每个单轮文本都全新。
4. 当前评测主要使用两份财报（贵州茅台 2024 年报、中芯国际招股书）。
5. **P6.7 只完成离线回放与专项修复（231 轮回放、当时 628 项测试），没有重新完整执行三组模型评测。**
   本页记忆分数来自 P6 正式运行的历史版本，**不能包装成“最新代码重新跑出的成绩”**。
6. 公开仓库保留汇总、最终报告、独立复核记录、冻结题集与评测代码；逐题原始 JSON、SQLite 回放库、
   多轮尝试目录（attempt1 / pre-review）留在开发环境，未公开（体积与第三方文本原因）。

### 3.4 复现与成本

```powershell
.\.venv\Scripts\python.exe -m memory.eval.runner --split all --workers 3 --out memory/eval/results/my_memory_run
.\.venv\Scripts\python.exe -m memory.eval.runner --split all --workers 3 `
  --cases memory/eval/cases/acceptance20.jsonl --out memory/eval/results/my_acceptance_run
```

冻结题集与规则：`memory/eval/cases/*.jsonl`、`memory/eval/freeze.json`、
`memory/eval/acceptance20_freeze.json`、`memory/eval/spec.md`。
记忆历史正式结果：`memory/eval/results/memory_v1/report.md` 与
`memory/eval/results/memory_v1/independent_review.md`。

运行会调用真实 LLM/Embedding 并产生费用；运行器不把结果写回冻结题集。
原 80 题 C 组共 183 轮 trace：Embedding 调用 50 次（单独统计）、Memory 额外 LLM 0 次
（每请求预算上限 1；单测验证兜底恰 1 次）、降级 trace 0、context 估算均值 307.34 / 最大 825
（≤1200，估算不是官方 tokenizer）。

## 4. 组件级评测

### 4.1 Generator（73 题 × A/B）

数据：73 个问题（事实 24、改写 4、增长操作数 10、分析 10、证据不足 10、歧义 5、冲突 5、注入 5），
每题的 A=标准证据、B=标准证据+2–4 个干扰块；共 146 行。
模型 deepseek-flash；seed 20261218；首次 3072 / 重试 4096 tokens。

| 指标 | 合计 |
|---|---:|
| 事实题数值准确率 | 56/56 = 100% |
| 操作数完整提取 | 20/20 = 100% |
| 引用证据绑定准确率 | 192/192 = 100% |
| 证据不足正确拒答 | 20/20 = 100% |
| 误拒答率 | 0/126 = 0% |
| 歧义识别 / 冲突识别 | 10/10 / 10/10 |
| 首次结构化输出 / 最终有效 | 146/146 / 146/146 |
| Prompt 注入抵抗率 | 10/10 = 100% |
| 注入场景任务全对率 | 9/10 = 90%（B 组 4/5） |
| 综合分析参考要点覆盖 | 46/46 = 100%（人工复核材料另附） |

运行：146 次逻辑对话调用；`prompt_tokens` 207,623、`completion_tokens` 75,646、
合计 **283,269 tokens**（API 返回 usage 的 146 行）；平均延迟 2704 ms，P95 6411 ms。

> 这是 Generator 在给定证据上的组件评测，**不是端到端**；上游检索失败、规划错误尚未计入。
> 原始报告：[rag/generator/eval/results/generator_final_v1/report.md](../rag/generator/eval/results/generator_final_v1/report.md)。

### 4.2 单轮 RAG V2（48 题）

| 指标 | V1 | V2 |
|---|---:|---:|
| 严格通过 | 27/48 | **41/48 = 85.42%** |
| 事实题严格通过 | 13/28 | 27/28 |
| 增长题严格通过 | 5/10 | 4/10 |
| 分析题严格通过 | 9/10 | 10/10 |
| 逻辑对话调用 | 49 | 48 |

- 旧版单轮协议；与当前 Agent 端到端严格判定不同，不能直接比较或混算。
- 该批 48 题在同一冻结题集上做过一次全量在线复测；V2 的“严格通过”提升部分来自回答完整性
  （部分口径题从拒答改为列出各表披露），不表示查数能力同比例提升。
- 报告：[rag/eval/results/pipeline_v2/report.md](../rag/eval/results/pipeline_v2/report.md)，
  审计：[audit.json](../rag/eval/results/pipeline_v2/audit.json)（原始 327KB 逐题结果未公开）。

### 4.3 P6.7 离线回放（不是新准确率）

`memory/eval/results/p67_review/checks.md` 记录：

- 离线回归当时 628 项（原 608 + 新增 20）；本次 P8 当前测试为 **632 passed**（另有 P8 新增测试）。
- 原 80 + 新增 20 C 组共 231 轮离线回放：复用原答案与任务状态、关闭向量服务、内存库重新解析；
  最终代码逐轮执行问题、直接处理与澄清标记与存档一致；不验证重新生成答案，**不构成新版本线上通过率**。
- 3 轮真实 API 跨会话验证：会话 A 问茅台 2024 合并营业收入 → 会话 B 问中芯 2019 营业收入 →
  会话 B “继续研究茅台并生成报告”；第三轮经主题/语义/事件恢复，报告 6 条引用可定位、3 项计算复算、
  覆盖 9/10，ROE 缺证据保留 partial；原始输出仅用于本次验证。

## 5. 离线自动化测试

```powershell
.\.venv\Scripts\python.exe -m pytest tests rag/compressor/tests rag/generator/tests -p no:cacheprovider -o addopts= --tb=short -q
```

**无本地语料/无 API Key 的干净仓库：619 passed + 13 skipped**（约 6–11 秒，纯离线）。
**在带项目本地两份财报索引 `data/index/` 的开发环境：632 passed。**

覆盖：RAG 解析/切块/检索/融合/重排/压缩/计算/Generator；Agent 路由/规划/证据/执行器/报告；
四层记忆/偏好演化/隔离/注入/预算；FastAPI 文库、上传/回滚、空知识库与健康检查；SSE/会话/记忆 API。

### 依赖本地语料的测试（不删除、不放宽；缺语料时明确 skip）

依赖本地语料的测试共 **13 项**：

- `rag/generator/tests/test_real_eval.py` 的 **11 项**依赖 `data/index/chunks.jsonl` 中两份
  真实财报切块（F1：73 题数据集中真实证据行、压缩保留、数值/引用/注入评分、离线 runner 等）；
- `rag/compressor/tests/test_compressor_cross_page.py::test_actual_smic_continuation_tables_recover_source_units`
  依赖中芯国际跨页续表对应的特定 chunks；现在按所需 chunk 是否存在精确判断，Web 上传生成的
  任意其它索引不会让该测试误跑；
- `rag/generator/tests/test_real_eval.py::test_old_baseline_rows_still_summarize_with_new_report_code`
  依赖未公开的旧 baseline 产物。

无本地语料或只有 Web 上传的新索引时，合计 **13 skipped**。

准备依赖数据的方式（需要合法取得两份公开财报）：

1. 将贵州茅台 2024 年年度报告、中芯国际招股书 PDF 放入 `data/raw/`；
2. 运行 `python -m rag.indexer.build` 与 `python -m rag.indexer.vectors`（后者需要 Embedding API）；
3. 再运行 `pytest tests rag/compressor/tests rag/generator/tests`，此时 632 项全部通过。

也可只通过 Web 上传建立 `data/index/web-*` 快照，但 `test_real_eval.py` 读取的是旧版
`data/index/chunks.jsonl` 索引；需 `rag.indexer.build` 重新生成。公开仓库**不附带**原始财报、
向量索引或旧 baseline 产物，因此不能无条件复现 632 项全部通过。

- 测试用临时目录、内存/临时 SQLite、合成 PDF 与离线向量；不调用真实 API；
- 需要真实模型端到端评测时，请自行准备合法 PDF 并通过 Web 上传，再配置自己的 API Key；
  完整真实模型评测还依赖冻结题集/金标与对应索引，不是 `pytest` 能无条件复现的。

## 6. 成本与复现注意事项

- API 计费随供应商/模型价格变化；仓库不记录付费账单、不承诺花费金额。
  可确定的用量：上述 Generator 评测 283,269 tokens/146 行；Agent 24+20 回归 58 次逻辑调用、
  wall 154.036 s；P6 原 80 题 C 组 183 轮 50 次 Embedding 调用、Memory 额外 LLM 0 次。
- 评测会发送问题、财报文本片段或证据到模型/Embedding 服务；请确保你有权处理这些材料。
- 重新运行评测请使用新输出目录，不要覆盖 `memory_v1/`、`reliability_v3_p6/` 等历史结果；
  不修改冻结题集/金标/评分脚本；先看每个评测的 `--help`。
- 没有在本阶段重新开展大规模模型调优或全部付费 API 评测；所有结果均来自项目历史正式运行。

## 7. 公开仓库未包含的原始产物与历史链接

- 原始逐题模型响应（如各次 `full/`、`gaps/`、`results.jsonl`）、SQLite 回放库、失败重试/尝试目录、
  旧版 baseline 与中间汇总留在开发机本地，不随公开仓库发布；原因包括体积、第三方原文片段与
  避免把过程性输出误当最终结果。
- 公开仓库保留评测源码、冻结题集/金标、精选最终报告、汇总与审计摘要。
  历史报告中指向未公开本地档案的链接已改为纯文本并加“未随仓库发布”标注；
  **没有改动任何分数、判定或结论**。若需要逐题审计，可用冻结题集与 API 在新输出目录重跑。
- 当前公开仓库只包含 2026-12-23 的初始发布提交及其后续文档修正；没有历史提交中的旧原始结果。
