# FinResearch-Agent 历史开发记录（归档）

> 本文是 P8 收尾前的 README 存档，保留 P1–P7 的开发与实验细节，供技术追溯阅读。
> 当前项目入口请先看项目根目录 README 与 `docs/architecture.md`、`docs/evaluation.md`。
> 文中指向的逐题原始结果、尝试目录和 SQLite 回放库属于开发者本地审计资料，**未全部随公开仓库发布**；
> 公开仓库只保留精选的代表性汇总与报告（见 `docs/evaluation.md`）。

---
# FinResearch Agent · 财报问答

## 单 Agent 快速开始

在项目根目录运行。旧环境需要补装 LangGraph 等依赖，可在激活虚拟环境后执行
`python -m pip install -e ".[dev]"`。已有索引可直接复用。

```powershell
.\.venv\Scripts\python.exe main.py agent "你好" --trace
.\.venv\Scripts\python.exe main.py agent "贵州茅台2024年合并营业总收入较2023年增长率是多少？" --json
```

默认开启自适应路由。Supervisor 优先匹配规则，不确定时向路由模型发送问题，
最多请求一次。普通交流走 Chat，简单财报问答走直接 RAG，综合研究或撰写报告
走 Deep Research 路径（Planner → DAG 调度 → 分任务执行与引用汇总）。缺少上文或分类失败时请求澄清。
各路径最终都经过 Verify，每个问题独立处理。

**深度路径按计划执行任务，有可核实材料时默认输出带公式、全局引用和局限的 Markdown 报告。**

## P5.7 执行可靠性

Planner 只保留原问目标、必要计算依赖和原有评分所需上下文，未要求的比率不自动扩展；
同报告期盈利科目与比率合并任务，收入归因单独规划主营业务和管理层讨论与分析。
任务完成由必需/支持证据决定，可选扩展不阻塞；搜索与确定性计算分开计子任务额度，
全局工具和模型调用上限不变。补检先固化已验证证据；“净利率”支持净利润÷营业收入
的系统计算，仍保留同公司、同期间、同口径、同单位及原文操作数复核。

[P5.7 验收与残余限制](../agent/eval/results/reliability_v3/report.md)：子任务完成率
**21/24 = 87.50%**（P5.6 为 5/26），严格通过率 21/24（持平），必需要点 94/101，
信息不足 20/20，逻辑调用 70→59。剩余缺口集中在 Q2 的复杂表格、Q6 的比率检索/Q9
未标合并口径的叙述绑定。三次完整运行均保留，最终结果见 `reliability_v3/`。
复核：`python -m agent.eval.audit_accuracy --out agent/eval/results/reliability_v3`。

## P5.6 研究可靠性

研究计划的 `requested_metrics` 记录根据原问题识别的交付项。
`evidence_requirements[].priority` 区分 required、supporting、optional，
只用于优先级和局限说明。P5.7 起 required/supporting 作为阻塞项，optional 不再阻塞
子任务完成；旧 `required` 字段保留用于历史对照。旧的子任务状态判定已被 P5.7 替换。
直接披露的周转率可引用原文。用户要求复算时，相关基础数据属于计算依赖。

报表读取区分营业总收入与营业收入、归母净利润与净利润，以及存货账面余额、跌价准备、净值。
存货明细只读取预定义的年度合计行布局。三列等式有一个末位单位以内的差额时，
必须通过各列明细独立加总，并在输出中明确说明差额。无法核实时保留缺口。

报告的 `coverage` 按主体、期间、口径和指标列出证据状态及对应的条目编号。
回填仅使用本次已引用的原文，最终检查正文是否保留数值、单位、摘录和关联引用。
覆盖率反映已识别的需求，不能替代独立的原题评分。缺少对应公司文档时仍会请求补充材料。

[P5.6 评测与限制](../agent/eval/results/reliability_v2/report.md) ·
[存货明细示例](../agent/eval/results/reliability_v2/offline/inventory.md)

从项目根目录复核存档，按顺序执行
`python -m agent.eval.reliability --final`、`python -m agent.eval.unseen`。
另可运行 `python -m agent.eval.replay_reliability` 复查报告和本地数值问答。

## P5.5 证据充分性与准确率

单 Agent 的快速问答与深度研究复用正式报表定位器。明确公司、年度及指标的单项查询
优先从本地表题、金额单位、年份列、数据行构建证据。同比计算使用同一公司、
同口径、同单位的连续两年数据。检索不足时，快速路径的年度报表查询至多追加一次
定向检索，其余复杂问题沿用深度研究的子任务预算。仅规划及显式指定的模式优先。

- `answered` 表示快速路径已回答。研究路径沿用 `completed` 等任务状态。
- `partial` 保留可核实的部分，缺少任一操作数时不计算增长率。
- `insufficient` 和 `missing_documents` 提示用户补充材料。没有检索到证据不代表原文一定没有披露。
- `ambiguous` 列出已核实的候选口径，`conflict` 提示核对同口径冲突。服务异常保留为错误。

运行 `python -m agent.eval.audit_accuracy --out agent/eval/results/accuracy_v2`
可离线复核[集中优化后的评测](../agent/eval/results/accuracy_v2/report.md)。
新一轮在线评测用 `python -m agent.eval.eval_accuracy --out <新目录>`，会调用已配置的服务。
评测默认保留已有题目结果，仅执行缺失题目。对照组使用独立目录。

## P5 研究报告与端到端基线

运行 `main.py agent "综合分析贵州茅台2024年的盈利能力、偿债能力和现金流" --json`。
结果的 answer 为报告正文，report 包含摘要、章节、证据卡片、局限、生成模式和用量。
证据编号关联 citations 中的文档、页码、chunk 和原文偏移。Python 可用
`agent.ask(query, reports=False)` 获取旧版汇总。快速路径、仅规划和缺文档拒答跳过报告。

报告按计划大纲排列任务。程序核对原文金额及计算，模型从候选陈述中选择摘要与各节重点，
校验器剔除改写、错误绑定和跨节陈述。无有效摘要或预算不足时使用证据汇编。
报告沿用执行器状态，partial 仍代表上游有未完成部分。默认从总预算预留 2 次调用和
16096 个 token，首次生成后仅允许一次格式修复，实际用量另见 trace.report。
每次输入按 UTF-8 字节数保守估算，输出上限 4096。计时和 token 为软预算。

参见[样例报告](../agent/eval/results/agent_e2e_v1/example.md)和
[正式对照及局限](../agent/eval/results/agent_e2e_v1/report.md)。
运行 `python -m agent.eval.audit_e2e` 可离线复核原始成绩。
自动进入深度路径会产生额外模型调用，详情见下方工具预算。

```powershell
.\.venv\Scripts\python.exe main.py agent "贵州茅台2024年营业收入是多少？" --mode fast --trace
.\.venv\Scripts\python.exe main.py agent "综合分析茅台现金流和经营风险" --mode deep --trace
```

Python 对应 `agent.ask(query, mode="auto")`，可改为 `fast` 或 `deep` 强制财报路径。
与旧参数 `--react` 互斥。明确目录查询使用目录工具。Trace 中 `route` 为决策路径，
`execution_backend` 为实际执行方式，另含分类耗时、调用数、Token 和提取的维度。
公司、期间、维度为辅助信息，可能不完整，不改变文档权限和原问题。

路由模型默认复用现有 OpenAI 兼容服务，支持 `ROUTER_MODEL`、`ROUTER_BASE_URL`、
`ROUTER_API_KEY`、`ROUTER_TIMEOUT`（10 秒）、`ROUTER_MAX_TOKENS`（512）、
`ROUTER_TEMPERATURE`（0）。切换地址时需要单独设置路由密钥。
运行 `python -m agent.eval.eval_router --out agent/eval/results/my_run` 评测路由，
使用新的输出目录，会产生 API 用量。详见 [P1 结果](../agent/eval/results/routing_p1/summary.json)。

- 问候、能力介绍和部分缺少上文的追问在本地回复，无需密钥和索引。通用概念由对话模型回答。
- 显式 `--task fact|analysis|calculation` 默认走快速路径。`--doc-id` 限制检索范围。
- 规则无法判断意图时，会把问题发送给对话模型分类。分类失败时返回 `clarify`，请在下次提问中补全信息。财报证据存在口径歧义时保留 `ambiguous`。
- Verify 检查回复非空，对财报结果额外核对引用绑定、索引原文、页码、偏移和计算结果。校验失败时隐藏原回答，返回 `error`。校验通过不保证自然语言结论正确。

`--trace` 输出节点路径、耗时、对话调用次数和校验结果。`--json` 包含相同诊断信息。
当前版本不保存多轮记忆。

### 生成阶段诊断

`agent --trace` 的 `rag.generation_attempts` 和 `ask --trace` 的
`generation_attempts` 记录每次逻辑生成的预算、结束原因、Token 用量、可见字符数及
是否主动关闭思考。API 没有返回的用量记为 `null`。不记录推理内容。
其中 `outcome=text` 仅说明收到文本，解析、引用与计算校验仍以最终状态为准。

针对官方 DeepSeek 接口的 `deepseek-flash`，请求撰写报告的分析题在最终短回答阶段
关闭思考，避免推理耗尽 JSON 输出预算。普通题保留默认设置，只有生成器因空回复或
校验失败而重试且上次结束原因为 `length` 时，才在重试中关闭思考。
规划、工具决策及其他模型不使用此开关。生成预算和最多两次逻辑调用的限制保持不变。

```python
from config.settings import load_settings
from graph.builder import SingleAgent

agent = SingleAgent.from_settings(load_settings())
result = agent.ask("中芯国际2019年交易性金融资产是多少？")
print(result.status, result.answer, result.trace["path"])
```

## P2 研究规划与报告大纲

```powershell
.\.venv\Scripts\python.exe main.py agent "研究贵州茅台2024年盈利能力、现金流和经营风险" --plan-only
.\.venv\Scripts\python.exe main.py agent "分开研究茅台母公司与合并口径2024年净利润增长率" --plan-only --json
```

Python 调用 `agent.ask(query, plan_only=True)`。仅规划会强制走深度路径，不能与
`--react` 或 `--mode fast` 组合。此时只读本地索引的 `manifest.json`，向模型发送
问题、允许查看的目录和领域配置。不会启动检索、工具调用或财报生成。指定
`--doc-id` 会限制规划和后续问答的文档范围。普通聊天、直接 RAG 和快速路径均跳过 Planner。

模型决定研究目标、任务标题、维度、指标和依赖。程序据此产生分公司和报表口径的
候选查询、共享证据编号、可用工具、执行批次和章节映射。计划保存在
`result.planning.plan`，JSON 输出为 `research_plan`。检查 `trace.planner` 可查看
调用次数、服务返回的 Token 总量、校验反馈和耗时。计划状态 `planned` 只表示
结构和规则通过校验。任务编号与证据需求编号不能作为真实财报引用。

- 通过标题和公司别名匹配目录。目录无法保证某年份或指标有数据。缺少部分公司的材料时，
  只为有候选文档的公司建立证据需求，并记录缺口。全部缺失时返回 `missing_documents`，
  研究对象不明时返回 `clarify`。相对期间保留原文，未指定口径时保持待确认。
- 最多 6 项任务、3 层依赖、每项 4 条查询、全计划 16 条查询。营业收入和净利润同比
  增长率自动展开上一年证据。尚未支持的比率只查披露值。
- 默认复用现有模型服务与密钥。可配置 `PLANNER_MODEL`、`PLANNER_TEMPERATURE`（0.1）、
  `PLANNER_MAX_TOKENS`（3072）、`PLANNER_TIMEOUT`（45 秒）。
  规划最多修复一次。请求失败时跳过修复。失败时仅规划命令报错，默认深度路径回退到单次 ReAct。
- `python -m agent.eval.eval_planner --out agent/eval/results/my_planner_run` 将调用在线服务。
  每次使用新目录，结果包含模型草案，需妥善保存。题集只测规划阶段，
  覆盖率按逐题预标的维度与指标名称统计，不能用于衡量财务结论准确率。

## P3 并行研究

```powershell
.\.venv\Scripts\python.exe main.py agent "请生成贵州茅台2024年现金流分析报告" --trace
.\.venv\Scripts\python.exe main.py agent "综合分析茅台2024年盈利能力、经营风险和现金流" --mode deep --workers 1 --json
```

Python 使用 `result = agent.ask(query, mode="deep", workers=3)`。仅需要计划时使用
`plan_only=True`。可在 `result.planning.plan` 查看任务依赖与大纲，在
`result.research.tasks` 查看已执行任务及各项结果，在 `result.trace["research"]`
查看调度计时、预算、模型和工具用量。未进入执行器时 `result.research` 为空。

- 每个请求独立维护调度器、证据池与引用编号。任务依赖一旦就绪就可占用空闲线程，
  失败任务不影响独立分支。缺少必要前置证据时阻断后续任务。
- 常规任务用定向检索和局部生成，单一公司和口径、明确年份的营业收入或净利润
  增长率任务进入 ReAct 计算。需要综合前置研究的任务使用前置任务引用的原文，
  对新增的证据需求执行定向检索。跨期多项计算和自动补检仍有局限。
- 文档范围、查询、任务类型、提示和检索数量相同才合并检索。只在同次研究内复用。
  限定报表口径时仅接纳有表题支持的证据。单任务需要超过两条首检查询或公司有多份候选文档时，
  当前会阻断并提示缩小范围。资料不全时只处理可用公司，阻断依赖缺失资料的比较。
- 原文跨度相同的引用按计划顺序统一分配 G 编号。通过 `tasks[].results[].citation_map`
  可从任务局部 E 编号追溯全局原文，操作数和算式也使用 G 编号。
  `verified` 表示结构、引用定位和计算复核通过，语义准确性及全部指标的覆盖情况仍需独立核验。
- 研究状态包括 `completed`、`partial`、`insufficient`、`error`。任务还可能
  `blocked`、`cancelled` 或 `failed`。只要有通过校验的部分成果就会保留。
  `research_plan.executed` 仅表示有任务启动，不能代表所有任务完整成功。

| 配置 | 默认值 | 用途 |
|---|---:|---|
| RESEARCH_WORKERS | 3 | 单次研究线程上限，命令行 `--workers` 可降低 |
| RESEARCH_CALLS | 24 | 逻辑模型调用，进入执行器前已发生的路由、规划调用计入 |
| RESEARCH_TOOLS | 18 | 工具调用，独立任务普通工具最多 4 次；确定性计算另计，仍受全局限制 |
| RESEARCH_SEARCHES | 12 | 深度研究每项首检最多 2 次，含单轮补检最多 4 次 |
| RESEARCH_TOKENS | 80000 | 已回报的对话 Token 软上限，在途调用可超出 |
| RESEARCH_TASK_TIMEOUT | 90 | 单任务截止时间，秒 |
| RESEARCH_TIMEOUT | 240 | 研究截止时间，秒，扣除上游耗时 |

执行器在调用前原子检查额度，同步 HTTP 请求无法强行中断，超时后会等待在途请求结束，
丢弃过期结果。线程内模型请求不做传输层重试，保留 Generator 原有的一次逻辑修复。
官方 DeepSeek Flash 在子任务的结构化短回答中关闭思考模式，工具决策仍按原有设置。
并发上限以一次研究为单位。多个请求之间不共享预算。

### 执行器评测

在激活虚拟环境后使用新的输出目录。前两步会产生在线 API 费用，第三步仅本地复核。

```powershell
python -m agent.eval.eval_executor --out agent/eval/results/my_execution --prepare
python -m agent.eval.eval_executor --out agent/eval/results/my_execution
python -m agent.eval.score_executor --out agent/eval/results/my_execution
python -m agent.eval.audit_scope --out agent/eval/results/my_execution
```

12 道题强制深度模式生成一次计划。3 道对照题使用相同计划分别以 3 和 1 个线程运行，
独立加载检索器。加速比按执行器耗时计算，不包含规划及索引加载。评测检查任务依赖、
预算、原文偏移及绑定。有效子任务统计有有效引用的完整及部分结果，分母为全部计划任务。
请结合完整完成数阅读该指标。评测输出包含原文，请按原始资料的权限要求保存。
最后一步从存档离线复核口径及推算限制。详见 [P3 验收报告](../agent/eval/results/execution_p3_v2/report.md)。

## P4 证据检查和单轮补检

深度研究默认启用。沿用 P3 的命令、并发、超时和调用预算。简单问答与
`--plan-only` 不执行补检。任务汇总保存在 research 中，P5 在校验后生成报告。

1. 根据计划中的公司、期间、口径和指标检查本次检索及前置任务引用的证据。
   表格按原始表头和数据行匹配。金额需要原文单位，口径不明确时显式保留未知。
2. 分析任务在生成前最多补检一轮。正式报表按表题、单位、年列、指标行进行本地
   精确检索，其他缺口用原有检索器。没有新材料时沿用
   已有证据。增长率沿用 ReAct 调用，执行后纳入同一证据需求检查。
3. 优先使用已披露指标。仅在同公司、同文档、同期间、同口径、同单位的操作数
   能唯一配对且分母为正时，计算毛利率、净利率、资产负债率、流动比率和净现比。
   只查披露值时不推算。合并和母公司同时存在完整操作数且用户未指定时保留歧义。
4. 合并后执行一次局部生成。用户指定口径时，无明确口径的经营原因仅可作为单独标明的
   管理层背景引文。该引文不能满足指定口径的证据要求。

在 `result.research.tasks` 中可查看以下记录。

- `recovery` 含首轮 `before` 和补检后的 `after` 快照、检索词、耗时、恢复项和停止原因。
  快照使用局部 E 编号及来源块。没有进行常规补检的任务可能没有快照。
- `evidence` 对应计划内的需求编号，记录 `satisfied`、`missing`、`ambiguous`、
  `conflict` 或 `unavailable` 以及原因、年度、单位、数值、公式和全局 G 编号。
  同一需求可在多个任务中出现。每个任务独立判断，缺失项会保留在限制中。
- `results` 中的计算结果附原始操作数。解释性内容依靠主题规则和模型引用筛选，
  仍需人工核查语义。完整完成还要求生成器成功回答且前置任务满足要求。

固定 P3 计划复测需要已配置的 API。使用尚不存在的输出目录，在线运行后再离线评分。

```powershell
.\.venv\Scripts\python.exe -m agent.eval.eval_evidence --out agent/eval/results/evidence_new --jobs 2
.\.venv\Scripts\python.exe -m agent.eval.score_evidence --out agent/eval/results/evidence_new
```

默认一次执行一题。`--jobs 2` 允许同时测两道独立题，各自遵循原有单请求预算。
验收详见 [P4 对照报告](../agent/eval/results/evidence_p4_v2/report.md)。

## P4.5 多公司补检和前置证据核验

- 只在同一文档具有唯一年度释义、金额序列长度和单位一致时解析“报告期各期分别为”。
  释义行与数值行一同保留在原文引用里。应收账款净额与未扣除坏账准备的余额分别处理。
- 先保护排队中和执行中分支的首检额度。按公司、报表口径对本任务首轮缺口分组，
  优先处理缺口多的组。每组至多一次定向查询，单任务累计最多 4 次检索和 4 次工具调用，
  共享全局 12 次检索、18 次工具、24 次模型调用。查看 `recovery.actions` 获取补检明细。
- `dependencies` 逐前置任务记录需要、收到和暂未取得的需求编号。上游仅部分完成时，
  只复用同一需求明确绑定的证据。下游仍须独立核验全部必需项。前置任务不可用、
  缺少目标文档、报表口径冲突时仍阻断。原始问答和增长率 ReAct 的检索限制保持不变。
- 旧评分脚本继续检查每项最多两次检索。另运行 `python -m agent.eval.audit_p45 --out <目录>`
  查看旧上限告警、旧前置状态规则回算、新预算核查和逐任务证据覆盖。详见
  [P4.5 验收记录](../agent/eval/results/evidence_p45/report.md)。

## 原生 Function Calling 和 ReAct

```powershell
.\.venv\Scripts\python.exe main.py agent "列出可用文档" --react --trace
.\.venv\Scripts\python.exe main.py agent "贵州茅台2024年合并营业总收入较2023年增长率是多少？" --react --trace
```

Python 入口为 `agent.ask(query, react=True)`。需要兼容 Chat Completions
工具调用的模型。工具决策会增加模型用量，文档标题和证据片段会发送给配置的模型。
普通聊天保持原路径。

财报问题进入 `plan → tools → plan`，每轮至多执行一个调用。模型可以列出目录
（`list_documents`）、检索（`search_documents`）、展开本轮证据
（`get_evidence`），计算题还可以调用 `calculate_financial` 完成提取和计算。
目录查询和计算完成后直接校验。其他问题使用最后一次有效检索上下文生成并校验，
调度模型的自由文本不作为答案。

- 每题最多执行 4 次工具，最多检索 2 次。补检关键词只影响召回和排序，沿用原问题和文档限定。
  非空补检结果替换旧证据集，编号随之更新。
- 规划服务失败、参数越界、重复调用、达到上限等情况下结束循环，复用当前证据或回到直接 RAG。
  工具执行失败返回错误。检查 `trace.steps[].tool`、`trace.stop` 和 `trace.chat_calls`
  可区分实际调用和回退。次数为逻辑调用，不含 HTTP 重试。
- 为 xMemory 预留 [MemoryPort](../memory/port.py)；P6 已在 [memory/](../memory/README.md)
  实现真实四层记忆并接入 `SingleAgent`。`SingleAgent(Dependencies(..., memory=scoped_memory))`
  配合 `ask(..., session_id=...)` 使用；召回提示仅供调度，不作为引用，默认无存储。

## P6 自研金融分层记忆

借鉴 xMemory 的“解耦再聚合”和按需展开，新增 `memory/`：短期 6 轮上下文 +
Message / Episode / Semantic / Theme 四层长期记忆。支持连续追问补全、跨会话口径/研究兴趣/输出偏好、
历史研究恢复、换公司/换指标、偏好冲突更新、按用户隔离、遗忘/清空、提示注入拒绝和 Embedding 降级。
所有记忆写入都带来源；历史背景明确不作为财务证据，验证仍只校验当前 RAG 答案。

```powershell
.\.venv\Scripts\python.exe main.py agent "以后分析财报时默认使用合并报表，重点关注现金流。" --memory --user-id demo --session-id s1 --json
.\.venv\Scripts\python.exe main.py agent "贵州茅台2024年合并口径的营业收入是多少元？" --memory --user-id demo --session-id s1 --json
.\.venv\Scripts\python.exe main.py agent "那2023年呢？" --memory --user-id demo --session-id s1 --json
.\.venv\Scripts\python.exe main.py agent "继续上次的营业收入查询" --memory --user-id demo --session-id s2 --json
```

架构、数据库、`MemoryService` Python 接口、自适应检索与预算、限制见
[memory/README.md](../memory/README.md)。80 场景专项评测（60 dev + 20 holdout，A 无记忆 /
B 最近 6 轮窗口 / C 分层记忆三组消融）与冻结规则见
[memory/eval/spec.md](../memory/eval/spec.md)，最终结果与验收见
[P6 验收报告](../memory/eval/results/memory_v1/report.md)。

## 直接调用 RAG

在项目根目录运行。已有索引的 Windows 工作区可直接使用虚拟环境。

```powershell
.\.venv\Scripts\python.exe main.py docs
.\.venv\Scripts\python.exe main.py ask "贵州茅台2024年合并营业总收入较2023年增长率是多少？"
.\.venv\Scripts\python.exe main.py ask "中芯国际2019年交易性金融资产是多少？" --task fact --trace
.\.venv\Scripts\python.exe main.py ask "中芯国际存货余额增加可能带来哪些财务风险？" --task analysis --json
```

`docs` 只读本地索引。可用 `--doc-id` 将检索限制在列出的单份文档。
`ask` 使用配置的远程向量、精排和对话服务，会发送问题和相关材料并产生接口用量。
普通输出列出证据页码和块编号，`--json` 还包含原文、绝对字符偏移、计算明细和各阶段诊断信息。
`--trace` 将诊断信息另写到标准错误流。请保护带原文的结果文件。

## 从空环境建库

使用 Python 3.11 或更高版本并激活虚拟环境。运行 `python -m pip install -e ".[dev]"`。
参考 `.env.example` 配置密钥和模型，保留已有的 `.env`。放置 PDF 到 `data/raw/` 后依次执行
`python -m rag.indexer.build` 和 `python -m rag.indexer.vectors`。这两步会重建本地索引，第二步会把分块发送给向量服务。
已有索引且模型和语料没有变化时不必重建。

## 接入其他应用

```python
from config.settings import load_settings
from rag.pipeline import RAGPipeline

pipeline = RAGPipeline.from_settings(load_settings())
result = pipeline.ask("贵州茅台2024年合并营业总收入是多少？")
print(result.status, result.answer)
for ref in result.citations:
    print(ref.evidence_id, ref.doc_title, sorted({s.page for s in ref.spans}))
```

每个进程可复用装配好的 Pipeline。任务支持 `auto`、`fact`、`analysis`、`calculation`。
默认使用规则分类和现有文档路由，混合召回后将 30 个候选送精排，取前 5 个进入 2000 token 压缩预算。
精排失败时沿用混合排名，在 `trace.rerank_fallback` 标记。问答过程不增加生成重试。
`PipelineError` 提供出错阶段和 trace，参数错误抛出 `ValueError`。命令行运行错误返回非零退出码。

回答状态沿用 [Generator 协议](../rag/generator/README.md)。普通金额查询可以按来源列出不同报表的完整披露值。需要唯一值时请指定口径。
只有 `answered` 且能核实两个原始值时才返回单一 `calculation`。
同一指标的可比年度支持增长率、增减额和差值，同一期间支持“A占B”的比例。
增长率、占比用 Decimal 计算并四舍五入到百分数小数点后两位。差额类问题优先明确写“相差多少”或“增加多少元”。
口径均未标注时，两个值必须来自共同证据并保留原生成器的限制说明。
不明确的期间、跨公司计算、环比和非正分母会停止计算。出现 `ambiguous` 时可在新问题中明确“合并”或“母公司”。
若两个正式口径各有完整可比的两年数据且能核实年份列和指标行，`scoped_calculations` 会返回两项独立增长率、算式和引用。
这时 `status` 仍为 `ambiguous`，`calculation` 为空，不混算、不代选。详见 [V2 复测](../rag/eval/results/pipeline_v2/report.md)。
P6 之前默认不保存多轮状态；显式使用 `agent --memory --session-id` 或
`SingleAgent.ask(..., session_id=...)` 时才启用多轮与长期记忆。早期规划保存在
[ARCHITECTURE.md](../ARCHITECTURE.md)。

## 验证

```powershell
python -m pytest tests rag/compressor/tests rag/generator/tests
python -m rag.eval.e2e_eval --out rag/eval/results/my_run --workers 2
```

第一条为离线测试。第二条调用真实服务，要求原有题库对应的索引和未使用过的输出目录，可用 `--limit 2` 做小规模检查。
评测覆盖 38 道已核实的事实及增长题和 10 道引用真实文档的分析题。系统只收到问题，评分时才使用参考答案和原文位置。
`strict_success` 同时要求任务、回答状态、目标内容和标准来源引用通过。分析题自动检查参考要点和标签，仍需人工判断论证是否充分。
含正确数值的部分回答、请求澄清的回答、未计算的增长题均不计入严格成功。小样本上的结果不代表其他文档的表现。
