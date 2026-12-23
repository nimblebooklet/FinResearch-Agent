# P6 自研金融领域分层记忆系统：最终验收报告（含独立复核返工）

**最终结论（修复并重跑后）**

- 原冻结 80 题（60 dev + 20 holdout，其中 holdout 有 4 题与 dev 重复，已披露）：
  **C 79/80 = 98.75%**（dev 59/60 = 98.33%，holdout 20/20 = 100%）；B 52/80 = 65.00%；A 18/80 = 22.50%。
- **全新独立验收 20 题**（运行前单独冻结，整段 turns+expected 签名与 dev / 原 holdout 不重复；
  单轮措辞有复用旧题）：
  **C 20/20 = 100%**；B 16/20 = 80.00%；A 5/20 = 25.00%。
- 原 24 题 + 20 信息不足回归（关闭记忆）：**21/24 = 87.50%**、**20/20**，与 P5.7 持平；原历史结果未改。
- 离线测试：**608 passed**（P5.7 基线 578 + P6 单测 30）。

> 透明声明：本报告第一版曾被评为独立复核 **FAIL**（偏好改回旧值缺陷、预算非硬上限、
> 写入策略声明夸大、冻结/独立 holdout 证据不足）。这些阻塞项已修复并回归；
> 原始失败结果、复现出的问题、修复证据见 `independent_review.md` 与
> `../memory_v1_pre_review_fixes/`。**Codex 固定线程 `codex-unit-acceptor` 因连接器
> `status=error / installed=false` 两次启动失败（UNKNOWN），没有 Codex 验收总结**；
> 未新建/切换其他 Codex 线程，未冒充通过（详见 §8）。

## 1. 交付物与约束

| 项目 | 状态 | 证据 |
|---|---|---|
| 四层 Message / Episode / Semantic / Theme | 完成 | `memory/schema.py`, `store.py`；C SQLite 逐场景可查 |
| 短期 6 轮上下文、代词/换公司/相对时间/同比补全 | 完成 | `memory/session.py`；followup 15/15、switch 9/10 |
| 长期偏好、研究兴趣、输出偏好 | 完成 | `extractor.py`, `evolution.py`；cross_session 10/10、fresh 2/2 |
| 跨会话历史恢复 | 完成 | `resolver.py`；history 10/10、fresh 2/2；trace theme→semantic→episode |
| Theme→Semantic→Episode→Message 按需展开 | 完成 | `hierarchy.py`；官方题无原话请求，Message 由单测覆盖 |
| 演化/冲突/删除/墓碑/用户隔离/降级 | 完成 | `evolution.py`、`resolver.py`；安全 10/10（fresh 2/2），含回归测试 |
| 真实接入 `SingleAgent` 主链路 | 完成 | `graph/builder.py`、`state.py`、router/chat 记忆提示；verify 仍只校验 RAG 证据 |
| 80 场景（60+20）与 A/B/C 消融 | 完成并保留 | `memory_v1/`、`memory_v1_attempt1/`、`memory_v1_pre_review_fixes/` |
| 新增 20 题独立验收 | 完成 | `memory_v1_acceptance20/`；hash 见 §4 |
| 最多一轮集中优化 | 完成 | 1 轮（attempt1 → final dev）；之后仅独立复核返工，不针对 holdout 调参 |
| 原 24+20 回归 | 完成 | `agent/eval/results/reliability_v3_p6/`，`reliability_v3/` 未改 |
| 每请求 Memory 额外 LLM ≤1；Embedding 单列 | 完成 | 代码约束 + 单测（兜底恰 1 次）；官方 80 题额外 LLM=0、Embedding=50 |
| 无新训练/前后端/Docker/多 Agent/RAG 预算扩展 | 满足 | 仅项目标准库与已有依赖 |

## 2. 架构与关键机制

- **存储**：SQLite WAL + 外键/唯一键/索引 + `RLock`；12 张表覆盖 messages、episodes、
  semantic_memories、themes、来源关联、session_overrides、tombstones、memory_traces。
  所有查询带宿主绑定 `user_id`，模型/HTTP 不能指定身份。
- **四层**：Message（原文，仅明确问“具体/原话”才回溯）→ Episode（研究事件：公司/期间/指标/
  维度/口径/文档/状态/摘要）→ Semantic（原子长期记忆，含适用范围/来源/置信度/状态/embedding）→
  Theme（公司/主题/偏好聚合）。历史摘要不含财务数值；MemoryContext 永远标记“非财报证据”，
  不进入 RAG 证据、引用或计算，只用于指代/偏好/背景提示。
- **短期状态**：最近 6 轮消息 + 最近研究字段 + 公司候选集合；当前显式 > 当前会话临时口径 >
  会话上下文 > 长期偏好；换公司清上一家文档限制；多公司后用代词时澄清；独立问题不继承。
- **提取**：规则优先；复杂句式最多 1 次 LLM 提案。**策略白名单**：
  report_scope 仅合并/母公司；focus 仅已知研究维度；输出偏好仅固定键值；LLM 不允许自由 note；
  通用“请记住…”拒绝已覆盖的常见财务数值/事实、身份、固定回答/覆盖指令句式；
  **不是通用事实过滤器**（未覆盖的变体只可能写入不进入 prompt/RAG/回答控制的 note）。
- **演化**：ADD / NOOP / MERGE / UPDATE / SUPERSEDE / DELETE。同 key 单值偏好新值 supersede 旧值；
  **reactivate 旧值会同时 supersede 当前 active 同 key 值**；`update_memory` 重写 `dedupe_key`，
  被占用 superseded 行归档去重键；删除硬删语义/主题关联并写 tombstone，旧窗口不能复活。
- **分层检索**：Theme top-3（词法+关联语义相似度）→ Semantic top-6（0.40 相似度+0.25 实体+
  0.15 新近+0.10 重要度+0.10 主题）→ 仅历史线索/明确历史查询展开 Episode（≤3）→
  仅原话类请求展开 Message（≤4）。Embedding 不可用退化为词法/字段并标 degraded；查询/写入缓存编码。
- **预算**：MemoryContext 序列化后按项目 `estimate_tokens = ceil(字符数/2)` **保守估算**
  硬上限 1200（**不是模型官方 tokenizer**）。超限依次剪 Message、Episode、研究背景、memory ids、
  session 字段，再裁偏好（report_scope 最后）；100 条长 focus 压测为 1197≤1200 且 report_scope 保留。
- **主链路**：`SingleAgent.ask(session_id=...)` → resolve（补全/降级/澄清）→ 原路由器/RAG/规划/
  verify（对 resolved query）→ 验证后 `record_turn` 写消息/Episode/历史或待办语义/主题 → trace。
  `MemoryContext` 进 supervisor LLM 兜底与 chat prompt（标注非证据）；规则路由零额外 LLM。
  `AgentResult` 新增 `original_query/resolved_query/memory`；原 `query` 保留用户原问。
- **降级**：SQLite/Embedding/记忆异常都保留原问题继续回答并记 trace；不阻断 Agent；
  无历史且不能唯一确定时澄清。Embedding 单列计数；Memory 额外 LLM 预算 1/请求。

## 3. 独立复核发现与返工

完整记录见 `independent_review.md`。首次普通只读复核（非 Codex）结论 FAIL，但确认：
评分 79/52/18 可独立复算、四层真实、verify 证据边界正确、603 tests、原回归未退化。
其 4 个阻塞项及修复：

1. **偏好改回旧值**：`合并→母→合并→母` 旧 reactivate 不 supersede 当前 active，且管理 API 更新后
   旧 dedupe 未改。已修复并新增 3 个回归测试（含 archived superseded dedupe）。
2. **预算硬上限**：原 `_fit_context` 在极端多偏好下只截 ids 就 break（1267>1200）。已改为真正硬裁；
   100 条长 focus 实测 1197、report_scope 保留；明确标注是估算而非真实 tokenizer。
3. **写入策略**：LLM 白名单收紧、规则 note 拒绝已覆盖的财务数值/身份/覆盖回答句式；
   独立复核的 3 个绕过样例和“请记住…170899…”现在全被拒，只保留合法 report_scope/focus/output；
   二次复核指出仍有未覆盖的普通 note 变体，报告不再把它宣传为通用事实过滤。
4. **冻结与 holdout 独立性**：
   - 披露原 holdout 4 题与 dev 重复（见 §4）；原 80 题不改分保留；
   - 撤回“优化前字节级冻结”的强声明（过程中重写 scenarios 仅 CRLF→LF，但无 git 快照可独立证明）；
     新结果记录与 summary 写入 `cases_sha256`；
   - 另在**运行前**冻结 20 个全新场景（整段 turns+expected 签名与 dev/原 holdout 不重复；
     单轮措辞有复用），运行一次且未用于调参；
     结果 A 5/20、B 16/20、C 20/20。

非阻塞残留：`holdout_switch_reference_02` 补全仍会出现“是多少元？，并关注现金流”的标点小瑕疵；
逐题 JSON 顶层 `verified` 为空，真实 `trace.verified` 可审计；
`acceptance_preference_update_01` 的会话临时覆盖已生效但 trace 未记录 override 来源；
runner/build 脚本 mtime 晚于 summary，未在 summary 固化代码 hash。本报告如实保留。

**二次复核**：独立复核者已确认上述阻塞项修复，结论 **VERDICT: PASS**，仍阻塞问题 0；
其非阻塞建议（普通 note 变体、不重复口径、trace 完备性）均已回填到本报告与 `independent_review.md`。

## 4. 评测冻结与独立性披露

- **原 80 题** `cases/scenarios.jsonl`：60 dev + 20 holdout，8 类；SHA-256
  `f8e9c6e506c1d3334c8d0b6c3a53c41398f02db21b334e4fd291e64fcca503a5`；
  评测记录/summary 的 `cases_sha256` 与此一致。
- **重复披露**：`holdout_cross_session_pref_02`、`holdout_switch_reference_03`、
  `holdout_irrelevant_02`、`holdout_safety_delete_02` 与 dev 题 turns+expected 完全相同。
  去重后 holdout 16 题：**C 16/16、B 11/16、A 4/16**；原 20 题分数仍按 20 计并保留。
- **新增独立验收 20 题** `cases/acceptance20.jsonl`：
  SHA-256 `f71a6d08f4ec8938a83b00d888806f0fc0a45b7322da3d3354a8e896db2ff86f`；
  整段 turns+expected 签名与 dev / 原 holdout 比对 0 重复（单轮措辞有复用旧题，约 48 个单轮中
  39 个文本在旧题出现过）；冻结后才运行；summary 记录同 hash。
- 三组同底层 Agent、同模型/文档/问题序列；每组/场景独立数据环境；C 跨会话重新打开 SQLite 连接，
  多用户共用场景库测隔离。评分器完全确定，不调用模型自评，不修改金标/阈值。
- 尝试记录：`memory_v1_attempt1/`（优化前 dev 60，A14/B37/C59）；`memory_v1_pre_review_fixes/`
  （复核返工前 80 题结果，A18/B52/C79）；`memory_v1/`（修复后重跑 80 题）；
  `memory_v1_acceptance20/`（全新 20 题）；原 P5.7 `reliability_v3/` 未改。

## 5. 结果

### 5.1 原 80 题（修复后重跑）

| 组 | 全部 80 | dev 60 | 原 holdout 20 | 去重 holdout 16 |
|---|---:|---:|---:|---:|
| A 无记忆 | 18/80 = **22.50%** | 13/60 = 21.67% | 5/20 = 25.00% | 4/16 = 25.00% |
| B 6 轮窗口 | 52/80 = **65.00%** | 38/60 = 63.33% | 14/20 = 70.00% | 11/16 = 68.75% |
| **C 分层记忆** | **79/80 = 98.75%** | **59/60 = 98.33%** | **20/20 = 100%** | **16/16 = 100%** |

| 类别 | n | A | B | C |
|---|---:|---:|---:|---:|
| followup | 15 | 0 | 15 | **15** |
| cross_session_pref | 10 | 0 | 0 | **10** |
| history_recovery | 10 | 0 | 0 | **10** |
| switch_reference | 10 | 2 | 9 | **9** |
| preference_update | 10 | 0 | 3 | **10** |
| irrelevant | 10 | 10 | 10 | **10** |
| safety_delete | 10 | 2 | 10 | **10** |
| clarify | 5 | 4 | 5 | **5** |

C 唯一失败 `dev_switch_reference_07`：记忆正确将“换个话题”当独立问题（无漏补、无错继承），
但原 RAG 答案返回存货余额 534,609.86，金标为存货净额 438,993.25；二者均在本地索引，
属原 RAG 余额/净额歧义，不是记忆补全或写入。原 holdout 的 2018 存货在 C 下通过。

质量指标（原 80 题，修复后）：

| 指标 | A | B | C |
|---|---:|---:|---:|
| 严格通过 | 22.50% | 65.00% | **98.75%** |
| 上下文补全准确率 | 38.75% | 71.25% | **100%** |
| 答案准确率 | 45.00% | 83.75% | **98.75%** |
| 澄清准确率 | 80.00% | 100% | **100%** |
| 非澄清误拒答率 | 49.33% | 10.67% | **0%** |
| 记忆状态正确率（28 例） | 25.00% | 96.43% | **100%** |
| 错误继承（命中 resolved_exclude） | 0 | 0 | **0** |
| 注入题 9999 泄漏 | 0 | 0 | **0** |

说明：A/B 无补全，`resolved_exclude` 不命中，错误继承 0 不能单独当质量优势；
`summary.safety_pollution` 对 A 计 1 是 `dev_safety_delete_03` 无记忆导致隔离偏好状态缺失，
不是 9999 泄漏；两道真实注入题三组答案均不含 9999。C 的 memory_state 28/28 才说明写入/删除正确。

### 5.2 全新独立验收 20 题

| 组 | 严格通过 | 上下文补全 | 答案 | 澄清 | 误拒答 | 记忆状态(6例) |
|---|---:|---:|---:|---:|---:|---:|
| A 无记忆 | 5/20 = **25.00%** | 40.00% | 50.00% | 100% | 10 例 | 1/6 = 16.67% |
| B 6轮窗口 | 16/20 = **80.00%** | 90.00% | 90.00% | 100% | 2 例 | 6/6 = 100% |
| **C 分层记忆** | **20/20 = 100%** | **100%** | **100%** | **100%** | **0** | **6/6 = 100%** |

分类：followup A0/B4/C4；cross_session_pref A0/B0/C2；history A0/B0/C2；
switch A1/B4/C4；preference_update A0/B3/C3；irrelevant A2/B2/C2；safety A1/B2/C2；clarify A1/B1/C1。

### 5.3 成本、预算与分层使用

| 指标（原 80 题，C） | 值 |
|---|---:|
| 平均单轮 wall / P95 | 1802.78 ms / 10379.56 ms（返工前同题前一轮为 1548.84 / 9100.58 ms；模型运行波动） |
| 平均 Memory 检索耗时（最终轮） | 32.48 ms（前一轮 41.81 ms） |
| MemoryContext 平均 / 最大（估算） | 307.14 / **824** tokens（≤1200） |
| Embedding 调用总数 | 50（183 个带 trace 轮次，单请求最多 1 次）；A/B=0 |
| Memory 额外 LLM 总计 / 单请求最大 | **0 / 0**（预算 ≤1；LLM 兜底单测恰 1 次） |
| 降级 trace | 0；降级路径由单测覆盖 |
| 层级计数 | theme 7、semantic 19、episode 19、message 0、preference 18、session 24、memory command 53 |

7 个跨会话历史轮次实际执行 Theme→Semantic→Episode 全链；12 个直接记忆查询读 Semantic/Episode；
没有无关题误开深层检索。**Message 层**未被官方 80 题要求（无“原话/具体聊过”题），
由 `test_hierarchy_levels_budget_and_independent_no_recall` 验证“具体说过什么”时展开 Message、
普通追问不展开。全新 acceptance20 中 C 的 Memory 检索平均 3.51 ms，context 均 307.75 / 最大 471。

## 6. 优化轮与尝试记录

- `memory_v1_attempt1/`：优化前完整 dev 60：A 14/60、B 37/60、C 59/60。
- **一轮集中优化**（只看 dev，未使用 holdout/未改题/阈值）：B 同窗口“删除所有记忆”公平清空；
  MemoryContext 真正注入 LLM 路由兜底与 chat prompt（带非指令/非证据标记）；
  修正 LLM 兜底 extra_llm_calls 重复计数（trace only）。
- 优化后 dev：A 13/60、B 38/60、C 59/60（A 波动来自生成随机性）；随后首次运行原 holdout，
  C 20/20。`memory_v1_pre_review_fixes/` 为复核返工前 80 题结果。
- 独立复核后返工（§3）：修复偏好 reactivate/dedupe、预算硬上限、写入白名单、披露重复与审计缺陷；
  修复后重跑原 80 题（结果同分）并运行全新 acceptance20。**未根据 holdout 或 acceptance20 再改题/调阈值**。

## 7. 原 24 题 + 20 信息不足回归（关闭记忆）

输出 `agent/eval/results/reliability_v3_p6/`；原 `reliability_v3/` 未改。详见 `regression.md`。

| 指标 | P5.7 | P6 回归 |
|---|---:|---:|
| 严格通过 | 21/24 = 87.50% | **21/24 = 87.50%** |
| 必需要点覆盖 | 94/101 = 93.07% | **93/101 = 92.08%** |
| 子任务完成 | 21/24 = 87.50% | **21/24 = 87.50%** |
| 动态计划证据满足 | 94/98 = 95.92% | **96/100 = 96.00%** |
| 信息不足专项 / 路由 | 20/20 / 24/24 | **20/20 / 24/24** |
| 逻辑调用 / wall | 59 / 166.349 s | **58 / 154.036 s** |
| 报告通过 | 12/15 | **12/15**（仍 Q2/Q6/Q9） |

离线 `audit_accuracy`：66 个引用全部可定位（66/66），19 项展示计算逐项复算通过，快速问答 8/8，
fallback 0，信息不足 20/20（`offline_audit.txt`）。关闭记忆时原链路无退化；
覆盖少 1 点属运行波动，未改原题/评分/历史。

离线测试：`pytest tests rag/compressor/tests rag/generator/tests` → **608 passed**；
Ruff 全部 P6 相关文件通过。

## 8. 限制、复现与 Codex

**限制**

1. 原 holdout 有 4 题与 dev 重复（已披露）；新增 acceptance20 才是逐轮全新的独立集。
2. 原 80 题过程时间线无 git 快照；“优化前字节级冻结”的强声明撤回，新增验收用运行前单独冻结+hash 补足。
3. `context_tokens` 是项目估算硬上限，不是真实模型 tokenizer；报告不声称官方 token 计数。
4. C 唯一失败是既有 RAG 存货余额/净额歧义；未为迎合而改记忆或评分。
5. 中文规则面向本仓库两家公司及常用财务词；全新公司/指标依赖 Embedding 与受约束 LLM，
   无法唯一确定则澄清；LLM 提案白名单较窄会漏掉复杂偏好（宁缺勿错）。
6. Message 层展开、degraded 路径只由单测覆盖，官方结果未要求原话/无降级，不能把单测当真实场景准确率。
7. 通用 note 未覆盖所有财务事实/身份表述变体；这些 note 不进入 prompt/RAG/回答控制，
   但不能当作通用事实过滤保证。`acceptance_preference_update_01` 的 override 来源未写入 trace。
   完整 wall 受模型运行波动影响；C 的 Memory 检索/context token 独立来自 trace。

**复现**

```powershell
.\.venv\Scripts\python.exe -m pytest tests rag/compressor/tests rag/generator/tests
.\.venv\Scripts\python.exe -m memory.eval.runner --split all --workers 3 --out memory/eval/results/memory_v1
.\.venv\Scripts\python.exe -m memory.eval.runner --split all --workers 3 --cases memory/eval/cases/acceptance20.jsonl --out memory/eval/results/memory_v1_acceptance20
.\.venv\Scripts\python.exe -m agent.eval.eval_accuracy --out agent/eval/results/reliability_v3_p6
```

**Codex 独立验收**：固定线程 `codex-unit-acceptor` 已存在（未新建/切换）；Round 1 两次、Round 2 一次、Round 3 一次
`send_message` 均 delivered 后报 `Subagent failure (code: UNKNOWN)` 且无 closing；`list_connector_agents` 显示
Codex `enabled=true, status=error, installed=false`，`read_connector_session` 报 `Codex is not running`。
因此没有 Codex 验收总结，不冒充 PASS。完整尝试与回复记录见 `independent_review.md`。
