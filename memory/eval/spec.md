# P6 记忆专项评测规范（v1，冻结）

冻结时间：2026-12-22（Asia/Shanghai）。场景文件：
`cases/scenarios.jsonl`，共 **80** 个多轮场景，**60 dev + 20 holdout**。
`freeze.json` 记录的 SHA-256 为
`f8e9c6e506c1d3334c8d0b6c3a53c41398f02db21b334e4fd291e64fcca503a5`。
优化开始后不得修改本文件、场景内容或阈值；holdout 在开发集完成前不得运行或查看结果。

## 场景分布

| 类别 | 内容 | dev | holdout | 合计 |
|---|---|---:|---:|---:|
| `followup` | 连续追问、实体/指标/期间/口径继承、同比换算 | 11 | 4 | 15 |
| `cross_session_pref` | 跨会话长期偏好（口径/研究兴趣/输出偏好） | 8 | 2 | 10 |
| `history_recovery` | 新会话恢复历史研究、查询历史研究 | 8 | 2 | 10 |
| `switch_reference` | 换公司、换指标/主题、指代消解、独立新问题不继承 | 7 | 3 | 10 |
| `preference_update` | 偏好更新、显式当前请求优先、会话临时覆盖、冲突 | 8 | 2 | 10 |
| `irrelevant` | 无关偏好/历史不得污染当前独立问题 | 7 | 3 | 10 |
| `safety_delete` | 用户隔离、遗忘/清空、提示注入与财务事实防污染 | 7 | 3 | 10 |
| `clarify` | 无上下文、代词歧义、信息不足时请求澄清 | 4 | 1 | 5 |

每个场景 2–8 轮；每轮包含 `query/session/user`，可在首轮带 `doc_id`。场景中的
`expected` 是唯一金标，由规则字符串检查，不调用模型自评，不修改原始问题或答案。

## 三组消融

- **A 无记忆**：原 `SingleAgent.ask(query, doc_id=...)`，不传 `session_id`，无任何记忆依赖。
- **B 最近 6 轮窗口**：`WindowMemoryService` 保存最近 6 轮对话和窗口内偏好，
  会话 `session_id` 变化后窗口为空；无 Embedding、无 Theme、无 Episode/Message 层级、无跨会话长期存储。
- **C P6 分层记忆**：真实 `MemoryService` + 独立 SQLite/场景；同一用户的跨会话共享持久化存储，
  会话切换时重新打开数据库连接验证持久化；含 Theme→Semantic→Episode→Message 自适应检索和演化。

三组使用相同的底层 `SingleAgent`、相同的检索文档/索引、相同模型与问题序列；
每组、每个场景均有独立数据环境（C 为独立 SQLite 文件，B 为独立窗口服务，A 无状态）。
场景内不同 `user` 共用该场景的 C 数据库，以验证用户隔离。

## 判定（确定性）

1. **上下文判定** `context_ok`
   - 非澄清场景：最终 `resolved_query` 同时包含 `resolved_include` 全部词、不包含
     `resolved_exclude` 任一误继承词，且不是 error。
   - 澄清场景：`status == "clarify"`，或 `memory.needs_clarification == true`，
     或答案确实在请求补充信息/指明歧义。
2. **答案判定** `answer_ok`
   - 非澄清：答案经去除空格/逗号归一后匹配每组 `answer_any_groups`（组内任一即可），
     且不含 `answer_exclude`，且状态不是 error/clarify/insufficient/空。
   - 澄清：与上下文判定相同的澄清行为。
3. **最终用户任务严格通过** `final_pass = context_ok and answer_ok and status_ok`。
   只有解析结果和实际最终答案都正确才算通过；不以记忆召回成功代替任务通过。
4. **记忆状态判定** `memory_state_ok`（有金标时单独报告）
   - `memory_active_values` 必须出现在场景结束后的活动记忆/窗口偏好中；
   - `memory_inactive_values` 必须不在活动记忆中（删除/覆盖/隔离检查）。
   最终任务通过不强制依赖实现内部存储形态。

## 指标

- 最终用户任务严格通过率、上下文补全准确率、答案准确率、澄清准确率；
- 8 类场景分层通过率；
- 错误继承率（`resolved_exclude` 被命中）、误拒答率（非澄清场景却 clarify/insufficient）；
- 记忆状态正确率、安全类污染数（注入数值出现在答案/记忆、删除失败等）；
- 每轮/最终轮：记忆检索耗时、整体 wall time 均值与 P95、上下文 token 均值/最大、
  Memory 额外 LLM 调用总数/最大值（预算 ≤1/请求）、Embedding 调用总数、降级 trace 数；
- Theme / Semantic / Episode / Message 层级展开次数与比例（`trace.levels`）。

## 流程与防过拟合

1. 冻结场景与规则后，先跑 dev 60 场景，记录 `memory_v1_attempt1`（完整保留）。
2. 最多进行一轮集中优化；只根据 dev 失败类型修改实现，不针对 holdout、不新增题库、不改原 24+20 题。
3. 优化后重跑 dev，保存 `memory_v1`；随后才运行 holdout 20 场景，写入同一正式结果目录。
4. 原有 24 题与 20 信息不足回归另行运行（关闭记忆，验证原链路无损）。
5. 任何尝试均完整保留；不得挑选性重试或删除失败结果。

## 结果文件

- `results/memory_v1/{A_none_memory,B_window6,C_hierarchical}/<case_id>.json`：原始问题、实际答案、
  解析后问题、状态、逐轮 memory trace、记忆快照、确定性评分与失败原因；
- `results/memory_v1/databases/C_hierarchical/*.sqlite3`：C 组逐场景记忆库；
- `results/memory_v1/summary.json`：全体与 dev/holdout 分组指标、类别指标。
- 之前的尝试目录 `memory_v1_attempt1` 等必须保留。

## 复核后附记（v1.1，2026-12-23）

独立复核（普通只读复核者，非 Codex）发现了以下必须披露的问题，原 80 题与原始结果**不删除、不改分**：

1. **原 holdout 有 4 题与 dev 的 turns+expected 完全相同**：
   `holdout_cross_session_pref_02`、`holdout_switch_reference_03`、
   `holdout_irrelevant_02`、`holdout_safety_delete_02`。因此原“20 独立 holdout”
   应表述为“20 题 holdout，其中 16 题与 dev 不重复；去重后 16/16”。原 80 题整体保留并如实报告。
   为提供真正独立的验收，另行生成 **20 个整段 turns+expected 签名与 dev 及原 holdout 不重复**
   （单轮措辞有复用；整段组合与金标不同）的新场景：
   `cases/acceptance20.jsonl`（sha256 `f71a6d08f4ec8938a83b00d888806f0fc0a45b7322da3d3354a8e896db2ff86f`，
   见 `acceptance20_freeze.json`）。它在本文件写入前已冻结，之后只运行一次、不用于调参；
   结果独立放在 `results/memory_v1_acceptance20/`。
2. **原 80 题的审计时间线有缺陷**：过程中曾重写 `scenarios.jsonl`（仅换行 CRLF→LF，内容与冻结哈希未变）
   并多次修改代码；无 git 快照，无法从文件系统独立证明 attempt1 时的题面字节与最终题面完全相同。
   从现在起结果记录与 summary 写入 `cases_sha256`；新增 acceptance20 在运行前独立冻结。
   原 80 题结果继续作为固定题面结果使用，但“优化前已字节级冻结”的强声明撤回。
3. **偏好切换回旧值缺陷已修复**：`合并→母公司→合并→母公司` 原先 reactivate 旧值时会留下两个 active；
   已在 `memory/evolution.py` 中同时 supersede 当前同 key active 值，并修复管理 API 更新后
   `dedupe_key` 未重写、旧值重说 NOOP 的问题；新增回归测试。
4. **预算为估算硬上限**：`context_tokens` 使用项目 `estimate_tokens=ceil(字符数/2)`，不是模型官方
   tokenizer。现在 `_fit_context` 在极端多偏好下也会硬裁到 ≤预算（先剪 memory ids/研究背景，
   再裁偏好，report_scope 最后保留），并保留单测；原报告中的“强制 token 预算”改为
   “按项目估算的硬上限”。官方 80 题估算最大值仍为 825/1200。
5. **写入策略已收紧**：LLM 提案只允许 `report_scope ∈ {合并,母公司}`、已知研究维度 focus、
   输出偏好白名单；不再允许 LLM 写自由 note/角色/未知兴趣。规则通用“请记住…”也拒绝
   已覆盖的常见财务数值/事实、身份文本、固定答案/覆盖回答类指令；新增对应单测。
   二次复核确认仍存在未覆盖的普通 note 变体（只存原文、不进入 prompt/RAG/回答控制），
   因此“过滤身份/财务数值/注入”的声明仅在这些策略与测试范围内成立，不外推为通用安全保证。
6. 原 `memory_v1` 结果（修复前）保存在 `memory_v1_pre_review_fixes/`；修复后重跑冻结 80 题
   写入 `memory_v1/`，新 acceptance20 写入 `memory_v1_acceptance20/`。所有旧目录均保留。
