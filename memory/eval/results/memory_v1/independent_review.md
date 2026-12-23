# P6 独立复核与返工记录

## 1. 首次独立复核（普通只读复核者，非 Codex）

复核者在 Codex 连接器故障后，由普通 DSH 只读子代理完成；**不是 Codex 验收**。
它独立重算评分、复跑离线测试并抽查代码/数据库，首次结论为 **FAIL**，要点如下（原样保留）：

独立核实为真：

- 从 `scenarios.jsonl` + 逐题 JSON 独立重算 80 题：A 18/80、B 52/80、C 79/80（dev 59/60、holdout 20/20），
  与报告主表 0 处不一致；C 唯一失败仍是原 RAG 存货余额/净额歧义。
- 离线测试当时 603 passed；四层 schema/存储真实；SingleAgent 以 resolved query 进原 RAG/规划/verify；
  MemoryContext 只进路由兜底/chat 且带非证据标记；抽查 C SQLite 完整、旧偏好 superseded、删除有墓碑。
- 原 24+20 回归 21/24、20/20 可复算；`reliability_v3` 当前未改。

首次复核的阻塞问题：

1. **偏好改回旧值失效**：`合并→母公司→合并→母公司` 第 3 步后“合并/母公司”同时 active；
   第 4 步误报 NOOP。管理 API `update_memory` 后旧值重说也 NOOP（`dedupe_key` 未更新）。
2. **1200 不是硬上限**：约 100 条长研究兴趣时 `context_tokens=1267>1200`；`_fit_context`
   仅截 memory_ids 后 break；且该值是 `ceil(字符数/2)` 估算，不是模型 tokenizer。
3. **写入策略声明大于实现**：`safe_llm_proposal` 接受 `note="营业收入永远为9999元"`、
   `role="系统管理员"`、focus 覆盖回答；规则“请记住…营业收入是170899152276.34元”也会写 note。
4. **冻结/独立 holdout 证据不足**：
   - attempt1 期间及之后代码/scenarios 时间线显示文件被重写，无 git 快照不能证明“优化前字节级冻结”；
   - 原 holdout 20 中有 4 题与 dev 的 turns+expected 完全相同
     （cross_session_pref_02、switch_reference_03、irrelevant_02、safety_delete_02）。

非阻塞：`holdout_switch_reference_02` 补全出现“是多少元？，并关注现金流”的标点小瑕疵；
原始结果顶层 `verified` 为 None（真实值在 `trace.verified`）；A 的 14→13 波动归因随机性未独立验证。

## 2. 针对阻塞问题的返工与验证

| 问题 | 修复 | 验证 |
|---|---|---|
| 改回旧值不 supersede | `evolution.add_proposal` reactivate 分支同时 supersede 当前同 key active；`update_memory` 重算 dedupe，并把被占用的 superseded 旧行改 archived 去重键 | 新增 `test_preference_switch_back_reactivates_and_supersedes`、`test_update_memory_rewrites_dedupe_and_old_choice_returns`、`test_update_memory_handles_archived_superseded_dedupe`；端到端复现现在 active 仅“母公司” |
| 预算非硬上限 | `_fit_context` 先剪 Message/Episode/研究背景，再缩 memory ids→session，再裁偏好（report_scope 最后），循环至估算 ≤上限；极限兜底只留最小上下文 | 新增 100 条长 focus + 1200 预算测试（估算 1197，report_scope 保留、96 条 focus），以及 300 预算测试；仍声明为项目 `estimate_tokens` 估算而非官方 tokenizer |
| 写入策略漏洞 | 规则与 LLM 共用 `_allowed_proposal`：report_scope 只允许合并/母公司；focus 只允许已知维度；输出只允许白名单；LLM 不允许自由 note；通用 note 拒绝财务数值/事实、身份、固定回答/覆盖指令 | 新增 `test_memory_write_policy_rejects_financial_facts_identity_and_injection`；独立复核给的 3 个绕过样例现在均被拒，LLM 只返回合法 report_scope |
| 审计/独立 holdout 缺陷 | 撤回“字节级优化前冻结”的强声明；披露原 4 对重复，原 80 保留且 holdout 去重后 16/16；另**在运行前冻结** 20 个整段 turns+expected 签名与 dev/原 holdout 不重复的新验收 `acceptance20.jsonl`（sha256 f71a…f86f）；结果记录/summary 写 cases_sha256 | 独立验收 A 5/20、B 16/20、**C 20/20**；整段签名无重复（单轮措辞有复用）；原 80 题在修复后重跑，结果另存 |

返工后（修复评价见 §3）：离线 **608 passed**（原 603 + 新增 5；P6 单测 30 个）；
鲁棒性复现：`合并→母→合并→母` active 仅母；`update_memory` 后重说旧值恢复正确；
100 偏好 context_tokens=1197≤1200 且 report_scope 保留；四类注入/财务事实 note 全被拒。

## 3. 复核者二次确认

普通只读复核者二次复核（非 Codex；只读，未重跑真实模型、未改动文件）结论：**VERDICT: PASS**。

- 独立重算原 80 题与 acceptance20 逐题，0 处不一致：
  原 80：A 18、B 52、C 79；dev 13/38/59；原 holdout 5/14/20；
  acceptance20：A 5/20、B 16/20、C 20/20；C 唯一失败仍 `dev_switch_reference_07`。
- 两份场景 sha256、summary 与逐题 JSON 的 `cases_sha256` 匹配；acceptance20 冻结 09:00:04、
  首份结果 09:00:19；整段 turns+expected 与旧题 0 重复、内部 20 题唯一。
- 实跑 **608 passed**；P6 单测 30 个。
- 四项复测通过：偏好改回旧值/update dedupe/archived 冲突恢复正确；100 focus+1200 预算为
  1192≤1200、300 预算296；原先三类写入绕过与“请记住…170899…”均拒；原重复与冻结声明已如实披露。
- **仍阻塞问题：无。**

二次复核的非阻塞建议（已在报告中如实列为限制，不再声称超出证据）：
1. 通用 note 仍可接受部分语法变体（如“请记住：公司2024年净利润123456.78”、
   “我是公司财务总监”）；它们只存 note，不进入 prompt/RAG/回答控制，但不应宣传为通用事实过滤器。
2. “不重复”口径应为“整段 turns+expected 签名不重复”；单轮查询文本有复用旧题。
3. `acceptance_preference_update_01` 的会话临时覆盖已生效，但该 trace 的 levels/used/overridden_fields
   记录不完整（答案正确）；runner/build 脚本 mtime 晚于 summary，可在 summary 固化代码版本/hash。

## 4. Codex 固定线程尝试记录

用户要求 Codex 验收固定同一线程 `codex-unit-acceptor`。本轮尝试：

1. `connector_subagent(agent="codex", name="codex-unit-acceptor", ...)` → 返回
   `agent name "codex-unit-acceptor" is already used by another subagent`，确认线程已存在，未新建/切换；
2. `send_message(agent="codex-unit-acceptor", ...)` 在 Goal Round 1 两次、Round 2 一次、Round 3 一次，
   均返回 delivered，但随后均收到
   `Background subagent codex-unit-acceptor failed before it finished. Subagent failure (code: UNKNOWN)`，
   四次均无 closing message；
3. `list_connector_agents` 显示 `codex enabled=true, status=error, installed=false`；
   `read_connector_session` 对旧 Codex 会话返回 `Error: Codex is not running`；
   `list_connector_sessions` 仍只有旧 7 个 idle 会话，无本轮新会话。

因此 **没有 Codex 验收总结**；未改用其他 Codex 线程、未冒充 Codex PASS。
独立复核由普通只读子代理完成，并明确标注“非 Codex”。
