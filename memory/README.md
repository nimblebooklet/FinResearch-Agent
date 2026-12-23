# P6 自研金融领域分层记忆（借鉴 xMemory）

本目录实现一个可独立审计的 **Message → Episode → Semantic → Theme** 四层金融记忆系统。
它不是把历史对话堆进提示词：短期上下文、长期偏好、历史研究背景分别有明确结构、生命周期和预算，
并真正接入现有 `SingleAgent` 主链路。

## 分层模型

| 层 | 作用 | 存储 |
|---|---|---|
| **Message** | 用户原始问题、助手最终答案；只在需要时回溯，不提升为财务事实 | `messages` |
| **Episode** | 一次已结束的研究事件：公司、期间、指标、维度、口径、文档、状态、摘要 | `episodes` / `episode_sources` |
| **Semantic** | 原子化、带适用范围的长期语义：默认口径、研究兴趣、输出偏好、历史研究背景、未完成研究 | `semantic_memories` |
| **Theme** | 公司/主题/偏好聚合；先选主题，再进入原子记忆与历史事件 | `themes` 及关联表 |

`SessionContext` 是短期状态（最近 6 轮 + 最近研究字段 + 公司候选集合），不是长期记忆。
`MemoryContext` 只包含给 Agent 的辅助上下文，明确标记 **不能作为财报证据、引用或计算依据**。
财报数值、原文片段和 RAG 证据只来自原检索/校验链路。

### SQLite

`MemoryStore` 使用 WAL、外键、唯一键和 `RLock`；默认数据库 `data/memory/memory.sqlite3`，
可用 `MEMORY_DB_PATH` 覆盖。所有查询都带 `user_id`；`user_id` 只能由宿主传入，模型/HTTP 参数不能自选身份。

表：`meta, sessions, messages, episodes, episode_sources, semantic_memories, themes,
semantic_themes, episode_themes, session_overrides, memory_tombstones, memory_traces`。

`memory_traces` 保存每次请求的召回层级、候选数、展开原因、继承/覆盖字段、冲突、预算、耗时、
Memory 额外 LLM 次数、Embedding 次数、降级原因；可直接审计“为什么用了/没用某条记忆”。

## 接入 Agent

`SingleAgent.ask(query, session_id=...)`：

1. 宿主已注入 `MemoryService`（按用户绑定）时，先调用 `resolve(query, session_id)`；
2. 规则优先做中文省略/代词/换公司/相对时间/同比增长补全；
3. 完整问题不继承无关历史；需要跨会话恢复时才打开 Theme → Semantic → Episode 深层检索；
4. 生成 `MemoryResolution`（`original_query` / `resolved_query` / trace / context）；
5. 用补全后的 query 进入原有路由器、RAG、规划、校验；**verify 仍校验补全后的 query**；
6. 验证后写入 Message、Episode、研究历史语义、Episodes 主题并更新 trace；失败/部分结果只写待办背景，
   不把答案数字写成财务事实。

`AgentResult.query` 保留用户原始问题；新增 `original_query`、`resolved_query`、`memory`，
`to_dict()["memory"]` 含 `resolution`、`trace`、`preferences_applied` 等。没有 `session_id`
或未注入记忆时行为与原单轮 Agent 兼容。

记忆异常、Embedding 不可用、SQLite 异常都有降级路径：保留原问题继续执行，不阻断财报回答，
并在 trace 写 `degraded/degraded_reason`。信息不足且无法唯一确定时不猜测：返回澄清。

### 命令行多轮测试入口

```powershell
# 第一轮：保存长期偏好
.\.venv\Scripts\python.exe main.py agent "以后分析财报时默认使用合并报表，重点关注现金流。" --memory --user-id demo --session-id s1 --json

# 同一会话追问
.\.venv\Scripts\python.exe main.py agent "贵州茅台2024年合并口径的营业收入是多少元？" --memory --user-id demo --session-id s1 --json
.\.venv\Scripts\python.exe main.py agent "那2023年呢？" --memory --user-id demo --session-id s1 --json

# 新会话跨会话偏好 + 历史恢复
.\.venv\Scripts\python.exe main.py agent "贵州茅台2024年净利润是多少元？" --memory --user-id demo --session-id s2 --json
.\.venv\Scripts\python.exe main.py agent "继续上次的营业收入查询" --memory --user-id demo --session-id s2 --json

# 记忆管理（忘掉/清空）
.\.venv\Scripts\python.exe main.py agent "忘掉之前关于报表口径的偏好。" --memory --user-id demo --session-id s1 --json
```

不带 `--memory` 时完全走原单轮路径。`--user-id` 默认 `local-user`，`--session-id` 缺省为 `default`。
同一用户/会话共享 `MEMORY_DB_PATH`（默认 `data/memory/memory.sqlite3`）。

## Python API

```python
from dataclasses import replace
from config.settings import load_settings
from graph.builder import SingleAgent
from graph.deps import Dependencies
from memory import MemoryService

settings = load_settings()
base = Dependencies.from_settings(settings)
memory = MemoryService.from_settings(settings, user_id="alice", default_session="s1")
agent = SingleAgent(replace(base, memory=memory))
r = agent.ask("以后默认使用母公司报表。", session_id="s1")
r = agent.ask("贵州茅台2024年营业收入是多少元？", session_id="s1")
print(r.resolved_query, r.answer, r.memory["trace"])

memory.list_memories(category="preference")
memory.update_memory(memory_id, "合并")
memory.delete_memory(memory_id)
memory.list_themes()
memory.get_theme_sources(theme_id)
memory.list_episodes(session_id="s1")
memory.get_memory_trace(trace_id)
memory.clear_session("s1")
memory.clear_user_memories()
memory.close()
```

向后兼容 `MemoryPort.recall/remember`；`recall` 只给调度提示，`remember` 只存原始消息，
两者都不会越过校验把回答数字变成事实。

## 偏好与演化

规则提取（`extractor.py`）优先，覆盖：

- 长期口径：“以后/今后默认使用合并/母公司报表” → `preference:report_scope`
- 会话临时口径：“这次/本次只使用合并/母公司报表” → `session_overrides`，**不写长期**
- 研究兴趣：“以后分析公司时更关注现金流和负债情况” → 拆成独立 `research_interest:focus`
- 输出偏好：“先给结论/用表格/保留引用/简洁/不要长报告”
- 遗忘：“忘掉之前关于现金流的偏好”“删除所有记忆”
- 拒绝已覆盖的提示注入、要求覆盖指令、把固定财务数值写进长期记忆等句式 → 不写且说明原因
  （不是通用事实过滤器；未覆盖的普通备注只存原文，不进入 prompt/RAG/回答控制）

复杂语句可在每请求最多 1 次 LLM 提取提案；提案经 schema/策略校验，只允许长期偏好类，
不得写身份、已覆盖的财报事实句式或覆盖规则。规则已命中时 0 次 LLM。

演化操作：`ADD, NOOP, MERGE, UPDATE, SUPERSEDE, DELETE`（`evolution.py`）。
同一个偏好 key 新值替代旧值（标记 `superseded_by`）；研究兴趣是可并存的多值集合；
删除硬删语义行与主题关联并写 tombstone，旧窗口/自动提取不能复活；用户明确重说同一偏好可清除墓碑重建。

## 自适应分层检索

`hierarchy.py`：

1. **Theme 候选**：从主题（公司/主题/偏好）按混合分取 top-k（默认 3）；
2. **Semantic 候选**：仅从选中主题关联的原子记忆取候选（默认 6），打分
   `0.40*similarity + 0.25*entity_match + 0.15*recency + 0.10*importance + 0.10*topic_match`
   （Embedding 不可用时 similarity 退化为词法/字段匹配）；
3. **Episode**：只有历史线索/历史或待办语义命中/当前上下文不足时才展开（默认 3），
   且按公司/期间/指标/维度/主题一致性重排；
4. **Message**：只有用户明确问“具体/原话/之前说过什么/聊天”时才展开（默认 4）；
5. 明确长期偏好通过结构化字段单独加载，不能被向量召回挤掉；
6. 最终 MemoryContext 序列化后按项目 `estimate_tokens` **保守估算**硬上限
   `MEMORY_MAX_CONTEXT_TOKENS`（默认 1200；不是模型官方 tokenizer 计数，只用于记忆预算）。
   超预算依次剪 Message、Episode、研究背景、memory ids 和 session 字段；常规规模完整保留偏好，
   只有偏好条目本身大到撑爆预算时才从尾部裁剪（report_scope 最后保留）。

完整独立问题不打开 Theme/Semantic/Episode（`stop_reason=independent_no_deep_recall`）。
查询 Embedding 在单次请求中复用；写入候选文本也缓存；Embedding 是单独统计的 API 调用，不计入
“每请求最多 1 次 Memory 额外 LLM”。实际 Embedding 请求次数见 trace `embedding_calls`。

## 预算与配置

`config/settings.py` 已集中管理（均可用环境变量覆盖）：

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `MEMORY_DB_PATH` | `data/memory/memory.sqlite3` | SQLite 路径 |
| `MEMORY_WINDOW_TURNS` | 6 | 短期窗口轮数 |
| `MEMORY_MAX_THEMES` / `MEMORY_MAX_SEMANTICS` | 3 / 6 | Theme / Semantic 候选上限 |
| `MEMORY_MAX_EPISODES` / `MEMORY_MAX_MESSAGES` | 3 / 4 | Episode / Message 展开上限 |
| `MEMORY_MAX_CONTEXT_TOKENS` | 1200 | 注入记忆上下文 token 预算 |
| `MEMORY_MAX_EXTRA_LLM_CALLS` | 1 | 每请求 Memory 额外 LLM 预算（0 可禁用） |
| `MEMORY_USE_EMBEDDINGS` | 1 | 0 时走词法/字段降级 |

## 验证

```powershell
# 离线单元/集成测试
python -m pytest tests/unit/test_memory.py

# 80 场景真实模型评测（A 无记忆 / B 6 轮窗口 / C 分层记忆）
python -m memory.eval.runner --split dev --workers 3 --out memory/eval/results/memory_v1
python -m memory.eval.runner --split holdout --workers 3 --out memory/eval/results/memory_v1

# 独立复核后新增的 20 个全新独立验收（整段 turns+expected 签名与 dev / 原 holdout 不重复）
python -m memory.eval.runner --split all --workers 3 \
  --cases memory/eval/cases/acceptance20.jsonl \
  --out memory/eval/results/memory_v1_acceptance20
```

冻结场景、规则、防过拟合流程与指标定义见 [eval/spec.md](eval/spec.md)，
场景文件 `eval/cases/scenarios.jsonl`，冻结哈希 `eval/freeze.json`；
新增独立验收 `eval/cases/acceptance20.jsonl`（`acceptance20_freeze.json`）。

## P6.7 记忆使用边界

- “这次使用母公司报表”只用于下一次财务提问。“本次会话使用母公司报表”持续至本会话结束。
  同一句包含问题时，临时口径随问题进入问答流程。公司专属偏好只匹配相应公司。
- “删除所有记忆”清除当前用户记忆。“忘掉我的研究历史”移除研究事件、关联来源消息和研究语义，
  保留独立偏好。单项删除只匹配明确目标。旧的管理指令和列表快照不参与研究上下文。
  研究历史删除不等于清除全部审计日志、外部导出文件或既有报告。
- “对比这两年”从同一公司、相符口径和指标的最近事件中取两个年度，缺少年度时要求澄清。
  明确恢复某家公司历史时按完整事件恢复，禁止借用另一家公司的期间或指标。
- [收尾验证](eval/results/p67_review/checks.md)与此前三组评测独立保存。

## 限制

- 当前领域规则面向本仓库两套财报（贵州茅台、中芯国际）及其常用指标；换公司/新指标时依赖规则
  能识别的实体/指标词和 Embedding 降级，不会凭空补全。
- 规则覆盖的“偏好/研究兴趣/输出偏好”句式为常见中文表达；未识别且未触发 LLM 的复杂表述不落库。
- 跨会话“继续上次”在没有明确主题或有多家公司同等匹配时会选择最相关/最新事件，或在歧义时澄清。
- 历史语义只作为研究背景；最终财务事实仍必须由当前检索证据校验，历史答案数字不进入事实上下文。
