# FinResearch-Agent 技术架构

本文档描述当前代码中的真实调用关系与数据流。历史规划草稿见
[history/original-project-plan.md](history/original-project-plan.md)，P1–P7 的开发记录见
[development-history.md](development-history.md)。

## 1. 总览

```mermaid
flowchart TB
    subgraph Browser["浏览器 · localhost"]
        UI["React 19 + TypeScript + Vite<br/>研究工作台 / 报告分屏 / PDF.js / 记忆中心"]
    end
    subgraph Service["FastAPI 单服务 (backend/app.py)"]
        API["REST + SSE<br/>/api/runs /events /documents /memories /sessions"]
        WS[("SQLite data/workspace.db<br/>sessions / runs / events")]
        Q["单后台队列<br/>ThreadPoolExecutor(1)"]
        LIB["文库与上传<br/>backend/library.py"]
    end
    subgraph Agent["LangGraph SingleAgent (graph/)"]
        MR["Memory Context Resolver<br/>memory/resolver.py"]
        SUP["Supervisor<br/>rules → 最多一次模型分类"]
        CHAT["chat"]
        RAGNODE["rag · 快速路径"]
        PLAN["research_plan"]
        EXEC["executor · 并行任务"]
        REACT["plan ⇄ tools · ReAct"]
        VER["verify"]
        REPORT["write_report → verify_report"]
    end
    subgraph Brain["领域能力"]
        RAG["Agentic RAG<br/>混合召回→精排→压缩→生成"]
        REC["证据需求 / 定向补检 / 依赖校验"]
        CALC["Decimal 确定性财务计算"]
        MEM["四层记忆<br/>Message / Episode / Semantic / Theme"]
    end
    subgraph Local["本地数据与索引"]
        IDX[("data/index/<br/>chunks.jsonl · vectors.npy · manifest.json")]
        WEBIDX[("data/index/web-* + web-current<br/>Web 增量索引快照")]
        PDFS[("data/raw/ + index/web-files/<br/>原始 PDF")]
        MS[("SQLite memory.sqlite3")]
    end
    LLM["OpenAI 兼容服务<br/>Chat / Embedding / Reranker"]

    UI -->|"fetch + EventSource"| API
    API --> WS
    API --> Q
    API --> LIB
    Q --> MR
    MR -->|"resolved query + MemoryContext"| SUP
    MR <--> MEM
    MEM <--> MS
    SUP --> CHAT
    SUP --> RAGNODE
    SUP --> PLAN
    CHAT --> VER
    RAGNODE --> VER
    PLAN --> EXEC
    PLAN --> REACT
    PLAN -->|plan_only| VER
    EXEC --> REC
    EXEC --> CALC
    EXEC --> RAG
    REACT --> RAG
    REACT --> CALC
    RAG --> IDX
    RAG --> LLM
    REC --> RAG
    CALC --> VER
    REC --> VER
    EXEC --> VER
    RAGNODE --> VER
    VER --> REPORT
    REPORT --> VER
    VER -->|写入运行结果| API
    VER -->|record_turn| MEM
    LIB --> WEBIDX
    LIB --> PDFS
    LIB -->|首次/增量编码| LLM
    WEBIDX --> RAG
    WS --> API
    API -->|静态 dist| UI
```

### 请求生命周期（Web）

1. `POST /api/runs` 在一个事务内检查是否有运行中的任务；无会话时创建会话并写入 `runs`。
2. 唯一的后台线程运行 `SingleAgent.ask`；`agent/progress.py` 的 observer 把节点、检索、工具、
   补检、报告事件写入 `events` 表；`GET /api/runs/{id}/events` 用 SSE 增量推送。
3. 运行完成后将 `AgentResult.to_dict()` 写入 `runs.result`，状态 `done` / `failed`；
   `GET /api/runs/{id}` 用于刷新/回放。
4. 前端在重新加载后通过 `/api/sessions`、`/api/runs` 恢复历史与报告。

## 2. LangGraph 节点和分支

实际边由 `graph/builder.py::build_graph` 定义：

| 节点 | 职责 |
|---|---|
| `supervisor` | 规则路由（`agent/router/rules.py`）；否则最多一次模型分类；返回 `RouteDecision` |
| `chat` | 本地社交/帮助回复，或通用概念对话；无检索证据声明 |
| `rag` | 快速路径：`exact` 精确查表 → `no_document` 缺文档 → `RAGPipeline`；计算题走确定性计算 |
| `research_plan` | Planner 生成/校验任务 DAG；`plan_only` 直接转 verify；失败回退单次 ReAct |
| `executor` | 按依赖并行执行 ResearchTask；每任务检索、局部生成/计算、证据需求检查与定向补检 |
| `plan` / `tools` | ReAct + Function Calling 循环：`list_documents` / `search_documents` / `get_evidence` / `calculate_financial` |
| `verify` | 验证引用、原文偏移、页码、计算与证据边界；失败时隐藏原回答为 error |
| `write_report` | 从已校验任务结果生成 Markdown 研究报告、摘要、章节与覆盖清单 |
| `verify_report` | 逐点检查报告中的数值、引用与上下文绑定；失败时回退证据汇编 |

```mermaid
flowchart TD
    S[START] --> SUP[supervisor]
    SUP -->|chat| CHAT[chat] --> VER[verify]
    SUP -->|fast| RAG[rag] --> VER
    SUP -->|"deep_research 或 plan_only"| RP[research_plan]
    SUP -->|"react=True + rag 分支"| PL[plan] -->|工具调用| TL[tools] -->|继续/收尾| PL
    PL -->|无需工具| RAG
    TL -->|rag| RAG
    TL -->|verify| VER
    RP -->|plan_only| VER
    RP -->|待执行| EX[executor] --> VER
    RP -->|fallback / 无计划| PL
    VER -->|"reports + 已验证 research"| WR[write_report] --> VR[verify_report] --> E[END]
    VER --> E
```

### 预算保护

- 单次研究：`RESEARCH_CALLS=24`、`RESEARCH_TOOLS=18`、`RESEARCH_SEARCHES=12`、
  `RESEARCH_TOKENS=80000`、`RESEARCH_TIMEOUT=240s`、`RESEARCH_TASK_TIMEOUT=90s`；
  `RESEARCH_WORKERS=3`。预算在一个研究的任务间共享，不跨请求复用。
- 首检/补检上限、已验证证据保护与每任务证据需求检查由 `agent/evidence/` 与
  `agent/executor/` 实现；详见下节。
- 快速路的 RAG 精排取 top-5；候选召回 `candidate_k=30`；压缩预算 2000 tokens；
  Generator 首次 3072 tokens、重试 4096 tokens。
- PowerShell/CLI 的 `--workers` 只能降低并发；预算参数不因展示目的静默提高。

## 3. 证据链与财务计算

### 3.1 索引与检索

```text
PDF
  → rag/parser/pdf.py（pypdf + pdfplumber，页面/表格/标题结构）
  → rag/chunker/heading.py（标题感知切块，保留页码/章节/表头）
  → rag/indexer/build.py（chunks.jsonl + manifest.json）
  → rag/indexer/vectors.py（ApiEmbedder 批量编码 → vectors.npy + vector_ids.json）

query
  → rag/retriever/hybrid.py：BM25（本地词法）+ Dense（向量）→ RRF 融合
  → rag/reranker/cross_encoder.py：Cross-Encoder /rerank（失败回退融合排名）
  → rag/compressor：按预算压缩证据，保留表头/单位/跨页关系
  → rag/generator：事实/分析/操作数/JSON 等模式生成 + 结构化引用
  → agent/evidence/fast.py / rag/calculator.py：精确查表、同口径操作数核验与 Decimal 计算
```

- 索引文本把表题、单位、年度列与数据行一起保存；跨页续表会补入表头与单位证据
  （`rag/chunker` 与相关测试）。
- 计算须满足同公司、同期间、同报表口径、同单位、原文操作数可复核；不同口径同时存在且用户
  未指定时保留 `ambiguous` 或多口径试算，不混算。
- 增长率、占比、差值、毛利率/净利率/资产负债率/流动比率/净现比等由 `rag/calculator.py`
  计算，返回操作数、公式、结果与引用编号。

### 3.2 Verify 的边界

`graph/nodes/verify.py` 要求引用 `evidence_id` 对应到当前证据，chunk、页码、原文偏移、计算
操作数与公式可复核；未通过时返回 error 并隐藏回答。记忆模块的 `MemoryContext` **不会**进入
RAG 证据、引用或计算输入；它只用于路由/偏好/历史背景，且显式标注“非财报证据”。

## 4. Planner、并行执行与自主补检

1. **Planner**（`agent/planner/`）：根据问题、目录与领域规则产出
   `research_goal`、`tasks[]`（公司、期间、维度、指标、依赖、证据需求、候选查询）和报告大纲。
   领域白名单/校验器限制任务和需求范围；结构或范围不合法时重试一次或回退 ReAct。
2. **Executor**（`agent/executor/`）：按依赖就绪顺序并行执行任务；预算原子检查。
   每任务先首检（最多 2 次检索），再用原文/计算/局部生成得到结果；可调用确定性计算工具。
3. **证据需求与补检**（`agent/evidence/`）：把任务需求标为 required / supporting / optional；
   逐项检查 satisfied / missing / ambiguous / conflict / unavailable。生成前按公司-期间-口径
   对缺口定向补检一次；已验证证据先固化保护，补检结果合并且保持全局 G 引用编号。
4. **报告**（`agent/report/`）：按计划大纲组织任务结果、摘要、证据卡片、图表和局限；
   程序校验后回填；校验失败回退证据汇编，不编造内容。

## 5. 四层记忆

```mermaid
flowchart TD
    MSG["Message<br/>用户原话 / 最终答案"] --> EP["Episode<br/>研究事件：公司·期间·指标·维度·口径·文档·状态"]
    EP --> SEM["Semantic<br/>原子语义：偏好 / 兴趣 / 输出偏好 / 研究背景 / 待办"]
    SEM --> TH["Theme<br/>公司 / 主题 / 偏好聚合"]
    TH --> TS["Theme 候选 top-3"]
    TS --> SS["Semantic 候选 top-6"]
    SS --> ES["Episode 仅历史线索时展开"]
    ES --> MM["Message 仅原话/具体对话时展开"]
    PREFS["结构化长期偏好<br/>report_scope / focus / output"] --> CTX["MemoryContext<br/>预算内 ≤1200 tokens"]
    SS --> CTX
    ES --> CTX
    MM --> CTX
    CTX --> MR["resolved query + 记忆背景<br/>非证据"]
    MR --> AGENT["SingleAgent"]
    AGENT -->|校验后 record_turn| MSG
    AGENT -->|演化| SEM
```

- 短期：SQLite `messages` 中最近 6 轮 + 最近 Episode 字段；`SessionContext` 仅用于当前会话补全。
- 长期：`semantic_memories`（含状态/适用范围/来源/embedding）、`themes` 与多对多关联、
  `memory_traces`（每次请求的层级、候选、继承/覆盖、预算、耗时、降级等）、`tombstones`。
- 检索：Theme top-3 → Semantic top-6（`0.40 similarity + 0.25 entity + 0.15 recency +
  0.10 importance + 0.10 topic`）；仅历史需求时展开 Episode top-3；只有原话请求才展开 Message top-4。
- 演化：ADD / NOOP / MERGE / UPDATE / SUPERSEDE / DELETE；同 key 单值偏好更新时旧值 superseded；
  改回旧值会同时 supersede 当前 active；删除硬删并写 tombstone；用户隔离由宿主 `user_id` 绑定。
- 写入策略：规则优先；最多 1 次受约束 LLM 提案。LLM 只允许 report_scope（合并/母公司）、
  已知研究维度 focus、输出偏好白名单；自由 note 不由 LLM 写入；规则通用 note 拒绝已覆盖的
  财务数值/身份/固定回答/注入句式。注意：这不是通用事实过滤器，未覆盖的 note 不会进入
  prompt/RAG/回答控制。

完整表结构、事件运算和测试见 [memory/README.md](../memory/README.md)。

## 6. Web 与持久化

- **workspace.db**：`sessions(id,title)`、`runs(id,session,query,status,result,created)`、
  `events(seq,run,data)`；启动时把上次残留的 `running` 标为 `failed`。
- **memory.sqlite3**：四层记忆、来源关联、覆盖、墓碑与 trace；`GET /api/memories` 去除 embedding，
  补充来源用户原话；`PATCH`/`DELETE` 只操作当前宿主用户。
- **上传与增量索引**（`backend/library.py`）：
  1. 验证类型/大小/PDF 头；有运行中上传时 409；无 Embedding Key 时 503 并提示配置；
  2. 在 `data/index` 下的临时目录解析、切块、仅编码新增 blocks；校验旧向量/模型/编号；
  3. 合并旧 chunks/vectors 与新数据，生成新快照目录 `web-<uuid>`；
  4. `prepare()` 构建新检索/Agent bundle 后才原子切换 `data/index/web-current`；失败不破坏旧快照；
  5. 重复 PDF 以 SHA-1 文档号拦截。旧快照保留以便回滚/审计，不自动删除用户数据。
- **上传边界**：单文件 ≤50 MB、≤1000 页、未加密、文本型 PDF；扫描件/OCR 不支持。
- **零数据冷启动**：`data/` 不存在时由 lifespan 和 `MemoryStore` 自动创建；空目录
  `manifest()` 返回空列表；空库提问返回“知识库为空，请先上传 PDF”的明确提示（而不是初始化失败）；
  上传第一份文档时自动 `build_index` 并初始化向量索引。

## 7. 目录映射

| 路径 | 职责 |
|---|---|
| `graph/` | 状态/依赖/节点/条件边；唯一编排入口 `SingleAgent` |
| `agent/` | 路由、Planner、执行器、证据、报告、prompt 与离线评测；`agent/eval` 是评测代码与冻结题集 |
| `rag/` | 解析、切块、索引、embedding、检索、重排、压缩、生成、计算与评测 |
| `memory/` | 四层记忆与评测；`memory/port.py` 保留旧 MemoryPort 协议 |
| `backend/` | FastAPI 单服务、文库上传、静态前端挂载 |
| `frontend/` | React + TypeScript + Vite 工作台（生产 `dist/` 不入库） |
| `config/` | 唯一环境变量入口 `Settings`；`agent/planner/domain.json` 为领域数据 |
| `scripts/` | 本地启动与发布前敏感信息扫描 |
| `docs/` | 架构、评测、部署、历史记录与真实截图 |

## 8. 已知边界

- 主要验证语料为两份公开财报；没有验证任意新公司的完整深度研究泛化。
- `pdfplumber` 表格解析对复杂合并单元格、跨多页多级表头仍有误差；无法解析时明确报错或保留缺口。
- 自然语言分析结论由模型生成，程序只验证可核实的引用/数值/计算；论证充分性仍应人工复核。
- 评测运行于单机、单用户、本地 SQLite；并发写入由一个后台队列串行化，不支持多租户/公网并发。
