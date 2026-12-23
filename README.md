# FinResearch-Agent

**企业财报智能研究 Agent** · An AI-powered financial research agent featuring Agentic RAG, autonomous research planning, hierarchical memory, and evidence-grounded financial analysis.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.x-FF6B6B)](https://langchain-ai.github.io/langgraph/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![SQLite](https://img.shields.io/badge/SQLite-local-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Tests](https://img.shields.io/badge/tests-619%20pass%20%2B%2013%20skipped-brightgreen)](#测试与评测)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

上传年报或招股书，用自然语言做财报事实查询、确定性财务计算和带原文引用的深度研究。FinResearch-Agent 是一个可在本地运行的全栈项目：**React 研究工作台 + FastAPI/SSE 服务 + LangGraph 单 Agent + 领域 RAG + 四层金融记忆**。

> 面向个人作品展示与技术面试：重点不在“接一个聊天框”，而在金融场景中的**证据获取、缺口补检、口径消歧、数值复核与可追溯引用**。

## 产品界面

![FinResearch-Agent 首页：黑白极简研究工作台](docs/images/home.png)

<table>
<tr>
<td width="50%"><img src="docs/images/research.png" alt="深度研究工作台：任务进度、财务图表与研究报告分屏"></td>
<td width="50%"><img src="docs/images/source.png" alt="PDF 原文引用溯源：第 63 页合并利润表原件定位"></td>
</tr>
<tr>
<td><img src="docs/images/memory.png" alt="自研记忆中心：偏好、研究兴趣、输出偏好与研究历史"></td>
<td><img src="docs/images/library.png" alt="财报知识库：文档上传与增量索引"></td>
</tr>
</table>

> 截图来自本项目真实运行界面。研究案例使用贵州茅台 2024 年年度报告与中芯国际招股书（公开披露文件）；记忆中心截图使用隔离的演示数据库，不含个人密钥或本地历史数据。完整截图包括 [对话问答](docs/images/chat.png)、[移动端首页](docs/images/mobile.png) 与[记忆主题视图](docs/images/memory-themes.png)。

## 核心功能

- **证据可追溯的问答**：`BM25 + Dense` 混合召回、RRF 融合、Cross-Encoder 精排、证据压缩；每个结论可回到文档、页码、分块和原文偏移。
- **深度研究 Agent**：LangGraph 单 Agent 自适应路由；Planner 生成研究计划与证据需求，DAG 调度并行子任务；缺口识别后最多一轮定向补检；最终报告经过逐点引用与数值复核。
- **金融领域 RAG**：标题感知切块、跨页表格续表、单位上下文保留、合并/母公司口径消歧、证据不足不硬算。
- **确定性财务计算**：增长率、占比、差额、毛利率/净利率/资产负债率/流动比率/净现比等；保留原始操作数、公式、口径与引用。
- **四层金融记忆（自研）**：Message → Episode → Semantic → Theme；短期 6 轮上下文补全、跨会话偏好、历史研究恢复；记忆更新、冲突、删除、遗忘与用户隔离；历史记忆永不作为财报证据。
- **可用的本地产品**：上传 PDF 并增量向量化、SSE 研究事件流、报告分屏、财务图表、PDF.js 原文定位、记忆中心、会话与报告管理。

## 系统架构

```mermaid
flowchart TD
    U[用户] --> FE["React + TypeScript + Vite 研究工作台"]
    FE -->|"REST + SSE"| API["FastAPI 单服务"]
    API --> WS[("SQLite workspace.db<br/>会话 / 运行 / 事件 / 报告")]
    API --> MEM[("SQLite memory.sqlite3<br/>四层记忆")]
    API --> MC["Memory Context Resolver<br/>短期上下文 / 偏好 / 历史恢复"]
    API --> UP["PDF 上传 / 增量索引"]
    API --> AG["LangGraph SingleAgent"]
    MC --> AG
    AG --> SUP["Supervisor 自适应路由"]
    SUP --> CHAT["普通对话"]
    SUP --> FAST["快速路径<br/>精确查表 / RAG / 财务计算"]
    SUP --> DEEP["深度研究<br/>Planner → 并行 Executor"]
    DEEP --> EXEC["任务执行 / ReAct / Function Calling"]
    EXEC --> REC["证据需求检查 / 定向补检"]
    EXEC --> RAG["RAG 检索"]
    FAST --> RAG
    RAG --> RET["BM25 + Dense → RRF → Rerank → 压缩"]
    RET --> IDX[("本地索引<br/>chunks / vectors / manifest")]
    UP --> IDX
    DEEP --> REPORT["研究报告生成"]
    REC --> VERIFY["Verify<br/>引用 / 原文 / 数值 / 计算校验"]
    RAG --> VERIFY
    CHAT --> VERIFY
    REPORT --> VERIFY
    VERIFY -->|通过| WRITE["运行与报告持久化 + Memory 写回"]
    WRITE --> WS
    WRITE --> MEM
    API -.-> LLM["OpenAI 兼容服务<br/>LLM / Embedding / Reranker"]
```

更详细的节点、预算与数据结构见 [docs/architecture.md](docs/architecture.md)。Agent 工作流与记忆结构图也在其中。

## Agent 工作流程

1. **入口与记忆解析**：宿主绑定 `user_id`，请求只带 `session_id`；`MemoryService.resolve` 用规则优先补全省略问法、加载长期偏好与历史背景，必要时按 Theme → Semantic → Episode → Message 展开。
2. **Supervisor**：规则优先，未命中时最多一次模型分类；路由到 Chat、快速问答或 Deep Research。
3. **快速路径**：精确查表、RAG、确定性财务计算；不足时给出 `insufficient` / `ambiguous` / `missing_documents`，不猜。
4. **深度研究**：Planner 输出可校验的任务 DAG 与证据需求；Executor 并行执行“检索 → 局部生成 / 计算 → 证据需求检查”；按公司/期间/口径对缺口定向补检一次。
5. **校验与报告**：Verify 检查引用绑定、原文偏移、操作数与公式；通过后生成带摘要、图表、引用和局限的 Markdown 报告。
6. **写回**：校验后的结果写入会话/报告；记忆模块记录原始消息、研究事件与历史背景，更新偏好与主题。记忆上下文明确标注“非财报证据”。

## 五个技术亮点

### 1. 自适应 Agent 编排

- LangGraph 单 Agent：`supervisor → chat / rag / research_plan / executor / report`，所有结果必须经过统一 Verify。
- 规则优先路由 + 一次受约束模型分类；简单事实查询走快速路径，报告型/多维度问题走深度研究。
- Planner 的任务、指标、证据需求经过领域规则校验；执行器按任务依赖并行调度，并受全局 calls/tools/searches/tokens 预算约束。

### 2. 自主补充检索与证据需求建模

- 把“用户到底需要哪些公司的哪些指标/口径/期间”显式建模为 Evidence Requirement。
- 生成前逐项检查披露证据；缺口可用时定向补检，已验证证据先固化，避免“补检把已满足的证据挤掉”。
- 计算题检查原始操作数是否齐全、同公司同期间同口径同单位；不满足时停止计算并说明缺少什么。

### 3. 金融领域 Agentic RAG

- 结构感知切块与跨页表格续表；表题、单位、年度列与数值行一起进入索引上下文。
- BM25 + 向量召回 → RRF → Cross-Encoder 精排 → 预算内证据压缩；精排失败可回退。
- 同一金额区分合并/母公司披露；增长率等计算保留原文引用与可复算公式。

### 4. 借鉴 xMemory 的自研四层记忆

- **Message**：原始轮次，只作历史上下文，不可作为证据。
- **Episode**：一次研究事件（公司、期间、指标、维度、口径、文档、状态、摘要）。
- **Semantic**：带适用范围、来源、重要度、置信度的长期偏好/研究兴趣/历史背景。
- **Theme**：公司、主题、偏好聚合，支撑自顶向下的按需检索。
- 短期 6 轮上下文；偏好更新/冲突/删除/遗忘与 tombstone；用户隔离；LLM 提案白名单与写入策略；预算内 MemoryContext（默认 ≤1200 tokens，按项目估算）。
- 详细设计、SQLite 表与评测见 [memory/README.md](memory/README.md)。

### 5. 可追溯财务分析与自动化评测

- 每个财务回答绑定结构化 citations：文档、页码、chunk、原文偏移；引用可打开原文 PDF 对应页。
- 增长率、占比、差额与常见比率均为 Decimal 确定性计算，保留操作数、公式和全局引用编号。
- 真实模型端到端评测、记忆 A/B/C 消融、离线审计与 630+ 自动化测试；完整数据与局限见 [docs/evaluation.md](docs/evaluation.md)。

## 真实评测结果

> 以下均为固定题库上的历史正式结果，**不是当前所有代码/所有财报上的泛化准确率**，也不能互相替代。评测主要使用两份公开财报（贵州茅台 2024 年报、中芯国际招股书）；没有重新运行本轮收尾的所有模型评测。

| 评测 | 结果 | 说明 |
|---|---|---|
| Agent 端到端（24 道冻结题 + 20 道信息不足） | **严格通过 21/24 = 87.50%**；简单问答 8/8；深度报告 12/15 = 80%；信息不足 20/20 | P5.7 结果；P6 关闭记忆回归同样 21/24、20/20；剩余 Q2/Q6/Q9 |
| P6 回归离线审计 | 引用定位 **66/66**；财务计算复算 **19/19**；fallback 0 | 关闭记忆的原链路回归 |
| 记忆专项 · 原 80 场景 | A 无记忆 **18/80 = 22.50%**；B 6 轮窗口 **52/80 = 65.00%**；C 分层记忆 **79/80 = 98.75%** | 记忆专项题，不是整个 Agent 准确率；原 20 holdout 有 4 题与 dev 重复 |
| 记忆专项 · 新增 20 独立场景 | A **5/20 = 25%**；B **16/20 = 80%**；C **20/20 = 100%** | 与旧题整段签名不重复；范围为两份财报相关场景 |
| RAG Generator 组件评测 | 73 题 × A/B 两组；事实值 56/56、引用 192/192、证据不足 20/20 | 组件级、非端到端；见报告 |
| 单轮 RAG V2 | 严格通过 41/48 = 85.42% | 旧版单轮协议；不要与 Agent 端到端混算 |
| 离线自动化测试 | 无本地语料：**619 passed + 13 skipped**；有 `data/index` 的完整环境：**632 passed** | 测试数量不是真实用户问题数；13 项依赖本地财报索引或旧 baseline 产物 |

**重要限制**：P6.7 只做离线回放与专项修复，没有重新完整执行三组模型评测；上表记忆分数来自此前正式运行，不能包装成“最新代码重新评测”。新增 20 题样本范围有限。评测数据、指标定义、原始报告与复现命令见 [docs/evaluation.md](docs/evaluation.md)。

## 快速开始

### 前置要求

- Python **3.11+**（本机在 Python 3.12.1 验证）
- Node.js **22.14.0**（版本要求 `^20.19.0 || >=22.12.0`）与 **pnpm 11.25.0**
- 可用的 OpenAI 兼容 LLM API，以及 Embedding API（当前示例接入 DeepSeek + 硅基流动；其他兼容网关填写对应 base URL/model 即可）
- 可选：Docker + Docker Compose（配置已提供，本仓库开发机未安装 Docker，详见 [docs/deployment.md](docs/deployment.md)）

### 本地启动（推荐）

```bash
git clone https://github.com/nimblebooklet/FinResearch-Agent.git
cd FinResearch-Agent

python -m venv .venv
# Windows: .venv\Scripts\python.exe -m pip install -e ".[dev]"
# Linux/macOS: source .venv/bin/activate && python -m pip install -e ".[dev]"

cp .env.example .env          # Windows: Copy-Item .env.example .env
# 编辑 .env，至少填写 DEEPSEEK_API_KEY 与 EMBEDDING_API_KEY

cd frontend
corepack enable && corepack prepare pnpm@11.25.0 --activate
pnpm install --frozen-lockfile
pnpm build
cd ..

# Windows（若系统执行策略禁止直接运行脚本，用下一行）
.\scripts\start.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
# Linux/macOS
bash scripts/start.sh
```

打开 **http://127.0.0.1:8765**。也可以手动启动：

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

`data/` 不是必需文件：首次启动会自动创建空 SQLite 数据库与所需目录；在「财报知识库」上传第一份 PDF 后，后端会解析、切块、向量化并建立索引，第二份 PDF 只编码新增内容。服务重启后知识库、会话、报告与记忆自动恢复。

### Docker 启动

```bash
cp .env.example .env    # 填好 API Key
docker compose up --build
# 打开 http://localhost:8765
```

Docker 配置为多阶段构建（Node 构建前端 → Python 运行 FastAPI），只向宿主 `127.0.0.1` 发布端口；SQLite 与会话/上传/索引数据保存在 `finresearch-data` 命名卷中。详见 [docs/deployment.md](docs/deployment.md)。**本机未安装 Docker，Docker 构建与 compose 未实际执行验证；仅完成静态配置检查。**

## API 配置

首次启动前只需关心两个必填项：

| 变量 | 必填 | 默认值 | 用途 |
|---|---:|---|---|
| `DEEPSEEK_API_KEY` | 是 | — | LLM（对话、路由、规划、报告）。兼容旧别名 `LLM_API_KEY` |
| `EMBEDDING_API_KEY` | 是 | — | `/embeddings` 向量服务；上传、检索、记忆语义索引 |
| `LLM_BASE_URL` / `LLM_MODEL` | 否 | `https://api.deepseek.com/v1` / `deepseek-chat` | OpenAI 兼容 `/chat/completions` 地址与模型 |
| `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL` / `EMBEDDING_DIM` | 否 | 硅基流动 / `BAAI/bge-m3` / `1024` | 向量服务与维度 |
| `RERANK_BASE_URL` / `RERANK_API_KEY` / `RERANK_MODEL` | 否 | 复用 Embedding 服务 / key / `BAAI/bge-reranker-v2-m3` | Cross-Encoder 精排；不可用时可回退混合排名 |
| `ROUTER_BASE_URL` / `ROUTER_MODEL` / `ROUTER_API_KEY` | 否 | 复用主 LLM | 路由模型；独立服务时填写 |
| `PLANNER_MODEL` | 否 | 复用主 LLM | Planner 模型 |
| `RESEARCH_WORKERS` / `RESEARCH_CALLS` / `RESEARCH_TOOLS` / `RESEARCH_SEARCHES` / `RESEARCH_TOKENS` / `RESEARCH_TIMEOUT` / `RESEARCH_TASK_TIMEOUT` | 否 | 3 / 24 / 18 / 12 / 80000 / 240 / 90 | 深度研究预算 |
| `MEMORY_*` | 否 | 见 `.env.example` | 记忆数据库、窗口、候选数与 token 预算（默认 1200），额外 LLM 上限 1/请求 |

- 所有服务调用都在**服务端**通过环境变量读取，浏览器端不包含任何 API Key。
- 支持任何 OpenAI 兼容的 `/chat/completions` 与 `/embeddings` 网关；Reranker 需 `/rerank` 协议，留空时回退到混合排名。修改 base URL 时请确认相应模型名与维度一致。
- 完整逐项模板见 [`.env.example`](.env.example)；未填写密钥时会启动空服务、前端可打开，但提问/上传会给出明确的配置提示，`GET /api/health` 可查看 `llm_configured` / `embedding_configured` / `documents`。
- 未设置 `DEEPSEEK_API_KEY` 时也兼容 `LLM_API_KEY`。

## 使用示例

### Web 研究流程

1. 打开首页 → 左侧「财报知识库」→ 上传文本型 PDF（≤50 MB、≤1000 页；暂不支持加密/纯扫描件）。
2. 在输入框用自然语言提问；快速模式直接给带引用的结论，深度研究模式展示任务进度、补检与报告分屏。
3. 点击引用查看页码、原文分块与 PDF 原件；展开计算依据可看操作数与公式。
4. 在「记忆中心」查看/编辑/删除长期偏好与历史研究背景；输入“以后默认使用合并报表”“重点关注现金流”等即可保存偏好。

### 命令行与 Python

```powershell
# 常规问答（需配置 .env 与已建索引）
.\.venv\Scripts\python.exe main.py agent "贵州茅台2024年合并口径的营业收入是多少元？" --json
.\.venv\Scripts\python.exe main.py agent "综合分析贵州茅台2024年的盈利能力与现金流，生成研究报告"

# 带记忆的多轮对话（同一 --user-id + --session-id）
.\.venv\Scripts\python.exe main.py agent "以后分析财报时默认使用合并报表，重点关注现金流。" --memory --user-id demo --session-id s1 --json
.\.venv\Scripts\python.exe main.py agent "贵州茅台2024年合并口径的营业收入是多少元？" --memory --user-id demo --session-id s1 --json
.\.venv\Scripts\python.exe main.py agent "那2023年呢？" --memory --user-id demo --session-id s1 --json
.\.venv\Scripts\python.exe main.py agent "继续上次的营业收入查询" --memory --user-id demo --session-id s2 --json
```

```python
from config.settings import load_settings
from graph.builder import SingleAgent

agent = SingleAgent.from_settings(load_settings())
result = agent.ask("中芯国际2019年营业收入是多少万元？")
print(result.status, result.answer)
for ref in result.citations:
    print(ref.evidence_id, ref.doc_title, sorted({s.page for s in ref.spans}))
```

Web API 摘要（无登录，仅本地单用户）：

| 方法与路径 | 用途 |
|---|---|
| `POST /api/documents?name=报告.pdf` | 上传 PDF（`Content-Type: application/pdf`），进入单后台队列处理 |
| `GET /api/library` / `GET /api/documents` | 知识库与已索引文档 |
| `POST /api/runs` → `GET /api/runs/{id}` | 提交问题、轮询结果 |
| `GET /api/runs/{id}/events` | SSE 研究事件流（`run_started`、节点/检索进度、`end`） |
| `POST /api/runs/{id}/cancel` | 停止当前研究 |
| `GET /api/sessions`、`GET/PATCH/DELETE /api/sessions/{id}` | 历史对话管理 |
| `GET /api/reports` | 已生成的研究报告列表 |
| `GET /api/memories`、`PATCH/DELETE /api/memories/{id}` | 记忆中心查看/编辑/删除 |
| `GET /api/health` | 启动检查：文档数与配置状态（不返回密钥） |

## 项目结构

```text
FinResearch-Agent/
├── agent/                  # 路由、Planner、ReAct、执行器、证据检查、报告与评测
├── backend/                # FastAPI 单服务：会话/运行/SSE/上传/记忆/静态前端
├── config/                 # Settings（唯一环境变量入口）与领域配置
├── graph/                  # LangGraph 状态、依赖装配、节点与 verify
├── llm/                    # OpenAI 兼容 ChatClient（重试、token/usage）
├── memory/                 # 四层记忆、演化、检索、CLI 端口与 80+20 评测
├── rag/                    # 解析/切块/BM25/向量/精排/压缩/计算/Generator 与评测
├── storage/                # NumPy 向量存储
├── frontend/               # React + TypeScript + Vite 工作台（截图见 docs/images）
├── tests/                  # 离线单元/集成测试
├── scripts/                # start.ps1 / start.sh / check_release.py
├── docs/                   # architecture / evaluation / deployment / 历史记录 / 图片
├── Dockerfile              # 多阶段构建
├── compose.yaml            # 单服务 + 持久化卷
├── .env.example            # 完整配置模板（无真实密钥）
└── pyproject.toml          # 依赖与工具配置单一来源
```

原始 `ARCHITECTURE.md` 的规划草稿已归档至 [docs/history/original-project-plan.md](docs/history/original-project-plan.md)；P1–P7 详细开发记录归档于 [docs/development-history.md](docs/development-history.md)。当前架构见 [docs/architecture.md](docs/architecture.md)；后端与前端说明见 [frontend/README.md](frontend/README.md) 和 [memory/README.md](memory/README.md)。

## 测试与评测

```bash
python -m pytest tests rag/compressor/tests rag/generator/tests -q
```

当前在无本地语料/无 API Key 的干净仓库中为 **619 passed + 13 skipped**；跳过项来自
`rag/generator/tests/test_real_eval.py` 与 `rag/compressor/tests/test_compressor_cross_page.py`
（需要 `data/index/chunks.jsonl` 中的真实财报/中芯国际跨页 chunks，以及旧 baseline 产物）。
在带有项目本地两份财报索引的开发环境中为 **632 passed**。测试使用临时目录、合成 PDF 与离线向量，
不使用私人财报/API Key；测试总数不是用户问题数，也不能替代真实模型评测。

```bash
# 真实模型评测（需配置 API；会产生费用，结果写入新目录）
python -m agent.eval.eval_accuracy --out agent/eval/results/my_run
python -m memory.eval.runner --split dev --workers 3 --out memory/eval/results/my_memory_run
python -m rag.eval.e2e_eval --out rag/eval/results/my_rag_run --workers 2
```

更多复现方法、评测指标、历史结果与注意事项见 [docs/evaluation.md](docs/evaluation.md)，以及以下精选档案：

- [P5.7 / P6 回归验收报告](agent/eval/results/reliability_v3/report.md) · [P6 回归说明](agent/eval/results/reliability_v3_p6/regression.md)
- [P6 分层记忆最终报告](memory/eval/results/memory_v1/report.md) · [独立复核记录](memory/eval/results/memory_v1/independent_review.md)
- [Generator 真实模型评测](rag/generator/eval/results/generator_final_v1/report.md) · [单轮 RAG V2 报告](rag/eval/results/pipeline_v2/report.md)

## 数据隐私与项目限制

- **本地优先**：应用默认只监听 `127.0.0.1:8765`；数据保存在本地 `data/`（会话/报告 SQLite、PDF、向量索引、记忆 SQLite）。没有账号系统、云端多租户或公网访问控制，请勿直接暴露公网。
- **无私有数据**：仓库不包含真实 `.env`、API Key、原始财报 PDF、向量索引、历史会话、用户记忆或逐题原始模型输出；`.gitignore` 与 [scripts/check_release.py](scripts/check_release.py) 用于发布前检查。
- **第三方材料**：截图中的财报页面来自公开披露文件，仅作为产品功能展示；请按原始材料许可使用。上传的 PDF 文本会发送给你配置的 Embedding/LLM 服务并产生用量。
- **评测范围有限**：主要使用两份公开财报；长表格、扫描件、OCR、新公司泛化仍是已知限制。深度研究报告的引用与数值由程序复核，但自然语言论证的充分性仍需人工判断。
- **已知残余**：24 题中 Q2（复杂表格）、Q6（部分比率检索/歧义）、Q9（未标口径的叙述绑定）仍不严格通过；P6 记忆专项 80 题中 C 的唯一失败是既有 RAG 的存货“余额/净额”口径歧义。详见评测文档。
- **Docker 未在本机实测**：配置文件按标准多阶段构建编写，最终报告如实标记为静态检查；常规本地启动已验证。
- **许可证**：MIT License，见 [LICENSE](LICENSE)（Copyright © 2026 nimblebooklet）。

## 技术参考与致谢

- xMemory：*Beyond RAG for Agent Memory: Retrieval by Decoupling and Aggregation*，[arXiv:2602.02007](https://arxiv.org/abs/2602.02007)（本项目的领域分层记忆为借鉴其“解耦再聚合/按需展开”思想的自研金融实现）
- [LangGraph](https://langchain-ai.github.io/langgraph/) · [FastAPI](https://fastapi.tiangolo.com/) · [React](https://react.dev/) · [Vite](https://vite.dev/) · [PDF.js](https://mozilla.github.io/pdf.js/)
- [pypdf](https://pypdf.readthedocs.io/) · [pdfplumber](https://github.com/jsvine/pdfplumber) · [NumPy](https://numpy.org/) · [Shields.io](https://shields.io/)
- 感谢 DeepSeek / 硅基流动的兼容 API 与所有开源维护者。
