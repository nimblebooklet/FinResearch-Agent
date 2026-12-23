# 部署与运行指南

## 1. 支持的环境

| 组件 | 验证/要求 |
|---|---|
| Python | 要求 3.11+；本机 3.12.1 验证 |
| Node.js | 要求 `^20.19.0 || >=22.12.0`（Vite 7）；本机 22.14.0 验证 |
| pnpm | 11.25.0（`frontend/packageManager` 固定；lockfileVersion 9） |
| 操作系统 | Windows 本机验证；纯标准库/Python/Node 代码，不依赖盘符；Linux/macOS 按常规 shell/Docker 路径使用 |
| Docker | 配置已提供；**开发机无 Docker，未实际构建/运行验证**（见 §5） |

项目不需要 Redis、MySQL、Nginx、Node 运行时服务（前端构建成静态文件由 FastAPI 托管）。

## 2. 本地部署（推荐）

### 2.1 安装

```bash
git clone https://github.com/nimblebooklet/FinResearch-Agent.git
cd FinResearch-Agent
python -m venv .venv
# Windows: .venv\Scripts\python.exe -m pip install -e ".[dev]"
# Linux/macOS: source .venv/bin/activate && python -m pip install -e ".[dev]"
cp .env.example .env   # Windows: Copy-Item .env.example .env
```

编辑 `.env`：至少填写 `DEEPSEEK_API_KEY` 与 `EMBEDDING_API_KEY`。`pyproject.toml` 是依赖单一来源
（运行依赖：fastapi、uvicorn、pypdf、pdfplumber、numpy、langgraph、pydantic；开发依赖：httpx、pytest、ruff）。

### 2.2 构建前端

```bash
cd frontend
corepack enable
corepack prepare pnpm@11.25.0 --activate
pnpm install --frozen-lockfile
pnpm build
cd ..
```

`pnpm build` = `tsc --noEmit && vite build`，输出 `frontend/dist/`；**dist 与 node_modules 不入库**。
构建后由 FastAPI 在 `/` 直接托管，无需单独运行前端开发服务器。

### 2.3 启动

```powershell
# Windows PowerShell
.\scripts\start.ps1
# 若系统执行策略为 Restricted，使用：
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
# 或手动
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

```bash
# Linux / macOS
bash scripts/start.sh
# 或手动
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

打开 **http://127.0.0.1:8765**。脚本会检查 `.venv`、Python>=3.11、核心依赖、`.env`、
`frontend/dist/index.html`，缺项时给出修复命令，不自动安装系统软件、不覆盖已有 `.env`。
若 `.env` 不存在，脚本会从模板复制并退出，要求填写后再启动。

`scripts/start.sh` 支持 `PORT` 环境变量（如 `PORT=9000 bash scripts/start.sh`）；PowerShell 脚本支持 `-Port 9000`。

### 2.4 零数据冷启动

仓库不包含 `data/`。首次启动时：

1. `backend/app.py` lifespan 创建 `data/`（以及 `data/workspace.db` 的父目录），初始化
   `events/sessions/runs` 表；`MemoryStore` 自动创建 `data/memory/memory.sqlite3` 与四层表；
2. 空知识库时 `manifest()` 返回 `{"docs": []}`，服务正常启动、首页与 `/api/health` 正常；
3. 空知识库提问会返回明确提示（`知识库为空，尚未建立财报索引。请先在「财报知识库」上传 PDF 财报...`），
   不会因缺 `manifest.json` / `vectors.npy` / `chunks.jsonl` 而崩溃；
4. 在「财报知识库」上传第一份文本型 PDF：解析、切块、向量化、生成 `data/index/web-*` 快照并切换
   `data/index/web-current`；第二份 PDF 只编码新增块并与已有向量合并；重复 PDF 返回提示；
5. 重启服务后，`workspace.db`、`memory.sqlite3` 与 `data/index/web-current` 自动恢复历史、记忆与索引；
6. 缺少 `DEEPSEEK_API_KEY`/`EMBEDDING_API_KEY` 时服务仍可启动，`GET /api/health` 返回布尔状态；
   上传 PDF 会收到 503 并提示设置 `EMBEDDING_API_KEY`；模型调用错误会在结果中提示缺少的变量名。

`data/raw/` 仅用于离线命令行建库；Web 上传的 PDF 存在 `data/index/web-files/`，随增量快照保留。

### 2.5 手动建库（可选）

如不通过 Web 上传，可把合法 PDF 放入 `data/raw/`，然后：

```bash
python -m rag.indexer.build      # 解析/切块 → data/index/chunks.jsonl + manifest.json
python -m rag.indexer.vectors    # 调 Embedding API → vectors.npy / vector_ids.json / vector_meta.json
```

两条命令会重建命令行索引；Web 的 `web-current` 快照不会自动同步。通常直接使用 Web 上传更简单。

## 3. 配置参考

完整模板见 [`.env.example`](../.env.example)；**默认值保持项目原参数，文档不改默认模型/预算**。

### 必填

| 变量 | 说明 |
|---|---|
| `DEEPSEEK_API_KEY` | 主 LLM Key；未设置时也兼容 `LLM_API_KEY` |
| `EMBEDDING_API_KEY` | Embedding 服务 Key；上传、检索、记忆语义向量需要 |

### 模型与端点

| 变量 | 默认 | 说明 |
|---|---|---|
| `LLM_BASE_URL` / `LLM_MODEL` | `https://api.deepseek.com/v1` / `deepseek-chat` | 任何 OpenAI 兼容 `/chat/completions` |
| `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL` / `EMBEDDING_DIM` / `EMBEDDING_BATCH_SIZE` | 硅基流动 / `BAAI/bge-m3` / 1024 / 16 | `/embeddings`；维度必须与模型一致 |
| `RERANK_BASE_URL` / `RERANK_API_KEY` / `RERANK_MODEL` | 空→复用 Embedding / 空→复用 Embedding Key / `BAAI/bge-reranker-v2-m3` | `/rerank`；可留空；失败时回退混合排名 |
| `RERANK_CANDIDATE_K` / `RERANK_TIMEOUT` / `RERANK_MAX_RETRIES` | 30 / 10 / 2 | 精排候选与超时 |
| `ROUTER_BASE_URL` / `ROUTER_MODEL` / `ROUTER_API_KEY` / `ROUTER_TIMEOUT` / `ROUTER_MAX_TOKENS` / `ROUTER_TEMPERATURE` | 空→复用主 LLM / 空→复用 / 空 / 10 / 512 / 0 | 路由器；独立服务时需配 Key |
| `PLANNER_MODEL` / `PLANNER_TIMEOUT` / `PLANNER_MAX_TOKENS` / `PLANNER_TEMPERATURE` | 空→复用主 LLM / 45 / 3072 / 0.1 | 研究规划 |
| `GENERATOR_MAX_TOKENS` / `GENERATOR_EMPTY_RETRY_MAX_TOKENS` | 3072 / 4096 | 生成与重试预算；后者必须 ≥ 前者 |

### 深度研究预算（单请求内）

`RESEARCH_WORKERS=3`、`RESEARCH_CALLS=24`、`RESEARCH_TOOLS=18`、`RESEARCH_SEARCHES=12`、
`RESEARCH_TOKENS=80000`、`RESEARCH_TIMEOUT=240`、`RESEARCH_TASK_TIMEOUT=90`。
详见 [architecture.md](architecture.md)。

### P6 分层记忆

`MEMORY_DB_PATH=data/memory/memory.sqlite3`、`MEMORY_WINDOW_TURNS=6`、`MEMORY_MAX_THEMES=3`、
`MEMORY_MAX_SEMANTICS=6`、`MEMORY_MAX_EPISODES=3`、`MEMORY_MAX_MESSAGES=4`、
`MEMORY_MAX_CONTEXT_TOKENS=1200`、`MEMORY_MAX_EXTRA_LLM_CALLS=1`、`MEMORY_USE_EMBEDDINGS=1`。
`context_tokens` 是项目保守估算（`ceil(字符数/2)`），不是官方 tokenizer 计数。

### 可选评测变量

`QA_GEN_MODEL`、`QA_CHECK_MODEL` 仅离线出题/校验脚本使用，Web 运行不需要。

## 4. 数据目录、备份与隔离

```text
data/
├── workspace.db                  # 会话/运行/SSE 事件/报告索引（SQLite）
├── memory/memory.sqlite3         # P6 四层记忆（SQLite）
├── raw/                          # 手工建库用 PDF（不入库）
└── index/
    ├── chunks.jsonl / manifest.json / vectors.npy / vector_ids.json
    └── web-files/*.pdf + web-<uuid>/ + web-current   # Web 上传与增量快照
```

- `.gitignore` 已排除整个 `data/`、SQLite/WAL/SHM、PDF、npy、上传与记忆库；**不要**为了分享而提交。
- 备份：停服务后复制整个 `data/`（含 WAL/SHM 时确保进程已退出）；恢复：停服务后替换 `data/`。
- 删除单个会话：前端/API `DELETE /api/sessions/{id}` 同时清理会话事件与对应记忆会话；
  `data/index/web-*` 旧快照不自动删除，磁盘占用会随上传次数增长；可停机后清理旧 `web-*`，
  但保留 `web-current` 指向的目录与 `web-files/`。
- 服务为单用户本地设计：单后台队列串行处理上传与研究，不要启动多个写入进程同时访问同一 `data/`。

## 5. Docker 部署（配置已提供，未实际执行）

开发机未检测到 `docker` 命令，因此 **`docker compose up --build` 未在本机执行验证**；
以下为按标准 Docker/Compose 编写的配置与静态检查结果，首次使用请按下文自检。

```bash
cp .env.example .env   # 填好 API Key；.env 不会被复制进镜像（.dockerignore + 非 COPY）
docker compose up --build
# 打开 http://localhost:8765
```

- `Dockerfile` 两阶段：
  1. `node:22-bookworm-slim`：`corepack enable`、`pnpm install --frozen-lockfile`、`pnpm build`；
  2. `python:3.12-slim`：`pip install --no-cache-dir .`，复制 `frontend/dist`，非 root 用户运行 uvicorn。
- 运行时只有 FastAPI 一个服务；`compose.yaml`：
  - 端口发布 `127.0.0.1:8765:8765`（默认不暴露公网；需要服务器部署时请自行加反向代理与鉴权）；
  - `env_file: .env` 读取 API Key 与服务预算，**不把真实 `.env` 打进镜像**；
  - `finresearch-data:/app/data` 命名卷持久保存 SQLite、记忆、上传 PDF 与增量索引；
    `docker compose down` 不删卷；`docker compose down -v` 才会删除（破坏性，请先备份）；
  - `MEMORY_DB_PATH=/app/data/memory/memory.sqlite3` 显式固定在持久卷内；
  - 容器含 `/api/health` HEALTHCHECK。
- 前提：Docker Engine + Docker Compose v2；`.env` 必须存在且至少填 LLM/Embedding Key。
- 自检命令（有 Docker 的机器）：

```bash
docker compose config
docker compose build
docker compose up -d
docker compose ps
curl http://127.0.0.1:8765/api/health
# 上传一份 PDF，重启容器，确认知识库/会话/记忆仍在
docker compose restart
docker compose logs --tail=80
```

- 配置静态检查（本机）：`compose.yaml` YAML 可解析、Dockerfile 指令/COPY 源路径存在、
  `.dockerignore` 排除 `.env`/`data`/`node_modules`/`dist`；**运行态未验证**。

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| `GET /api/health` 显示 `embedding_configured=false` | `.env` 设 `EMBEDDING_API_KEY` 后重启；上传前会返回 503 提示 |
| `llm_configured=false` | 填 `DEEPSEEK_API_KEY`（或 `LLM_API_KEY`）；或使用兼容 `LLM_BASE_URL`/`LLM_MODEL` |
| 空知识库提问显示“知识库为空…” | 在「财报知识库」上传 PDF；或检查 `data/index/manifest.json` |
| 启动 404 / 页面为空 | 未 build 前端：在 `frontend/` 执行 `pnpm install --frozen-lockfile && pnpm build` |
| `pnpm install --frozen-lockfile` 失败 | 确认 pnpm 11.25.0 与 Node 版本；可 `corepack prepare pnpm@11.25.0 --activate` |
| 上传失败“无法解析该 PDF” | 仅支持文本型未加密 PDF（≤50 MB、≤1000 页）；扫描件需先 OCR（项目不内置） |
| 重启后找不到刚上传文档 | 确认用的是同一 `data/`（Docker 下为同一命名卷），且未删除 `web-current` 与对应 `web-*` |
| 端口占用 | PowerShell `-Port 9000` / `PORT=9000 bash scripts/start.sh`；`docker compose` 改 `ports` |
| 数据库写入锁 | 只运行一个服务/进程；不要手动并发写 SQLite 或同时跑多个 uvicorn worker |
| 模型回答慢/费用高 | 检查 `RESEARCH_*` 预算；快速模式用 `--mode fast`；查看结果 `trace` 的 calls/tokens |

## 7. 发布前安全检查

```powershell
git status --short
git diff --cached --stat
git diff --cached --check
.\.venv\Scripts\python.exe scripts\check_release.py --staged --private-term "<你的姓名/私人目录关键词>"
```

扫描器默认检查：真实 token 形式（常见前缀/Bearer/JWT/URL 凭据）、`KEY/TOKEN/SECRET/PASSWORD`
赋值（占位值除外）、Windows 绝对路径、`/Users`/`/home`、私人邮箱、传入的私人关键词，以及
`.env`/密钥文件被暂存；只输出类别/路径/行号，不打印匹配值。发布前必须扫描实际暂存内容，
推送后对 HEAD 与远端干净 clone 再检查。
