# 原始项目规划

以下保留原 main.py 内的架构草案。实际已实现的单轮问答入口和评测方式见 [README](../development-history.md)。

```text
doc_assistant/  —— 智能文档问答 Agent（LangGraph + RAG + 记忆）

注：`doc_assistant/` 就是当前工作目录本身，不要再套一层子目录。

三个约定（违反就会烂掉）：
  1. 依赖单向向下：graph → rag / memory / agent → llm / storage → config / utils
     同层之间不互相 import；节点之间只通过 QAState 通信。
  2. 形状唯一：★ 标记的文件是该层的「合同」，同一个类型只能有一个定义处。
     schema 文件只 import 标准库，不 import 项目内任何模块。
  3. 编号唯一：chunk_id 只由 rag/schema.py::make_chunk_id 生成，别处不得自行拼接。

doc_assistant/
├── main.py                          # CLI 入口：ingest / ask / chat
├── pyproject.toml                   # 依赖与工具配置（ruff / pyright / pytest）
├── .env.example                     # API_KEY / BASE_URL / MODEL 示例
├── .gitignore
├── README.md
├── ARCHITECTURE.md                  # 调用关系与数据流
│
├── config/
│   ├── __init__.py
│   ├── settings.py                  # 读 .env → Settings；只被 main / builder 调用
│   └── prompts/                     # 提示词资源（纯数据，无 __init__.py）
│       ├── route.md
│       ├── rewrite.md
│       ├── generate.md
│       └── verify.md
│
├── graph/                           # 编排层：只负责顺序，不负责能力
│   ├── __init__.py
│   ├── state.py                     # ★ QAState：节点间唯一的通信契约
│   ├── deps.py                      # ★ Deps：注入给节点的依赖容器
│   ├── builder.py                   # 唯一装配处：new 依赖 + add_node + compile
│   ├── routing.py                   # 条件边：纯函数，只读 state，不碰 IO
│   └── nodes/
│       ├── __init__.py
│       ├── route.py                 # 分流：闲聊 / 检索 / 工具
│       ├── rewrite.py               # 多轮指代消解、query 改写
│       ├── recall.py                # 读取长期记忆与画像
│       ├── retrieve.py              # 检索 → 精排 → 压缩（一次做完）
│       ├── generate.py              # 生成答案 + 引用
│       ├── verify.py                # 引用校验，必要时回炉重试
│       └── remember.py              # 判定并写回长期记忆
│
├── rag/                             # 能力层：离线建库 + 在线检索
│   ├── __init__.py
│   ├── schema.py                    # ★ Document / Chunk / Hit / make_chunk_id
│   ├── pipeline.py                  # 离线建库编排（在线问答不调用）
│   ├── bm25.py                      # 词法检索（零依赖，可与向量混合）
│   ├── loader/
│   │   ├── __init__.py
│   │   ├── base.py                  # Loader 协议
│   │   ├── file.py                  # .md / .txt
│   │   └── pdf.py                   # .pdf
│   ├── parser/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   └── markdown.py              # 保留标题层级，供引用定位
│   ├── chunker/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── fixed.py                 # 定长 + 重叠
│   │   └── heading.py               # 按标题切
│   ├── embedding/
│   │   ├── __init__.py
│   │   ├── base.py                  # Embedder 协议
│   │   ├── hash.py                  # 零依赖占位，先把链路跑通
│   │   └── bge.py                   # 本地 bge-small-zh-v1.5
│   ├── indexer/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   └── vector.py                # embedding + vector_store 写入
│   ├── retriever/
│   │   ├── __init__.py
│   │   ├── base.py                  # Retriever 协议
│   │   ├── dense.py
│   │   └── hybrid.py                # dense + bm25 融合
│   ├── reranker/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   └── cross_encoder.py
│   └── compressor/
│       ├── __init__.py
│       ├── base.py
│       └── token_trim.py            # 按 token 预算裁剪上下文
│
├── memory/
│   ├── __init__.py
│   ├── schema.py                    # ★ Profile / Fact / Summary
│   ├── checkpointer.py              # 短期：按 thread_id 存 State 快照（交给 compile）
│   ├── store.py                     # 长期：跨会话事实与画像读写
│   ├── profile/
│   │   ├── __init__.py
│   │   └── builder.py               # 从对话抽取 / 更新画像
│   └── policy/
│       ├── __init__.py
│       ├── write.py                 # 「这条值得记吗」
│       └── decay.py                 # TTL / 冲突合并 / 遗忘
│
├── agent/                           # 工具调用（可延后，别提前建）
│   ├── __init__.py
│   └── tools/
│       ├── __init__.py
│       ├── base.py                  # Tool 协议 + JSON Schema 参数声明
│       ├── registry.py              # name → tool
│       └── docs_search.py           # 把 retriever 包成一个工具
│
├── llm/
│   ├── __init__.py
│   ├── schema.py                    # ★ Message / ToolCall / LLMResponse / Usage
│   ├── client.py                    # LLM 协议 + OpenAI 兼容实现 + MockLLM
│   └── token_budget.py              # token 估算与预算分配
│
├── storage/
│   ├── __init__.py
│   └── vector_store/
│       ├── __init__.py
│       ├── base.py                  # ★ VectorStore 协议（add / search / delete）
│       ├── numpy_store.py           # 零依赖，先跑通
│       └── faiss_store.py           # 数据量上来后替换
│
├── utils/
│   ├── __init__.py
│   ├── log.py                       # 不叫 logging.py，避免遮蔽标准库
│   └── tokenizer.py
│
├── tests/
│   ├── conftest.py                  # FakeLLM / 临时索引 / 小语料 fixture
│   ├── unit/
│   ├── integration/
│   └── fixtures/
│       └── qa_set.jsonl             # 评测集：question / gold_chunk_ids / answer
│
└── data/                            # 纯数据，不放 __init__.py
    ├── raw/
    ├── index/
    ├── checkpoint.db
    └── profile.db
```
