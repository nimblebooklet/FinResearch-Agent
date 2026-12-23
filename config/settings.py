"""项目配置：路径与模型接入。

规矩：**只有这里读环境变量**。其他模块一律通过 Settings 拿配置，
不要在业务代码里 `os.environ[...]`——那样测试就没法替换了。

切块参数（target_size 等）不在这里：它们的家是 rag/chunker/base.py 的
SplitConfig，两处维护会漂移。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Settings", "load_settings"]

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    """把 .env 里的 KEY=VALUE 读进环境变量（已存在的不覆盖）。

    不引入 python-dotenv：就十几行，省一个依赖。
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True, slots=True)
class Settings:
    """不可变配置。需要改值就新建一个，别偷偷改。"""

    root: Path = ROOT
    data_dir: Path = ROOT / "data"
    raw_dir: Path = ROOT / "data" / "raw"
    index_dir: Path = ROOT / "data" / "index"

    # 模型接入（OpenAI 兼容协议；DeepSeek / 硅基流动 / 通义都按这个来）
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    api_key: str = field(default="", repr=False)  # repr 里不打印，避免日志泄露

    # 向量模型（检索用）。bge-m3：1024 维、8192 token 上限、中文强
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"
    embedding_api_key: str = field(default="", repr=False)
    embedding_dim: int = 1024
    embedding_batch_size: int = 16

    # 重排模型（/rerank 接口）。地址和密钥为空时回退到嵌入服务
    rerank_base_url: str = ""
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_api_key: str = field(default="", repr=False)
    rerank_candidate_k: int = 30
    rerank_timeout: float = 10.0
    rerank_max_retries: int = 2  # 含首次请求的总尝试次数

    # Generator 输出预算：首次生成与任意一次重试（空回复/格式/引用修复）统一使用的重试预算
    generator_max_tokens: int = 3072
    generator_empty_retry_max_tokens: int = 4096

    # 出题与校验：必须用不同模型家族，避免「自己出题自己判」
    qa_gen_model: str = "deepseek-ai/DeepSeek-V4-Flash"
    qa_check_model: str = "zai-org/GLM-5.3-Flash"
    router_base_url: str = ""
    router_model: str = ""
    router_api_key: str = field(default="", repr=False)
    router_timeout: float = 10
    router_max_tokens: int = 512
    router_temperature: float = 0
    planner_model: str = ""
    planner_timeout: float = 45
    planner_max_tokens: int = 3072
    planner_temperature: float = 0.1
    research_workers: int = 3
    research_calls: int = 24
    research_tools: int = 18
    research_searches: int = 12
    research_tokens: int = 80000
    research_timeout: float = 240
    research_task_timeout: float = 90
    memory_db_path: Path = ROOT / "data" / "memory" / "memory.sqlite3"
    memory_window_turns: int = 6
    memory_max_themes: int = 3
    memory_max_semantics: int = 6
    memory_max_episodes: int = 3
    memory_max_messages: int = 4
    memory_max_context_tokens: int = 1200
    memory_max_extra_llm_calls: int = 1
    memory_use_embeddings: bool = True

    def __post_init__(self) -> None:
        if not (0 < self.planner_timeout < math.inf and self.planner_max_tokens > 0
                and 0 <= self.planner_temperature <= 2):
            raise ValueError("规划模型参数无效")
        if not (0 < self.router_timeout < math.inf and 0 < self.router_max_tokens
                and 0 <= self.router_temperature <= 2):
            raise ValueError("路由模型参数无效")
        if not self.rerank_base_url:
            object.__setattr__(self, "rerank_base_url", self.embedding_base_url)
        if not self.rerank_api_key:
            object.__setattr__(self, "rerank_api_key", self.embedding_api_key)
        if self.rerank_candidate_k < 1:
            raise ValueError(f"rerank_candidate_k 必须 >= 1，当前 {self.rerank_candidate_k}")
        if not math.isfinite(self.rerank_timeout) or self.rerank_timeout <= 0:
            raise ValueError("rerank_timeout 必须是有限正数")
        if self.rerank_max_retries < 1:
            raise ValueError("rerank_max_retries 必须 >= 1")
        if type(self.generator_max_tokens) is not int or self.generator_max_tokens < 1:
            raise ValueError("generator_max_tokens 必须是正整数")
        if (
            type(self.generator_empty_retry_max_tokens) is not int
            or self.generator_empty_retry_max_tokens < 1
        ):
            raise ValueError("generator_empty_retry_max_tokens 必须是正整数")
        if self.generator_empty_retry_max_tokens < self.generator_max_tokens:
            raise ValueError("generator_empty_retry_max_tokens 不能小于 generator_max_tokens")
        if self.memory_window_turns < 1 or self.memory_max_context_tokens < 100:
            raise ValueError("记忆窗口与上下文预算必须为正")
        if any(v < 0 for v in (self.memory_max_themes, self.memory_max_semantics,
                              self.memory_max_episodes, self.memory_max_messages,
                              self.memory_max_extra_llm_calls)):
            raise ValueError("记忆检索/LLM 预算不能为负")

    def ensure_dirs(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    @property
    def has_embedding_key(self) -> bool:
        return bool(self.embedding_api_key)

    @property
    def has_rerank_key(self) -> bool:
        return bool(self.rerank_api_key)


def load_settings(root: Path | None = None) -> Settings:
    """读取 .env 与环境变量，产出 Settings。"""
    base = Path(root) if root else ROOT
    _load_dotenv(base / ".env")
    embedding_base_url = os.environ.get("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1")
    embedding_api_key = os.environ.get("EMBEDDING_API_KEY", "")
    return Settings(
        root=base,
        data_dir=base / "data",
        router_base_url=os.getenv("ROUTER_BASE_URL", ""),
        router_model=os.getenv("ROUTER_MODEL", ""),
        router_api_key=os.getenv("ROUTER_API_KEY", ""),
        router_timeout=float(os.getenv("ROUTER_TIMEOUT") or "10"),
        router_max_tokens=int(os.getenv("ROUTER_MAX_TOKENS") or "512"),
        router_temperature=float(os.getenv("ROUTER_TEMPERATURE") or "0"),
        planner_model=os.getenv("PLANNER_MODEL", ""),
        planner_timeout=float(os.getenv("PLANNER_TIMEOUT") or "45"),
        planner_max_tokens=int(os.getenv("PLANNER_MAX_TOKENS") or "3072"),
        planner_temperature=float(os.getenv("PLANNER_TEMPERATURE") or "0.1"),
        research_workers=int(os.getenv("RESEARCH_WORKERS") or "3"),
        research_calls=int(os.getenv("RESEARCH_CALLS") or "24"),
        research_tools=int(os.getenv("RESEARCH_TOOLS") or "18"),
        research_searches=int(os.getenv("RESEARCH_SEARCHES") or "12"),
        research_tokens=int(os.getenv("RESEARCH_TOKENS") or "80000"),
        research_timeout=float(os.getenv("RESEARCH_TIMEOUT") or "240"),
        research_task_timeout=float(os.getenv("RESEARCH_TASK_TIMEOUT") or "90"),
        raw_dir=base / "data" / "raw",
        index_dir=base / "data" / "index",
        llm_base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"),
        llm_model=os.environ.get("LLM_MODEL", "deepseek-chat"),
        api_key=os.environ.get("DEEPSEEK_API_KEY", os.environ.get("LLM_API_KEY", "")),
        embedding_base_url=embedding_base_url,
        embedding_model=os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3"),
        embedding_api_key=embedding_api_key,
        embedding_dim=int(os.environ.get("EMBEDDING_DIM", "1024")),
        embedding_batch_size=int(os.environ.get("EMBEDDING_BATCH_SIZE", "16")),
        rerank_base_url=os.environ.get("RERANK_BASE_URL") or embedding_base_url,
        rerank_model=os.environ.get("RERANK_MODEL") or "BAAI/bge-reranker-v2-m3",
        rerank_api_key=os.environ.get("RERANK_API_KEY") or embedding_api_key,
        rerank_candidate_k=int(os.environ.get("RERANK_CANDIDATE_K") or "30"),
        rerank_timeout=float(os.environ.get("RERANK_TIMEOUT") or "10"),
        rerank_max_retries=int(os.environ.get("RERANK_MAX_RETRIES") or "2"),
        generator_max_tokens=int(os.environ.get("GENERATOR_MAX_TOKENS") or "3072"),
        generator_empty_retry_max_tokens=int(
            os.environ.get("GENERATOR_EMPTY_RETRY_MAX_TOKENS") or "4096"
        ),
        qa_gen_model=os.environ.get("QA_GEN_MODEL", "deepseek-ai/DeepSeek-V4-Flash"),
        qa_check_model=os.environ.get("QA_CHECK_MODEL", "zai-org/GLM-5.3-Flash"),
        memory_db_path=Path(
            os.environ.get("MEMORY_DB_PATH")
            or (base / "data" / "memory" / "memory.sqlite3")
        ),
        memory_window_turns=int(os.environ.get("MEMORY_WINDOW_TURNS") or "6"),
        memory_max_themes=int(os.environ.get("MEMORY_MAX_THEMES") or "3"),
        memory_max_semantics=int(os.environ.get("MEMORY_MAX_SEMANTICS") or "6"),
        memory_max_episodes=int(os.environ.get("MEMORY_MAX_EPISODES") or "3"),
        memory_max_messages=int(os.environ.get("MEMORY_MAX_MESSAGES") or "4"),
        memory_max_context_tokens=int(os.environ.get("MEMORY_MAX_CONTEXT_TOKENS") or "1200"),
        memory_max_extra_llm_calls=int(os.environ.get("MEMORY_MAX_EXTRA_LLM_CALLS") or "1"),
        memory_use_embeddings=(os.environ.get("MEMORY_USE_EMBEDDINGS", "1").lower()
                                not in ("0", "false", "no", "off")),
    )
