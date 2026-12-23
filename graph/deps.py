"""依赖按需装配。纯聊天无需加载索引或配置向量服务。"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

from agent.executor.budget import Limits
from agent.planner.planner import Planner
from agent.router.llm_router import router_client
from config.settings import Settings
from llm.client import ChatClient
from memory.port import MemoryPort
from rag.generator import ChatBackend
from rag.pipeline import RAGPipeline


@dataclass(frozen=True)
class Dependencies:
    chat: Callable[[], ChatBackend]
    pipeline: Callable[[], RAGPipeline]
    memory: MemoryPort | None = None
    router: Callable[[], ChatBackend] | None = None
    router_temperature: float = 0
    router_max_tokens: int = 512
    planner: Callable[[], Planner] | None = None
    limits: Limits = Limits()

    @classmethod
    def from_settings(cls, settings: Settings) -> "Dependencies":
        @lru_cache(maxsize=1)
        def chat() -> ChatClient:
            return ChatClient(settings.llm_base_url, settings.api_key, settings.llm_model)

        @lru_cache(maxsize=1)
        def pipeline() -> RAGPipeline:
            return RAGPipeline.from_settings(settings)

        limits = Limits(**{k: getattr(settings, "research_"+k) for k in Limits.__annotations__})
        return cls(chat, pipeline, limits=limits, router=lambda: router_client(settings),
                   router_temperature=settings.router_temperature,
                   router_max_tokens=settings.router_max_tokens,
                   planner=lru_cache(maxsize=1)(lambda: Planner.from_settings(settings)))
