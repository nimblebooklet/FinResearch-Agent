"""由宿主按用户和会话绑定实例，模型不能指定身份。"""

from typing import Protocol


class MemoryPort(Protocol):
    def recall(self, query: str) -> str:
        """只提供研究上下文提示，不作为财报证据；P6 服务可接受额外 session_id。"""
        ...

    def remember(self, query: str, answer: str) -> None:
        """兼容端口：只存原始消息，不把回答直接提升为财务事实。"""
        ...
