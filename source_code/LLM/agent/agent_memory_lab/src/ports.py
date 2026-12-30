"""Ports：服务层依赖这些协议，而非具体 JSON / Fixture 实现。"""

from typing import Any, Protocol

from src.models import LLMRequest, LLMResponse, Memory


class MemoryRepository(Protocol):
    def list_by_user(self, user_id: str) -> list[Memory]: ...
    def save(self, memory: Memory) -> None: ...
    def get(self, memory_id: str) -> Memory | None: ...


class LLMGateway(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> list[float]: ...


class Tool(Protocol):
    name: str

    def execute(self, arguments: dict[str, Any]) -> Any: ...
