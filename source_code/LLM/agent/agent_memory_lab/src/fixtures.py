"""本地 Embedding 和工具适配器。

FixtureEmbeddingProvider 优先读取 fixtures/embeddings/embeddings.json 中的固定向量；
未命中时使用稳定哈希向量，保证离线 Demo 对任意输入都可运行。
"""
import hashlib
import json
from pathlib import Path
from typing import Any


class FixtureEmbeddingProvider:
    """Fixture 优先的 Embedding Provider。

    Fixture 文件格式：
    {
      "dimensions": 32,
      "vectors": {
        "规范化后的文本": [0.1, ...]
      }
    }

    注意：哈希回退向量只用于演示向量计算流程，不具备真实语义能力。
    """

    def __init__(self, dimensions: int = 32, fixture_path: Path | None = None):
        self.dimensions = dimensions
        self.vectors: dict[str, list[float]] = {}
        if fixture_path is not None:
            if not fixture_path.exists():
                raise FileNotFoundError(f"Embedding Fixture 不存在：{fixture_path}")
            payload: dict[str, Any] = json.loads(fixture_path.read_text(encoding="utf-8"))
            self.dimensions = int(payload.get("dimensions", dimensions))
            self.vectors = {
                self._normalize(text): [float(value) for value in vector]
                for text, vector in payload.get("vectors", {}).items()
            }
            for text, vector in self.vectors.items():
                if len(vector) != self.dimensions:
                    raise ValueError(
                        f"Embedding 维度错误：{text!r}，期望 {self.dimensions}，实际 {len(vector)}"
                    )

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().split())

    def embed(self, text: str) -> list[float]:
        """返回 Fixture 向量；没有 Fixture 时返回稳定哈希向量。"""
        key = self._normalize(text)
        if key in self.vectors:
            return list(self.vectors[key])
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        return [
            (digest[index % len(digest)] / 127.5) - 1
            for index in range(self.dimensions)
        ]


class ToolRegistry:
    """按名称注册并执行工具。"""

    def __init__(self):
        self.tools = {}

    def register(self, tool):
        '''注册工具'''
        if tool.name in self.tools:
            raise ValueError(f"工具重复注册：{tool.name}")
        self.tools[tool.name] = tool

    def execute(self, name, args):
        if name not in self.tools:
            raise KeyError(f"工具未注册：{name}")
        return self.tools[name].execute(args)


class FixtureTool:
    """从本地 JSON Fixture 返回工具结果，不访问外部网络。"""

    def __init__(self, name: str, path: Path):
        self.name = name
        self.path = path

    def execute(self, arguments):
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        return payload.get("result", {"echo": arguments})
