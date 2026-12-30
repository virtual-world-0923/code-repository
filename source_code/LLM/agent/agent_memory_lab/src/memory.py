"""Memory Writer 与 Retrieval 服务：业务决策在 Python 中真实执行。"""

import hashlib
import math
import re
from datetime import datetime, timezone

from src.fixtures import FixtureEmbeddingProvider
from src.mock_llm import FixtureLLMGateway
from src.models import LLMRequest, Memory, MemoryKind, MemoryStatus
from src.storage import FileMemoryRepository


class MemoryService:
    def __init__(self, repository, llm, embeddings):
        self.repository: FileMemoryRepository = repository
        self.llm: FixtureLLMGateway = llm
        self.embeddings: FixtureEmbeddingProvider = embeddings

    def extract_and_save(self, user_id: str, session_id: str, text: str, call_id: str):
        request = LLMRequest(
            operation="memory_extract",
            call_id=call_id,
            system_prompt="提取值得长期保存的用户事实、偏好、项目和经验，返回 memories 数组。",
            user_prompt=f"user_id={user_id}\nsession_id={session_id}\nconversation={text}",
            input_fingerprint=hashlib.sha256(text.encode()).hexdigest(),  # 把字符串 text 算出一个 64 位长的 SHA-256 哈希值。
        )
        output = self.llm.complete(request).output
        saved = []
        for item in output.get("memories", []):
            content = str(item["content"]).strip()
            if len(content) < 4:
                continue
            
            # 当前版采用规范化精确去重；语义近似去重留作后续实验。
            normalized = self._normalize(content)

            # 查找迭代器（Iterator）或生成器（Generator）中符合条件的第一条记录，找不到返回None
            existing = next((m for m in self.repository.list_by_user(user_id) if m.status == MemoryStatus.ACTIVE and self._normalize(m.content) == normalized), None)
           
            if existing:
                existing.importance = max(existing.importance, float(item.get("importance", 0.5)))
                existing.source_refs = sorted(set(existing.source_refs + [session_id]))
                existing.updated_at = datetime.now(timezone.utc)
                existing.version += 1
                self.repository.save(existing)
                saved.append(existing)
                continue
            memory = Memory(
                memory_id=item["memory_id"],
                user_id=user_id,
                memory_kind=MemoryKind(item.get("memory_kind", "semantic")),
                memory_domain=item.get("memory_domain", "general"),
                content=content,
                summary=item.get("summary", content),
                confidence=float(item.get("confidence", 0.9)),
                importance=float(item.get("importance", 0.5)),
                tags=item.get("tags", []),
                entities=item.get("entities", []),
                source_refs=[session_id],
            )
            self.repository.save(memory)
            saved.append(memory)
        return saved

    def retrieve(self, user_id, query, top_k=5):
        # 混合检索：结构化用户过滤 + 关键词得分 + 向量余弦相似度。
        terms = set(self._tokens(query))
        qv = self.embeddings.embed(query)
        scored = []
        for memory in self.repository.list_by_user(user_id):
            if memory.status != MemoryStatus.ACTIVE:
                continue
            text = memory.content + " " + " ".join(memory.tags)
            kw = len(terms & set(self._tokens(text))) / max(1, len(terms))
            vec = self._cosine(qv, self.embeddings.embed(memory.content))
            score = 0.55 * kw + 0.45 * vec
            if score > 0:
                scored.append((score, memory))
        scored.sort(key=lambda pair: (-pair[0], pair[1].memory_id))
        results = [m for _, m in scored[:top_k]]
        for m in results:
            m.access_count += 1
            self.repository.save(m)
        return results

    @staticmethod
    def _tokens(text):
        return re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+", text.lower())

    @staticmethod
    def _normalize(text):
        return re.sub(r"\s+", "", text).lower() # 去除字符串 text 中的所有空白字符（包括空格、换行、制表符等），并将所有字母转换为小写

    @staticmethod
    def _cosine(a, b):
        if not a or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na and nb else 0.0
