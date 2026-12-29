"""长期记忆模块：
1. 分层存储：情景记忆 (Episodic)、语义记忆 (Semantic)、程序性记忆 (Procedural)
2. 写入与经验巩固 (Consolidation)：抽取、去重、抽象
3. 多因子混合检索：Dense 语义 + BM25 稀疏 + 时间衰减 + 重要度 + 访问频次
4. 冲突覆盖与版本化 (Supersede) + 时序图谱更新
5. 遗忘与混合淘汰 (LRU + LFU + Time Decay)
"""
import math
import re
import uuid
from typing import Any, Dict, List, Tuple

from LLM.agent.agent_memory_lab import config
from LLM.agent.agent_memory_lab.schemas import MemoryItem


def _tokenize(text: str) -> List[str]:
    """轻量分词：兼容中英文与下划线标识符
    假设有一段中英混合的文本：
    text = "我在学习python_3和nlp，很有趣！"
    经过这三行代码处理后，三个变量的具体值如下：
    • en_tokens：['python_3', 'nlp']（连续的英文、数字、下划线组成的词元）
    • zh_chars：['我', '在', '学', '习', '和', '很', '有', '趣']（按顺序提取的所有单个汉字）
    • zh_bigrams：['我在', '在学', '学习', '习和', '和很', '很有', '有趣']（相邻两个汉字拼成的二字组合）

    """
    text = text.lower()
    en_tokens = re.findall(r"[a-z0-9_]+", text) # 提取连续的英文小写字母、数字和下划线（作为一个完整单词/词元）
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text) # 提取单个中文汉字（按字切分）
    # 中文增加二元切片提升语义匹配
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return en_tokens + zh_chars + zh_bigrams


class LongTermMemory:
    def __init__(self, initial_items: List[Dict[str, Any]] = None):
        self.items: List[MemoryItem] = []
        if initial_items:
            for d in initial_items:
                self.items.append(MemoryItem(**d))

    # ---------- 1. 检索：多因子混合排序 ----------
    def _cosine_sim(self, q_tokens: List[str], d_tokens: List[str]) -> float:
        if not q_tokens or not d_tokens:
            return 0.0
        q_set, d_set = {}, {}
        for t in q_tokens:
            q_set[t] = q_set.get(t, 0) + 1
        for t in d_tokens:
            d_set[t] = d_set.get(t, 0) + 1
        # 当把字典传给 set() 函数时，Python 会提取该字典中所有的键（Key）并转换成一个集合
        # & 表示求交集
        common = set(q_set) & set(d_set) # 找出同时存在于 q_set 和 d_set 中的键
        dot = sum(q_set[t] * d_set[t] for t in common)
        norm_q = math.sqrt(sum(v * v for v in q_set.values()))
        norm_d = math.sqrt(sum(v * v for v in d_set.values()))
        return dot / (norm_q * norm_d) if (norm_q and norm_d) else 0.0

    def _bm25_like_score(self, q_tokens: List[str], d_tokens: List[str]) -> float:
        if not q_tokens or not d_tokens:
            return 0.0
        d_freq = {}
        for t in d_tokens:
            d_freq[t] = d_freq.get(t, 0) + 1
        # 简化的 BM25 饱和打分
        k1 = 1.5
        score = 0.0
        for qt in set(q_tokens):
            tf = d_freq.get(qt, 0)
            if tf > 0:
                # 英文标识符/专有名词给予更高精确匹配权重
                boost = 1.4 if re.match(r"^[a-z0-9_]+$", qt) else 1.0
                score += boost * (tf * (k1 + 1)) / (tf + k1)
        return min(1.0, score / max(1.0, len(set(q_tokens))))

    def hybrid_retrieve(self, query: str, top_k: int = None,
                        only_active: bool = True) -> List[Tuple[MemoryItem, Dict[str, float]]]:
        """多因子混合检索：Dense语义 + BM25稀疏 + 时间衰减 + 重要度 + 访问频次"""
        top_k = top_k or config.RETRIEVAL_TOP_K
        q_tokens = _tokenize(query)
        candidates:list[MemoryItem] = [m for m in self.items if (not only_active or m.status == "active")]

        scored = []
        for m in candidates:
            d_tokens:list = _tokenize(m.content + " " + " ".join(m.tags))
            s_dense:float = self._cosine_sim(q_tokens, d_tokens)
            s_bm25:float = self._bm25_like_score(q_tokens, d_tokens)
            s_recency:float = math.exp(-config.TIME_DECAY_LAMBDA * m.created_days_ago) # 记忆条目的时间新鲜度得分（Recency Score），采用指数衰减公式把“距今创建了多少天”映射成 0.0 ~ 1.0 之间的分数
            s_imp:float = m.importance    # 重要度
            s_freq:float = min(1.0, math.log1p(m.access_count) / 3.0)  # 根据被检索/访问次数计算频率得分

            final_score:float = (                       # 计算输入问题和长记忆里的数据得到总分
                config.WEIGHT_DENSE * s_dense
                + config.WEIGHT_BM25 * s_bm25
                + config.WEIGHT_RECENCY * s_recency
                + config.WEIGHT_IMPORTANCE * s_imp
                + config.WEIGHT_FREQUENCY * s_freq
            )
            scored.append((m, {                   # （长记忆数据，每项得分）
                "final": round(final_score, 4),   # 将数字四舍五入到指定的小数位数
                "dense": round(s_dense, 3),
                "bm25": round(s_bm25, 3),
                "recency": round(s_recency, 3),
                "imp": round(s_imp, 2),
                "freq": round(s_freq, 3),
            }))

        scored.sort(key=lambda x: x[1]["final"], reverse=True)
        top_results = scored[:top_k]

        # 更新命中条目的访问计数与最近访问时间（服务于 LRU/LFU）
        for m, _ in top_results:
            m.access_count += 1              # 被检索/访问次数 +1
            m.last_accessed_days_ago = 0.0   # 距今上次被命中的天数 置0

        return top_results

    # ---------- 2. 冲突覆盖与版本化更新 ----------
    def upsert_semantic_with_conflict_resolution(
        self, content: str, subject: str, predicate: str, obj: str,
        importance: float = 0.85, tags: List[str] = None, session_id: str = ""
    ) -> Dict[str, Any]:
        """当 (subject, predicate) 相同但 obj 不同时，将旧记忆标记为 superseded 并写入新版本"""
        superseded_ids = []
        new_version = 1

        for m in self.items:
            if m.memory_type == "semantic" and m.status == "active":
                if m.subject == subject and m.predicate == predicate:
                    if m.obj == obj:
                        # 去重合并：更新访问时间与重要度
                        m.access_count += 1
                        m.importance = max(m.importance, importance)
                        m.created_days_ago = 0.0
                        return {"action": "dedup_merged", "memory_id": m.id, "version": m.version}
                    else:
                        # 冲突覆盖：旧条目失效并保留版本链
                        m.status = "superseded"
                        superseded_ids.append(m.id)
                        new_version = max(new_version, m.version + 1)

        new_item = MemoryItem(
            id=f"mem_{uuid.uuid4().hex[:6]}",
            memory_type="semantic",
            content=content,
            created_days_ago=0.0,
            last_accessed_days_ago=0.0,
            access_count=1,
            importance=importance,
            tags=tags or [],
            session_id=session_id,
            subject=subject,
            predicate=predicate,
            obj=obj,
            version=new_version,
            status="active",
            supersedes_id=superseded_ids[0] if superseded_ids else None,
        )
        self.items.append(new_item)
        evicted = self.evict_if_needed()
        return {
            "action": "superseded" if superseded_ids else "inserted",
            "new_id": new_item.id,
            "superseded_ids": superseded_ids,
            "version": new_version,
            "evicted": evicted,
        }

    # ---------- 3. 写入与经验巩固 (Consolidation) ----------
    def consolidate_episode(self, session_id: str, event_summary: str,
                            extracted_rule: str = None, importance: float = 0.75,
                            tags: List[str] = None) -> Dict[str, Any]:
        """将高价值情景片段写入 Episodic，并按需抽象为 Procedural（程序性规则）"""
        ep_item = MemoryItem(
            id=f"ep_{uuid.uuid4().hex[:6]}",
            memory_type="episodic",
            content=event_summary,
            created_days_ago=0.0,
            last_accessed_days_ago=0.0,
            access_count=1,
            importance=importance,
            tags=tags or [],
            session_id=session_id,
        )
        self.items.append(ep_item)
        result = {"episodic_id": ep_item.id, "procedural_id": None, "evicted": []}

        if extracted_rule:
            # 简单去重检查
            exists = any(
                m.memory_type == "procedural" and m.status == "active" and m.content == extracted_rule
                for m in self.items
            )
            if not exists:
                proc_item = MemoryItem(
                    id=f"proc_{uuid.uuid4().hex[:6]}",
                    memory_type="procedural",
                    content=extracted_rule,
                    created_days_ago=0.0,
                    last_accessed_days_ago=0.0,
                    access_count=1,
                    importance=min(1.0, importance + 0.15),
                    tags=(tags or []) + ["SOP", "rule"],
                    session_id=session_id,
                )
                self.items.append(proc_item)
                result["procedural_id"] = proc_item.id

        result["evicted"] = self.evict_if_needed()
        return result

    # ---------- 4. 遗忘与混合淘汰 (LRU + LFU + Time Decay) ----------
    def evict_if_needed(self) -> List[Dict[str, Any]]:
        """当活跃记忆数超过上限时，按综合保留分淘汰最低分条目"""
        evicted_log = []
        active_items = [m for m in self.items if m.status == "active"]
        while len(active_items) > config.MAX_LONG_TERM_MEMORIES:
            scored = []
            for m in active_items:
                decay = math.exp(-config.TIME_DECAY_LAMBDA * m.last_accessed_days_ago)
                freq_bonus = 0.08 * math.log1p(m.access_count)
                idle_penalty = 0.015 * m.last_accessed_days_ago
                retention_score = m.importance * decay + freq_bonus - idle_penalty
                scored.append((m, retention_score))

            scored.sort(key=lambda x: x[1])
            victim, victim_score = scored[0]
            victim.status = "expired"
            evicted_log.append({
                "id": victim.id,
                "type": victim.memory_type,
                "content": victim.content[:40] + "...",
                "retention_score": round(victim_score, 4),
            })
            active_items.remove(victim)
        return evicted_log

    def format_for_prompt(self, retrieved: List[Tuple[MemoryItem, Dict[str, float]]]) -> str:
        if not retrieved:
            return "(无相关长期记忆)"
        lines = []
        for m, scores in retrieved:
            lines.append(
                f"- [{m.memory_type.upper()}|v{m.version}|score={scores['final']}] {m.content}"
            )
        return "\n".join(lines)
