import json
from pathlib import Path
from typing import Any, Optional

import faiss
import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from LLM.RAG.重排_筛选.util import *


def match_metadata(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """判断单条文档 metadata 是否满足前置过滤条件。
    支持：
      - 精确值匹配：{"status": "active"}
      - 列表/集合包含：{"year": [2025, 2026]}
      - 比较操作符字典：{"year": {"$gte": 2025, "$lt": 2027}}
    """
    if not filters:
        return True

    OPS = {
        "$eq": lambda a,b: a==b,
        "$ne": lambda a,b: a!=b,
        "$gt": lambda a,b: a>b,
        "$gte": lambda a,b: a>=b,
        "$lt": lambda a,b: a<b,
        "$lte": lambda a,b: a<=b,
        "$in": lambda a, b: a in b,
    }

    for key, expected in filters.items(): 
        actual = metadata.get(key)
        if actual is None: # 如果过滤器里的条件metadata里没有对应的属性，拒绝
            return False

        if isinstance(expected, dict):
            for op, val in expected.items(): # dict里面的条件都要检查符合，只要一项不符合，拒绝（一票否决）
                if (op not in OPS) or (not OPS[op](actual, val)): # 如果op不在OPS里 或者 不满足校验规则 拒绝
                    return False
        elif isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False

    return True


class PreFilteredHybridRetriever:
    """支持“前置过滤”的多路召回器（BM25 稀疏检索 + FAISS 稠密检索）。"""

    def __init__(
        self,
        docs: list[dict[str, Any]],
        model_name: str = "BAAI/bge-small-zh-v1.5",
    ) -> None:
        self.docs = docs
        self.id_to_doc = {d["id"]: d for d in docs}
        self.model = SentenceTransformer(model_name)

        # 预计算全量文档的文本向量（L2 归一化），便于前置过滤时快速切片复用
        texts = [d["text"] for d in docs]
        if texts:
            embeddings = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self.all_embeddings = np.asarray(embeddings, dtype=np.float32)
        else:
            self.all_embeddings = np.zeros((0, 384), dtype=np.float32)

        # 预计算全量分词结果，过滤后直接重组语料，避免重复分词
        self.all_tokens = [tokenize_zh(d["text"]) for d in docs]

    def _bm25_search(
        self,
        query: str,
        candidate_indices: list[int],
        top_k: int,
    ) -> list[tuple[str, float]]:
        if not candidate_indices or top_k <= 0:
            return []

        corpus = [self.all_tokens[i] for i in candidate_indices]
        bm25 = BM25Okapi(corpus)
        query_tokens = tokenize_zh(query)
        scores = bm25.get_scores(query_tokens)

        ranked_pairs: list[tuple[str, float]] = []
        for idx_in_sub, doc_idx in enumerate(candidate_indices):
            doc_id = self.docs[doc_idx]["id"]
            ranked_pairs.append((doc_id, float(scores[idx_in_sub])))

        ranked_pairs.sort(key=lambda x: x[1], reverse=True)
        return ranked_pairs[:top_k]

    def _dense_search(
        self,
        query: str,
        candidate_indices: list[int],
        top_k: int,
    ) -> list[tuple[str, float]]:
        if not candidate_indices or top_k <= 0:
            return []

        sub_vectors = self.all_embeddings[candidate_indices]
        dim = sub_vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(sub_vectors)

        q_vec = self.model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_vec = np.asarray(q_vec, dtype=np.float32)

        actual_k = min(top_k, len(candidate_indices))
        scores, indices = index.search(q_vec, actual_k)

        results: list[tuple[str, float]] = []
        for score, sub_idx in zip(scores[0], indices[0]):
            if sub_idx < 0:
                continue
            orig_doc_idx = candidate_indices[int(sub_idx)]
            doc_id = self.docs[orig_doc_idx]["id"]
            results.append((doc_id, float(score)))
        return results

    def recall(
        self,
        query: str,
        filters: dict[str, Any] | None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """执行前置过滤后的双路召回。"""
        candidate_indices = [i for i, doc in enumerate(self.docs) if match_metadata(doc["metadata"], filters)]

        bm25_hits = self._bm25_search(query, candidate_indices, top_k=top_k)
        dense_hits = self._dense_search(query, candidate_indices, top_k=top_k)

        return {
            "query": query,
            "filters": filters,
            "candidate_count": len(candidate_indices),
            "bm25_top_k": bm25_hits,
            "dense_top_k": dense_hits,
        }


def format_hits(hits: list[tuple[str, float]], id_to_doc: dict[str, dict[str, Any]]) -> None:
    if not hits:
        print("    (无召回结果)")
        return
    for rank, (doc_id, score) in enumerate(hits, start=1):
        meta = id_to_doc[doc_id]["metadata"]
        snippet = id_to_doc[doc_id]["text"].replace("\n", " ")[:45]
        print(f"    {rank}. [{doc_id}] score={score:.4f} | meta={meta} | {snippet}...")


def compare_pre_filter(
    retriever: PreFilteredHybridRetriever,
    query: str,
    filters: dict[str, Any],
    top_k: int = 5,
) -> None:
    """对比“无前置过滤”与“有前置过滤”的召回差异。"""
    no_filter_res = retriever.recall(query=query, filters=None, top_k=top_k)
    with_filter_res = retriever.recall(query=query, filters=filters, top_k=top_k)

    print("=" * 72)
    print(f"Query: {query}")
    print(f"前置过滤条件: {filters} | 候选池变化: {len(retriever.docs)} -> {with_filter_res['candidate_count']}")
    print("-" * 72)

    print("【无前置过滤】BM25 Top-K:")
    format_hits(no_filter_res["bm25_top_k"], retriever.id_to_doc)
    print("【有前置过滤】BM25 Top-K:")
    format_hits(with_filter_res["bm25_top_k"], retriever.id_to_doc)

    print("-" * 72)
    print("【无前置过滤】Dense Top-K:")
    format_hits(no_filter_res["dense_top_k"], retriever.id_to_doc)
    print("【有前置过滤】Dense Top-K:")
    format_hits(with_filter_res["dense_top_k"], retriever.id_to_doc)


if __name__ == "__main__":
    current_file_path = Path(__file__).resolve()
    data_file = current_file_path.parent.parent / "data" / "rag_experiment_data.json"
    docs = load_documents(data_file)
    retriever = PreFilteredHybridRetriever(docs)

    # 1. 常规前置过滤实验：仅保留生效中（status == "active"）且年份 >= 2025 的文档
    compare_pre_filter(
        retriever=retriever,
        # query="最新的报销或请假规范是什么？",
        query="HTTP-502-GW88",
        filters={"status": "active", "year": {"$gte": 2026}},
        top_k=3,
    )

    # 2. 过滤过严实验：观察候选池急剧收缩或为空时的表现
    compare_pre_filter(
        retriever=retriever,
        query="系统报错代码处理指南",
        filters={"status": "active", "year": 2099, "department": "non_existent"},
        top_k=5,
    )
