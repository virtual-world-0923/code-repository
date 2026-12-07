import json
from pathlib import Path
from typing import Any, Optional

import faiss
import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from LLM.RAG.重排_筛选.util import *

# -----------------------------
# 2. 示例数据集（若无外部 data.json 自动使用）
# -----------------------------
SAMPLE_DOCS = [
    {
        "id": "doc_01",
        "text": "错误码 ERR-9042 表示网关连接超时：请先检查上游服务健康状态、连接池耗尽情况以及防火墙策略。",
        "metadata": {"status": "active", "year": 2025, "category": "tech"},
    },
    {
        "id": "doc_02",
        "text": "网关在高峰期出现请求延迟升高时，可先观察线程队列积压与下游接口响应耗时。",
        "metadata": {"status": "active", "year": 2025, "category": "tech"},
    },
    {
        "id": "doc_11",
        "text": "员工出差住宿标准：一线城市（如上海、北京）每晚最高报销 600 元，需凭合规发票报销。",
        "metadata": {"status": "active", "year": 2025, "category": "finance"},
    },
    {
        "id": "doc_12",
        "text": "员工出差餐饮补贴标准：前往上海等城市出差，每人每天发放餐饮补贴 120 元，按自然日核算。",
        "metadata": {"status": "active", "year": 2025, "category": "finance"},
    },
    {
        "id": "doc_13",
        "text": "员工出差市内交通补贴：出差期间可按实际公共交通凭证或定额标准申请交通费用。",
        "metadata": {"status": "active", "year": 2025, "category": "finance"},
    },
    {
        "id": "doc_16",
        "text": "【旧版制度】员工出差返回后需在 7 个工作日内提交报销单，逾期未交将延后处理。",
        "metadata": {"status": "deprecated", "year": 2023, "category": "finance"},
    },
    {
        "id": "doc_17",
        "text": "【新版制度】员工出差返回后需在 30 个自然日内提交报销单及完整票据，超期需部门审批。",
        "metadata": {"status": "active", "year": 2026, "category": "finance"},
    },
    {
        "id": "doc_18",
        "text": "日常办公用品采购申请需在 OA 系统填写预算编号，单笔超 2000 元需总监审批。",
        "metadata": {"status": "active", "year": 2025, "category": "admin"},
    },
]


def load_docs(data_path: str = "data.json") -> list[dict[str, Any]]:
    return SAMPLE_DOCS


# -----------------------------
# 3. 混合检索 + RRF + Rerank + 后置过滤
# -----------------------------
class HybridRerankPipeline:
    def __init__(
        self,
        docs: list[dict[str, Any]],
        embed_model_name: str = "BAAI/bge-small-zh-v1.5",
        rerank_model_name: str = "BAAI/bge-reranker-base",
        rrf_k: int = 60,
    ):
        self.docs = docs
        self.doc_map = {d["id"]: d for d in docs}
        self.doc_ids = [d["id"] for d in docs]
        self.texts = [d["text"] for d in docs]
        self.rrf_k = rrf_k

        # 稀疏检索：jieba + BM25
        self.tokenized_corpus = [list(jieba.cut_for_search(t)) for t in self.texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        # 稠密检索：BGE Embedding + FAISS IndexFlatIP
        self.embed_model = SentenceTransformer(embed_model_name)
        embeddings = self.embed_model.encode(
            self.texts, normalize_embeddings=True, show_progress_bar=False
        )
        embeddings = np.asarray(embeddings, dtype="float32")
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        # 精排模型：Cross-Encoder Reranker
        self.reranker = CrossEncoder(rerank_model_name) # CrossEncoder 交叉编码器

    def search_bm25(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        tokens = list(jieba.cut_for_search(query))
        scores = self.bm25.get_scores(tokens)
        ranked_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in ranked_idx]

    def search_dense(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q_emb = self.embed_model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        q_emb = np.asarray(q_emb, dtype="float32")
        scores, indices = self.index.search(q_emb, top_k)
        results: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1:
                results.append((self.doc_ids[idx], float(score)))
        return results

    def rrf_fuse(
        self,
        bm25_res: list[tuple[str, float]],
        dense_res: list[tuple[str, float]],
        top_k: int = 20,
    ) -> list[tuple[str, float]]:
        
        rrf_scores: dict[str, float] = {} # {doc_id,rrf_score}

        for rank, (doc_id, _) in enumerate(bm25_res, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, (doc_id, _) in enumerate(dense_res, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)

        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return fused[:top_k]

    def run(
        self,
        query: str, # 问题
        post_filters: dict[str, Any] | None = None, # 后置过滤条件
        score_threshold: float | None = None, # 最终重排后的分数阈值
        recall_top_k: int = 10, # 召回 top数量
        rrf_top_k: int = 20, # rrf top数量
        final_top_k: int = 3, # 重排后最终输出top数量
    ) -> dict[str, Any]:
        bm25_list = self.search_bm25(query, top_k=recall_top_k)
        dense_list = self.search_dense(query, top_k=recall_top_k)
        rrf_list = self.rrf_fuse(bm25_list, dense_list, top_k=rrf_top_k)

        # 构造 (query, text) 对进行批量 Rerank
        candidate_ids = [doc_id for doc_id, _ in rrf_list]
        pairs = [(query, self.doc_map[doc_id]["text"]) for doc_id in candidate_ids]
        rerank_scores = self.reranker.predict(pairs)

        reranked: list[dict[str, Any]] = []
        rrf_score_map = dict(rrf_list)
        for doc_id, r_score in zip(candidate_ids, rerank_scores):
            doc = self.doc_map[doc_id]
            reranked.append(
                {
                    "id": doc_id,
                    "rrf_score": float(rrf_score_map[doc_id]),
                    "rerank_score": float(r_score),
                    "metadata": doc["metadata"],
                    "text": doc["text"],
                }
            )

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)

        # 后置过滤：1) 元数据过滤 -> 2) Rerank 分数阈值 -> 3) Top-K 截断
        filtered: list[dict[str, Any]] = []
        for item in reranked:
            if not match_metadata(item["metadata"], post_filters):
                continue
            if score_threshold is not None and item["rerank_score"] < score_threshold:
                continue
            filtered.append(item)

        final_items = filtered[:final_top_k]
        return {
            "query": query,
            "bm25": bm25_list,
            "dense": dense_list,
            "rrf": rrf_list,
            "reranked_all": reranked,
            "filtered_count": len(filtered),
            "final": final_items,
        }


def print_funnel_log(result: dict[str, Any], show_k: int = 5) -> None:
    print("=" * 80)
    print(f"Query: {result['query']}")
    print("-" * 80)
    print(
        "BM25 Top-5 :",
        [(doc_id, round(s, 3)) for doc_id, s in result["bm25"][:show_k]],
    )
    print(
        "Dense Top-5:",
        [(doc_id, round(s, 3)) for doc_id, s in result["dense"][:show_k]],
    )
    print(
        "RRF Top-5  :",
        [(doc_id, round(s, 5)) for doc_id, s in result["rrf"][:show_k]],
    )
    print("-" * 80)
    print(
        f"后置过滤后剩余 {result['filtered_count']} 条 | 最终输出 Top-{len(result['final'])}:"
    )
    for rank, item in enumerate(result["final"], start=1):
        print(
            f"  #{rank}   {item['id']}   rerank={item['rerank_score']:.4f} "
            f"rrf={item['rrf_score']:.5f} meta={item['metadata']}"
        )
        print(f"      {item['text']}")


if __name__ == "__main__":
    docs = load_docs()
    pipeline = HybridRerankPipeline(docs)

    test_queries = [
        {
            "query": "出差回来几天内要交报销单？",
            "post_filters": {"status": "active"},
            "score_threshold": -2.0,
            "final_top_k": 3,
        },
        {
            "query": "去上海出差吃饭每天补多少钱？",
            "post_filters": {"category": "finance"},
            "score_threshold": -1.0,
            "final_top_k": 3,
        },
        {
            "query": "ERR-9042 网关超时怎么排查？",
            "post_filters": None,
            "score_threshold": 0.0,
            "final_top_k": 3,
        },
    ]

    for cfg in test_queries:
        res = pipeline.run(
            query=cfg["query"],
            post_filters=cfg["post_filters"],
            score_threshold=cfg["score_threshold"],
            final_top_k=cfg["final_top_k"],
        )
        print_funnel_log(res)