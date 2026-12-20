import faiss
import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from LLM.RAG.重排_筛选.util import *


class HybridRetriever:
    def __init__(self, docs: list[dict], embedding_model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.docs = docs
        self.doc_map: dict[str, dict] = {d["id"]: d for d in docs}
        self.doc_ids: list[str] = [d["id"] for d in docs]
        self.texts: list[str] = [d["text"] for d in docs]

        # 1. 构建 BM25 索引
        tokenized_corpus = [tokenize_zh(t) for t in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. 构建 FAISS 余弦相似度索引（向量归一化后用 IndexFlatIP）
        self.embedder = SentenceTransformer(embedding_model_name)
        embeddings = self.embedder.encode(
            self.texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        emb_np = np.asarray(embeddings, dtype="float32")
        dim = emb_np.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(emb_np)

    def search_bm25(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q_tokens = tokenize_zh(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in ranked_idx]

    def search_dense(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q_emb = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_np = np.asarray(q_emb, dtype="float32")
        scores, indices = self.faiss_index.search(q_np, top_k)
        results: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1:
                results.append((self.doc_ids[idx], float(score)))
        return results


def rrf_fuse(
    ranked_lists: dict[str, list[tuple[str, float]]],
    k: int = 60,  # k: 平滑常数. Defaults to 60.
    top_k: int = 20,
) -> list[dict]:
    """对多路检索结果执行 RRF 融合、去重与降序排序。

    Args:
        ranked_lists: 各路检索器召回的文档 {"通道名称"：{doc_id,分数}}
        k: 平滑常数. Defaults to 60.
        top_k：融合之后取出前top位. Defaults to 20.

    Returns:
        {
            doc_id:{
                doc_id：文档id,
                rrf_score：rrf总分,
                channels:{
                    rank:通道里排名，
                    score：通道里分数，
                    rrf_contrib：当前通道贡献rrf多少
                }
            }
        }
    """
    fused_map: dict[str, dict] = {}

    for channel, results in ranked_lists.items():
        for idx, (doc_id, raw_score) in enumerate(results):
            rank = idx + 1  # 排名从 1 开始
            contrib = 1.0 / (k + rank)

            if doc_id not in fused_map:
                fused_map[doc_id] = {
                    "doc_id": doc_id,
                    "rrf_score": 0.0,
                    "channels": {},
                }

            fused_map[doc_id]["rrf_score"] += contrib
            fused_map[doc_id]["channels"][channel] = {
                "rank": rank,
                "score": round(float(raw_score), 4),
                "rrf_contrib": round(contrib, 6),
            }

    fused_list = sorted(
        fused_map.values(),
        key=lambda x: x["rrf_score"],
        reverse=True,
    )
    return fused_list[:top_k]


def run_comparison(
    retriever: HybridRetriever,
    queries: list[tuple[str, str]],
    recall_k: int = 10,
    show_top_k: int = 5,
) -> None:
    """批量对比纯 BM25、纯 Dense 与 RRF 混合在同一批 Query 下的排序表现

    Args:
        retriever: 检索器
        queries: 问题
        recall_k: 召回分数最高top数量. Defaults to 10.
        show_top_k: 打印显示多少条. Defaults to 5.
    """
    for q_type, query in queries:
        bm25_res = retriever.search_bm25(query, top_k=recall_k)
        dense_res = retriever.search_dense(query, top_k=recall_k)
        rrf_res = rrf_fuse(
            {"bm25": bm25_res, "dense": dense_res},
        )

        print("\n" + "=" * 78)
        print(f"[{q_type}] Query: {query}")
        print("-" * 78)

        print(f"1) 纯 BM25 Top-{show_top_k}:")
        for i, (doc_id, score) in enumerate(bm25_res[:show_top_k], 1):
            text = retriever.doc_map[doc_id]["text"]
            print(f"   #{i} {doc_id} (bm25={score:.4f}) -> {text[:30]}")

        print(f"2) 纯 Dense Top-{show_top_k}:")
        for i, (doc_id, score) in enumerate(dense_res[:show_top_k], 1):
            text = retriever.doc_map[doc_id]["text"]
            print(f"   #{i} {doc_id} (cos={score:.4f}) -> {text[:30]}")

        print(f"3) RRF 融合 Top-{show_top_k}")
        for i, item in enumerate(rrf_res[:show_top_k], 1):
            doc_id = item["doc_id"]
            ch = item["channels"]
            b_str = f"r{ch['bm25']['rank']}:{ch['bm25']['score']:.2f}" if "bm25" in ch else "miss"
            d_str = f"r{ch['dense']['rank']}:{ch['dense']['score']:.2f}" if "dense" in ch else "miss"
            meta = retriever.doc_map[doc_id]["metadata"]
            text = retriever.doc_map[doc_id]["text"]
            print(
                f"   #{i} {doc_id} (rrf={item['rrf_score']:.6f} | bm25={b_str}, dense={d_str} | "
                f"status={meta.get('status')}, year={meta.get('year')}) -> {text[:30]}"
            )


if __name__ == "__main__":
    docs = load_documents()
    retriever = HybridRetriever(docs)

    test_queries = [
        ("精确错误码", "ERR-9042 网关超时怎么排查？"),
        ("同义口语改写", "一年能休多少天年假，没休完会作废吗？"),
        ("高相似干扰项", "去上海出差吃饭每天补多少钱？"),
        ("新旧版本冲突", "出差回来几天内要交报销单？"),
    ]

    run_comparison(
        retriever=retriever,
        queries=test_queries,
    )
