import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import jieba
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def jieba_preprocess(text: str) -> List[str]:
    return [w.strip() for w in jieba.lcut(text) if w.strip()]


def load_and_split_documents(
    data_path: Path,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> List[Document]:
    raw_items = json.loads(data_path.read_text(encoding="utf-8"))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    docs: List[Document] = []
    for item in raw_items:
        base_meta = dict(item.get("metadata", {}))
        base_meta["doc_id"] = item["id"]
        chunks = splitter.create_documents(
            texts=[item["text"]],
            metadatas=[base_meta],
        )
        for idx, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = idx
            docs.append(chunk)
    return docs


def match_metadata(doc: Document, filters: Optional[Dict[str, Any]]) -> bool:
    if not filters:
        return True
    for k, expected in filters.items():
        val = doc.metadata.get(k)
        if isinstance(expected, dict):
            if "gte" in expected and (val is None or val < expected["gte"]):
                return False
            if "lte" in expected and (val is None or val > expected["lte"]):
                return False
            if "in" in expected and val not in expected["in"]:
                return False
        else:
            if val != expected:
                return False
    return True


def rrf_fuse(
    ranked_lists: List[List[Document]],
    rrf_k: int = 60,
    top_n: int = 20,
) -> List[Document]:
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}

    for docs in ranked_lists:
        for rank_idx, doc in enumerate(docs, start=1):
            doc_id = doc.metadata["doc_id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank_idx)
            if doc_id not in doc_map:
                doc_map[doc_id] = Document(
                    page_content=doc.page_content,
                    metadata=dict(doc.metadata),
                )

    fused_ids = sorted(scores.keys(), key=lambda did: scores[did], reverse=True)[:top_n]
    results: List[Document] = []
    for did in fused_ids:
        d = doc_map[did]
        d.metadata["rrf_score"] = round(scores[did], 6)
        results.append(d)
    return results


def build_lc_pipeline(
    all_docs: List[Document],
    embedding_model_name: str = "BAAI/bge-small-zh-v1.5",
    reranker_model_name: str = "BAAI/bge-reranker-base",
):
    # 1. LangChain 稠密向量模型
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        encode_kwargs={"normalize_embeddings": True},
    )

    # 2. LangChain Cross-Encoder 重排模型
    cross_encoder = HuggingFaceCrossEncoder(model_name=reranker_model_name)

    def multi_route_and_fuse(payload: Dict[str, Any]) -> Dict[str, Any]:
        query: str = payload["query"]
        pre_filter: Optional[Dict[str, Any]] = payload.get("pre_filter")
        fetch_k: int = payload.get("fetch_k", 10)
        rrf_k: int = payload.get("rrf_k", 60)
        rrf_top_n: int = payload.get("rrf_top_n", 20)

        # 前置元数据过滤：在召回前缩小候选集
        candidate_docs = [d for d in all_docs if match_metadata(d, pre_filter)]
        if not candidate_docs:
            return {
                "bm25_docs": [],
                "dense_docs": [],
                "fused_docs": [],
            }

        k_eff = min(fetch_k, len(candidate_docs))

        # 稀疏检索（LangChain BM25Retriever + jieba）
        bm25_retriever = BM25Retriever.from_documents(
            candidate_docs,
            preprocess_func=jieba_preprocess,
        )
        bm25_retriever.k = k_eff
        bm25_docs = bm25_retriever.invoke(query)

        # 稠密检索（LangChain FAISS VectorStore Retriever）
        vectorstore = FAISS.from_documents(candidate_docs, embeddings)
        dense_retriever = vectorstore.as_retriever(search_kwargs={"k": k_eff})
        dense_docs = dense_retriever.invoke(query)

        # RRF 结果融合
        fused_docs = rrf_fuse([bm25_docs, dense_docs], rrf_k=rrf_k, top_n=rrf_top_n)
        return {
            "bm25_docs": bm25_docs,
            "dense_docs": dense_docs,
            "fused_docs": fused_docs,
        }

    def rerank_and_filter(payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        fused_docs: List[Document] = state["fused_docs"]
        if not fused_docs:
            return {**state, "final_docs": []}

        query: str = payload["query"]
        post_filter: Optional[Dict[str, Any]] = payload.get("post_filter")
        score_threshold: Optional[float] = payload.get("score_threshold")
        top_k: int = payload.get("top_k", 3)

        # 用 LangChain HuggingFaceCrossEncoder.score 批量计算相关性得分
        pairs = [(query, d.page_content) for d in fused_docs]
        scores = cross_encoder.score(pairs)

        rescored: List[Document] = []
        for doc, score in zip(fused_docs, scores):
            rescored.append(
                Document(
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "rerank_score": float(score)},
                )
            )

        rescored.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)

        # 后置过滤（元数据 + 分数阈值） -> 再 Top-K 截断
        filtered: List[Document] = []
        for doc in rescored:
            if not match_metadata(doc, post_filter):
                continue
            if score_threshold is not None and doc.metadata["rerank_score"] < score_threshold:
                continue
            filtered.append(doc)

        return {
            **state,
            "reranked_all": rescored,
            "final_docs": filtered[:top_k],
        }

    def execute(payload: Dict[str, Any]) -> Dict[str, Any]:
        state = multi_route_and_fuse(payload)
        result = rerank_and_filter(payload, state)
        return {
            "query": payload["query"],
            "bm25_ids": [d.metadata["doc_id"] for d in result["bm25_docs"]],
            "dense_ids": [d.metadata["doc_id"] for d in result["dense_docs"]],
            "fused_ids": [d.metadata["doc_id"] for d in result["fused_docs"]],
            "final_docs": result["final_docs"],
        }

    return RunnableLambda(execute)


if __name__ == "__main__":
    current_file_path = Path(__file__).resolve()
    data_file = current_file_path.parent.parent / "data" / "data.json"
    docs = load_and_split_documents(data_file)
    chain = build_lc_pipeline(docs)

    output = chain.invoke({
        "query": "ERR-9042 网关超时怎么排查？",
        "pre_filter": {"status": "active"},
        "post_filter": None,
        "fetch_k": 5,
        "rrf_k": 60,
        "rrf_top_n": 10,
        "score_threshold": None,
        "top_k": 3,
    })

    print("Query:", output["query"])
    print("BM25:", output["bm25_ids"])
    print("Dense:", output["dense_ids"])
    print("RRF:", output["fused_ids"])
    for idx, doc in enumerate(output["final_docs"], start=1):
        print(
            f"[{idx}] {doc.metadata['doc_id']} | "
            f"rrf={doc.metadata.get('rrf_score')} | "
            f"rerank={doc.metadata.get('rerank_score'):.4f} | "
            f"text={doc.page_content}"
        )