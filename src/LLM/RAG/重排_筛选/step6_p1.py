import json
from pathlib import Path
from typing import Any

import jieba
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_compressors import CrossEncoderReranker
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def jieba_preprocess(text: str) -> list[str]:
    return [w.strip() for w in jieba.lcut(text) if w.strip()]


def load_and_split_documents(
    data_path: Path,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[Document]:
    raw_items = json.loads(data_path.read_text(encoding="utf-8"))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    docs: list[Document] = []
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


def match_metadata(doc: Document, filters: dict[str, Any] | None) -> bool:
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
    ranked_lists: list[list[Document]],
    rrf_k: int = 60,
    top_n: int = 20,
) -> list[Document]:
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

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
    results: list[Document] = []
    for did in fused_ids:
        d = doc_map[did]
        d.metadata["rrf_score"] = round(scores[did], 6)
        results.append(d)
    return results


def build_lc_pipeline(
    all_docs: list[Document],
    embedding_model_name: str = "BAAI/bge-small-zh-v1.5",
    reranker_model_name: str = "BAAI/bge-reranker-base",
    rerank_top_n: int = 5,
):
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        encode_kwargs={"normalize_embeddings": True},
    )

    # 真正接入 CrossEncoderReranker
    cross_encoder = HuggingFaceCrossEncoder(model_name=reranker_model_name)
    reranker = CrossEncoderReranker(model=cross_encoder, top_n=rerank_top_n)

    def multi_route_and_fuse(payload: dict[str, Any]) -> dict[str, Any]:
        query: str = payload["query"]
        pre_filter: dict[str, Any] | None = payload.get("pre_filter")
        fetch_k: int = payload.get("fetch_k", 10)
        rrf_k: int = payload.get("rrf_k", 60)
        rrf_top_n: int = payload.get("rrf_top_n", 20)

        candidate_docs = [d for d in all_docs if match_metadata(d, pre_filter)]
        if not candidate_docs:
            return {"bm25_docs": [], "dense_docs": [], "fused_docs": []}

        k_eff = min(fetch_k, len(candidate_docs))

        bm25_retriever = BM25Retriever.from_documents(
            candidate_docs,
            preprocess_func=jieba_preprocess,
        )
        bm25_retriever.k = k_eff
        bm25_docs = bm25_retriever.invoke(query)

        vectorstore = FAISS.from_documents(candidate_docs, embeddings)
        dense_retriever = vectorstore.as_retriever(search_kwargs={"k": k_eff})
        dense_docs = dense_retriever.invoke(query)

        fused_docs = rrf_fuse([bm25_docs, dense_docs], rrf_k=rrf_k, top_n=rrf_top_n)
        return {
            "bm25_docs": bm25_docs,
            "dense_docs": dense_docs,
            "fused_docs": fused_docs,
        }

    def rerank_and_filter(payload: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
        fused_docs: list[Document] = state["fused_docs"]
        if not fused_docs:
            return {**state, "reranked_docs": [], "final_docs": []}

        query: str = payload["query"]
        post_filter: dict[str, Any] | None = payload.get("post_filter")
        top_k: int = payload.get("top_k", 3)

        # 使用 CrossEncoderReranker 对融合候选做精排与截断
        reranker.top_n = payload.get("rerank_top_n", rerank_top_n)
        reranked_docs = reranker.compress_documents(documents=fused_docs, query=query)

        # 后置元数据过滤 -> 最终 Top-K 截断
        filtered = [d for d in reranked_docs if match_metadata(d, post_filter)]
        return {
            **state,
            "reranked_docs": reranked_docs,
            "final_docs": filtered[:top_k],
        }

    def execute(payload: dict[str, Any]) -> dict[str, Any]:
        state = multi_route_and_fuse(payload)
        result = rerank_and_filter(payload, state)
        return {
            "query": payload["query"],
            "bm25_ids": [d.metadata["doc_id"] for d in result["bm25_docs"]],
            "dense_ids": [d.metadata["doc_id"] for d in result["dense_docs"]],
            "fused_ids": [d.metadata["doc_id"] for d in result["fused_docs"]],
            "reranked_ids": [d.metadata["doc_id"] for d in result["reranked_docs"]],
            "final_docs": result["final_docs"],
        }

    return RunnableLambda(execute)


if __name__ == "__main__":
    data_file = Path("rag_lab/data.json")
    docs = load_and_split_documents(data_file)
    chain = build_lc_pipeline(docs, rerank_top_n=5)

    output = chain.invoke({
        "query": "ERR-9042 网关超时怎么排查？",
        "pre_filter": {"status": "active"},
        "post_filter": None,
        "fetch_k": 5,
        "rrf_k": 60,
        "rrf_top_n": 10,
        "rerank_top_n": 5,
        "top_k": 3,
    })

    print("Query:", output["query"])
    print("BM25:", output["bm25_ids"])
    print("Dense:", output["dense_ids"])
    print("RRF:", output["fused_ids"])
    print("CrossEncoderReranker Top-N:", output["reranked_ids"])
    for idx, doc in enumerate(output["final_docs"], start=1):
        print(
            f"[{idx}] {doc.metadata['doc_id']} | "
            f"rrf={doc.metadata.get('rrf_score')} | "
            f"text={doc.page_content}"
        )