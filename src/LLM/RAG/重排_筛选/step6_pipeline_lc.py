import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(data_path: Path) -> list[Document]:
    raw_items = json.loads(data_path.read_text(encoding="utf-8"))
    docs: list[Document] = []
    for item in raw_items:
        meta = dict(item.get("metadata", {}))
        meta["doc_id"] = item["id"]
        docs.append(Document(page_content=item["text"], metadata=meta))
    return docs


def load_and_split_documents(
    data_path: Path,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[Document]:
    raw_items: list[str] = json.loads(data_path.read_text(encoding="utf-8"))
    splitter = RecursiveCharacterTextSplitter(  # 递归字符文本分割器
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


def build_lc_pipeline(payload: dict[str, str], all_docs: list[Document]):

    query: str = payload["query"]  # 问题
    pre_filter: dict[str, Any] = payload.get("pre_filter")  # 前置过滤
    post_filter: dict[str, Any] = payload.get("post_filter")  # 后置过滤

    rrf_k: int = payload.get("rrf_k", 60)  # ffr常数
    rrf_top_n: int = payload.get("rrf_top_n", 20)  # ffr融合后top数量
    score_threshold = payload.get("score_threshold", -sys.maxsize)  # 重排分数阈值
    top_k = payload.get("top_k", 3)  # 最后返回top数量

    # 前置元数据过滤：在召回前缩小候选集
    from LLM.RAG.重排_筛选.step6_前置过滤 import get_precondition_candidate_docs

    candidate_docs: list[Document] = get_precondition_candidate_docs(all_docs, pre_filter)
    if not candidate_docs:
        return {
            "bm25_docs": [],
            "dense_docs": [],
            "fused_docs": [],
        }

    # 稀疏检索（LangChain BM25Retriever + jieba）
    from LLM.RAG.重排_筛选.step6_稀疏检索 import get_bm25_docs

    bm25_docs: list[Document] = get_bm25_docs(query,candidate_docs)

    # 稠密检索（LangChain FAISS VectorStore Retriever）
    from LLM.RAG.重排_筛选.step6_稠密检索 import get_dense_docs, get_dense_docs1

    dense_docs: list[Document] = get_dense_docs1(query,candidate_docs)

    # RRF 结果融合
    from LLM.RAG.重排_筛选.step6_RRF融合 import rrf_fuse1, rrf_fuse2,rrf_fuse3

    fused_docs1: list[Document] = rrf_fuse1([bm25_docs, dense_docs])
    fused_docs2: list[Document] = rrf_fuse2([bm25_docs, dense_docs])
    fused_docs3: list[Document] = rrf_fuse3(query,candidate_docs)

    # 用 LangChain HuggingFaceCrossEncoder.score 批量计算相关性得分
    from LLM.RAG.重排_筛选.step6_重排 import cross_rerank2,cross_rerank1,cross_rerank3

    reranked_docs1: list[Document] = cross_rerank1(query,fused_docs1)

    # 后置过滤（元数据 + 分数阈值） -> 再 Top-K 截断
    from LLM.RAG.重排_筛选.step6_后置过滤 import get_postcondition_candidate_docs

    postcondition_candidate_docs = get_postcondition_candidate_docs(reranked_docs1, post_filter)
    filtered: list[Document] = []
    for doc in postcondition_candidate_docs:
        if score_threshold is not None and doc.metadata["rerank_score"] < score_threshold:
            continue
        filtered.append(doc)

    result = {
        "payload": payload,
        "bm25_docs": bm25_docs,
        "dense_docs": dense_docs,
        "fused_docs": fused_docs1,
        "reranked_docs": reranked_docs1,
        "final_docs": filtered[:top_k],
    }

    return result


if __name__ == "__main__":
    current_file_path = Path(__file__).resolve()
    data_file = current_file_path.parent.parent / "data" / "rag_experiment_data.json"
    docs: list[Document] = load_documents(data_file)

    status_counts = Counter(item.metadata["status"] for item in docs)
    year_counts = Counter(item.metadata["year"] for item in docs)
    print(status_counts)
    print(year_counts)

    t1 = {
        "query": "ERR-9042 网关超时怎么排查？",
        "pre_filter": {"status": "active"},
        "post_filter": None,
        "fetch_k": 5,
        "rrf_k": 60,
        "rrf_top_n": 10,
        "score_threshold": None,
        "top_k": 3,
    }

    result = build_lc_pipeline(t1, docs)

    print("Query:", result["payload"]["query"])
    print("BM25:", result["bm25_docs"])
    print("Dense:", result["dense_docs"])
    print("RRF:", result["fused_docs"])
    for idx, doc in enumerate(result["final_docs"], start=1):
        print(
            f"[{idx}] {doc.metadata['doc_id']} | "
            f"rrf={doc.metadata.get('rrf_score')} | "
            f"rerank={doc.metadata.get('rerank_score'):.4f} | "
            f"text={doc.page_content}"
        )
