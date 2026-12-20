from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

rrf_k: int = 60
rrf_top_n: int = 20


def rrf_fuse1(ranked_lists: list[list[Document]]) -> list[Document]:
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

    fused_ids = sorted(scores.keys(), key=lambda did: scores[did], reverse=True)[:rrf_top_n]
    results: list[Document] = []
    for did in fused_ids:
        d = doc_map[did]
        d.metadata["rrf_score"] = round(scores[did], 6)
        results.append(d)
    return results


class RRFRetriever(BaseRetriever):
    """将多路 Retriever 结果按 RRF 公式融合去重后输出的 Retriever。"""

    retrievers: list[BaseRetriever]

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for retriever in self.retrievers:
            ranked_docs = retriever.invoke(
                query,
                config={"callbacks": run_manager.get_child()},
            )
            for rank_idx, doc in enumerate(ranked_docs, start=1):
                doc_id = doc.metadata["doc_id"]
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank_idx)
                if doc_id not in doc_map:
                    doc_map[doc_id] = Document(
                        page_content=doc.page_content,
                        metadata=dict(doc.metadata),
                    )

        fused_ids = sorted(scores.keys(), key=lambda did: scores[did], reverse=True)[:rrf_top_n]
        results: list[Document] = []
        for did in fused_ids:
            d = doc_map[did]
            d.metadata["rrf_score"] = round(scores[did], 6)
            results.append(d)
        return results


class RRFRetriever1(BaseRetriever):
    """将多路 Retriever 结果按 RRF 公式融合去重后输出的 Retriever。"""

    ranked_lists: list[list[Document]]

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for ranked_docs in self.ranked_lists:
            for rank_idx, doc in enumerate(ranked_docs, start=1):
                doc_id = doc.metadata["doc_id"]
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank_idx)
                if doc_id not in doc_map:
                    doc_map[doc_id] = Document(
                        page_content=doc.page_content,
                        metadata=dict(doc.metadata),
                    )

        fused_ids = sorted(scores.keys(), key=lambda did: scores[did], reverse=True)[:rrf_top_n]
        results: list[Document] = []
        for did in fused_ids:
            d = doc_map[did]
            d.metadata["rrf_score"] = round(scores[did], 6)
            results.append(d)
        return results


def rrf_fuse2(ranked_lists: list[list[Document]]):
    rrf_retriever = RRFRetriever1(ranked_lists=ranked_lists)
    results: list[Document] = rrf_retriever.invoke("")
    return results


def rrf_fuse3(query: str, candidate_docs: list[Document]):
    from langchain_classic.retrievers import EnsembleRetriever

    from LLM.RAG.重排_筛选.step6_稀疏检索 import create_bm25_retriever
    from LLM.RAG.重排_筛选.step6_稠密检索 import create_faiss_retriever

    bm25_retriever = create_bm25_retriever(candidate_docs)
    dense_retriever = create_faiss_retriever(candidate_docs)
    weights = [0.5, 0.5]
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=weights,
    )
    fused_raw = ensemble_retriever.invoke(query)
    return fused_raw
