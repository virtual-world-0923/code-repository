from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import (
    CrossEncoderReranker,
    DocumentCompressorPipeline,
    EmbeddingsFilter,
    LLMChainExtractor,
)
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document

reranker_model_name: str = "BAAI/bge-reranker-base"


def cross_rerank1(query, fused_docs):
    # LangChain Cross-Encoder 重排模型
    pairs = [(query, d.page_content) for d in fused_docs]
    cross_encoder = HuggingFaceCrossEncoder(model_name=reranker_model_name)
    scores = cross_encoder.score(pairs)
    rescored: list[Document] = []
    for doc, score in zip(fused_docs, scores):
        rescored.append(
            Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "rerank_score": float(score)},
            )
        )

    rescored.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)
    return rescored


def cross_rerank2(query, fused_docs):
    # 使用 CrossEncoderReranker 对融合候选做精排与截断
    cross_encoder = HuggingFaceCrossEncoder(model_name=reranker_model_name)
    reranker = CrossEncoderReranker(model=cross_encoder, top_n=10)

    reranker.top_n = 10
    reranked_docs = reranker.compress_documents(documents=fused_docs, query=query)
    return reranked_docs


def cross_rerank3(query, fused_docs):
    # 在传统检索（Retriever）的基础上，对检索到的文档进行上下文压缩和过滤，只保留与用户问题最相关的部分
    cross_encoder = HuggingFaceCrossEncoder(model_name=reranker_model_name)
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=10)
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.retrievers import BaseRetriever

    class retriever_test(BaseRetriever):
        def _get_relevant_documents(
            self,
            query: str,
            *,
            run_manager: CallbackManagerForRetrieverRun,
        ) -> list[Document]:
            return fused_docs

    retriever = retriever_test()
    compression_retriever = ContextualCompressionRetriever( # 从 retriever 中返回的 docs 在经过 compressor 重排
        base_compressor=compressor,
        base_retriever=retriever,
    )

    compressed_docs = compression_retriever.invoke(query)
    return compressed_docs
