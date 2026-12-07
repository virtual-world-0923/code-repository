from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_compressors import CrossEncoderReranker
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from langchain_classic.retrievers import EnsembleRetriever
    from langchain.retrievers import ContextualCompressionRetriever
except ImportError:
    from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever


def build_declarative_rag_chain(
    docs: list[Document],
    jieba_tokenizer,
    embedding_model: str = "BAAI/bge-small-zh-v1.5",
    reranker_model: str = "BAAI/bge-reranker-base",
    fetch_k: int = 10,
    rerank_top_n: int = 3,
):
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )

    # 1. 稀疏与稠密两个标准 BaseRetriever
    bm25_retriever = BM25Retriever.from_documents(
        docs,
        preprocess_func=jieba_tokenizer,
    )
    bm25_retriever.k = fetch_k

    dense_retriever = FAISS.from_documents(docs, embeddings).as_retriever(
        search_kwargs={"k": fetch_k}
    )

    # 2. 多路融合 Retriever（RRF 思路）
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.5, 0.5],
        c=60,
    )

    # 3. 重排压缩器 + ContextualCompressionRetriever
    compressor = CrossEncoderReranker(
        model=HuggingFaceCrossEncoder(model_name=reranker_model),
        top_n=rerank_top_n,
    )
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=hybrid_retriever,
    )

    # 4. 用 LCEL 声明整条检索+精排链（可直接接 | prompt | llm）
    rag_retrieval_chain = (
        {"query": RunnablePassthrough()}
        | RunnableParallel(
            query=lambda x: x["query"],
            contexts=lambda x: compression_retriever.invoke(x["query"]),
        )
    )
    return rag_retrieval_chain