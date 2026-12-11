import jieba
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

k = 5


def jieba_preprocess(text: str) -> list[str]:
    return [w.strip() for w in jieba.lcut(text) if w.strip()]


def create_bm25_retriever(candidate_docs: list[Document]):

    # 稀疏检索（LangChain BM25Retriever + jieba）
    bm25_retriever: BM25Retriever = BM25Retriever.from_documents(  # 创建BM25 retriever
        candidate_docs,
        preprocess_func=jieba_preprocess,  # 自定义预处理方法
    )
    bm25_retriever.k = k  # 设置检索器返回top数量
    return bm25_retriever


def get_bm25_docs(query, candidate_docs: list[Document]):
    bm25_retriever = create_bm25_retriever(candidate_docs)
    bm25_docs = bm25_retriever.invoke(query)
    return bm25_docs
