# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model_name: str = "BAAI/bge-small-zh-v1.5"
k = 5


def create_faiss_retriever(candidate_docs: list[Document]):
    # LangChain 稠密向量模型
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        encode_kwargs={"normalize_embeddings": True},
    )

    # 稠密检索（LangChain FAISS VectorStore Retriever）
    vectorstore: FAISS = FAISS.from_documents(
        candidate_docs, embeddings, 
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT, # 使用内积计算，L2 归一化向量，取值范围 [-1, 1]，越大越相似。distance_strategy默认是DistanceStrategy.EUCLIDEAN_DISTANCE，欧几里得距离，L2 归一化向量，取值范围 [0, 2]，越小越相近。FAISS 底层 IndexFlatL2 返回的是距离的平方，因此实际返回值的范围是 [0, 4]
        normalize_L2=True # 是否归一化，如果embeddings已经归一化，这里不用传
    )  # 创建 faiss 向量库
    dense_retriever: VectorStoreRetriever = vectorstore.as_retriever(
        search_kwargs={"k": k}
    )  # 使用当前向量库创建一个向量库retriever
    return dense_retriever


def get_dense_docs(query, candidate_docs: list[Document]):
    dense_retriever = create_faiss_retriever(candidate_docs)
    dense_docs = dense_retriever.invoke(query)
    return dense_docs


def get_dense_docs1(query, candidate_docs: list[Document]):
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore: FAISS = FAISS.from_documents(candidate_docs, embeddings)  # 创建 faiss 向量库
    dense_docs_score: list[tuple[Document, float]] = vectorstore.similarity_search_with_score(query, k)
    dense_docs = [dds[0] for dds in dense_docs_score]
    return dense_docs
