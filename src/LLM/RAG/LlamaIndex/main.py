"""串联文档读取、向量检索和模型回答的 RAG 示例入口。"""

from LLM.RAG.LlamaIndex.config import *
from LLM.RAG.LlamaIndex.documents import load_and_split_documents
from LLM.RAG.LlamaIndex.llm import answer_with_llm
from LLM.RAG.LlamaIndex.vector_store import create_embedding_model, load_or_create_vector_store, retrieve


def run_rag() -> str:

    nodes = load_and_split_documents(DATA_FILE)
    embeddings = create_embedding_model()
    index = load_or_create_vector_store(nodes, embeddings, FAISS_PATH) 
    retrieved_nodes = retrieve(index, DEFAULT_QUERY)
    return answer_with_llm(DEFAULT_QUERY, retrieved_nodes)


if __name__ == "__main__":
    run_rag()
