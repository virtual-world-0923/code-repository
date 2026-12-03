"""串联文档读取、向量检索和模型回答的 RAG 示例入口。"""

from LLM.RAG.LlamaIndex.config import *
from LLM.RAG.LlamaIndex.documents import load_and_split_documents
from LLM.RAG.LlamaIndex.llm import answer_with_llm
from LLM.RAG.LlamaIndex.vector_store import create_embedding_model, load_or_create_vector_store, retrieve


def run_rag() -> str:

    # 读取文档，并切分
    nodes = load_and_split_documents(DATA_DIR)

    # 加载文本向量模型
    embeddings = create_embedding_model()

    # 创建文本向量索引，并保存到磁盘
    index = load_or_create_vector_store(nodes, embeddings, FAISS_PATH)

    #根据问题搜索相关文档
    retrieved_nodes = retrieve(index, DEFAULT_QUERY)

     # 调用模型回答函数并返回基于检索资料生成的最终回答。
    return answer_with_llm(DEFAULT_QUERY, retrieved_nodes)


if __name__ == "__main__":
    answer = run_rag()
    print(answer)
