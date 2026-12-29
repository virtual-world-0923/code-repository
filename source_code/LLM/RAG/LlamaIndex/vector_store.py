"""提供嵌入模型创建、FAISS 索引持久化和相似度检索功能。"""

from pathlib import Path

import faiss

# StorageContext（存储上下文）：把多个底层存储组件打包成一个统一上下文。统一管理 vector_store（向量存储）、docstore（文档/节点存储）、index_store（索引结构和元数据存储） 三个存储组件，并负责统一的 persist 持久化保存/恢复上下文。
# VectorStoreIndex（向量索引类）：基于 StorageContext 中的 vector_store 构建或连接向量索引，提供检索器（as_retriever）和查询引擎（as_query_engine）
# load_index_from_storage（从磁盘恢复索引函数）：读取之前持久化到磁盘的 StorageContext 目录，重新还原出索引对象（如 VectorStoreIndex），避免重复建库。
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore  # （向量存储后端）：封装 Meta 的 FAISS 向量库，负责保存向量与节点映射关系，并提供高效的相似向量检索

from LLM.RAG.LlamaIndex.config import *


def _is_faiss_index_available(index_path: Path) -> bool: 
    """判断指定目录中是否存在可供 LlamaIndex 加载的完整索引文件。

    Args:
        index_path (Path): 需要检查的本地 FAISS 索引目录。

    Returns:
        bool: 当 FAISS 向量文件、节点文档库和索引元数据均存在时返回 True。
    """
    vector_file = index_path / "default__vector_store.json" 
    docstore_file = index_path / "docstore.json" 
    index_store_file = index_path / "index_store.json" 
    return ( 
        index_path.is_dir() 
        and vector_file.is_file() 
        and docstore_file.is_file()
        and index_store_file.is_file()
    ) 


def create_embedding_model() -> HuggingFaceEmbedding: 
    embeddings = HuggingFaceEmbedding(
        model_name=EMBED_MODEL,  # 指定将文本编码为向量所使用的预训练模型。
        device=DEVICE,  # 模型推理设备，例如 cuda 或 cpu。
        normalize=True,  # 对输出向量进行归一化
    )
    return embeddings


def load_or_create_vector_store(
    nodes: list[TextNode],
    embedding: HuggingFaceEmbedding,
    index_path: Path,
) -> VectorStoreIndex: 

    if _is_faiss_index_available(index_path): 
        vector_store = FaissVectorStore.from_persist_dir(str(index_path))  # 从磁盘上加载向量存储后端
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store,  
            persist_dir=str(index_path), 
        )  
        loaded_index = load_index_from_storage(storage_context, embed_model=embedding) # 根据 StorageContext 里保存的索引记录还原出对应的索引实例（如 VectorStoreIndex），以便后续调用 .as_retriever() 或 .as_query_engine() 进行检索与查询
        return loaded_index

    if not nodes: 
        raise ValueError("索引不存在且没有可用于构建索引的文本节点。") 

    sample_vec = embedding.get_text_embedding("测试编码模型是多少维")
    dimension = len(sample_vec)
    
    faiss_index = faiss.IndexFlatL2(dimension) # faiss向量库，底层向量检索引擎

    vector_store = FaissVectorStore(faiss_index=faiss_index)  # FaissVectorStore(faiss向量库的封装类)， 将底层 FAISS 索引接入 LlamaIndex。
    
    storage_context = StorageContext.from_defaults(vector_store=vector_store)  # StorageContext(底层存储组件集合与持久化上下文管理器)，创建包含 FAISS 向量库的存储上下文。
    
    index = VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embedding)  # VectorStoreIndex(面向检索与查询的向量索引操作类),增加、删除、检索等操作
    
    storage_context.persist(persist_dir=str(index_path))  # 调用 persist 将 FAISS 向量文件、节点库和索引结构写入磁盘

    print(f"FAISS 索引构建并保存完成：{index_path}（共 {faiss_index.ntotal} 条向量）")  # 调用 print 显示索引目录及底层 FAISS 向量数。
    return index  # 返回刚创建并持久化的向量索引。


def retrieve(index: VectorStoreIndex, query: str, top_k: int = TOP_K) -> list[TextNode]:

    retriever = index.as_retriever(similarity_top_k=top_k)  # as_retriever 创建至多返回 top_k 个候选项的 LlamaIndex 检索器。
    scored_nodes = retriever.retrieve(query)  # retrieve 将 query 向量化并获取候选节点及 FAISS L2 距离。
    retrieved_nodes: list[TextNode] = []

    for position, scored_node in enumerate(scored_nodes, start=1):
        score = scored_node.score
        node = scored_node.node
        similarity = 1.0 / (1.0 + score)
        print(f"检索结果 {position}：相似度 {similarity:.4f}，来源 {node.metadata.get('source', '未知来源')}")
        if similarity >= SIMILARITY_THRESHOLD:  # 判断当前候选是否达到配置的相似度下限。
            retrieved_nodes.append(node)  # 调用 list.append 将达标的 TextNode 加入最终结果。

    if not retrieved_nodes:
        print(f"没有找到相似度达到阈值 {SIMILARITY_THRESHOLD} 的文本块。")

    return retrieved_nodes 
