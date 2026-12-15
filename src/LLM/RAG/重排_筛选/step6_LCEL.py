from pathlib import Path

from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings

from LLM.RAG.重排_筛选 import util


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
        {"query": RunnablePassthrough()} # 是一个占位符组件，意思是“原封不动把输入传下去”
        | RunnableParallel(
            query=lambda x: x["query"],
            contexts=lambda x: compression_retriever.invoke(x["query"]),
        )
    )
    return rag_retrieval_chain

""" 逐行拆解
输入假设：当你调用 rag_retrieval_chain.invoke("ERR-9042 网关超时怎么排查？") 时，传进去的是一个纯字符串 str（而不是字典）。

{"query": RunnablePassthrough()}：

RunnablePassthrough() 的意思是“原封不动把输入传下去”。

放在字典里，LangChain 会自动把它转成 RunnableParallel，于是它把输入的纯字符串 "ERR-9042..." 包装成一个字典：

{"query": "ERR-9042 网关超时怎么排查？"}
为什么要多这一步？ 因为后面的 RunnableParallel 需要用 x["query"] 按键名取值；如果上游直接传进来的是字符串而不是字典，直接写 x["query"] 会报错。

| RunnableParallel(...)：

接收上一步生成的字典 x = {"query": "ERR-9042..."}；

同时并行执行两个分支，拼出最终输出字典：

query=lambda x: x["query"]：把原问题原样保留到新字典的 "query" 键里；

contexts=lambda x: compression_retriever.invoke(x["query"])：把 x["query"] 喂给检索器，拿到检索并重排后的 list[Document]，放进 "contexts" 键里。

二、 翻译成普通 Python 函数，完全等价于下面这样
Python
def rag_retrieval_fn(raw_query: str) -> dict:
    # 1. 对应 {"query": RunnablePassthrough()}
    step1 = {"query": raw_query}
    
    # 2. 对应 RunnableParallel(...)
    result = {
        "query": step1["query"],
        "contexts": compression_retriever.invoke(step1["query"]),
    }
    return result
最终返回的结果就是一个包含两项的字典：{"query": "...", "contexts": [Document(...), ...]}，刚好可以直接作为下一步 answer_chain 的输入。
一个更简洁的等价写法
在 LCEL 里，RunnablePassthrough.assign(...) 它的含义就是“保留上游字典里原有的所有键，只新增/覆盖指定的键”。上面那段用 RunnableParallel 写的逻辑，也可以简写成：

rag_retrieval_chain = (
    {"query": RunnablePassthrough()}
    | RunnablePassthrough.assign(
        contexts=lambda x: compression_retriever.invoke(x["query"])
    )
)
两者的输入输出完全一样：assign 会自动保留原有的 "query"，只把新算出来的 "contexts" 塞进字典里。
"""

current_file_path = Path(__file__).resolve()
data_file = current_file_path.parent.parent / "data" / "rag_experiment_data.json"
docs: list[Document] = util.load_documents1(data_file)
jieba_tokenizer = util.tokenize_zh
rag_retrieval_chain = build_declarative_rag_chain(docs,jieba_tokenizer)

result:dict[str,str] = rag_retrieval_chain.invoke("ERR-9042 网关超时怎么排查？")
print(result)