from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI


def format_docs(docs: list[Document]) -> str:
    if not docs:
        return "（未检索到相关参考资料）"
    formatted: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        doc_id = doc.metadata.get("doc_id", f"doc_{idx}")
        formatted.append(f"[{idx}] ({doc_id}) {doc.page_content}")
    return "\n\n".join(formatted)


def build_rag_qa_chain(
    compression_retriever,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
):
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是一个严谨的知识库问答助手。请仅根据提供的【参考资料】回答问题；"
            "如果参考资料中没有足够信息，请明确说明无法确认，不要编造。"
            "回答时尽量标注对应的编号，如 [1]。",
        ),
        (
            "human",
            "【参考资料】\n{context}\n\n【问题】\n{question}",
        ),
    ])

    llm = ChatOpenAI(model=model_name, temperature=temperature)
    parser = StrOutputParser()

    # 1. 检索阶段：输出 {"question": ..., "docs": [...]}
    retrieve_step = RunnablePassthrough.assign(
        docs=lambda x: compression_retriever.invoke(x["question"])
    )

    # 2. 生成回答阶段：渲染 Prompt -> 调用 ChatModel -> 解析文本
    answer_chain = (
        {
            "context": lambda x: format_docs(x["docs"]),
            "question": lambda x: x["question"],
        }
        | prompt
        | llm
        | parser
    )

    # 3. 完整链路：同时返回 answer 与命中的 docs，方便排查和第 7 步评测
    full_chain = retrieve_step.assign(answer=answer_chain)
    return full_chain


# --- 使用示例 ---
# 假设前面已经拿到 compression_retriever：
# qa_chain = build_rag_qa_chain(compression_retriever)
# result = qa_chain.invoke({"question": "ERR-9042 网关超时怎么排查？"})
# print("回答：", result["answer"])
# print("命中文档：", [d.metadata.get("doc_id") for d in result["docs"]])