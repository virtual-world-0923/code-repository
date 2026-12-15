import os
from pathlib import Path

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

# def format_docs(docs) -> str:
#     print("type:", type(docs), "keys:", docs.keys() if isinstance(docs, dict) else "not dict")
#     ...


def build_rag_qa_chain(
    compression_retriever,
    temperature: float = 0.0,
):
    OPENAI_KEY = os.environ.get("OPENAI_KEY")
    OPENAI_URL = os.environ.get("OPENAI_URL")
    OPENAI_MODEL = os.environ.get("OPENAI_MODEL")
    prompt = ChatPromptTemplate.from_messages(
        [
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
        ]
    )

    llm = ChatOpenAI(model=OPENAI_MODEL, base_url=OPENAI_URL, api_key=OPENAI_KEY, temperature=temperature)
    parser = StrOutputParser()

    # 1. 检索阶段：输出 {"question": ..., "docs": [...]}
    retrieve_step = RunnablePassthrough.assign(docs=lambda x: compression_retriever.invoke(x["question"]))

    # 2. 生成回答阶段：渲染 Prompt -> 调用 ChatModel -> 解析文本
    answer_chain = (
        {
            "context": lambda x: format_docs(x["docs"]["contexts"]),
            "question": lambda x: x["question"],
        }
        | prompt
        | llm
        | parser
    )

    """ 相当于
    mapped = {
        "context": format_docs(x["docs"]),
        "question": x["question"],
    }
    prompt_value = prompt.invoke(mapped)   # 填好占位符 -> 生成消息列表
    ai_message = llm.invoke(prompt_value) # 吃进消息列表 -> 返回 AIMessage
    final_text = parser.invoke(ai_message) # 吃进 AIMessage -> 提取纯文本 str
    """

    # 3. 完整链路：同时返回 answer 与命中的 context，方便排查和第 7 步评测
    full_chain = retrieve_step.assign(answer=answer_chain)
    return full_chain

""" 串联起来的数据流转过程

假设一开始调用：
qa_chain.invoke({"question": "ERR-9042 网关超时怎么排查？"})
经过 retrieve_step：

输入：{"question": "ERR-9042 网关超时怎么排查？"}

保留 "question"，新增 "docs"。

输出：{"question": "ERR-9042 网关超时怎么排查？", "docs": [Document(...), ...]}。

经过 full_chain（也就是在 retrieve_step 后面再 .assign(answer=answer_chain)）：

输入：上一步的 {"question": ..., "docs": [...]}。

answer_chain 拿到这个字典后，内部用 x["docs"] 格式化出 context，结合 x["question"] 填进 prompt，送给 llm 并用 StrOutputParser() 转成字符串。

保留原有的 "question" 和 "docs"，新增 "answer"。

最终输出：{"question": ..., "docs": [...], "answer": "..."}。
"""

from LLM.RAG.重排_筛选 import step6_LCEL
from LLM.RAG.重排_筛选 import util

current_file_path = Path(__file__).resolve()
data_file = current_file_path.parent.parent / "data" / "rag_experiment_data.json"
docs: list[Document] = util.load_documents1(data_file)
jieba_tokenizer = util.tokenize_zh
rag_retrieval_chain = step6_LCEL.build_declarative_rag_chain(docs,jieba_tokenizer)
qa_chain = build_rag_qa_chain(rag_retrieval_chain)
result = qa_chain.invoke({"question": "ERR-9042 网关超时怎么排查？"})
print("回答：", result["answer"])
print("命中文档：", [d.metadata.get("doc_id") for d in result["docs"]["contexts"]])