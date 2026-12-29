"""提供基于智谱 GLM 的 RAG 回答生成功能。"""

import os  # 导入操作系统接口，用于从环境变量读取 API Key。
from collections.abc import Sequence  # 导入 Sequence，用于声明只读文档序列参数。

from langchain_core.documents import Document  # 导入 Document 类型，作为回答上下文文档的类型。
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from LLM.http.httpx截取 import http_client
from LLM.RAG.LangChain.config import *


def build_prompt(query: str, retrieved_docs: Sequence[Document]) -> str:
    """将问题和检索到的资料组合成限制模型回答范围的提示词。

    Args:
        query (str): 用户提出的问题。
        retrieved_docs (Sequence[Document]): 用作回答依据的检索文档序列。

    Returns:
        str: 包含系统规则、参考资料和用户问题的完整提示词。
    """
    context_parts: list[str] = []
    for position, document in enumerate(retrieved_docs, 1):
        context_parts.append(f"--- 资料{position}（{document.metadata['source']}）---\n{document.page_content}")
    context = "\n\n".join(context_parts)
    prompt = f"""【系统指令】
你是一个严谨的问答助手。请严格基于下面提供的资料回答问题。

规则：
1. 只使用资料中的信息回答，不要编造或补充资料外的内容
2. 如果资料中没有明确答案，必须回答"不知道"
3. 回答要简洁，直接给结论，必要时引用资料原文
4. 如果多份资料有矛盾，指出矛盾并说明各资料内容
5. 回答前，先列出资料中的相关条件，再逐一比对用户情况，最后给出结论

【参考资料】
{context}

【问题】
{query}

【回答】"""

    return prompt


def answer_with_llm(query: str, retrieved_docs: Sequence[Document]) -> str:

    if not retrieved_docs:
        message = "不知道。资料库中没有找到与您问题相关的信息。"
        return message

    prompt = build_prompt(query, retrieved_docs)  # 以用户问题和检索文档构造模型提示词。
    print(f"\n   ⏳ 正在调用 {LLM_OPENAI_MODEL} 生成回答...")

    llm = ChatOpenAI(
        model=LLM_OPENAI_MODEL,
        api_key=LLM_OPENAI_KEY,
        base_url=LLM_OPENAI_URL,
        temperature=0.7,
        http_client=http_client
    )

    messages = [
        SystemMessage(content="你是一个严谨的问答助手。"),
        HumanMessage(content=prompt),
    ]
    answer = llm.invoke(messages)

    print("\n   ✅ LLM 返回回答:")
    print(f"   {'─' * 50}")
    print(f"   {answer}")
    print(f"   {'─' * 50}")
    return answer
