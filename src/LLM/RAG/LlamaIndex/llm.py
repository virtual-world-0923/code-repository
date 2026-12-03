"""提供基于 LlamaIndex OpenAI 集成的检索增强回答生成功能。"""

from collections.abc import Sequence  # 导入 Sequence，用于声明只读文本节点序列参数。

from llama_index.core.schema import TextNode  # 导入 TextNode，声明生成回答所使用的检索资料类型。
from llama_index.llms.openai_like import OpenAILike  # 支持openai格式的第三方模型

from LLM.RAG.LlamaIndex.config import *


def build_prompt(query: str, retrieved_nodes: Sequence[TextNode]) -> str:  # 声明提示词构造函数的参数和返回类型。
    """将问题及检索资料组合为限制回答范围的提示词。

    Args:
        query (str): 用户提出的问题。
        retrieved_nodes (Sequence[TextNode]): 用作回答依据的检索文本节点序列。

    Returns:
        str: 包含回答规则、参考资料和用户问题的完整提示词。
    """
    context_parts: list[str] = []
    for position, node in enumerate(retrieved_nodes, start=1):
        source = node.metadata.get("source", "未知来源")
        context_parts.append(f"--- 资料{position}（{source}）---\n{node.text}")
    context = "\n\n".join(context_parts)
    prompt_lines = [
        "【系统指令】",
        "你是一个严谨的问答助手。请严格基于下面提供的资料回答问题。",
        "",
        "规则：",
        "1. 只使用资料中的信息回答，不要编造或补充资料外的内容",
        "2. 如果资料中没有明确答案，必须回答“不知道”",
        "3. 回答要简洁，直接给结论，必要时引用资料原文",
        "4. 如果多份资料有矛盾，指出矛盾并说明各资料内容",
        "5. 回答前，先列出资料中的相关条件，再逐一比对用户情况，最后给出结论",
        "",
        "【参考资料】",
        context,
        "",
        "【问题】",
        query,
        "",
        "【回答】",
    ]
    return "\n".join(prompt_lines)


def answer_with_llm(query: str, retrieved_nodes: Sequence[TextNode]) -> str:  # 声明回答生成函数的参数和返回类型。
    """使用检索节点构造提示词并调用 OpenAI 模型生成回答。

    Args:
        query (str): 用户提出的问题。
        retrieved_nodes (Sequence[TextNode]): 作为回答依据的检索文本节点序列。

    Returns:
        str: OpenAI 模型生成的回答；没有检索资料时返回“不知道”提示。

    Raises:
        RuntimeError: OpenAI 没有返回有效文本内容时抛出。
    """
    if not retrieved_nodes:
        return "不知道。资料库中没有找到与您问题相关的信息。"

    prompt = build_prompt(query, retrieved_nodes)
    print(f"正在调用 {LLM_OPENAI_MODEL} 生成回答...")
    llm = OpenAILike(
        model=LLM_OPENAI_MODEL,  # 填入第三方模型的实际名称
        api_base=LLM_OPENAI_URL,  # 填入第三方的接口地址
        api_key=LLM_OPENAI_KEY,
        is_chat_model=True,  # 务必设为 True，以使用 /chat/completions 接口
        context_window=64000,  # 建议手动指定上下文长度
    )
    response = llm.complete(prompt)
    answer = response.text.strip()
    if not answer:
        raise RuntimeError("模型未返回有效回答文本。")

    print("LLM 返回回答：")
    print("-" * 50)
    print(answer)
    print("-" * 50)
    return answer
