from typing import Any

from langchain_core.documents import Document

from LLM.RAG.重排_筛选.step6_前置过滤 import get_precondition_candidate_docs


def get_postcondition_candidate_docs(all_docs: list[Document], pre_filter: dict[str, Any]):
    return get_precondition_candidate_docs(all_docs, pre_filter)