from typing import Any

from langchain_core.documents import Document


def match_metadata(doc: Document, filters: dict[str, Any]) -> bool:
    """判断单条文档 metadata 是否满足过滤条件。
    支持：
      - 精确值匹配：{"status": "active"}
      - 列表/集合包含：{"year": [2025, 2026]}
      - 比较操作符字典：{"year": {"$gte": 2025, "$lt": 2027}}

    Args:
        doc: Document 文档
        filters: 过滤条件

    Returns:
        过滤条件中全部都满足：True
        过滤条件中只要一条不满足：False
    """

    if not filters:
        return True

    OPS = {
        "$eq": lambda a, b: a == b,
        "$ne": lambda a, b: a != b,
        "$gt": lambda a, b: a > b,
        "$gte": lambda a, b: a >= b,
        "$lt": lambda a, b: a < b,
        "$lte": lambda a, b: a <= b,
        "$in": lambda a, b: a in b,
    }

    for key, expected in filters.items():
        actual = doc.metadata.get(key)
        if actual is None:  # 如果过滤器里的条件metadata里没有对应的属性，拒绝
            return False

        if isinstance(expected, dict):
            for op, val, in expected.items():  # dict里面的条件都要检查符合，只要一项不符合，拒绝（一票否决）
                if (op not in OPS) or (not OPS[op](actual, val)):  # 如果op不在OPS里 或者 不满足校验规则 拒绝
                    return False
        elif isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False

    return True


def get_precondition_candidate_docs(all_docs: list[Document], pre_filter: dict[str, Any]):
    candidate_docs: list[Document] = [d for d in all_docs if match_metadata(d, pre_filter)]
    return candidate_docs
