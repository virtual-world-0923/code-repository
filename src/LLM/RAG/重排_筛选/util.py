import json
from pathlib import Path
from typing import Any

import jieba
from langchain_core.documents import Document


def resolve_data_file() -> str:
    """判断实验数据是否存在"""
    current_file_path = Path(__file__).resolve()
    DATA_DIR = current_file_path.parent.parent / "data"
    candidates = [
        "rag_experiment_data.json",
    ]
    for c in candidates:
        file_path = Path(DATA_DIR / c)
        if file_path.exists():
            return file_path
    raise FileNotFoundError("未找到 rag_experiment_data.txt 或 data.json，请检查文件路径。")


def load_documents() -> list[dict[str, Any]]:
    """兼容标准 JSON 列表与 JSONL 格式，统一维护 id、text 与 metadata。"""
    current_file_path = Path(__file__).resolve()
    data_file = current_file_path.parent.parent / "data" / "rag_experiment_data.json"

    raw_text = data_file.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    if raw_text.startswith("["):
        items = json.loads(raw_text)
    else:
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    docs: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        doc_id = str(item.get("id", f"doc_{idx}"))
        text = item.get("text", "")
        metadata = dict(item.get("metadata") or {})
        docs.append(
            {
                "id": doc_id,
                "text": text,
                "metadata": metadata,
            }
        )
    return docs

def load_documents1(data_path: Path) -> list[Document]:
    raw_items = json.loads(data_path.read_text(encoding="utf-8"))
    docs: list[Document] = []
    for item in raw_items:
        meta = dict(item.get("metadata", {}))
        meta["doc_id"] = item["id"]
        docs.append(Document(page_content=item["text"], metadata=meta))
    return docs

def split_documents(
    raw_docs: list[dict[str, Any]],
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[dict[str, Any]]:
    """
    按最大chunk_size文档切分
    """
    chunks: list[dict[str, Any]] = []
    step = max(1, chunk_size - chunk_overlap)

    for item in raw_docs:
        doc_id = str(item["id"])
        text = str(item["text"]).strip()
        metadata = dict(item.get("metadata") or {})
        metadata.setdefault(
            "source_doc_id", doc_id
        )  # 获取指定键的值；如果键不存在，则先把它插入字典并设为默认值，再返回该默认值

        if len(text) <= chunk_size:
            chunks.append(
                {
                    "id": doc_id,
                    "text": text,
                    "metadata": metadata,
                }
            )
        else:
            idx = 0
            part_num = 0
            while idx < len(text):
                sub_text = text[idx : idx + chunk_size].strip()
                if sub_text:
                    part_meta = dict(metadata)
                    part_meta["chunk_index"] = part_num
                    chunks.append(
                        {
                            "id": f"{doc_id}#c{part_num}",
                            "text": sub_text,
                            "metadata": part_meta,
                        }
                    )
                    part_num += 1
                idx += step

    return chunks


def tokenize_zh(text: str) -> list[str]:
    """中文分词函数：保留英文/数字/连字符等型号与错误码 token。"""
    tokens = jieba.lcut(text.lower())
    return [t.strip() for t in tokens if t.strip()]

from collections.abc import Mapping, Sequence # Mapping dict基类，Sequence list基类
from types import MappingProxyType # 只读字典
from typing import Any

_EMPTY_MAP: Mapping[str, Any] = MappingProxyType({})

def format_print_hits(
    query: tuple[str, str] = ("无", "无"),
    hits: Sequence[tuple[str, float]] = (("无", 0.0),),
    id_to_doc: Mapping[str, Mapping[str, Any]] = MappingProxyType({"无": MappingProxyType({"无": "无"})}),
    filters: Mapping[str, Any] = MappingProxyType({"无": "无"}),
) -> None:
    """格式化打印输出

    Args:
        query: 查询的问题 ("问题类型", "问题")
        hits: 命中召回的信息 [("doc_id", 分数)]
        id_to_doc: RAG资料 {"doc_id": {"id": doc_id, "text": text, "metadata": metadata}}
        filters: 过滤条件 {"条件": "值"}
    """
    print("=" * 80)
    q = tuple(i for i in query)
    print(f"Query: [{q}]")
    print("-" * 80)

    print(f"前置过滤条件: {dict(filters)}")

    for rank, (doc_id, score) in enumerate(hits, start=1):
        # 1. 用变量 doc_id（不要加引号），且找不到时默认返回空映射，避免 None.get() 报错
        doc = id_to_doc.get(doc_id, _EMPTY_MAP)

        # 2. 安全取值，给 text 默认空字符串 ""，避免 None.replace() 报错
        meta = doc.get("metadata")
        text = str(doc.get("text", ""))
        snippet = text.replace("\n", " ")[:45]

        print(f"    {rank}    {doc_id} \n score={score:.4f} \n meta={meta} \n {snippet}...")

def match_metadata(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """判断单条文档 metadata 是否满足过滤条件。
    支持：
      - 精确值匹配：{"status": "active"}
      - 列表/集合包含：{"year": [2025, 2026]}
      - 比较操作符字典：{"year": {"$gte": 2025, "$lt": 2027}}

    Args:
        metadata: doc metadata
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
        actual = metadata.get(key)
        if actual is None:  # 如果过滤器里的条件metadata里没有对应的属性，拒绝
            return False

        if isinstance(expected, dict):
            for op,val,in expected.items():  # dict里面的条件都要检查符合，只要一项不符合，拒绝（一票否决）
                if (op not in OPS) or (not OPS[op](actual, val)):  # 如果op不在OPS里 或者 不满足校验规则 拒绝
                    return False
        elif isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False

    return True