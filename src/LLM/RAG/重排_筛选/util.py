import json
from pathlib import Path
from typing import Any

import jieba


def load_documents(path: str) -> list[dict[str, Any]]:
    """兼容标准 JSON 列表与 JSONL 格式，统一维护 id、text 与 metadata。"""
    file_path = Path(path)
    raw_text = file_path.read_text(encoding="utf-8").strip()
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
        docs.append({
            "id": doc_id,
            "text": text,
            "metadata": metadata,
        })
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
        metadata.setdefault("source_doc_id", doc_id) # 获取指定键的值；如果键不存在，则先把它插入字典并设为默认值，再返回该默认值

        if len(text) <= chunk_size:
            chunks.append({
                "id": doc_id,
                "text": text,
                "metadata": metadata,
            })
        else:
            idx = 0
            part_num = 0
            while idx < len(text):
                sub_text = text[idx : idx + chunk_size].strip()
                if sub_text:
                    part_meta = dict(metadata)
                    part_meta["chunk_index"] = part_num
                    chunks.append({
                        "id": f"{doc_id}#c{part_num}",
                        "text": sub_text,
                        "metadata": part_meta,
                    })
                    part_num += 1
                idx += step

    return chunks


def tokenize_zh(text: str) -> list[str]:
    """中文分词函数：保留英文/数字/连字符等型号与错误码 token。"""
    tokens = jieba.lcut(text.lower())
    return [t.strip() for t in tokens if t.strip()]
