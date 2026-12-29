"""提供语料读取、文档封装和递归文本切分功能。"""

from pathlib import Path  # 导入 Path，以便通过路径对象读取 UTF-8 语料文件。

from langchain_core.documents import Document  # 导入 LangChain 文档类型，用于保存正文和来源元数据。
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 导入递归文本切分器，用于按优先级拆分长文档。

from LLM.RAG.LangChain.config import *  # 导入文本切分长度和重叠长度配置。


def load_and_split_documents(data_path: Path) -> list[Document]:
    """读取语料文件，将文档标记解析为 LangChain 文档并切分为检索块。

    Args:
        data_path (Path): UTF-8 编码的语料文件路径，指向txt文件或者一个目录

    Returns:
        list[Document]: 已切分的文档列表，每个文档都保留首行来源元数据。
    """

    files = list[Path]

    if data_path.is_file(): # 1. 如果指向单个文件
        files = [data_path] if data_path.suffix.lower() == ".txt" else []
    elif data_path.is_dir(): # 2. 如果指向目录（rglob 会递归查找所有子目录下的 .txt，若只读当前层可改为 path.glob("*.txt")）
        files = [f for f in data_path.rglob("*.txt") if f.is_file()]
    else:
        return []

    documents:list[Document] = []
    for file in files:
        content = file.read_text(encoding="utf-8")
        documents.append(Document(page_content=content, metadata={"source": str(file.name)}))

    # 设置切分器 
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "，", ""],  # 设置优先切割顺序
        keep_separator=True,# 是否保留分隔符以及对应的位置
        chunk_size=CHUNK_SIZE,  # 设置每个文本块的目标最大字符数。
        chunk_overlap=CHUNK_OVERLAP,  # 设置相邻文本块重叠字符数，以保留跨块上下文。
        length_function=len,  # 指定内置 len 计算文本长度
    ) 
    splits = text_splitter.split_documents(documents)
    return splits
