"""提供基于 LlamaIndex 的语料读取、文档封装和递归文本切分功能。"""

from pathlib import Path

from llama_index.core import Document, SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter, TokenTextSplitter
from llama_index.core.schema import TextNode

# 继续复用原项目中的切分配置，避免维护两份相同配置。
from LLM.RAG.LlamaIndex.config import *


def load_and_split_documents(data_path: Path) -> list[TextNode]:
    """读取 TXT 语料，将其封装为 LlamaIndex 节点并切分。

    Args:
        data_path: 单个 .txt 文件路径，或者需要递归扫描的目录。

    Returns:
        切分后的 LlamaIndex TextNode 列表。每个节点保留 source 元数据。
        注意：虽然类型注解使用 LlamaIndex 的节点类型，返回值实际为
        TokenTextSplitter.get_nodes_from_documents() 生成的 TextNode。
    """

    data_path = Path(data_path)

    # 1. 收集需要读取的 TXT 文件。
    #    单文件模式只接受 .txt；目录模式递归查找所有 .txt 文件。
    if data_path.is_file():
        files = [data_path] if data_path.suffix.lower() == ".txt" else []
    elif data_path.is_dir():
        files = [file_path for file_path in data_path.rglob("*") if file_path.is_file() and file_path.suffix.lower() == ".txt"]
    else:
        return []

    # 没有符合条件的文件时，直接返回空列表。
    if not files:
        return []

    # 2. 使用 LlamaIndex 官方 SimpleDirectoryReader 读取文件。
    #    file_metadata 回调将每个文件的元数据统一设置为 source=文件名，
    #    与原 LangChain 版本的 metadata={"source": file.name} 保持一致。
    reader = SimpleDirectoryReader(
        input_files=[str(file_path) for file_path in files],
        file_metadata=lambda file_path: {"source": Path(file_path).name},
    )

    # load_data() 返回 LlamaIndex Document 对象列表。
    documents: list[Document] = reader.load_data()

    # 3. 配置 LlamaIndex 官方 TokenTextSplitter。
    """
    四层递归顺序进行切分
        1. 第一级：paragraph_separator（段落切分）
        先用段落分隔符（默认 "\n\n\n"）将文本切成大段。如果段落的 Token 数小于 chunk_size，则直接保留，不再往下切分。
    
        2. 第二级：chunking_tokenizer_fn（默认分句器）
        如果某一段依然超过 chunk_size，会调用内置的分句函数（默认基于 NLTK 或中英文常见句末标点 .、!、?、。、！、？ 等）将段落拆成句子。
    
        3. 第三级：secondary_chunking_regex（次级正则切分）
        如果切出来的单个句子依然超过 chunk_size，才会动用 secondary_chunking_regex（默认正则为 [^,.;。？！]+[,.;。？！]?）按逗号、分号等次级标点切分。
    
        4. 第四级：separator（最终兜底切分）
        如果按次级标点切完后，单个片段还是超过 chunk_size，最后才会用 separator（默认空格 " "）拆分成更小的词块；若连 separator 都无法切分（例如超长连续中文无空格且无逗号），则会按字符硬截断。

        如果出现 PermissionError: Security Violation [pathsec.open]: refusing multiply-linked file 
        LlamaIndex 的 SentenceSplitter 在分句时默认会调用 nltk 加载英文停用词表（stopwords）。
        最新版本的 nltk 引入了严格的 pathsec 安全检查，它会检查文件硬链接数量（st.st_nlink > 1）。在 Windows 下，如果你使用了 uv 包管理器（依赖硬链接缓存）、OneDrive 同步目录或某些虚拟环境，NLTK 数据文件的硬链接数会大于 1，导致 nltk 误判为“多链接安全风险（CWE-59）”并抛出 PermissionError。
        
        解决办法：绕过 NLTK 分句器，自定义分词函数
    """
    # splitter = SentenceSplitter(
    #     chunk_size=CHUNK_SIZE,
    #     chunk_overlap=CHUNK_OVERLAP,

    #     # 段落分隔符
    #     paragraph_separator="\n\n",

    #     # 备用切分正则：句号、逗号等
    #     secondary_chunking_regex=r"[^，。！？；]+[，。！？；]?|[，。！？；]",

    #     # 最后备用分隔符
    #     separator=" "
    # )

    import re

    def simple_sentence_splitter(text: str):
        return [s for s in re.split(r"(?<=[。！？.!?])\s*", text) if s.strip()]

    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, chunking_tokenizer_fn=simple_sentence_splitter)

    # 4. 将 Document 列表切分为 TextNode 列表。
    #    节点会继承来源 Document 的 metadata，因此 source 会保留在每个切分块中。
    nodes: list[TextNode] = splitter.get_nodes_from_documents(documents)

    return nodes


a = load_and_split_documents(DATA_FILE)
# print(a[0])
# print(a[0].text)
# print(a[0].metadata)
