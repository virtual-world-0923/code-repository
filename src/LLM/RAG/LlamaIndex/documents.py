"""提供语料读取、来源标注和递归字符切块功能。"""

from pathlib import Path  # 导入 Path，以便通过路径对象读取 UTF-8 语料文件。

from llama_index.core.schema import TextNode  # 导入 TextNode，用 LlamaIndex 节点保存文本和来源元数据。


