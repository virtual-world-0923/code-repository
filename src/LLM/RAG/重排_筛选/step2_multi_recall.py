import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from LLM.RAG.重排_筛选.util import *


class SparseBM25Retriever:
    """稀疏检索器：jieba 分词 + rank_bm25。"""

    def __init__(self, docs: list[dict[str, Any]]):
        self.docs = docs
        self.doc_map: dict[str, dict[str, Any]] = {d["id"]: d for d in docs}
        self.doc_ids: list[str] = [d["id"] for d in docs]
        self.tokenized_corpus: list[list[str]] = [
            tokenize_zh(d["text"]) for d in docs
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus) # 初始化并建立语料库索引。在内存中完成全局词频统计。它会自动计算语料库的总文档数、平均文档长度，以及每个词的逆文档频率（IDF）

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        query_tokens = tokenize_zh(query)

        # self.bm25.get_top_n(query_tokens,top_k)
        scores = self.bm25.get_scores(query_tokens) # 查询语句与库中每篇文档的相关性得分。返回一个 NumPy 一维数组，数组的长度等于文档总数，每个数值代表对应位置文档的相关性分数（分数越高，说明匹配度越高）
        
        # np.argsort 从小到大排序，默认axis=-1 (最后一个轴)，返回对应的下标
        ranked_indices = np.argsort(scores)[::-1][:top_k] # 或者 np.argsort(-scores)：先对分数取负号再升序排，即等价于按原分数降序。
        
        return [
            (self.doc_ids[int(idx)], float(scores[int(idx)]))
            for idx in ranked_indices
        ]


class DenseFaissRetriever:
    """稠密检索器：BAAI/bge-small-zh-v1.5 归一化向量 + FAISS IndexFlatIP。"""

    def __init__(
        self,
        docs: list[dict[str, Any]],
        model_name: str = "BAAI/bge-small-zh-v1.5",
    ):
        self.docs = docs
        self.doc_map: dict[str, dict[str, Any]] = {d["id"]: d for d in docs}
        self.doc_ids: list[str] = [d["id"] for d in docs]
        self.model = SentenceTransformer(model_name)

        texts = [d["text"] for d in docs]
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        query_vec = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        scores, indices = self.index.search(query_vec, top_k)
        results: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1:
                results.append((self.doc_ids[int(idx)], float(score)))
        return results


def print_comparison(
    query: str,
    query_type: str,
    sparse_retriever: SparseBM25Retriever,
    dense_retriever: DenseFaissRetriever,
    top_k: int = 3,
) -> None:
    """打印单路 BM25 与稠密 FAISS 的召回结果对比。"""
    bm25_hits = sparse_retriever.search(query, top_k=top_k)
    dense_hits = dense_retriever.search(query, top_k=top_k)

    print("=" * 80)
    print(f"[{query_type}] Query: {query}")
    print("-" * 80)
    print("稀疏检索 (BM25) Top-K -> 输出 (doc_id, bm25_score):")
    for rank, (doc_id, score) in enumerate(bm25_hits, start=1):
        doc = sparse_retriever.doc_map[doc_id]
        print(f"  {rank}. ({doc_id}, {score:.4f}) | {doc['text']}")

    print("\n稠密检索 (FAISS / bge-small-zh-v1.5) Top-K -> 输出 (doc_id, dense_score):")
    for rank, (doc_id, score) in enumerate(dense_hits, start=1):
        doc = dense_retriever.doc_map[doc_id]
        print(f"  {rank}. ({doc_id}, {score:.4f}) | {doc['text']}")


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
    raise FileNotFoundError(
        "未找到 rag_experiment_data.txt 或 data.json，请检查文件路径。"
    )


if __name__ == "__main__":
    data_path = resolve_data_file()
    raw_docs = load_documents(data_path)
    chunks = split_documents(raw_docs, chunk_size=300, chunk_overlap=5)
    print(f"已加载 {len(raw_docs)} 条原始文档，切分/整理后共 {len(chunks)} 条候选片段。\n")

    sparse_retriever = SparseBM25Retriever(chunks)
    dense_retriever = DenseFaissRetriever(chunks)

    test_queries = [
        ("精确编号/错误码", "ERR-9042 报错怎么处理？"),
        ("精确设备型号", "X-Pro900 固件升级步骤"),
        ("同义改写/口语表达", "一年能请几天年假，没用完会不会作废？"),
        ("语义近似表达", "出差住酒店每天最多报销多少钱？"),
    ]

    """
        精确编号 / 型号类 Query：观察 BM25 是否能把包含精确代号/错误码的文档排在第 1 位，而稠密向量有时会因为通用语义词权重高或未见词切分而把相似主题文档排在前面。

        同义改写 / 口语化 Query：观察 FAISS + bge-small-zh-v1.5 是否能在词汇不完全重合的情况下（例如“年假”对应“带薪休假”，“作废”对应“过期/清零”）准确召回目标文档。

        分数尺度差异：会看到 bm25_score（通常为正浮点数，无固定上界）和 dense_score（余弦相似度，通常在 -1 到 1 之间）量纲完全不同，这也是要用 RRF（按排名融合） 而不是直接相加原始分数的原因。
    """
    for q_type, q_text in test_queries:
        print_comparison(q_text, q_type, sparse_retriever, dense_retriever, top_k=3)