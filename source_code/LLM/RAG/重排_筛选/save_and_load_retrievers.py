import json
import pickle
from pathlib import Path
import jieba
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def jieba_preprocess(text: str) -> list[str]:
    return [w.strip().lower() for w in jieba.lcut_for_search(text) if w.strip()]


def load_and_split_documents(
    data_path: Path,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[Document]:
    raw_items = json.loads(data_path.read_text(encoding="utf-8"))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    docs: list[Document] = []
    for item in raw_items:
        base_meta = dict(item.get("metadata", {}))
        base_meta["doc_id"] = item["id"]
        chunks = splitter.create_documents(texts=[item["text"]], metadatas=[base_meta])
        for idx, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = idx
            docs.append(chunk)
    return docs


def save_retrievers(
    docs: list[Document],
    store_dir: Path,
    embeddings: HuggingFaceEmbeddings,
) -> None:
    store_dir.mkdir(parents=True, exist_ok=True)

    # 1. 保存稠密检索（FAISS）
    faiss_dir = store_dir / "faiss_index"
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(str(faiss_dir))

    # 2. 保存稀疏检索（BM25 所需文档与分词结果）
    tokenized_docs = [jieba_preprocess(d.page_content) for d in docs]
    bm25_payload = {
        "docs": docs,
        "tokenized_docs": tokenized_docs,
    }
    with (store_dir / "bm25_store.pkl").open("wb") as f:
        pickle.dump(bm25_payload, f)


from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
import pickle
from pathlib import Path


def load_retrievers(
    store_dir: Path,
    embeddings: HuggingFaceEmbeddings,
    k: int = 5,
) -> tuple[BM25Retriever, FAISS]:
    faiss_dir = (store_dir / "faiss_index").resolve()
    bm25_path = (store_dir / "bm25_store.pkl").resolve()

    # 1. 读取稠密检索（FAISS）
    vectorstore = FAISS.load_local(
        str(faiss_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    # 2. 读取稀疏检索（BM25）
    with bm25_path.open("rb") as f:
        bm25_payload = pickle.load(f)

    docs: list[Document] = bm25_payload["docs"]
    tokenized_docs: list[list[str]] = bm25_payload["tokenized_docs"]

    # 直接用保存好的 tokenized_docs 构建 BM25Okapi，不再传空列表给 from_texts
    bm25_retriever = BM25Retriever(
        vectorizer=BM25Okapi(tokenized_docs),
        docs=docs,
        k=k,
        preprocess_func=jieba_preprocess,
    )

    return bm25_retriever, vectorstore


if __name__ == "__main__":
    current_file_path = Path(__file__).resolve()
    current_file_dir = current_file_path.parent
    data_file = current_file_dir.parent / "data" / "rag_experiment_data.json"
    store_dir = Path("D:/1/index_store")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )

    if not (store_dir / "faiss_index").exists() or not (store_dir / "bm25_store.pkl").exists():
        print("首次运行：切分文档并保存稀疏/稠密索引...")
        docs = load_and_split_documents(data_file)
        save_retrievers(docs, store_dir, embeddings)
    else:
        print("检测到已保存索引：直接加载...")

    bm25_retriever, vectorstore = load_retrievers(store_dir, embeddings, k=5)
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    query = "ERR-9042 网关超时怎么排查？"
    print("BM25 结果:", [d.metadata["doc_id"] for d in bm25_retriever.invoke(query)])
    print("FAISS 结果:", [d.metadata["doc_id"] for d in dense_retriever.invoke(query)])