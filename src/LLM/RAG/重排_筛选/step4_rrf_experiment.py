
def rrf_fuse(
    ranked_lists: dict[str, list[tuple[str, float]]],
    k: int = 60,
    top_k: int = 20,
) -> list[dict]:
    """
    对多路检索结果执行 RRF 融合、去重与降序排序。

    Args:
        ranked_lists: 字典，key 为通道名（如 "bm25"、"dense"），
                      value 为按相关性降序排列的 [(doc_id, raw_score), ...]
        k: RRF 平滑常数，默认 60
        top_k: 融合后输出的候选集数量

    Returns:
        按 rrf_score 降序排列的融合结果列表
    """
    fused_map: dict[str, dict] = {}

    for channel, results in ranked_lists.items():
        for idx, (doc_id, raw_score) in enumerate(results):
            rank = idx + 1  # 排名从 1 开始
            contrib = 1.0 / (k + rank)

            if doc_id not in fused_map:
                fused_map[doc_id] = {
                    "doc_id": doc_id,
                    "rrf_score": 0.0,
                    "channels": {},
                }

            fused_map[doc_id]["rrf_score"] += contrib
            fused_map[doc_id]["channels"][channel] = {
                "rank": rank,
                "score": round(float(raw_score), 4),
                "rrf_contrib": round(contrib, 6),
            }

    fused_list = sorted(
        fused_map.values(),
        key=lambda x: x["rrf_score"],
        reverse=True,
    )
    return fused_list[:top_k]


def compare_retrievers(
    query: str,
    bm25_results: list[tuple[str, float]],
    dense_results: list[tuple[str, float]],
    doc_texts: dict[str, str],
    k: int = 60,
    show_top_k: int = 5,
) -> None:
    """对比纯 BM25、纯向量（Dense）与 RRF 混合在同一 Query 下的 Top-K 排序差异。"""
    rrf_results = rrf_fuse(
        {"bm25": bm25_results, "dense": dense_results},
        k=k,
        top_k=max(show_top_k, 20),
    )

    print("=" * 72)
    print(f"Query: {query}")
    print("-" * 72)

    print(f"[纯 BM25 Top-{show_top_k}]")
    for i, (doc_id, score) in enumerate(bm25_results[:show_top_k], 1):
        print(f"  {i}. {doc_id} (score={score:.4f}) | {doc_texts.get(doc_id, '')}")

    print(f"\n[纯 Dense Top-{show_top_k}]")
    for i, (doc_id, score) in enumerate(dense_results[:show_top_k], 1):
        print(f"  {i}. {doc_id} (score={score:.4f}) | {doc_texts.get(doc_id, '')}")

    print(f"\n[RRF 混合 Top-{show_top_k} (k={k})]")
    for i, item in enumerate(rrf_results[:show_top_k], 1):
        ch = item["channels"]
        bm25_info = f"rank={ch['bm25']['rank']}" if "bm25" in ch else "miss"
        dense_info = f"rank={ch['dense']['rank']}" if "dense" in ch else "miss"
        print(
            f"  {i}. {item['doc_id']} (rrf={item['rrf_score']:.6f} | "
            f"bm25:{bm25_info}, dense:{dense_info}) | {doc_texts.get(item['doc_id'], '')}"
        )


if __name__ == "__main__":
    sample_docs = {
        "doc_1": "错误码 ERR-9042 表示网关超时，请检查上游连接池配置。",
        "doc_2": "接口响应慢或请求无返回时，可先排查网络超时与连接池耗尽问题。",
        "doc_3": "ERR-9042 常见于高峰期并发突增，建议调整超时阈值并扩容。",
        "doc_4": "系统日志归档规范：超过 90 天的访问日志自动迁移至冷存储。",
        "doc_5": "网关鉴权失败返回 401 状态码，需核对 Token 过期时间。",
    }

    # 模拟同一 Query 下两路检索的输出（已按各自得分降序）
    bm25_out = [
        ("doc_1", 4.82),
        ("doc_3", 4.15),
        ("doc_5", 1.20),
        ("doc_4", 0.65),
        ("doc_2", 0.30),
    ]
    dense_out = [
        ("doc_2", 0.89),
        ("doc_1", 0.84),
        ("doc_3", 0.79),
        ("doc_5", 0.52),
        ("doc_4", 0.31),
    ]

    compare_retrievers(
        query="ERR-9042 网关请求超时怎么处理",
        bm25_results=bm25_out,
        dense_results=dense_out,
        doc_texts=sample_docs,
        k=60,
        show_top_k=5,
    )