"""Reciprocal Rank Fusion: merges the BM25 ranked list and the vector search
ranked list into a single ranking without needing to normalize/compare their
raw scores (which live on different, incompatible scales)."""


def reciprocal_rank_fusion(
    result_lists: list[list[dict]], k: int = 60, top_k: int = 10
) -> list[dict]:
    """
    result_lists: e.g. [vector_results, bm25_results], each a list of dicts
                  with at least an "id" key, ordered best-first.
    k:            RRF damping constant (60 is the commonly used default).
    top_k:        number of fused results to return.
    """
    rrf_scores: dict[str, float] = {}
    item_by_id: dict[str, dict] = {}
    per_source_scores: dict[str, dict] = {}

    for source_idx, results in enumerate(result_lists):
        for rank, item in enumerate(results):
            cid = item["id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
            item_by_id[cid] = item
            per_source_scores.setdefault(cid, {})[f"source_{source_idx}_score"] = item.get("score")

    fused_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    fused_results = []
    for cid, rrf_score in fused_ids:
        base = item_by_id[cid]
        fused_results.append({
            "id": cid,
            "text": base["text"],
            "metadata": base.get("metadata", {}),
            "rrf_score": rrf_score,
            **per_source_scores.get(cid, {}),
        })
    return fused_results
