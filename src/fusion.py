"""
Reciprocal Rank Fusion (RRF): merge the rankings of BM25 and dense search.

    RRF(d) = sum over every ranking r of  1 / (k0 + rank_r(d))

rank_r(d) is the position of chunk d in ranking r (1 = best).
If a chunk is missing from a ranking, that ranking adds nothing.
k0 = 60 softens the difference between the top positions,
so one method cannot dominate just by putting a chunk at rank 1.

RRF only uses positions, not raw scores, so we do not need to
make BM25 scores and cosine scores comparable.
"""
from src import config


def reciprocal_rank_fusion(rankings, k0=config.RRF_K0, top_n=config.TOP_N):
    """
    rankings: a list of rankings; each ranking is a list of (chunk_id, score), best first.
    Returns a list of (chunk_id, rrf_score), best first.
    """
    fused_scores = {}
    for ranking in rankings:
        rank = 1
        for chunk_id, _score in ranking:
            if chunk_id not in fused_scores:
                fused_scores[chunk_id] = 0.0
            fused_scores[chunk_id] = fused_scores[chunk_id] + 1.0 / (k0 + rank)
            rank = rank + 1

    results = []
    for chunk_id in fused_scores:
        results.append((chunk_id, fused_scores[chunk_id]))
    results.sort(key=lambda pair: pair[1], reverse=True)
    return results[:top_n]
