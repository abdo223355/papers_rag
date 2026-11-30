"""
Retrieval metrics, written by hand so every step is visible.

Inputs for ONE question:
    ranked_ids   : the chunk ids returned by the retriever, best first
    relevant_ids : the set of chunk ids that are correct for this question

Formulas:
    Recall@k  = (number of relevant chunks inside the top k) / (number of relevant chunks)
    RR        = 1 / (rank of the first relevant chunk)      (0 if none is found)
    MRR       = average of RR over all questions
    DCG@k     = sum over positions i = 1..k of  rel_i / log2(i + 1)
    IDCG@k    = DCG@k of the perfect ranking (all relevant chunks first)
    nDCG@k    = DCG@k / IDCG@k
rel_i is 1 if the chunk at position i is relevant, otherwise 0.

Fair comparison between chunk sizes (word budget):
    With k = 5, big chunks return much more text than small chunks (5 x 256 vs 5 x 64 words),
    so they win partly because they show MORE text, not because they are better.
    Recall@budget takes chunks in rank order while the total number of words stays <= budget.
"""
import math


def recall_at_k(ranked_ids, relevant_ids, k):
    if len(relevant_ids) == 0:
        return 0.0

    found = 0
    position = 0
    for chunk_id in ranked_ids:
        if position >= k:
            break
        if chunk_id in relevant_ids:
            found = found + 1
        position = position + 1

    return found / len(relevant_ids)


def reciprocal_rank(ranked_ids, relevant_ids):
    rank = 1
    for chunk_id in ranked_ids:
        if chunk_id in relevant_ids:
            return 1.0 / rank
        rank = rank + 1
    return 0.0


def dcg_at_k(ranked_ids, relevant_ids, k):
    dcg = 0.0
    position = 1                      # positions start at 1
    for chunk_id in ranked_ids:
        if position > k:
            break
        if chunk_id in relevant_ids:
            relevance = 1.0
        else:
            relevance = 0.0
        dcg = dcg + relevance / math.log2(position + 1)
        position = position + 1
    return dcg


def ndcg_at_k(ranked_ids, relevant_ids, k):
    if len(relevant_ids) == 0:
        return 0.0

    dcg = dcg_at_k(ranked_ids, relevant_ids, k)

    # the perfect ranking puts all relevant chunks at the top
    number_of_ideal_hits = len(relevant_ids)
    if number_of_ideal_hits > k:
        number_of_ideal_hits = k
    idcg = 0.0
    for position in range(1, number_of_ideal_hits + 1):
        idcg = idcg + 1.0 / math.log2(position + 1)

    return dcg / idcg


def average(values):
    if len(values) == 0:
        return 0.0
    total = 0.0
    for value in values:
        total = total + value
    return total / len(values)


def recall_at_word_budget(ranked_ids, relevant_ids, words_per_chunk, budget):
    """
    words_per_chunk: dict chunk_id -> number of words
    Take chunks from the top while the total number of words stays <= budget,
    then compute recall on those chunks.
    """
    if len(relevant_ids) == 0:
        return 0.0
    used_words = 0
    found = 0
    for chunk_id in ranked_ids:
        length = words_per_chunk[chunk_id]
        if used_words + length > budget:
            break
        used_words = used_words + length
        if chunk_id in relevant_ids:
            found = found + 1
    return found / len(relevant_ids)
