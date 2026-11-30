"""
Ground truth: which chunks are "correct" for a question?

Each question in evalset.jsonl has evidence: a short exact quote from the paper.
Different parsers and chunk sizes produce different chunks, so we cannot store
fixed chunk ids. Instead we check each chunk:

    coverage = (longest common subsequence of evidence words and chunk words)
               / (number of evidence words)

A chunk is relevant if it belongs to the same paper and coverage >= threshold.
"Longest common subsequence" (LCS) = the most words of the evidence that appear
in the chunk in the same order (other words may sit in between).
It tolerates small parser differences (an extra symbol, a broken equation).
"""
from src import config
from src.bm25 import tokenize


def longest_common_subsequence_length(words_a, words_b):
    """Classic dynamic programming. table[i][j] = LCS of first i words of a and first j words of b."""
    rows = len(words_a) + 1
    cols = len(words_b) + 1
    table = []
    for _ in range(rows):
        table.append([0] * cols)

    for i in range(1, rows):
        for j in range(1, cols):
            if words_a[i - 1] == words_b[j - 1]:
                table[i][j] = table[i - 1][j - 1] + 1
            elif table[i - 1][j] >= table[i][j - 1]:
                table[i][j] = table[i - 1][j]
            else:
                table[i][j] = table[i][j - 1]
    return table[rows - 1][cols - 1]


def evidence_coverage(evidence_text, chunk_text):
    evidence_words = tokenize(evidence_text)
    chunk_words = tokenize(chunk_text)
    if len(evidence_words) == 0:
        return 0.0
    common = longest_common_subsequence_length(evidence_words, chunk_words)
    return common / len(evidence_words)


def find_relevant_chunks(question, chunks, threshold=config.RELEVANCE_THRESHOLD):
    """
    Returns (set of relevant chunk ids, number of evidence items that needed the fallback).
    Fallback: if no chunk reaches the threshold for one evidence item
    (for example the quote was cut between two chunks), we take the chunk
    with the highest coverage, but only if it covers at least 30%.
    """
    relevant_ids = set()
    fallbacks = 0

    for evidence in question["evidence"]:
        best_chunk_id = None
        best_coverage = 0.0
        found_one = False

        for chunk in chunks:
            if chunk["paper"] != evidence["paper"]:
                continue
            coverage = evidence_coverage(evidence["text"], chunk["text"])
            if coverage >= threshold:
                relevant_ids.add(chunk["chunk_id"])
                found_one = True
            if coverage > best_coverage:
                best_coverage = coverage
                best_chunk_id = chunk["chunk_id"]

        if not found_one and best_chunk_id is not None and best_coverage >= 0.3:
            relevant_ids.add(best_chunk_id)
            fallbacks = fallbacks + 1

    return relevant_ids, fallbacks
