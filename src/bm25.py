"""
BM25: a classic keyword search score, written by hand.

For a query Q with words q1..qn and a chunk D:

    score(D, Q) = sum over each query word q of:
                  IDF(q) * ( f(q, D) * (k1 + 1) ) / ( f(q, D) + k1 * (1 - b + b * |D| / avgdl) )

    f(q, D) = how many times word q appears in chunk D
    |D|     = number of words in chunk D
    avgdl   = average number of words in a chunk
    IDF(q)  = log( (N - n(q) + 0.5) / (n(q) + 0.5) + 1 )
    N       = number of chunks, n(q) = number of chunks that contain q
    k1      = how fast repeated words stop adding score (usually 1.2 - 2.0)
    b       = how much we punish long chunks (0 = no punishment, 1 = full)

Intuition:
    - rare words (high IDF) matter more than common words like "the"
    - a word repeated in a chunk helps, but with diminishing returns (k1)
    - long chunks are slightly punished so they don't win just by being long (b)
"""
import math
import re

from src import config

# very common English words that carry no meaning for search
STOP_WORDS = {
    "the", "a", "an", "of", "to", "in", "and", "or", "is", "are", "was", "were",
    "be", "been", "for", "on", "with", "as", "by", "at", "from", "that", "this",
    "it", "its", "we", "our", "which", "what", "how", "why", "does", "do", "did",
}


def tokenize(text):
    """lowercase, keep only letters/digits (English and Arabic), remove stop words"""
    text = text.lower()
    raw_tokens = re.findall(r"[a-z0-9؀-ۿ]+", text)
    tokens = []
    for token in raw_tokens:
        if token in STOP_WORDS:
            continue
        tokens.append(token)
    return tokens


class BM25Index:
    def __init__(self, chunks, k1=config.BM25_K1, b=config.BM25_B):
        self.k1 = k1
        self.b = b
        self.chunk_ids = []
        self.term_counts = []        # for each chunk: {word: count}
        self.chunk_lengths = []      # for each chunk: number of words
        document_frequency = {}      # word -> number of chunks containing it

        for chunk in chunks:
            tokens = tokenize(chunk["text"])

            counts = {}
            for token in tokens:
                if token in counts:
                    counts[token] = counts[token] + 1
                else:
                    counts[token] = 1

            for token in counts:
                if token in document_frequency:
                    document_frequency[token] = document_frequency[token] + 1
                else:
                    document_frequency[token] = 1

            self.chunk_ids.append(chunk["chunk_id"])
            self.term_counts.append(counts)
            self.chunk_lengths.append(len(tokens))

        self.number_of_chunks = len(self.chunk_ids)

        total_length = 0
        for length in self.chunk_lengths:
            total_length = total_length + length
        self.average_length = total_length / self.number_of_chunks

        # IDF of every word, computed once
        self.idf = {}
        for word in document_frequency:
            n_q = document_frequency[word]
            N = self.number_of_chunks
            self.idf[word] = math.log((N - n_q + 0.5) / (n_q + 0.5) + 1)

    def score_chunk(self, query_tokens, chunk_index):
        counts = self.term_counts[chunk_index]
        length = self.chunk_lengths[chunk_index]
        score = 0.0
        for word in query_tokens:
            if word not in counts:
                continue
            f = counts[word]
            idf = self.idf[word]
            length_part = 1 - self.b + self.b * length / self.average_length
            score = score + idf * (f * (self.k1 + 1)) / (f + self.k1 * length_part)
        return score

    def search(self, query, top_n=config.TOP_N):
        """Return a list of (chunk_id, score), best first."""
        query_tokens = tokenize(query)
        results = []
        for chunk_index in range(self.number_of_chunks):
            score = self.score_chunk(query_tokens, chunk_index)
            if score > 0:
                results.append((self.chunk_ids[chunk_index], score))
        results.sort(key=lambda pair: pair[1], reverse=True)
        return results[:top_n]
