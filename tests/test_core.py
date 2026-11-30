"""Small hand-checked examples for every formula. Run with:  python -m pytest -q"""
import math

from src.metrics import recall_at_k, reciprocal_rank, ndcg_at_k
from src.fusion import reciprocal_rank_fusion
from src.bm25 import BM25Index
from src.chunking import chunk_fixed, chunk_by_sentences
from src.relevance import longest_common_subsequence_length
from src.dense import cosine_similarity
import numpy as np


def test_recall():
    # relevant = {b, d}; top-3 = a b c -> 1 of 2 found
    assert recall_at_k(["a", "b", "c", "d"], {"b", "d"}, 3) == 0.5
    assert recall_at_k(["a", "b", "c", "d"], {"b", "d"}, 4) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"c"}) == 1 / 3
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0


def test_ndcg():
    # relevant at position 2 only: DCG = 1/log2(3); IDCG = 1/log2(2) = 1
    expected = (1 / math.log2(3)) / 1.0
    assert abs(ndcg_at_k(["a", "b", "c"], {"b"}, 3) - expected) < 1e-9
    # perfect ranking -> 1
    assert ndcg_at_k(["b", "a"], {"b"}, 2) == 1.0


def test_rrf():
    bm25 = [("x", 9.0), ("y", 5.0)]
    dense = [("y", 0.9), ("z", 0.8)]
    fused = dict(reciprocal_rank_fusion([bm25, dense], k0=60))
    # y: 1/(60+2) + 1/(60+1) ; x: 1/(60+1) ; z: 1/(60+2)
    assert abs(fused["y"] - (1 / 62 + 1 / 61)) < 1e-12
    assert abs(fused["x"] - 1 / 61) < 1e-12
    assert fused["y"] > fused["x"] > fused["z"]


def test_bm25_prefers_rare_matching_word():
    chunks = [
        {"chunk_id": "c1", "text": "adam optimizer learning rate"},
        {"chunk_id": "c2", "text": "learning rate schedule"},
        {"chunk_id": "c3", "text": "attention heads"},
    ]
    index = BM25Index(chunks)
    results = index.search("adam learning")
    assert results[0][0] == "c1"


def test_chunking_overlap():
    pages = [{"paper": "p", "page": 1, "text": "w1 w2 w3 w4 w5 w6 w7"}]
    chunks = chunk_fixed(pages, chunk_size=4, overlap_fraction=0.25)  # overlap 1, step 3
    assert chunks[0]["text"] == "w1 w2 w3 w4"
    assert chunks[1]["text"] == "w4 w5 w6 w7"
    assert len(chunks) == 2


def test_lcs():
    assert longest_common_subsequence_length(["a", "b", "c"], ["a", "x", "c"]) == 2


def test_cosine():
    assert abs(cosine_similarity(np.array([1.0, 0.0]), np.array([2.0, 0.0])) - 1.0) < 1e-9
    assert abs(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 3.0]))) < 1e-9


def test_cut_references():
    from src.parsing import cut_references
    pages = ["intro text\nmore", "results\nReferences\n[1] Someone 2010", "[2] Other 2012"]
    kept = cut_references(pages)
    assert kept[0] == "intro text\nmore"
    assert kept[1] == "results"
    assert kept[2] == ""


def test_repeated_header_removed_but_math_symbol_kept():
    from src.parsing import remove_noise_lines
    header = "Published as a conference paper at ICLR 2015"
    pages = [header + "\nt\nreal text one", header + "\nt\nreal text two", header + "\n7\nreal text three"]
    cleaned = remove_noise_lines(pages)
    assert header not in cleaned[0]
    assert "t" in cleaned[0].split("\n")      # short math symbol is kept
    assert "7" not in cleaned[2].split("\n")  # page number line removed


def test_sentence_chunking_keeps_sentences_whole():
    text = "One two three. Four five six seven. Eight nine. Ten eleven twelve."
    pages = [{"paper": "p", "page": 1, "text": text}]
    chunks = chunk_by_sentences(pages, chunk_size=7, overlap_fraction=0.0)
    assert chunks[0]["text"] == "One two three. Four five six seven."
    assert chunks[1]["text"] == "Eight nine. Ten eleven twelve."


def test_sentence_chunking_overlap_repeats_last_sentence():
    text = "A b. C d e. F g."
    pages = [{"paper": "p", "page": 1, "text": text}]
    chunks = chunk_by_sentences(pages, chunk_size=5, overlap_fraction=0.6)   # overlap 3 words
    assert chunks[0]["text"] == "A b. C d e."
    assert chunks[1]["text"] == "C d e. F g."


def test_abbreviation_does_not_end_sentence():
    text = "Shown by Vaswani et al. in Fig. 2 clearly. Next sentence here."
    pages = [{"paper": "p", "page": 1, "text": text}]
    chunks = chunk_by_sentences(pages, chunk_size=9, overlap_fraction=0.0)
    assert chunks[0]["text"] == "Shown by Vaswani et al. in Fig. 2 clearly."


def test_recall_at_word_budget():
    from src.metrics import recall_at_word_budget
    lengths = {"a": 300, "b": 300, "c": 300}
    # budget 700 -> only a and b fit (600 words); relevant c is not reached
    assert recall_at_word_budget(["a", "b", "c"], {"c"}, lengths, 700) == 0.0
    assert recall_at_word_budget(["a", "b", "c"], {"c"}, lengths, 900) == 1.0
