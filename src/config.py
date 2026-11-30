"""
All experiment settings in one place.
Change values here instead of changing the code.
"""
import os

# ---------- paths ----------
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPERS_DIR = os.path.join(PROJECT_DIR, "papers")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
EVALSET_PATH = os.path.join(DATA_DIR, "evalset.jsonl")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

# The 6 papers (file name without .pdf)
PAPER_NAMES = ["attention", "word2vec", "seq2seq", "distilling", "adam", "deepnets"]

# ---------- experiment grid ----------
# PDF parsers we compare (text-only, no OCR)
PARSERS = ["pymupdf_raw", "pymupdf_clean"]   # raw vs cleaned: measures the value of cleaning

# Chunking settings: (method, chunk size in WORDS, overlap as a fraction of the size)
#   method "fixed"    = sliding window over words (cuts sentences)
#   method "sentence" = packs whole sentences
# Max size is 256 words: the e5-small embedding model reads at most 512 tokens,
# and a 384-word chunk of these papers reaches ~700 tokens (numbers and symbols
# take extra tokens), so its end would be silently cut.
CHUNK_CONFIGS = []
for _method in ["fixed", "sentence"]:
    for _size, _overlap in [(64, 0.10), (128, 0.10), (128, 0.25), (192, 0.10), (256, 0.10)]:
        CHUNK_CONFIGS.append((_method, _size, _overlap))

# Fair comparison between chunk sizes: Recall when the retriever may return
# at most this many WORDS in total (instead of a fixed number of chunks).
WORD_BUDGETS = [512, 1024]

# Retrieval methods we compare
RETRIEVERS = ["bm25", "dense", "hybrid"]

# Free Hugging Face embedding models, run locally on the CPU
EMBEDDING_MODELS = [
    "intfloat/multilingual-e5-small",   # main model (small, fast, supports Arabic)
    # "BAAI/bge-m3",                    # bigger comparison model (slower on CPU)
]

# k values used by the metrics
K_VALUES = [1, 3, 5, 10]

# How many chunks we keep from each retriever before fusion / scoring
TOP_N = 20

# RRF constant (the usual value from the literature)
RRF_K0 = 60

# BM25 parameters (standard values)
BM25_K1 = 1.5
BM25_B = 0.75

# A chunk counts as relevant if it covers at least this fraction of the evidence words
RELEVANCE_THRESHOLD = 0.5

# ---------- chat model (answer generation), read from .env ----------
LLM_API_KEY_ENV = "LLM_API_KEY"
LLM_BASE_URL_ENV = "LLM_BASE_URL"
CHAT_MODEL_ENV = "CHAT_MODEL"
