# 📚 Papers RAG

Ask questions (Arabic or English) about 6 NLP / Deep Learning papers and get answers with sources.
Every design choice (PDF parser, chunk size, retriever) is decided by measured numbers.

## Pipeline
PDF → parser (PyMuPDF / pypdf) → chunks (sliding window) → BM25 + dense embeddings (free Hugging Face model, CPU)
→ hybrid ranking with RRF → router → chat model answers from the top chunks with citations.

Hand-written math: chunking, BM25, cosine similarity, RRF, Recall@k, MRR, nDCG@k, LCS ground-truth matching.

## Setup
```
python -m venv .venv
.venv\Scripts\activate          (Windows)
pip install -e .
copy .env.example .env          then fill in the values
```
Put the 6 PDFs in `papers/` (see NOTICE.md).

## Run
```
python -m pytest -q                      # tests for the formulas
python -m src.evaluate --bm25-only       # quick run (no embeddings)
python -m src.evaluate                   # full grid -> results/summary.csv
python -m src.export_corpus              # save the text + chunks the RAG uses -> data/corpus/
python -m src.pipeline                   # ask one question end to end
streamlit run app/streamlit_app.py       # demo
```

## Results (43 questions, 27 English + 16 Arabic)

Grid: 2 parsers (raw vs cleaned PyMuPDF) × 10 chunking settings (fixed vs sentence-aware, 64–256 words) × 3 retrievers (BM25, dense, hybrid RRF). Full numbers: `results/summary.csv`.

| Setting (clean text, 10% overlap) | Recall@5 | nDCG@5 | MRR | Recall@1024 words |
|---|---|---|---|---|
| fixed 256 · hybrid | 0.689 | 0.643 | 0.746 | 0.598 |
| sentence 256 · hybrid | 0.664 | 0.627 | 0.748 | 0.630 |
| sentence 128 · hybrid | 0.594 | 0.558 | 0.671 | 0.680 |
| **sentence 64 · hybrid (chosen)** | 0.571 | 0.527 | 0.620 | **0.720** |
| sentence 64 · BM25 | 0.474 | 0.429 | 0.546 | 0.723 |
| sentence 64 · dense | 0.491 | 0.452 | 0.530 | 0.711 |

Findings:
1. Cleaning (removing references, headers, arXiv stamps) raised BM25 Recall@5 at 256 words from 0.595 to 0.643.
2. Hybrid (RRF) beat dense alone on Recall@5 at every chunk size (8 of 8).
3. Dense alone was weaker than BM25 (mean Recall@512 words 0.433 vs 0.487): the questions use exact terms (BLEU, β1, Skip-gram).
4. At equal text (word budget), small sentence chunks win; at a fixed k, big chunks only look better because they return more words.

With 43 questions, differences under ~0.03 may be chance.

## Online demo (Streamlit Community Cloud)
Main file `app/streamlit_app.py`. Put `LLM_API_KEY`, `LLM_BASE_URL`, `CHAT_MODEL` and `APP_PASSWORD` in the app's Secrets.
The arXiv PDFs are downloaded at start (`src/download_papers.py`); they are not stored in this repository.

## Future work
Figure descriptions with a vision model, LLM-as-judge for answer quality, bootstrap confidence intervals,
translating Arabic questions before search.
