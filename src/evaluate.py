"""
Run the whole experiment grid and save the numbers.

For every  parser x chunking config x embedding model  we:
  1. parse the PDFs and cut them into chunks
  2. find the relevant chunks of every question (ground truth)
  3. build the BM25 index and the dense index
  4. for every question: search with bm25, dense and hybrid (RRF)
  5. compute Recall@k, MRR, nDCG@k
Outputs:
  results/per_question.csv  one row per (setting, retriever, question)
  results/summary.csv       averages per (setting, retriever), overall and per language

Usage:
  python -m src.evaluate                 # everything
  python -m src.evaluate --bm25-only     # quick run without embeddings
"""
import csv
import json
import os
import sys

from src import config
from src.parsing import parse_all_papers
from src.chunking import chunk_all_pages
from src.relevance import find_relevant_chunks
from src.bm25 import BM25Index
from src.fusion import reciprocal_rank_fusion
from src.metrics import recall_at_k, reciprocal_rank, ndcg_at_k, average, recall_at_word_budget


def load_questions():
    questions = []
    with open(config.EVALSET_PATH, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def score_one_ranking(ranked, relevant_ids, words_per_chunk):
    ranked_ids = []
    for chunk_id, _score in ranked:
        ranked_ids.append(chunk_id)
    row = {"MRR": reciprocal_rank(ranked_ids, relevant_ids)}
    for k in config.K_VALUES:
        row[f"Recall@{k}"] = recall_at_k(ranked_ids, relevant_ids, k)
        row[f"nDCG@{k}"] = ndcg_at_k(ranked_ids, relevant_ids, k)
    for budget in config.WORD_BUDGETS:
        row[f"Recall@{budget}w"] = recall_at_word_budget(ranked_ids, relevant_ids, words_per_chunk, budget)
    return row


def main():
    bm25_only = "--bm25-only" in sys.argv
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    questions = load_questions()
    print("Questions:", len(questions))

    if bm25_only:
        models = ["none"]
    else:
        models = config.EMBEDDING_MODELS

    per_question_rows = []

    for parser_name in config.PARSERS:
        pages = parse_all_papers(parser_name)

        for chunk_method, chunk_size, overlap in config.CHUNK_CONFIGS:
            chunks = chunk_all_pages(pages, chunk_size, overlap, chunk_method)
            words_per_chunk = {}
            for chunk in chunks:
                words_per_chunk[chunk["chunk_id"]] = chunk["num_words"]

            # ground truth for this chunking
            relevant_by_question = {}
            total_fallbacks = 0
            empty = 0
            for question in questions:
                relevant_ids, fallbacks = find_relevant_chunks(question, chunks)
                relevant_by_question[question["id"]] = relevant_ids
                total_fallbacks = total_fallbacks + fallbacks
                if len(relevant_ids) == 0:
                    empty = empty + 1
            print(f"\n[{parser_name} | {chunk_method} size={chunk_size} overlap={overlap}] "
                  f"chunks={len(chunks)} fallbacks={total_fallbacks} questions_without_relevant={empty}")

            bm25_index = BM25Index(chunks)

            for model_name in models:
                dense_index = None
                if not bm25_only:
                    from src.dense import DenseIndex, embed_texts
                    dense_index = DenseIndex(chunks, model_name)
                    question_texts = []
                    for question in questions:
                        question_texts.append(question["question"])
                    question_vectors = embed_texts(model_name, question_texts, "query")

                question_number = 0
                for question in questions:
                    relevant_ids = relevant_by_question[question["id"]]

                    rankings = {"bm25": bm25_index.search(question["question"])}
                    if dense_index is not None:
                        dense_ranking = dense_index.search_with_vector(question_vectors[question_number])
                        rankings["dense"] = dense_ranking
                        rankings["hybrid"] = reciprocal_rank_fusion([rankings["bm25"], dense_ranking])
                    question_number = question_number + 1

                    for retriever_name in rankings:
                        row = {
                            "parser": parser_name,
                            "chunk_method": chunk_method,
                            "chunk_size": chunk_size,
                            "overlap": overlap,
                            "embedding_model": model_name,
                            "retriever": retriever_name,
                            "question_id": question["id"],
                            "lang": question["lang"],
                            "qtype": question["qtype"],
                            "num_relevant": len(relevant_ids),
                        }
                        scores = score_one_ranking(rankings[retriever_name], relevant_ids, words_per_chunk)
                        for metric_name in scores:
                            row[metric_name] = scores[metric_name]
                        per_question_rows.append(row)

    # ---------- save per-question rows ----------
    per_question_path = os.path.join(config.RESULTS_DIR, "per_question.csv")
    with open(per_question_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(per_question_rows[0].keys()))
        writer.writeheader()
        for row in per_question_rows:
            writer.writerow(row)

    # ---------- average per setting, overall and per language ----------
    metric_names = ["MRR"]
    for k in config.K_VALUES:
        metric_names.append(f"Recall@{k}")
        metric_names.append(f"nDCG@{k}")
    for budget in config.WORD_BUDGETS:
        metric_names.append(f"Recall@{budget}w")

    groups = {}
    for row in per_question_rows:
        setting = (row["parser"], row["chunk_method"], row["chunk_size"], row["overlap"], row["embedding_model"], row["retriever"])
        for subset in ["all", row["lang"]]:
            key = setting + (subset,)
            if key not in groups:
                groups[key] = []
            groups[key].append(row)

    summary_rows = []
    for key in groups:
        rows = groups[key]
        summary = {
            "parser": key[0], "chunk_method": key[1], "chunk_size": key[2], "overlap": key[3],
            "embedding_model": key[4], "retriever": key[5], "subset": key[6],
            "n_questions": len(rows),
        }
        for metric_name in metric_names:
            values = []
            for row in rows:
                values.append(row[metric_name])
            summary[metric_name] = round(average(values), 4)
        summary_rows.append(summary)

    summary_path = os.path.join(config.RESULTS_DIR, "summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    # ---------- print the best settings ----------
    overall = []
    for row in summary_rows:
        if row["subset"] == "all":
            overall.append(row)
    overall.sort(key=lambda r: r["nDCG@5"], reverse=True)
    print("\nTop settings by nDCG@5 (all questions):")
    for row in overall[:12]:
        print(f"  {row['parser']:13} {row['chunk_method']:8} size={row['chunk_size']:4} ov={row['overlap']:.2f} "
              f"{row['retriever']:7} R@5={row['Recall@5']:.3f} MRR={row['MRR']:.3f} nDCG@5={row['nDCG@5']:.3f} "
              f"R@512w={row['Recall@512w']:.3f} R@1024w={row['Recall@1024w']:.3f}")
    print("\nSaved:", per_question_path, "and", summary_path)


if __name__ == "__main__":
    main()
