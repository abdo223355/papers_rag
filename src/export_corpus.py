"""
Save the exact text the RAG works on, so a human can open and read it.

Output (in data/corpus/):
  <paper>.md            cleaned text of each paper, page by page (what the parser produced)
  chunks_<paper>.md     the chunks of each paper, numbered, with their pages and word counts
  chunks.jsonl          all chunks in one file (one JSON per line), the real input of the indexes

Usage:  python -m src.export_corpus
"""
import json
import os

from src import config
from src.parsing import parse_paper
from src.chunking import chunk_all_pages, page_label
from src.pipeline import BEST_PARSER, BEST_CHUNK_METHOD, BEST_CHUNK_SIZE, BEST_OVERLAP

PAPER_TITLES = {
    "attention": "Attention Is All You Need (Vaswani et al., 2017)",
    "word2vec": "Efficient Estimation of Word Representations in Vector Space (Mikolov et al., 2013)",
    "seq2seq": "Sequence to Sequence Learning with Neural Networks (Sutskever et al., 2014)",
    "distilling": "Distilling the Knowledge in a Neural Network (Hinton et al., 2015)",
    "adam": "Adam: A Method for Stochastic Optimization (Kingma & Ba, 2015)",
    "deepnets": "Emerging trends: Deep nets for poets (Church et al., 2021)",
}


def main():
    out_dir = os.path.join(config.DATA_DIR, "corpus")
    os.makedirs(out_dir, exist_ok=True)

    all_chunks = []
    summary_lines = []

    for paper_name in config.PAPER_NAMES:
        pages = parse_paper(paper_name, BEST_PARSER)
        title = PAPER_TITLES[paper_name]

        # 1) the cleaned text, page by page
        lines = [f"# {title}", "", f"_Parser: {BEST_PARSER}. References, arXiv stamps, page numbers and repeated headers removed._", ""]
        total_words = 0
        for page in pages:
            lines.append(f"## Page {page['page']}")
            lines.append("")
            lines.append(page["text"])
            lines.append("")
            total_words = total_words + len(page["text"].split(" "))
        with open(os.path.join(out_dir, paper_name + ".md"), "w", encoding="utf-8") as file:
            file.write("\n".join(lines))

        # 2) the chunks of this paper
        chunks = chunk_all_pages(pages, BEST_CHUNK_SIZE, BEST_OVERLAP, BEST_CHUNK_METHOD)
        lines = [f"# Chunks: {title}", "",
                 f"_Method: {BEST_CHUNK_METHOD}, size {BEST_CHUNK_SIZE} words, overlap {int(BEST_OVERLAP * 100)}%. {len(chunks)} chunks._", ""]
        for chunk in chunks:
            lines.append(f"### {chunk['chunk_id']}  ({page_label(chunk)}, {chunk['num_words']} words)")
            lines.append("")
            lines.append(chunk["text"])
            lines.append("")
            all_chunks.append(chunk)
        with open(os.path.join(out_dir, "chunks_" + paper_name + ".md"), "w", encoding="utf-8") as file:
            file.write("\n".join(lines))

        summary_lines.append(f"| {paper_name} | {len(pages)} | {total_words} | {len(chunks)} |")

    # 3) all chunks in one machine-readable file
    with open(os.path.join(out_dir, "chunks.jsonl"), "w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    # 4) a small index file
    index = ["# Corpus used by the RAG", "",
             "| Paper | Pages kept | Words | Chunks |", "|---|---|---|---|"] + summary_lines + [
             "", f"Total chunks: {len(all_chunks)}", "",
             "Files: `<paper>.md` = cleaned text, `chunks_<paper>.md` = its chunks, `chunks.jsonl` = all chunks."]
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as file:
        file.write("\n".join(index))

    print("\n".join(index))
    print("\nSaved to", out_dir)


if __name__ == "__main__":
    main()
