"""
The full RAG system for one question (used by the demo).

LangGraph agent:  router node -> retrieve node -> generate node
  router   : language (ar/en), type (single/compare), word budget
  retrieve : BM25 + dense (cosine), fused with RRF, then chunks until the word budget is full
  generate : ready chat model via API, answers only from the chunks, cites [1], [2] ...

The settings below are the winners of the experiments (results/summary.csv):
  parser pymupdf_clean, sentence chunks of 64 words, hybrid retrieval,
  best Recall@1024w = 0.72 on our 43 questions.
"""
from src import config
from src.parsing import parse_all_papers
from src.chunking import chunk_all_pages
from src.bm25 import BM25Index
from src.dense import DenseIndex
from src.fusion import reciprocal_rank_fusion
from src.router import route, build_graph
from src.generate import generate_answer

BEST_PARSER = "pymupdf_clean"
BEST_CHUNK_METHOD = "sentence"
BEST_CHUNK_SIZE = 64
BEST_OVERLAP = 0.10
BEST_EMBEDDING_MODEL = config.EMBEDDING_MODELS[0]
CANDIDATES_PER_RETRIEVER = 50      # enough chunks to fill the biggest word budget


class RagSystem:
    def __init__(self):
        pages = parse_all_papers(BEST_PARSER)
        self.chunks = chunk_all_pages(pages, BEST_CHUNK_SIZE, BEST_OVERLAP, BEST_CHUNK_METHOD)
        self.chunk_by_id = {}
        for chunk in self.chunks:
            self.chunk_by_id[chunk["chunk_id"]] = chunk
        self.bm25 = BM25Index(self.chunks)
        self.dense = DenseIndex(self.chunks, BEST_EMBEDDING_MODEL)

        try:
            self.graph = build_graph(self.retrieve, generate_answer)
        except ImportError:
            self.graph = None            # langgraph not installed -> plain functions

    def retrieve(self, question, word_budget):
        bm25_ranking = self.bm25.search(question, top_n=CANDIDATES_PER_RETRIEVER)
        dense_ranking = self.dense.search(question, top_n=CANDIDATES_PER_RETRIEVER)
        fused = reciprocal_rank_fusion([bm25_ranking, dense_ranking], top_n=CANDIDATES_PER_RETRIEVER)

        # take chunks from the top while the total number of words stays within the budget
        chosen = []
        used_words = 0
        for chunk_id, _score in fused:
            chunk = self.chunk_by_id[chunk_id]
            if used_words + chunk["num_words"] > word_budget:
                break
            chosen.append(chunk)
            used_words = used_words + chunk["num_words"]
        return chosen

    def ask(self, question):
        if self.graph is not None:
            state = self.graph.invoke({"question": question})
            decision = {"language": state["language"], "type": state["type"], "word_budget": state["word_budget"]}
            return {"answer": state["answer"], "chunks": state["chunks"], "route": decision}

        decision = route(question)
        chunks = self.retrieve(question, decision["word_budget"])
        answer = generate_answer(question, chunks, decision["language"])
        return {"answer": answer, "chunks": chunks, "route": decision}


if __name__ == "__main__":
    system = RagSystem()
    result = system.ask("Why do we divide by the square root of d_k in attention?")
    print(result["route"])
    print(result["answer"])
    for chunk in result["chunks"][:3]:
        print("-", chunk["paper"], chunk["page"], chunk["text"][:100])
