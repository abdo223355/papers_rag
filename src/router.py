"""
A small router: look at the question and decide how to handle it.
  - language: Arabic or English (count Arabic letters)
  - type: does it compare papers? (then we fetch more chunks)
Built as a tiny LangGraph graph if langgraph is installed, otherwise plain functions.
"""
import re

PAPER_WORDS = ["attention", "transformer", "word2vec", "skip-gram", "cbow", "seq2seq", "lstm",
               "distill", "adam", "poets", "hub"]


def detect_language(question):
    arabic_letters = len(re.findall(r"[؀-ۿ]", question))
    latin_letters = len(re.findall(r"[A-Za-z]", question))
    if arabic_letters > latin_letters:
        return "ar"
    return "en"


def detect_question_type(question):
    text = question.lower()
    compare_signals = ["compare", "differ", "difference", "both", "which papers", "two papers",
                       "قارن", "الفرق", "بحثين", "الاتنين", "أنهي بحثين"]
    for signal in compare_signals:
        if signal in text:
            return "compare"
    mentioned = 0
    for word in PAPER_WORDS:
        if word in text:
            mentioned = mentioned + 1
    if mentioned >= 2:
        return "compare"
    return "single"


def route(question):
    """
    Returns a dict: language, type and how many WORDS of chunks to send to the LLM.
    We use a word budget (not a fixed number of chunks) because the experiments
    showed that a word budget is the fair way to compare chunk sizes.
    A comparison question needs evidence from 2+ papers, so it gets a bigger budget.
    """
    question_type = detect_question_type(question)
    if question_type == "compare":
        word_budget = 1536
    else:
        word_budget = 1024
    return {"language": detect_language(question), "type": question_type, "word_budget": word_budget}


def build_graph(retrieve_function, generate_function):
    """
    LangGraph version (optional): router -> retrieve -> generate.
    retrieve_function(question, word_budget) -> chunks ; generate_function(question, chunks, language) -> answer
    """
    from typing import TypedDict
    from langgraph.graph import StateGraph, END

    class State(TypedDict, total=False):
        question: str
        language: str
        type: str
        word_budget: int
        chunks: list
        answer: str

    def router_node(state):
        return route(state["question"])

    def retrieve_node(state):
        return {"chunks": retrieve_function(state["question"], state["word_budget"])}

    def generate_node(state):
        return {"answer": generate_function(state["question"], state["chunks"], state["language"])}

    graph = StateGraph(State)
    graph.add_node("router", router_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.set_entry_point("router")
    graph.add_edge("router", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
