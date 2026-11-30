"""
Answer generation with a ready chat model through an OpenAI-compatible API.
The key, URL and model name are read from the .env file (never written in code).
The model must answer ONLY from the given chunks and cite them as [1], [2], ...
"""
import os

from src import config
from src.chunking import page_label


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(config.PROJECT_DIR, ".env"))
    except ImportError:
        pass


def build_prompt(question, chunks, language):
    context_lines = []
    number = 1
    for chunk in chunks:
        context_lines.append(f"[{number}] ({chunk['paper']}, {page_label(chunk)}) {chunk['text']}")
        number = number + 1
    context = "\n\n".join(context_lines)

    if language == "ar":
        answer_language = "Answer in Egyptian-friendly simple Arabic, keep technical terms in English."
    else:
        answer_language = "Answer in English."

    return (
        "You answer questions about research papers using ONLY the sources below.\n"
        "If the sources do not contain the answer, say you could not find it.\n"
        "Cite the sources you used like [1] or [2].\n"
        f"{answer_language}\n\n"
        f"Sources:\n{context}\n\n"
        f"Question: {question}"
    )


def generate_answer(question, chunks, language):
    load_env()
    from openai import OpenAI

    api_key = os.environ.get(config.LLM_API_KEY_ENV)
    base_url = os.environ.get(config.LLM_BASE_URL_ENV)
    model = os.environ.get(config.CHAT_MODEL_ENV)
    if not api_key or not model:
        return "LLM_API_KEY / CHAT_MODEL are missing in .env, so no answer was generated."

    client = OpenAI(api_key=api_key, base_url=base_url or None)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": build_prompt(question, chunks, language)}],
        temperature=0,
    )
    return response.choices[0].message.content
