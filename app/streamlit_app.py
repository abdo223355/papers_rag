"""
Demo:  streamlit run app/streamlit_app.py

Online (Streamlit Community Cloud): put LLM_API_KEY, LLM_BASE_URL, CHAT_MODEL and
APP_PASSWORD in the app's Settings -> Secrets. Nothing secret is stored in the code.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

st.set_page_config(page_title="Papers RAG", page_icon="📚")


def load_secrets_into_environment():
    """Streamlit Cloud keeps secrets in st.secrets; our code reads os.environ, so copy them."""
    try:
        for key in ["LLM_API_KEY", "LLM_BASE_URL", "CHAT_MODEL", "APP_PASSWORD"]:
            if key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass   # running locally without secrets.toml -> the .env file is used instead


def password_ok():
    """If APP_PASSWORD is set, ask for it, so strangers cannot use the API through the app."""
    expected = os.environ.get("APP_PASSWORD", "")
    if expected == "":
        return True
    if st.session_state.get("password_ok"):
        return True
    typed = st.text_input("Password", type="password")
    if typed == "":
        return False
    if typed == expected:
        st.session_state["password_ok"] = True
        st.rerun()
    st.error("Wrong password")
    return False


load_secrets_into_environment()

st.title("📚 Ask the NLP / Deep Learning papers")
st.caption("Attention · Word2Vec · Seq2Seq · Distilling · Adam · Deep nets for poets")

if not password_ok():
    st.stop()

from src.download_papers import ensure_papers
from src.pipeline import RagSystem
from src.chunking import page_label


@st.cache_resource(show_spinner="Preparing the papers (first start takes about a minute)...")
def get_system():
    ensure_papers()
    return RagSystem()


system = get_system()

with st.expander("How it works"):
    st.markdown(
        "1. **Router** (LangGraph): language + question type → word budget (1024 or 1536 words)\n"
        "2. **Retrieve**: BM25 (keywords) + dense embeddings (cosine), merged with **RRF**\n"
        "3. **Generate**: a chat model answers **only** from the retrieved chunks, with [n] citations\n\n"
        "Settings chosen by experiments on 43 questions: cleaned PyMuPDF text, sentence chunks of 64 words, hybrid retrieval."
    )

examples = [
    "Why do we divide by the square root of d_k in attention?",
    "ليه Adam بيعمل bias correction؟",
    "How do Word2Vec and Seq2Seq differ in handling the softmax?",
]
choice = st.selectbox("Try an example or write your own", [""] + examples)
question = st.text_input("Your question (Arabic or English)", value=choice)

if question:
    with st.spinner("Searching and answering..."):
        result = system.ask(question)
    st.markdown("### Answer")
    st.write(result["answer"])
    st.caption(f"Router: language={result['route']['language']}, type={result['route']['type']}, "
               f"word budget={result['route']['word_budget']}, chunks used={len(result['chunks'])}")
    st.markdown("### Sources")
    number = 1
    for chunk in result["chunks"]:
        with st.expander(f"[{number}] {chunk['paper']} — {page_label(chunk)}"):
            st.write(chunk["text"])
        number = number + 1
