"""
Chat demo:  streamlit run app/streamlit_app.py

You type to the agent in a chat box; every answer shows its route and its sources.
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

if not password_ok():
    st.title("📚 Papers RAG")
    st.stop()

from src.download_papers import ensure_papers
from src.pipeline import RagSystem
from src.chunking import page_label


@st.cache_resource(show_spinner="Preparing the papers (first start takes about a minute)...")
def get_system():
    ensure_papers()
    return RagSystem()


system = get_system()

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("📚 Papers RAG")
    st.caption("Attention · Word2Vec · Seq2Seq · Distilling · Adam · Deep nets for poets")
    st.markdown(
        "**How the agent works (LangGraph)**\n"
        "1. **Router**: language + question type → word budget\n"
        "2. **Retrieve**: BM25 + dense (cosine), merged with **RRF**\n"
        "3. **Generate**: answers **only** from the retrieved chunks, with [n] citations"
    )
    st.markdown("**Try:**")
    examples = [
        "Why do we divide by the square root of d_k in attention?",
        "ليه Adam بيعمل bias correction؟",
        "How do Word2Vec and Seq2Seq differ in handling the softmax?",
    ]
    for example in examples:
        if st.button(example, use_container_width=True):
            st.session_state["pending_question"] = example
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

# ---------------- chat history ----------------
# Each message: {"role": "user" | "assistant", "content": str, "chunks": list, "route": dict}
if "messages" not in st.session_state:
    st.session_state["messages"] = []

st.title("💬 Chat with the papers")
st.caption("Ask in Arabic or English. Every answer shows the passages it came from.")


def show_sources(message):
    route = message.get("route")
    if route:
        st.caption(f"Router: language={route['language']}, type={route['type']}, "
                   f"word budget={route['word_budget']}, chunks used={len(message['chunks'])}")
    if message.get("chunks"):
        with st.expander(f"📄 Sources ({len(message['chunks'])})"):
            number = 1
            for chunk in message["chunks"]:
                st.markdown(f"**[{number}] {chunk['paper']} — {page_label(chunk)}**")
                st.write(chunk["text"])
                number = number + 1


for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message)

# ---------------- new question ----------------
typed = st.chat_input("Write your question to the agent...")

# small "prepared by" line pinned just under the chat box
st.markdown(
    """
    <style>
    .prepared-by {
        position: fixed; bottom: 4px; left: 0; right: 0;
        text-align: center; font-size: 12px; opacity: 0.75;
        z-index: 1000; pointer-events: none;
    }
    </style>
    <div class="prepared-by">Prepared by <b>Abdelrahman Mohamed Ezz</b></div>
    """,
    unsafe_allow_html=True,
)
question = typed or st.session_state.pop("pending_question", None)

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Routing, searching the papers and writing the answer..."):
            result = system.ask(question)
        reply = {"role": "assistant", "content": result["answer"],
                 "chunks": result["chunks"], "route": result["route"]}
        st.markdown(reply["content"])
        show_sources(reply)
    st.session_state["messages"].append(reply)
