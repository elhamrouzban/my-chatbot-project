"""Chat UI for the insurance chatbot.

Run it with:  uv run streamlit run src/my_chatbot_project/app.py
"""

from pathlib import Path

import streamlit as st

from my_chatbot_project.generate import MODELS, format_timing, format_token_usage, generate
from my_chatbot_project.ingest import STORE_PATH
from my_chatbot_project.retrieve import load_store, search

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


@st.cache_resource
def get_store(last_modified: float) -> dict:
    """Load the vector store once, and again only when the file changes (new `uv run ingest`)."""
    return load_store()


def answer(question: str, mode: str, model: str) -> str:
    store = get_store(STORE_PATH.stat().st_mtime)

    if mode == "answer":  # RAG: retrieve + LLM
        reply, chunks, timing = generate(question, store, model)
        if chunks:
            sources = "\n".join(
                f"- [{score:.2f}] {c['source']}, page {c['page']}, {', '.join(c['clauses'][:3])}"
                for score, c in chunks
            )
            reply += f"\n\n**Sources (retrieved chunks):**\n{sources}"
        reply += f"\n\n⏱️ {format_timing(timing)}"
        reply += "\n\n" + format_token_usage(question, chunks, timing, model)
        return reply

    # Search only: show the top-3 retrieved chunks (to test the retrieval)
    results = search(question, store, mode)
    if not results:
        return "I don't know: no part of the documents matches this question."
    parts = []
    for score, chunk in results:
        parts.append(f"**[{score:.2f}] {chunk['source']}, page {chunk['page']}**\n\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)


st.set_page_config(page_title="My Insurance Chatbot", page_icon="🛡️")
st.title("🛡️ Ask me :)")

with st.sidebar:
    mode = st.radio(
        "What should the bot do?",
        ["answer", "embedding", "tfidf"],
        format_func={
            "answer": "Search + answer with an LLM (RAG)",
            "embedding": "Search only, by meaning (Embedding)",
            "tfidf": "Search only, by exact words (TF-IDF)",
        }.get,
        help="Search only: shows the raw chunks the search finds, without an LLM. "
        "Useful to test the search method.",
    )
    model = st.radio(
        "LLM that writes the answer",
        ["local", "api"],
        format_func={
            "local": f"Local: {MODELS['local']} (free, slow)",
            "api": f"API: {MODELS['api']} (needs key in .env, costs money)",
        }.get,
        disabled=mode != "answer",
    )
    st.header("Documents (evidence)")
    for pdf in sorted(DATA_DIR.glob("*.pdf")):
        st.write("📄", pdf.name)
    if st.button("Clear chat"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Ask a question about your insurance..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.spinner("Thinking...", show_time=True):  # shows the seconds while waiting
        reply = answer(question, mode, model)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
