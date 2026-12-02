"""Chat UI for the insurance chatbot.

Run it with:  uv run streamlit run src/my_chatbot_project/app.py
"""

from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def answer(question: str) -> str:
    """The bot's brain. For now it only echoes; later it will do retrieval + Claude (RAG)."""
    return f"(Bot not built yet) You asked: {question}"


st.set_page_config(page_title="My Insurance Chatbot", page_icon="🛡️")
st.title("🛡️ Ask me :)")

with st.sidebar:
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

    reply = answer(question)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
