import streamlit as st
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from rag.query import get_answer
from pathlib import Path

st.set_page_config(page_title="Genpact RAG Chatbot", layout="wide")

# Constants
BASE_DIR = Path(__file__).resolve().parents[1]
STORAGE_DIR = BASE_DIR / "storage" / "chroma"

# Sidebar
with st.sidebar:
    st.header("Controls")
    
    # Industry filter
    industry = st.selectbox(
        "Filter by industry:",
        ["All", "Insurance", "Finance", "Supply Chain"]
    )
    
    # Mapping for industry filter
    industry_mapping = {
        "Insurance": "insurance",
        "Finance": "finance",
        "Supply Chain": "supply_chain"
    }
    
    # Clear chat button
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
    
    # Status
    if STORAGE_DIR.exists() and any(STORAGE_DIR.iterdir()):
        st.write("Index: ready")
    else:
        st.write("Index: not built")

# Main area
st.title("Genpact RAG Chatbot")
st.write("Ask questions based on the uploaded documents. Answers are grounded in the provided context.")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("Sources"):
                for i, source in enumerate(message["sources"], 1):
                    st.write(f"**{i}. {source['filename']}** - Page: {source['page']}, Chunk ID: {source['chunk_id']}")
                    st.write(f"Snippet: {source['snippet']}")
                    st.write("---")

# Chat input
if prompt := st.chat_input("Enter your question"):
    # Append user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Get industry filter
    industry_filter = industry_mapping.get(industry, None) if industry != "All" else None
    
    # Get chat history (last 6 messages)
    chat_history = st.session_state.messages[-7:-1] if len(st.session_state.messages) > 1 else []
    
    # Get answer
    with st.spinner("Generating answer..."):
        answer, sources = get_answer(prompt, industry_filter, chat_history)
    
    # Append assistant message
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
    
    # Rerun to display
    st.rerun()