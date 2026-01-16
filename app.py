import streamlit as st
from rag import get_qa_chain
from concurrent.futures import ThreadPoolExecutor
from langchain_groq import ChatGroq
import re


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Budget That You Have To Know",
    page_icon="🇮🇳",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(
            rgba(255,255,255,0.92),
            rgba(255,255,255,0.92)
        ),
        url("https://english.cdn.zeenews.com/sites/default/files/styles/zm_700x400/public/2024/11/15/1582053-untitled-design-2024-11-15t135126.076.jpg");
        background-size: cover;
        background-attachment: fixed;
    }

    .chat-title {
        text-align: center;
        font-size: 50px;
        font-weight: 800;
        color: #1a237e;
        letter-spacing: -0.5px;
        margin-bottom: 10px;
    }

    .chat-subtitle {
        text-align: center;
        font-size: 18px;
        color: #555;
        margin-bottom: 30px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------- TITLE ----------------
st.markdown(
    """
    <div class="header-box">
        <div class="chat-title">Indian Budget Assistant 🇮🇳</div>
        <div class="chat-subtitle">
            Ask clear, accurate questions about <b>taxes, policies, schemes</b> and<br>
            government spending in the Indian Budget
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------- LOAD RAG CHAIN ----------------
@st.cache_resource(show_spinner=False)
def load_chain():
    return get_qa_chain()

qa_chain, retriever = load_chain()

# ---------- Background executor (runs silently) ----------------

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    filename="evaluation.log"  # file-based logging
)

executor = ThreadPoolExecutor(max_workers=1)

# Small evaluator LLM (separate from RAG LLM)
evaluator_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# ---------------- Prompt for validator ----------------

def validate_answer(context, answer, evaluator_llm):
    prompt = f"""
    You are a strict evaluator.
    
    CONTEXT:
    {context}
    
    ANSWER:
    {answer}
    
    TASK:
    Check whether every factual claim in the answer
    is supported by the context.
    
    Reply with EXACTLY ONE word:
    SUPPORTED
    PARTIALLY_SUPPORTED
    UNSUPPORTED
    """
    return evaluator_llm.invoke(prompt).content.strip()


# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I’m **FM** 🇮🇳. Ask me anything about the Indian Budget."
        }
    ]

# ---------------- DISPLAY CHAT HISTORY ----------------
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="🧑" if message["role"] == "user" else "🏛️"):
        st.markdown(message["content"])

# ---------------- CHAT INPUT ----------------
user_query = st.chat_input("Ask a question about the budget...")

if user_query:
    # Show user message
    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_query)

    # Generate response
    with st.chat_message("assistant", avatar="🏛️"):
        with st.spinner("FM is analysing the budget..."):
            # Retrieve context explicitly
            docs = retriever.invoke(user_query)
            context = "\n\n".join(doc.page_content for doc in docs)

            # Generate answer (ONLY ONCE)
            response = qa_chain.invoke(user_query)
            answer = response.content
            answer = re.sub(r"`+", "", answer)
            
            st.markdown(answer)

            # Run silent validation in background
            def run_validation():
                verdict = validate_answer(context, answer, evaluator_llm)
                logging.info(f"Grounding verdict: {verdict}")

            executor.submit(run_validation)

    # Save assistant message
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
