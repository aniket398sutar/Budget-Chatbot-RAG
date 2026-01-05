import streamlit as st
from rag import get_qa_chain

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
        url("https://upload.wikimedia.org/wikipedia/commons/1/1e/Parliament_of_India.jpg");
        background-size: cover;
        background-attachment: fixed;
    }

    .chat-title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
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
st.markdown('<div class="chat-title">Budget That You Have To Know</div>', unsafe_allow_html=True)
st.markdown('<div class="chat-subtitle">Ask questions about the Indian Budget</div>', unsafe_allow_html=True)

# ---------------- LOAD RAG CHAIN ----------------
@st.cache_resource(show_spinner=False)
def load_chain():
    return get_qa_chain()

qa_chain = load_chain()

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
            response = qa_chain.invoke(user_query)
            answer = response.content

            st.markdown(answer)

    # Save assistant message
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
