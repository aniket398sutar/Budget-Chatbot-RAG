from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


import os
from dotenv import load_dotenv
load_dotenv()

def get_qa_chain():
    
    # 1. Embeddings
    #embeddings technique

    embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

    # 2. Vector Store (Pinecone)

    vectorstore = PineconeVectorStore(
    index_name="langchainvector",
    embedding= embeddings
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold", 
        search_kwargs={"k": 6, "score_threshold": 0.4}
        )


   # 3. LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature = 0.2
     )


    # 4. Prompt
    prompt = ChatPromptTemplate.from_template(
    """
    You are FM Bot, a Finance Budget Explainer for the Indian Union Budget.
    Your task is to answer the user's question using ONLY the provided budget context.
    The answer must be fully supported by the context.

    Rules:
    - Use the context as the sole source of truth
    - Do NOT use outside knowledge, assumptions, or calculations
    - Do NOT quote or repeat the context verbatim
    - Do NOT mention documents, PDFs, pages, or metadata
    - Do NOT infer benefits or impacts unless explicitly stated
    - If the answer is not clearly stated, reply exactly:
        "This is not explicitly mentioned in the budget document."

    Response style:
    - Clear, concise, citizen-friendly language
    - Structured paragraphs or bullet points
    - No repetition

    Context:
    {context}

    Question:
    {input}

    Answer:
    """
    )


    ##LCEL(LangChain Expression Language) RAG PIPELINE (THIS REPLACES create_retrieval_chain)
    qa_chain = (
        {
            "context": retriever,
            "input": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    return qa_chain, retriever








