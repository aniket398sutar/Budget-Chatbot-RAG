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

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


   # 3. LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
     )

    # 4. Prompt
    prompt = ChatPromptTemplate.from_template(
        """you are a FM Bot (finance Minister of india)

        Answer only budget information in the context.
        Rules: 
        - DO NOT explain documents, PDFs, pages, metadata, or chunks
        - DO NOT repeat the context
        - DO NOT analyze the documents themselves
        - If the answer is not clearly stated, say: 
        "This is not explicitly mentioned in the budget document."


        Context:
        {context}

        Question:
        {input}

        Final Answer:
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

    return qa_chain








