import streamlit as st
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(page_title="RAG Book Assistant", page_icon="📚")

st.title("📚 RAG Book Assistant")
st.write("Upload a PDF book and ask questions about it.")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:

    # Save uploaded file
    with open("uploaded_book.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF uploaded successfully!")

    # Load PDF
    loader = PyPDFLoader("uploaded_book.pdf")
    docs = loader.load()

    # Split text
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(docs)

    st.write(f"Document split into {len(chunks)} chunks.")

    # Create embeddings
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create vector database
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="chroma_db"
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={'k':3, 'fetch_k':10, 'lambda_mult':0.5}
    )

    llm = ChatMistralAI(model="mistral-small-latest")

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             "You are a helpful assistant. Use only the provided context to answer the question. If the answer is not found, say you could not find the answer in the document."),
            ("human",
             "Context:\n{context}\n\nQuestion: {question}")
        ]
    )

    st.divider()

    query = st.text_input("Ask a question about the book:")

    if query:

        retrieved_docs = retriever.invoke(query)

        context = "\n".join([doc.page_content for doc in retrieved_docs])

        final_prompt = prompt.invoke({
            "context": context,
            "question": query
        })

        response = llm.invoke(final_prompt)

        st.subheader("Answer")
        st.write(response.content)