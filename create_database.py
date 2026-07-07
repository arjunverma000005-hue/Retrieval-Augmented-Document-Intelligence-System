# load pdf
#split chunks
# create emmbeddings
#store in vectorstore(chroma)
from doctest import DocFileSuite

from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import  RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()
loader=PyPDFLoader(r'D:\pyton\python.py\GenAI\rag_vectorstore_lightweight_test.pdf')
docs=loader.load()
splitter= RecursiveCharacterTextSplitter (chunk_size=30,chunk_overlap=10)

chunks=splitter.split_documents(docs)

embeddings=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

vectorstore=Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory='chroma_db'
)

