from langchain_community.document_loaders import DirectoryLoader,TextLoader
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from google import genai

def rag(question,sysprpt):
    DATA_DIR="data"
    documents=[]
    documents+=DirectoryLoader(DATA_DIR,glob="**/*.txt",loader_cls=TextLoader,loader_kwargs={"encoding":"utf-8"})

    text_spliter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=100)
    chunks=text_spliter.split_documents(documents)

    CHROMA_DB="chroma_db"
    embedding_model="sentence-transformers/all-MiniLM-L6-v2"
    embedding=HuggingFaceEmbeddings(model_name=embedding_model)

    if Path(CHROMA_DB).exists:
        vector_db=Chroma(persist_directory=CHROMA_DB,embedding_function=embedding)
    else:
        vector_db=Chroma.from_documents(documents=chunks,persist_directory=CHROMA_DB,embedding=embedding)

    retriver=vector_db.as_retriever(search_kwargs={"k":3})

    load_dotenv()
    api_key=os.getenv("GEMINI_API_KEY")
    retrived_doc=retriver.invoke(question)
    context="\n\n".join(doc.page_content for doc in retrived_doc)
    return context