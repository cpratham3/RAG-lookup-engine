import streamlit as st
import os
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader

# --- CONFIGURATION ---
# Using a model that outputs exactly 1536 dimensions
# --- CONFIGURATION ---
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5" 
LLM_MODEL = "llama3"
DB_DIR = "./chroma_db"
DATA_FILE = "./data/knowledge_base.txt"

st.set_page_config(page_title="Internal AI Knowledge Base", layout="centered")
st.title("🧠 Company Knowledge Base AI")
st.write("Ask anything about our internal processes. 100% offline & private.")

@st.cache_resource
def initialize_system():
    # 1. Initialize 1536-dimension Local Embeddings
# 1. Initialize Local Embeddings (GPU Accelerated)
    # 1. Initialize Local Embeddings (Using Ollama to bypass network blocks)
    embeddings = OllamaEmbeddings(
        model="mxbai-embed-large"
    )
    
    # 2. Initialize or Load Vector Database
    if not os.path.exists(DB_DIR):
        with st.spinner("Indexing company data for the first time..."):
            loader = TextLoader(DATA_FILE, encoding="utf-8")
            docs = loader.load()
            
            # Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
            splits = text_splitter.split_documents(docs)
            
            # Create and persist the database
            vectorstore = Chroma.from_documents(
                documents=splits, 
                embedding=embeddings, 
                persist_directory=DB_DIR
            )
    else:
        # Load existing database
        vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
        
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # 3. Initialize Local LLM (Ollama)
    llm = ChatOllama(model=LLM_MODEL, temperature=0.3)
    
    # 4. Create RAG Chain
    system_prompt = (
        "You are a helpful internal company assistant. Use the following context from "
        "our private knowledge base to answer the user's question.\n"
        "If the answer is not in the context, say 'I don't have information on that in our private wiki.'\n\n"
        "Context: {context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

# Initialize the system
try:
    chain = initialize_system()
except Exception as e:
    st.error(f"Make sure Ollama is running! Error: {e}")
    st.stop()

# --- CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("E.g., How should I handle a bug caused by a coworker?")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching internal wiki..."):
            response = chain.invoke({"input": user_input})
            answer = response["answer"]
            st.markdown(answer)
            
    st.session_state.messages.append({"role": "assistant", "content": answer})