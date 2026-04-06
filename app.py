import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()
groq_api_key = os.getenv('GROQ_API_KEY')

# Page config
st.set_page_config(page_title="RAG with Groq", page_icon="🤖")
st.title("📄 RAG Question Answering with Groq")
st.markdown("Ask questions about the State of the Union address (or your own document).")

# Initialize session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chain" not in st.session_state:
    st.session_state.chain = None

# Sidebar for document upload
with st.sidebar:
    st.header("Document")
    uploaded_file = st.file_uploader("Upload a text file", type=["txt"])
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with open("temp_doc.txt", "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success("File uploaded!")
        
        # Process document
        with st.spinner("Processing document..."):
            loader = TextLoader("temp_doc.txt", encoding="utf8")
            documents = loader.load()
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            chunks = text_splitter.split_documents(documents)
            
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
            
            # Create retriever and chain
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
            
            template = """Answer the question based only on the following context:
            
            Context: {context}
            
            Question: {question}
            
            Answer:"""
            prompt = ChatPromptTemplate.from_template(template)
            
            llm = ChatGroq(
                api_key=groq_api_key,
                model_name="llama-3.3-70b-versatile",  # Updated model
                temperature=0.7,
                max_tokens=1024
            )
            
            st.session_state.chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            
            st.success("Document ready!")
    
    # Option to use default file
    if st.button("Use default state_of_the_union.txt"):
        with st.spinner("Processing default document..."):
            loader = TextLoader("state_of_the_union.txt", encoding="utf8")
            documents = loader.load()
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            chunks = text_splitter.split_documents(documents)
            
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
            
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
            
            template = """Answer the question based only on the following context:
            
            Context: {context}
            
            Question: {question}
            
            Answer:"""
            prompt = ChatPromptTemplate.from_template(template)
            
            llm = ChatGroq(
                api_key=groq_api_key,
                model_name="llama-3.3-70b-versatile",
                temperature=0.7,
                max_tokens=1024
            )
            
            st.session_state.chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            st.success("Default document ready!")

# Main chat area
if st.session_state.chain:
    st.subheader("Ask a question")
    question = st.text_input("Your question:")
    
    if question:
        with st.spinner("Thinking..."):
            try:
                answer = st.session_state.chain.invoke(question)
                st.markdown(f"**Answer:** {answer}")
            except Exception as e:
                st.error(f"Error: {e}")
else:
    st.info("Please upload a document or use the default file from the sidebar.")