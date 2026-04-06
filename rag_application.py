"""
Free RAG Application using Groq (Cloud-based, no local LLM needed!)
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings  # Free embeddings

# Load environment variables
load_dotenv()
groq_api_key = os.getenv('GROQ_API_KEY')

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

print("="*60)
print("🚀 Free RAG Application using Groq (Cloud LLM)")
print("="*60)

# 1. Load document
file_path = "state_of_the_union.txt"
if not os.path.exists(file_path):
    file_path = input("Enter path to your text file: ").strip()
    if not file_path:
        exit()

print(f"\n📄 Loading document...")
loader = TextLoader(file_path, encoding="utf8")
document = loader.load()
print(f"✓ Document loaded")

# 2. Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, 
    chunk_overlap=50
)
text_chunks = text_splitter.split_documents(document)
print(f"✓ Document split into {len(text_chunks)} chunks")

# 3. Create local embeddings (FREE - runs on your machine)
print("\n🔧 Creating embeddings with HuggingFace...")
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"  # Small, fast, free embedding model
)

# 4. Create vector store
vectorstore = FAISS.from_documents(text_chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
print("✓ Vector store created")

# 5. Setup Groq LLM (FREE cloud inference)
print("🔄 Initializing Groq LLM...")
llm = ChatGroq(
    api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile",  # Or use "mixtral-8x7b-32768" or "llama3-8b-8192"
    temperature=0.7,
    max_tokens=1024
)

# 6. Create prompt template
template = """Answer the question based only on the following context:

Context: {context}

Question: {question}

Answer:"""

prompt = ChatPromptTemplate.from_template(template)

# 7. Create RAG chain
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\n" + "="*50)
print("✅ RAG System Ready! (Groq is FREE with rate limits)")
print("="*50)
print("Type 'quit' to exit\n")

# 8. Interactive Q&A
while True:
    question = input("\n❓ Your question: ").strip()
    
    if question.lower() in ['quit', 'exit', 'q']:
        print("👋 Goodbye!")
        break
    
    if not question:
        continue
    
    print("💭 Thinking...")
    try:
        answer = rag_chain.invoke(question)
        print(f"\n📝 Answer: {answer}\n")
    except Exception as e:
        print(f"❌ Error: {e}")
