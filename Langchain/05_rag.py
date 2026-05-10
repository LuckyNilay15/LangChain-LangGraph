import os
from dotenv import load_dotenv

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpointEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

# =======================================================
# STAGE 1: LOAD
# =======================================================
print("1. Loading Website...")
# Let's load Paul Graham's famous essay about what to work on
loader = WebBaseLoader("http://www.paulgraham.com/worked.html")
raw_docs = loader.load()


# =======================================================
# STAGE 2: SPLIT
# =======================================================
print("2. Chunking Document...")

# We use a smart splitter that tries to slice at paragraphs or sentences, not mid-word.

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=200
)

chunks = text_splitter.split_documents(raw_docs)
print(f"   Split into {len(chunks)} chunks!")

# =======================================================
# STAGE 3 & 4: EMBED & STORE
# =======================================================
print("3. Embedding & Storing in ChromaDB...")

# We bypass local Mac PyTorch bugs by using HuggingFace's free Server API for embeddings!
embedding_model = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)
# This one line creates a local Vector Search Engine in your computer's RAM!
vectorstore = InMemoryVectorStore.from_documents(documents=chunks, embedding=embedding_model)

# We turn the database into a "Retriever" (a tool that takes a string, and returns top 3 chunks)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# =======================================================
# STAGE 5: RETRIEVE & GENERATE (The LCEL Magic)
# =======================================================
print("4. Setting up the LLM Brain...")
# Setup our LLM

llm = HuggingFaceEndpoint(repo_id="HuggingFaceH4/zephyr-7b-beta", huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN"))
model = ChatHuggingFace(llm=llm)

# The RAG Prompt Blueprint
template = """Answer the question based ONLY on the following context:
{context}
Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

# A helper function to turn the list of retrieved Document objects into one big string

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

print("\n--- BUILDING THE CHAIN ---")
# This is the ultimate LCEL pipe!

rag_chain = (
    # STEP A: Create the routing dictionary
    {
        # Take the user's question, pass it to the Database retriever, and format the results!
        "context": retriever | format_docs, 
        
        # Take the user's question, and just pass it blindly to the {question} variable in the prompt
        "question": RunnablePassthrough() 
    }
    # STEP B: The formatted Context and the Question go into the Prompt Template
    | prompt
    # STEP C: Prompt goes to LLM
    | model
    # STEP D: Raw string extraction
    | StrOutputParser()
)

if __name__ == "__main__":
    question = "What is the very first thing Paul Graham worked on before college?"
    
    print(f"\nUSER: {question}")
    print("AI IS THINKING (retrieving and generating)...")
    
    response = rag_chain.invoke(question)
    print(f"\nAI ANSWER:\n{response}")










