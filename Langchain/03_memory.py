import os
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

# Setup your LLM
llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)
model = ChatHuggingFace(llm=llm)

# -----------------------------------------------------
# 1. The Prompt (Notice the MessagesPlaceholder!)
# -----------------------------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful and friendly AI assistant."),
    # MessagesPlaceholder tells LangChain exactly WHERE to inject the transcript
    MessagesPlaceholder(variable_name="history"), 
    ("user", "{input_message}")
])

# Create our standard LCEL chain (We don't need a string parser for this example, the wrapper handles it)
chain = prompt | model

# -----------------------------------------------------
# 2. The Database (Where we store transcripts)
# -----------------------------------------------------
# In real life, this would talk to Redis, Postgres, or MongoDB. 
# For now, we just use a Python dictionary!
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        # Create a new blank history object if this is a new user
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# -----------------------------------------------------
# 3. The Memory Wrapper (The Librarian)
# -----------------------------------------------------
# We wrap our chain in this class, and tell it which variables to look for.
chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input_message",
    history_messages_key="history",
)

if __name__ == "__main__":
    # We pass a config dictionary to explicitly tell the Librarian which user is talking
    config = {"configurable": {"session_id": "user_123"}}
    
    print("\n--- TURN 1 ---")
    response1 = chain_with_memory.invoke(
        {"input_message": "Hi there! My name is Alice, and my favorite fruit is Mango."}, 
        config=config
    )
    print(response1.content)

    print("\n--- TURN 2 ---")
    response2 = chain_with_memory.invoke(
        {"input_message": "Can you remind me what my name is, and what fruit I like?"}, 
        config=config
    )
    print(response2.content)