import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model=ChatHuggingFace(llm=llm)

# 2. The Prompt (The instructions)
# We use placeholders like {topic} which will be filled in later
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that explains complex topics to a 5 year old."),
    ("user", "Please explain {topic}.")
])

# 3. The Output Parser (The translator)
# LLMs return complex objects (AIMessage). We just want the text.
parser = StrOutputParser()

# The Magic: LCEL (LangChain Expression Language)
# Notice the | operator linking them together!
chain = prompt | model | parser

# Execution
if __name__ == "__main__":
    topic = "Quantum Physics"
    print(f"Asking about: {topic}...\n")
    
    # We call .invoke() and pass in a dictionary with our variables
    respose= chain.invoke({"topic": topic})
    print(respose)
    # response = chain.stream({"topic": topic})
    # for chunk in response:
    #     print(chunk, end="", flush=True)