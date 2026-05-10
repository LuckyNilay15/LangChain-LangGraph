import os
from langchain_core.tools import tool
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()


# -----------------------------------------------------
# 1. Define the Tool (The Magic Wand)
# -----------------------------------------------------
# The @tool decorator tells LangChain: "This is a tool the LLM can use."
# The docstring ("""...""") is CRITICAL. The LLM physically reads the docstring to know when to use it!

@tool
def get_weather(location: str) -> str:
    """Returns the current weather temperature for a specific location or city."""
    print(f"\n[SYSTEM ALERT: THE LLM IS RUNNING Python code for {location}!]...\n")
    # In real life, you'd call Weather.com API here.
    if "paris" in location.lower():
        return "72°F and sunny"
    return "65°F and cloudy"
# We put our tools in a list. You could have 100 tools here.
tools = [get_weather]


# Setup the Model
llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)
model = ChatHuggingFace(llm=llm)

# -----------------------------------------------------
# 2. Bind the Tools to the Model
# -----------------------------------------------------
# This is how we hand the toolbox to the LLM BEFORE we ask the question.
model_with_tools = model.bind_tools(tools)

if __name__ == "__main__":
    question = "What is the weather like in Paris today?"
    
    # We ask the question. Notice we don't use a string parser here, 
    # because we WANT to see the raw AIMessage object to see what the LLM decided to do!
    print(f"USER: {question}")
    
    response = model_with_tools.invoke(question)

     # Let's inspect the response. Did it give text, or did it make a tool call?
    print("\n--- LLM RAW RESPONSE OBJECT ---")
    print(response)
    
    print("\n--- DID IT CALL A TOOL? ---")
    if response.tool_calls:
        print("YES! The LLM requested to run:")
        for tc in response.tool_calls:
            print(f"- Tool Name: {tc['name']}")
            print(f"- Arguments: {tc['args']}")
    else:
        print("NO. The LLM just decided to talk directly.")

        
    