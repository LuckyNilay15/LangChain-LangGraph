import os
from dotenv import load_dotenv

# LangGraph imports
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

# LangChain imports
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
load_dotenv()


# ==========================================
# 1. BUILD THE TOOLBOX
# ==========================================

@tool
def get_weather(location: str) -> str:
    """Returns the weather for a specific location."""
    print(f"\n[TOOL EXECUTION: Fetching weather for {location}...] ☀️\n")
    if "paris" in location.lower(): return "72 degrees and sunny"
    return "65 degrees and cloudy"

@tool
def get_flight_price(destination: str) -> str:
    """Returns the cost of a flight to a specific destination."""
    print(f"\n[TOOL EXECUTION: Fetching flight data for {destination}...] ✈️\n")
    return "$450"

tools = [get_weather, get_flight_price]

# ==========================================
# 2. SETUP THE BRAIN
# ==========================================

llm = HuggingFaceEndpoint(repo_id="HuggingFaceH4/zephyr-7b-beta", huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN"))
model = ChatHuggingFace(llm=llm)

# We bind the tools to the LLM so it knows it has a toolbox
model_with_tools = model.bind_tools(tools)

# ==========================================
# 3. DEFINE THE NODES
# ==========================================

def agent_node(state: MessagesState):
    # The agent reads ALL the messages on the paper, thinks, and writes 1 new message
    response = model_with_tools.invoke(state["messages"])
    
    # We return a dictionary. LangGraph's Reducer will automatically 
    # append this response to the master message list.
    return {"messages": [response]}

# ==========================================
# 4. DRAW THE GRAPH (The Figure-Eight Loop)
# ==========================================

workflow = StateGraph(MessagesState)

# Put the 2 runners on the track
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(tools)) # LangGraph's pre-built Executor node!

# The Edges (Routing)
workflow.add_edge(START, "agent")


# THE BRAIN Edge: We use LangGraph's pre-built condition
# It looks at the Agent node's output. If it sees a tool call, route to 'tools'. If not, route to END.
workflow.add_conditional_edges("agent", tools_condition)

# When tools finish, ALWAYS loop back to the agent so it can read the result!
workflow.add_edge("tools", "agent")


app = workflow.compile()

if __name__ == "__main__":
    user_query = "What is the weather in Paris, and how much does it cost to fly there?"
    print(f"USER: {user_query}\n")
    
    # Load the starting piece of paper
    initial_paper = {"messages": [HumanMessage(content=user_query)]}
    
    print("--- STARTING THE INFINITE LOOP ---")
    final_state = app.invoke(initial_paper)
    
    print("\n--- LOOP FINISHED! THE FINAL PIECE OF PAPER: ---")
    # Grab the very last message in the array
    print(final_state["messages"][-1].content)



