from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. THE STATE (The piece of paper)
class GraphState(TypedDict):
    word: str

# 2. THE NODES (The blindfolded runners)
def append_hello(state: GraphState):
    print("-> runner_1 is running!")
    return {"word": state["word"] + "Hello "}

def append_world(state: GraphState):
    print("-> runner_2 is running!")
    return {"word": state["word"] + "World "}

# 3. THE GRAPH (The Race Coordinator)
# We initialize the track and give it the shape of the paper
workflow = StateGraph(GraphState)

# Put the runners on the track
workflow.add_node("runner_1", append_hello)
workflow.add_node("runner_2", append_world)

# Connect the track logically (START and END are special keywords in LangGraph)
workflow.add_edge(START, "runner_1")     # Start of race -> Give baton to runner 1
workflow.add_edge("runner_1", "runner_2") # Runner 1 finishes -> Give to Runner 2
workflow.add_edge("runner_2", END)       # Runner 2 finishes -> End of the race!

# 4. COMPILE (Lock the track down into an Application)
app = workflow.compile()

if __name__ == "__main__":
    # We hand the very first piece of paper into the system
    initial_paper = {"word": ""}
    
    print("FIRING STARTING GUN...\n")
    final_output = app.invoke(initial_paper)
    
    print(f"\nRACE FINISHED! Final piece of paper says: '{final_output['word']}'")