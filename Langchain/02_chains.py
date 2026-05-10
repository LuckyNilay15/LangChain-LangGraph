
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()

# Setup your LLM like before
llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm=llm)
parser = StrOutputParser()

# -----------------------------------------------------
# CHAIN 1: The Copywriter
# -----------------------------------------------------
prompt1 = ChatPromptTemplate.from_template("Write a very short, 2-sentence advertisement for a new product called: {product}.")
copywriter_chain = prompt1 | model | parser


# -----------------------------------------------------
# CHAIN 2: The Editor
# -----------------------------------------------------
# Notice this prompt needs TWO variables: {product} and {ad_copy}
prompt2 = ChatPromptTemplate.from_template("""
You are a strict editor. 
Product Name: {product}
Advertisement Draft: {ad_copy}
Please write a 1-sentence critique of this advertisement. Use a professional tone.
""")
# We don't execute this chain independently; we'll connect it.
editor_chain = prompt2 | model | parser

overall_chain = (
    # STEP A: Create the variables needed for the Editor Prompt
    {
        "ad_copy": copywriter_chain, # Run the copywriter chain to get the 'ad_copy'
        "product": RunnablePassthrough() # Just pass the original input ('product') straight through!
    }
    # STEP B: Pipe that dictionary directly into the Editor Chain
    | editor_chain
)

if __name__ == "__main__":
    product_name = "Quantum-Powered Toaster"
    print(f"Running marketing pipeline for: {product_name}...\n")
    
    # We just invoke the master chain once!
    final_critique = overall_chain.invoke({"product": product_name})
    
    print("FINAL CRITIQUE:")
    print(final_critique)