from langgraph.prebuilt import create_react_agent
from langchain_community.llms import Ollama
# Assuming these are your custom tools
from rag_tool import document_search 
from web_tool import web_search 
from langchain_ollama import ChatOllama

# 1. Setup LLM
llm = ChatOllama(model="llama3.1")

# 2. Setup Tools
tools = [document_search, web_search]

# 3. Create the Agent (This is now a Compiled Graph)
# Note: LangGraph's create_react_agent handles the prompt internally 
# or via the 'state_modifier' argument.
agent_executor = create_react_agent(llm, tools)

# 4. Chat loop
while True:
    query = input("\nAsk: ")
    if query.lower() in ["exit", "quit"]:
        break

    # LangGraph uses .stream() or .invoke() 
    # It expects a dictionary with a "messages" key
    inputs = {"messages": [("user", query)]}
    
    for chunk in agent_executor.stream(inputs, stream_mode="values"):
        # The last message in the list is the most recent update
        final_result = chunk["messages"][-1]
    
    print("\nAnswer:", final_result.content)