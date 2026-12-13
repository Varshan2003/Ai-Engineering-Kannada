from langgraph.graph import START, END, StateGraph, MessagesState
from langchain_ollama import ChatOllama
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

llm = ChatOllama(model="llama3.2")

def chatbot(state: MessagesState):
    llm_response = llm
    return {"messages": llm.invoke(state["messages"])}

graph = StateGraph(MessagesState)
graph.add_node("chatbot", chatbot)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

app = graph.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": 1}}

while True:
    question = input("You: ")
    result = app.invoke({"messages": HumanMessage(question)}, config=config)
    print(result["messages"][-1].content)
