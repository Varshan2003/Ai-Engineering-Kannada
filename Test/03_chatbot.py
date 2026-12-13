from langchain.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

llm = ChatOllama(model="llama3.2")


# NODE: send all the messages to the LLM, return its reply
def chatbot(state: MessagesState):
    reply = llm.invoke(state["messages"])
    return {"messages": [reply]}


# GRAPH: START -> chatbot -> END
graph = StateGraph(MessagesState)
graph.add_node("chatbot", chatbot)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

# MEMORY: the checkpointer saves the messages after every run
app = graph.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "1"}}   # conversation number 1

while True:
    question = input("You: ")
    if question == "bye":
        break
    result = app.invoke({"messages": [HumanMessage(question)]}, config)
    print("Bot:", result["messages"][-1].content)
