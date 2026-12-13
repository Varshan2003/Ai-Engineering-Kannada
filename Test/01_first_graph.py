from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel


class State(BaseModel):
    tickets: int
    total: int = 0


# NODE 1
def ticket_price(state):
    return {"total": state.tickets * 300}


# NODE 2
def add_fee(state):
    return {"total": state.total + 30}


# GRAPH: START -> ticket_price -> add_fee -> END
graph = StateGraph(State)
graph.add_node("ticket_price", ticket_price)
graph.add_node("add_fee", add_fee)
graph.add_edge(START, "ticket_price")
graph.add_edge("ticket_price", "add_fee")
graph.add_edge("add_fee", END)

app = graph.compile()

result = app.invoke({"tickets": 2})
print(result)
