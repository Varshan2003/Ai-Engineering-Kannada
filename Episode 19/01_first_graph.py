from langgraph.graph import START, END, StateGraph
from pydantic import BaseModel

class TicketState(BaseModel):
    number_of_tickets: int
    total_price: int = 0


def ticket_price(state: TicketState):
    return {"total_price": state.number_of_tickets*300 }

def add_flatfees(state: TicketState):
    return {"total_price": state.total_price + 30 }

graph = StateGraph(TicketState)

graph.add_node("ticket_price", ticket_price)
graph.add_node("add_flatfees", add_flatfees)
graph.add_edge(START, "ticket_price")
graph.add_edge("ticket_price", "add_flatfees")
graph.add_edge("add_flatfees", END)

app = graph.compile()

result = app.invoke({"number_of_tickets": 3})
print(result)
print(app.get_graph().draw_mermaid())