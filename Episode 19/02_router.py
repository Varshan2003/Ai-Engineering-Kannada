from langgraph.graph import START, END, StateGraph
from pydantic import BaseModel

class TicketState(BaseModel):
    seats_left: int = 10
    tickets: int
    message: str = ""

def book(state: TicketState):
    return {
        "seats_left": state.seats_left - state.tickets,
        "message": f"Successfully Booked {state.tickets} tickets!"
    }

def housefull(state: TicketState):
    return {"message": f"Houseful sorry!" }


def manage_booking(state: TicketState):
    if state.seats_left<state.tickets:
        return "housefull"
    else:
        return "book"

graph = StateGraph(TicketState)
graph.add_node("book", book)
graph.add_node("housefull", housefull)
graph.add_conditional_edges(START, manage_booking)
graph.add_edge("book", END)
graph.add_edge("housefull", END)

app = graph.compile()

result = app.invoke({"tickets": 5})
result = app.invoke({"tickets": 3})

print(result)


