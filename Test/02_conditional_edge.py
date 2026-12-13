from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel


class State(BaseModel):
    seats_left: int = 5
    tickets: int
    message: str = ""


def book(state):
    return {
        "seats_left": state.seats_left - state.tickets,
        "message": f"Booked {state.tickets} tickets!",
    }

def housefull(state):
    return {"message": f"Sorry, only {state.seats_left} seats left!"}


# Decides which node runs next
def check_seats(state):
    if state.seats_left >= state.tickets:
        return "book"
    else:
        return "housefull"


graph = StateGraph(State)
graph.add_node("book", book)
graph.add_node("housefull", housefull)
graph.add_conditional_edges(START, check_seats)
graph.add_edge("book", END)
graph.add_edge("housefull", END)

app = graph.compile()

print(app.invoke({ "tickets": 2}))
print(app.invoke({ "tickets": 2}))
