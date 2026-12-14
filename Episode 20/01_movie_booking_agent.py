from typing import Literal

from langchain_ollama import ChatOllama
from langgraph.graph import START, END, StateGraph
from pydantic import BaseModel, Field
from langchain.messages import SystemMessage, HumanMessage

SHOWS = {
    "Starfall Odyssey": 10,
    "The Last Monsoon": 5,
    "Midnight Heist": 0,
}

llm = ChatOllama(model="llama3.2", temperature=0)

SYSTEM_PROMPT = """Fill the form from the user's message to a movie booking assistant.

Intents:
- show_tickets: wants to see movies or available tickets
- book_tickets: wants to book tickets

Examples:
"What movies are playing?" -> show_tickets, none, 1
"How many tickets are left?" -> show_tickets, none, 1
"Book 4 tickets for Kantara" -> book_tickets, Kantara, 4
"I want to watch Kantara" -> book_tickets, Kantara, 1
"Book a ticket" -> book_tickets, none, 1
"Get me 3 tickets" -> book_tickets, none, 3
"""



class UserRequest(BaseModel):
    movie: str = Field(description=" Name of the Moview")
    tickets: int = Field(description=" Number of tickets")
    intent: Literal["show_tickets", "book_tickets"]

class BookingState(BaseModel):
    movie: str = ""
    tickets: int = 0
    intent: str = ""
    request: str
    message: str = ""


def show_tickets(state: BookingState):
    lines = [f"{movie_name}: {tickets} number of tickets available!" for movie_name, tickets in SHOWS.items()]
    return {"message": "\n".join(lines)}

def book_tickets(state: BookingState):
    movie_name = state.movie.title()
    if movie_name == "None":
        return {"message": "Which Movie? e.g, Book 2 tickets for Starfall Odyssey"}
    if movie_name not in SHOWS:
        return {"message": f"{movie_name} is not playing"}
    if state.tickets>SHOWS[movie_name]:
        return {"message": f"Soryy, only {SHOWS[movie_name]} tickets available"}
    SHOWS[movie_name]-=state.tickets
    return {"message": f"Booked {state.tickets} tickets for {movie_name}"}

def understand(state: BookingState):
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(state.request)]
    form = llm.with_structured_output(UserRequest).invoke(messages)
    return {"movie": form.movie, "intent": form.intent, "tickets": form.tickets}

def choose_action(state: BookingState):
    return state.intent

graph = StateGraph(BookingState)
graph.add_node("understand", understand)
graph.add_node("show_tickets", show_tickets)
graph.add_node("book_tickets", book_tickets)
graph.add_edge(START, "understand")
graph.add_conditional_edges("understand", choose_action, ["show_tickets", "book_tickets"])
graph.add_edge("show_tickets", END)
graph.add_edge("book_tickets", END)

app = graph.compile()


while True:
    user_query = input("you: ").strip()
    response = app.invoke({"request": user_query})
    print(response["message"])
