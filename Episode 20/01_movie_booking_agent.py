from typing import Literal

from langchain.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# Movie name -> tickets left
SHOWS = {
    "Starfall Odyssey": 10,
    "The Last Monsoon": 5,
    "Midnight Heist": 0,
}

llm = ChatOllama(model="llama3.2", temperature=0)


# What the LLM must pull out of the user's sentence (structured output, Episode 7)
class UserRequest(BaseModel):
    intent: Literal["show_tickets", "book_ticket"]
    movie: str = Field(description="Name of the movie, or 'none'")
    tickets: int = Field(description="Number of tickets, or 1 if not mentioned")


SYSTEM_PROMPT = """Fill the form from the user's message to a movie booking assistant.

Intents:
- show_tickets: wants to see movies or available tickets
- book_ticket: wants to book tickets

Examples:
"What movies are playing?" -> show_tickets, none, 1
"How many tickets are left?" -> show_tickets, none, 1
"Book 4 tickets for Kantara" -> book_ticket, Kantara, 4
"I want to watch Kantara" -> book_ticket, Kantara, 1
"Book a ticket" -> book_ticket, none, 1
"Get me 3 tickets" -> book_ticket, none, 3
"""


class BookingState(BaseModel):
    request: str
    intent: str = ""
    movie: str = ""
    tickets: int = 0
    message: str = ""


# ---------------- NODES ----------------
def understand(state: BookingState) -> dict:
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(state.request)]
    form = llm.with_structured_output(UserRequest).invoke(messages)
    print(f"[understand] {form}")
    return {"intent": form.intent, "movie": form.movie, "tickets": form.tickets}


def show_tickets(state: BookingState) -> dict:
    lines = [f"{movie}: {left} tickets left" for movie, left in SHOWS.items()]
    return {"message": "\n".join(lines)}


def book_ticket(state: BookingState) -> dict:
    movie = state.movie.title()
    if movie == "None":
        return {"message": "Which movie? Example: Book 2 tickets for Starfall Odyssey"}
    if movie not in SHOWS:
        return {"message": f"Sorry, {movie} is not playing."}
    if state.tickets < 1:
        return {"message": "Please book at least 1 ticket."}
    if state.tickets > SHOWS[movie]:
        return {"message": f"Sorry, only {SHOWS[movie]} tickets left for {movie}."}

    SHOWS[movie] -= state.tickets
    return {"message": f"Booked {state.tickets} ticket(s) for {movie}!"}


# ---------------- ROUTER ----------------
def choose_action(state: BookingState) -> str:
    return state.intent          # the intent is also the name of the next node


# ---------------- GRAPH ----------------
graph = StateGraph(BookingState)
graph.add_node("understand", understand)
graph.add_node("show_tickets", show_tickets)
graph.add_node("book_ticket", book_ticket)

graph.add_edge(START, "understand")
graph.add_conditional_edges("understand", choose_action, ["show_tickets", "book_ticket"])
graph.add_edge("show_tickets", END)
graph.add_edge("book_ticket", END)

app = graph.compile()


if __name__ == "__main__":
    print("Movie booking agent. Type 'bye' to exit.")
    while True:
        request = input("\nYou: ").strip()
        if request.lower() == "bye":
            break
        result = app.invoke({"request": request})
        print(result["message"])
