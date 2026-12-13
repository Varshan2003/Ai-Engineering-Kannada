from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

# Fake theatre data (no real API, no real payment)
SHOWS = {
    ("kantara", "pvr orion"): {"show_time": "9:30 PM", "price": 320, "free_seats": ["F7", "F8", "F9", "F10"]},
    ("kgf", "inox garuda"): {"show_time": "7:00 PM", "price": 250, "free_seats": []},
}

llm = ChatOllama(model="llama3.2", temperature=0)


# What the LLM must pull out of the user's sentence (structured output, Episode 7)
class BookingRequest(BaseModel):
    movie: str = Field(description="Name of the movie")
    theatre: str = Field(description="Name of the theatre")
    tickets: int = Field(description="Number of tickets")


# STATE: the booking form
class BookingState(BaseModel):
    request: str = ""
    movie: str = ""
    theatre: str = ""
    tickets: int = 0
    show_time: str = ""
    price: int = 0
    seats: list[str] = []
    amount: int = 0
    approved: bool = False
    message: str = ""


# ---------------- NODES ----------------
def understand_request(state: BookingState) -> dict:
    booking = llm.with_structured_output(BookingRequest).invoke(state.request)
    print(f"[understand_request] {booking.tickets} x {booking.movie} at {booking.theatre}")
    return {"movie": booking.movie, "theatre": booking.theatre, "tickets": booking.tickets}


def find_show(state: BookingState) -> dict:
    show = SHOWS.get((state.movie.lower(), state.theatre.lower()))
    if show is None:
        print("[find_show] not playing")
        return {"message": f"Sorry, {state.movie} is not playing at {state.theatre}."}
    print(f"[find_show] {show['show_time']}, ₹{show['price']} per ticket")
    return {"show_time": show["show_time"], "price": show["price"]}


def check_seats(state: BookingState) -> dict:
    free = SHOWS[(state.movie.lower(), state.theatre.lower())]["free_seats"]
    if len(free) < state.tickets:
        print("[check_seats] not enough seats")
        return {"message": f"Sorry, only {len(free)} seats left for {state.movie}."}
    seats = free[: state.tickets]
    print(f"[check_seats] holding {seats}")
    return {"seats": seats, "amount": state.price * state.tickets}


def ask_user(state: BookingState) -> dict:
    answer = interrupt(
        f"{state.movie} at {state.theatre}, {state.show_time}, seats {', '.join(state.seats)}: "
        f"₹{state.amount}. Shall I pay? (yes/no)"
    )
    if answer.strip().lower() == "yes":
        return {"approved": True}
    return {"approved": False, "message": "Booking cancelled. No money taken."}


def make_payment(state: BookingState) -> dict:
    print(f"[make_payment] paid ₹{state.amount}")   # fake payment
    return {}


def send_ticket(state: BookingState) -> dict:
    ticket = f"{state.movie} | {state.theatre} | {state.show_time} | {', '.join(state.seats)} | ₹{state.amount}"
    return {"message": f"Booked! Ticket: {ticket}"}


# ---------------- ROUTERS (conditional edges) ----------------
def after_find_show(state: BookingState) -> str:
    return "check_seats" if state.show_time else END


def after_check_seats(state: BookingState) -> str:
    return "ask_user" if state.seats else END


def after_ask_user(state: BookingState) -> str:
    return "make_payment" if state.approved else END


# ---------------- GRAPH ----------------
graph = StateGraph(BookingState)
graph.add_node("understand_request", understand_request)
graph.add_node("find_show", find_show)
graph.add_node("check_seats", check_seats)
graph.add_node("ask_user", ask_user)
graph.add_node("make_payment", make_payment)
graph.add_node("send_ticket", send_ticket)

graph.add_edge(START, "understand_request")
graph.add_edge("understand_request", "find_show")
graph.add_conditional_edges("find_show", after_find_show, ["check_seats", END])
graph.add_conditional_edges("check_seats", after_check_seats, ["ask_user", END])
graph.add_conditional_edges("ask_user", after_ask_user, ["make_payment", END])
graph.add_edge("make_payment", "send_ticket")
graph.add_edge("send_ticket", END)

app = graph.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    request = input("What would you like to book? ")
    config = {"configurable": {"thread_id": "booking-1"}}

    result = app.invoke({"request": request}, config)

    if "__interrupt__" in result:                      # paused at ask_user
        answer = input(result["__interrupt__"][0].value + " ")
        result = app.invoke(Command(resume=answer), config)

    print("\n" + result["message"])
