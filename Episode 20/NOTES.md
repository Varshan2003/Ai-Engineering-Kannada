# Episode 20 — Notes: LangGraph Project, the Movie Booking Agent

| File | What it shows |
|------|---------------|
| [01_movie_booking_agent.py](01_movie_booking_agent.py) | The full movie booking flow: LLM + plain Python nodes + branches + human approval |

The last LangGraph episode. In [Episode 18](<../Episode 18/NOTES.md>) we saw why a normal agent can't be trusted with a booking flow. Now we build the flow ourselves.

---

## 1. Setup

Ollama running with `llama3.2`, and:

```bash
source .venv/bin/activate
pip install -qU langchain langchain-ollama langgraph
```

Run it and type a request:

```bash
python "Episode 20/01_movie_booking_agent.py"
```

---

## 2. The Movie Booking Agent

Everything from Episodes 18 and 19 together, plus one new idea: the graph **stops and asks a human** before paying. This is the flow we drew in [Episode 18, section 1.2](<../Episode 18/NOTES.md>):

```
START ──► understand_request (LLM) ──► find_show ── not playing ──► END
                                           │
                                           ▼
                                      check_seats ── not enough ──► END
                                           │
                                           ▼
                                       ask_user ⏸ ── no ──► END
                                           │ yes
                                           ▼
                                     make_payment ──► send_ticket ──► END
```

| Idea | Where | From |
|------|-------|------|
| LLM in a node + structured output | `understand_request` | Episode 19 (file 03) + Episode 7 |
| Plain Python nodes | `find_show`, `check_seats`, `make_payment`, `send_ticket` | Episode 19 (file 01) |
| Routers (conditional edges) | `after_find_show`, `after_check_seats`, `after_ask_user` | Episode 19 (file 02) |
| Human approval | `ask_user` with `interrupt()` | **New**, section 3 |

The LLM is used **once**, only to turn the sentence into a form:

```python
class BookingRequest(BaseModel):
    movie: str = Field(description="Name of the movie")
    theatre: str = Field(description="Name of the theatre")
    tickets: int = Field(description="Number of tickets")

booking = llm.with_structured_output(BookingRequest).invoke(state.request)
```

Everything after that is plain Python, in **our** order. A failing node writes a `message`, and its router sends it to `END`.

```
"Book 2 tickets for Kantara at PVR Orion" + yes
  [understand_request] 2 x Kantara at PVR Orion
  [find_show] 9:30 PM, ₹320 per ticket
  [check_seats] holding ['F7', 'F8']
  Kantara at PVR Orion, 9:30 PM, seats F7, F8: ₹640. Shall I pay? (yes/no) yes
  [make_payment] paid ₹640
  Booked! Ticket: Kantara | PVR Orion | 9:30 PM | F7, F8 | ₹640

"Book 2 tickets for Kantara at PVR Orion" + no   → Booking cancelled. No money taken.
"I want 3 tickets for KGF at INOX Garuda"        → Sorry, only 0 seats left for KGF.
"Book 2 tickets for Avatar at PVR Orion"         → Sorry, Avatar is not playing at PVR Orion.
```

Go back to the table in [Episode 18, section 1.1](<../Episode 18/NOTES.md>): no payment before seats, no payment without a yes, and every failure has its own path.

---

## 3. New: Human-in-the-Loop

The graph **pauses** at `ask_user`, waits for a human, then **continues**.

```python
def ask_user(state: BookingState) -> dict:
    answer = interrupt("... Shall I pay? (yes/no)")      # the graph stops here
    if answer.strip().lower() == "yes":
        return {"approved": True}
    return {"approved": False, "message": "Booking cancelled. No money taken."}
```

We call the graph twice, on the **same `thread_id`**:

```python
result = app.invoke({"request": request}, config)            # 1. runs until interrupt()

if "__interrupt__" in result:                                # paused: show the question
    answer = input(result["__interrupt__"][0].value + " ")
    result = app.invoke(Command(resume=answer), config)      # 2. continue with the answer
```

| Piece | Meaning |
|-------|---------|
| `interrupt(question)` | Stops the graph and sends `question` out |
| `result["__interrupt__"]` | How we know the graph is paused, and what it is asking |
| `Command(resume=answer)` | Continues the graph; `interrupt()` returns `answer` |
| Checkpointer (`InMemorySaver`) | Required: the paused graph is saved while it waits |

If the movie isn't playing or seats are sold out, the graph reaches `END` without pausing, so there is no `__interrupt__` and we skip step 2.

> On resume, `ask_user` runs again **from its first line**, so don't put anything before `interrupt()` that must happen only once (like a payment).

---

## 4. Try It Yourself

- Add another show to `SHOWS` and book it.
- Add a `seat_preference` field ("middle row", "aisle") to `BookingRequest` and use it in `check_seats`.
- Payment can fail in real life: make `make_payment` fail sometimes and add a router that retries it at most 3 times (a conditional edge that points back to `make_payment`).
