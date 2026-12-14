# Episode 20 — Notes: LangGraph Project, the Movie Booking Agent

| File | What it shows |
|------|---------------|
| [01_movie_booking_agent.py](01_movie_booking_agent.py) | A terminal agent that shows available tickets and books tickets |

We build a booking agent where **the LLM only understands the sentence, and our Python code does the booking**.

---

## 1. Run It

Ollama must be running with `llama3.2`. From the main course folder:

```bash
source .venv/bin/activate
pip install -qU langchain langchain-ollama langgraph
ollama pull llama3.2
python "Episode 20/01_movie_booking_agent.py"
```

Try these, one at a time. Type `bye` to exit.

```
show available tickets
Book 2 tickets for Starfall Odyssey
show available tickets
```

---

## 2. The Big Picture

```
              START
                │
                ▼
           understand      ◄── the only step that uses the LLM
                │
        choose_action      ◄── the router
        ┌───────┴───────┐
        ▼               ▼
  show_tickets     book_ticket
        │               │
        ▼               ▼
       END             END
```

---

## 3. Build It Step by Step

### Step 1: The data

`SHOWS` is a dictionary of movie name → tickets left. It stands in for a real database.

### Step 2: The form the LLM fills

```python
class UserRequest(BaseModel):
    intent: Literal["show_tickets", "book_ticket"]
    movie: str = Field(description="Name of the movie, or 'none'")
    tickets: int = Field(description="Number of tickets, or 1 if not mentioned")
```

Two things guide the LLM:

| Where | What it does |
|-------|--------------|
| `Literal[...]` in the form | **Limits** the choices: `intent` can only be one of these two words |
| `SYSTEM_PROMPT` | **Explains** the choices, with few-shot examples from [Episode 3](<../Episode 03/NOTES.md>) |

With only the prompt, the LLM could answer `"booking"`, and no node has that name.

### Step 3: The state

`BookingState` is the notebook that every node reads and writes. It starts with only `request`, and the nodes fill in the rest.

### Step 4: The nodes

| Node | What it does |
|------|--------------|
| `understand` | Asks the LLM to turn the sentence into `intent`, `movie` and `tickets` |
| `show_tickets` | Lists every movie with its tickets left |
| `book_ticket` | Checks the movie and the tickets left, then books |

`book_ticket` checks everything first and books only at the end:

```python
def book_ticket(state: BookingState) -> dict:
    movie = state.movie.title()                    # "the last monsoon" -> "The Last Monsoon"
    if movie == "None":                            # 1. no movie in the sentence
        return {"message": "Which movie? Example: Book 2 tickets for Starfall Odyssey"}
    if movie not in SHOWS:                         # 2. we are not showing it
        return {"message": f"Sorry, {movie} is not playing."}
    if state.tickets < 1:                          # 3. 0 or a negative number
        return {"message": "Please book at least 1 ticket."}
    if state.tickets > SHOWS[movie]:               # 4. not enough tickets left
        return {"message": f"Sorry, only {SHOWS[movie]} tickets left for {movie}."}

    SHOWS[movie] -= state.tickets                  # all checks passed: book
    return {"message": f"Booked {state.tickets} ticket(s) for {movie}!"}
```

Each `return` leaves the function, so if one check fails, the booking line never runs.

The order matters. `SHOWS[movie]` gives an error if the movie is not in `SHOWS`, so check 2 must come before check 4.

Why `"None"` with a capital N? The LLM writes `none` when there is no movie, and `.title()` turns it into `None`. It is ordinary text here, not Python's `None`.

### Step 5: The router

```python
def choose_action(state: BookingState) -> str:
    return state.intent
```

The LLM already made the decision, and the intents have the same names as the nodes, so the router just returns the intent.

**Why write a function for one line?** When we build the graph, nobody has typed anything yet, so there is no intent. We give LangGraph a function it can call later, after `understand` has run.

**A router is not a node:**

| | Node (`book_ticket`) | Router (`choose_action`) |
|---|---|---|
| Job | Does the work | Picks the next node |
| Returns | What changed in the state | The name of a node |
| Added with | `add_node` | `add_conditional_edges` |

### Step 6: Connect everything

```python
graph.add_edge(START, "understand")
graph.add_conditional_edges("understand", choose_action, ["show_tickets", "book_ticket"])
graph.add_edge("show_tickets", END)
graph.add_edge("book_ticket", END)
app = graph.compile()
```

The list `["show_tickets", "book_ticket"]` is only the **possible** next nodes. `choose_action` returns one name, so only that one runs.

---

## 4. What Happens When You Book

```
You: Book 2 tickets for Starfall Odyssey
[understand] intent='book_ticket' movie='Starfall Odyssey' tickets=2
Booked 2 ticket(s) for Starfall Odyssey!
```

1. `app.invoke({"request": request})` puts your sentence in the state.
2. `understand` sends it to the LLM, which fills the form. The LLM's work is now over.
3. `choose_action` returns `"book_ticket"`, so that node runs next.
4. `book_ticket` runs its four checks. All pass (10 tickets are left), so it takes away 2 and writes the `message`.
5. The graph reaches `END` and the loop prints `message`.

### When it cannot book

| Type this | Reply |
|-----------|-------|
| `Book a ticket` | Which movie? Example: Book 2 tickets for Starfall Odyssey |
| `Book 2 tickets for Avatar` | Sorry, Avatar is not playing. |
| `Book 1 ticket for Midnight Heist` | Sorry, only 0 tickets left for Midnight Heist. |

The LLM never changes `SHOWS`. Only Python does, after checking, so the agent cannot sell a ticket that does not exist.

The ticket counts go back to the start when you close the program.

---

## 5. Try It Yourself

1. **Easy:** add your favourite movie to `SHOWS` and book it.
2. **Medium:** add a price for each movie and show the total when booking.
3. **Hard:** add a third action, `cancel_ticket`. You need to change the `Literal`, the prompt and the graph (its node and edges).
