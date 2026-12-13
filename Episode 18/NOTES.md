# Episode 18 — Notes: LangGraph Theory

No code in this episode. We learn **why** LangGraph exists and the words it uses, so the code in Episode 19 makes sense.

| LangGraph episodes | Topic |
|--------------------|-------|
| 18 | Theory: why LangGraph, node, edge, START/END, router, state |
| 19 | Code basics: first graph, router, chatbot with memory |
| 20 | Agent built by hand, human-in-the-loop |
| 21 | Project: the movie booking agent |

In Episode 17, `create_agent()` gave us a working agent in a few lines. That's great when we're happy to let the LLM decide everything. This episode is about what to do when we **aren't**.

---

## 1. Why LangGraph? A Movie Booking Example

Say we're building a movie booking assistant. A user types:

> "Book 2 tickets for Kantara tonight at PVR Orion, somewhere in the middle row."

To do this properly, these steps must happen **in this order**:

```
1. Understand the request   → movie, theatre, date, number of tickets, seat preference
2. Find the show            → is Kantara playing at PVR Orion tonight? which show times?
3. Check seats              → are 2 seats free together in the middle?
4. Hold the seats           → lock them for 10 minutes so no one else takes them
5. Ask the user to confirm  → "2 seats, F7 & F8, 9:30 PM show, ₹640. Shall I pay?"
6. Take the payment         → only after the user says yes
7. Confirm the booking      → only if the payment succeeded
8. Send the ticket          → SMS / email with the QR code
```

### 1.1 Building it with a normal agent (`create_agent()`)

With what we learned in Episode 17, we would turn every step into a tool and hand them all to the agent:

```python
agent = create_agent(
    model=llm,
    tools=[search_shows, check_seats, hold_seats, make_payment, confirm_booking, send_ticket],
    system_prompt="You are a movie booking assistant. Always confirm with the user before paying.",
)
```

```
                 ┌──────────────────────────────────────┐
                 ▼                                      │
 request ──► LLM decides ──► calls ANY tool it wants ───┘
                 │
                 ▼
               answer
```

It will **probably** work. But look at who is in charge: **the LLM decides which tool to call, in what order, and how many times.** Our only control is the system prompt, which is a *request*, not a *rule*. Things that can go wrong:

| What the LLM might do | What happens |
|-----------------------|--------------|
| Calls `make_payment` before `check_seats` | User is charged, but there are no seats |
| Skips step 5 and pays directly | Money is taken without the user saying yes. The prompt *said* "always confirm", but nothing **forces** it |
| `make_payment` times out, so it calls it again | **Charged twice** |
| Misreads "2" as "12" | Books 12 tickets, no one double-checks |
| Invents a `show_id` that `search_shows` never returned | Booking fails, or books the wrong show |
| Keeps calling `check_seats` again and again | Slow, expensive, may never finish |
| Something went wrong | Hard to debug: the path is different every run |

The agent is like **giving your debit card to a friend** and saying *"book tickets for us"*. They'll most likely do it right, but you can't control **how** they do it, and if something goes wrong you only find out at the end.

For a weather or search assistant (Episode 17) that's fine: the worst case is a bad answer. For anything that **moves money, books, deletes or sends something**, "probably" is not enough.

### 1.2 Building it with LangGraph

In LangGraph **we** draw the flow, like the screens of a ticket booking app: you can't reach the payment screen without picking seats first.

```
          START
            │
            ▼
   ┌──────────────────┐
   │ understand_request│   ← LLM (structured output, Episode 7)
   └──────────────────┘
            │
            ▼
   ┌──────────────────┐    no shows
   │    find_show     │ ─────────────► tell_user_no_show ──► END
   └──────────────────┘
            │ found
            ▼
   ┌──────────────────┐    no seats
   │   check_seats    │ ─────────────► suggest_other_show ──► END
   └──────────────────┘
            │ available
            ▼
   ┌──────────────────┐
   │   hold_seats     │
   └──────────────────┘
            │
            ▼
   ┌──────────────────┐    user says no
   │ ask_confirmation │ ─────────────► release_seats ──► END
   └──────────────────┘      (pauses and waits for the human)
            │ user says yes
            ▼
   ┌──────────────────┐    failed (max 1 retry, then stop)
   │  make_payment    │ ─────────────► release_seats ──► END
   └──────────────────┘
            │ success
            ▼
   ┌──────────────────┐
   │ confirm_booking  │
   └──────────────────┘
            │
            ▼
   ┌──────────────────┐
   │   send_ticket    │
   └──────────────────┘
            │
            ▼
           END
```

Now:

- **Payment can never run before seats are held**: there is simply no arrow from `find_show` to `make_payment`.
- **Confirmation can never be skipped**: `ask_confirmation` is a step in the graph, not a line in a prompt. The graph **stops and waits** for the user (human-in-the-loop, Episode 20).
- **Retries are our decision**: the payment is retried at most once, and we decide that in code.
- **Every failure has a planned path**: no shows, no seats, user said no, payment failed — each one goes to a node we wrote.
- **The LLM is used only where it's needed**: understanding free text ("tonight", "middle row") and writing friendly messages. Searching, holding seats and paying are plain Python functions. Fewer LLM calls = faster, cheaper and predictable.
- **Easy to debug**: the run always follows the drawn arrows, so we can see exactly which node it stopped at.

Same friend, but now **you** give step-by-step instructions: *"first check seats, then send me a screenshot, pay only after I say OK."*

### 1.3 Side by side

| | Normal agent (`create_agent()`) | LangGraph |
|---|---|---|
| Who decides the next step? | The LLM | **We** do (edges), the LLM only where we allow it |
| Order of steps | Not guaranteed | Fixed by the graph |
| "Confirm before paying" | A request in the prompt | A node the flow **must** pass through |
| Pausing for a human | Not possible on its own | Built in (Episode 20) |
| Retries, errors | Whatever the LLM tries | Our own branches and limits |
| Same input, same path? | Not always | Yes |
| Debugging | Read the whole message history | See which node ran and what the state was |
| Code to write | Very little | More, but every step is ours |

### 1.4 This doesn't mean agents are bad

`create_agent()` is itself **built with LangGraph**: it is just a small ready-made graph (model node → tools node → back to model). LangGraph lets us go from "let the LLM do everything" to "I control every step", and anywhere in between. In the movie app, the "understand the request" step could even be a small agent of its own, while the payment part stays strict.

**Rule of thumb:**

- Open-ended question, any tool in any order is fine, mistakes are cheap → **`create_agent()`**
- Steps must happen in an order, need approval, touch money or data, or must be reliable → **LangGraph**

---

## 2. Node, Edge, START/END, Router, State

Before any code, learn these words using the movie booking flow:

```
START ──► find_show ──► check_seats ──► make_payment ──► send_ticket ──► END
```

### 1. Node = one step

Each box is a **node**: one step that does one job.

| Node | Its job |
|------|---------|
| `find_show` | Find the show |
| `check_seats` | See how many seats are free |
| `make_payment` | Take the money |
| `send_ticket` | Send the ticket |

In code, a node is **just a normal Python function**.

> Like the **counters** in a theatre: ticket counter, snacks counter, entry gate. Each counter does one job.

### 2. Edge = the arrow between two nodes

Each `──►` is an **edge**: *"when this node finishes, run that one next"*.

`check_seats ──► make_payment` means: after checking seats, take the payment.

Because **we** draw the edges, the order is fixed. There's no arrow from `find_show` to `make_payment`, so payment can **never** happen before seats are checked.

> Like the **queue lines** between counters: they decide where you go next.

### 3. START and END = where it begins and stops

Two special nodes that LangGraph gives you:

| | Meaning |
|---|---|
| `START` | The entrance. The first edge goes from `START` to your first node |
| `END` | The exit. When the flow reaches `END`, it stops and gives back the result |

They don't do any work. They only mark the beginning and the end.

> Like the **entry gate** and **exit gate** of the theatre.

### 4. Router = decides which way to go

Real life isn't a straight line. What if the seats are full?

```
                              enough seats ──► make_payment ──► send_ticket ──► END
START ──► find_show ──► check_seats ──►
                              not enough  ──► housefull ──► END
```

After `check_seats` the road **splits**. Something has to decide which way. That's the **router**:

```python
def route(state):
    if state.seats_left >= state.tickets:
        return "make_payment"
    else:
        return "housefull"
```

| | Node | Router |
|---|---|---|
| Job | Does work, changes the data | Only **decides** where to go next |
| Returns | The data it changed | The **name** of the next node |
| Drawn as | A box | The fork in the arrow |

An arrow that uses a router is called a **conditional edge**: the next node depends on a condition.

> Like the **security guard** who checks your ticket and says "screen 1 this way, screen 2 that way". The guard doesn't serve you; they only point.

### 5. Graph = all of the above together

Nodes + edges + `START` + `END` + routers = the **graph**. The whole picture above is one graph.

### 6. State = the data that moves through the graph

The nodes need to share information: `check_seats` needs to know how many tickets, and `send_ticket` needs to know the seats. That shared data is the **state**.

Think of it as a **booking form passed from counter to counter**. Each node reads the form, fills in its part and passes it on:

| After | Form now has |
|-------|--------------|
| (input) | movie = Kantara, tickets = 2 |
| `find_show` | + show_time = 9:30 PM, price = 300 |
| `check_seats` | + seats = F7, F8 |
| `make_payment` | + paid = yes |
| `send_ticket` | + ticket sent |

Nodes never call each other. They only talk **through the state**. The router also reads the form to decide.

### Summary

| Word | Meaning | Theatre example |
|------|---------|-----------------|
| **Node** | One step (a function) | A counter |
| **Edge** | Arrow: which node runs next | The queue line to the next counter |
| `START` / `END` | Where the flow begins / stops | Entry gate / exit gate |
| **Router** | Function that picks the next node | Security guard pointing the way |
| **Graph** | Everything together | The whole theatre |
| **State** | Data shared by all nodes | The booking form |

In [Episode 19](<../Episode 19/NOTES.md>) we write the code in the same order: file 01 = nodes, edges, START/END, state. File 02 = router.

---

## 3. Next: Episode 19

In [Episode 19](<../Episode 19/NOTES.md>) we turn every word from section 2 into code.
