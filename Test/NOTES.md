# Episode 19 — Notes: LangGraph in Code

| File | What it shows |
|------|---------------|
| [01_first_graph.py](01_first_graph.py) | **First graph:** state, two nodes, edges, START/END |
| [02_conditional_edge.py](02_conditional_edge.py) | **Router:** booked or housefull |
| [03_chatbot.py](03_chatbot.py) | **LLM chatbot** with memory |

[Episode 18](<../Episode 18/NOTES.md>) explained node, edge, START/END, router and state. Now we write them in code.

---

## 1. Setup

Ollama running with `llama3.2` (as in Episode 17), and:

```bash
source .venv/bin/activate
pip install -qU langchain langchain-ollama langgraph
```

`01` and `02` need no LLM. `03` uses Ollama.

---

## 2. File 01: Your First Graph

2 tickets at ₹300, plus a ₹30 fee.

```
START ──► ticket_price ──► add_fee ──► END
```

**State:** the data that moves through the graph.

```python
class State(BaseModel):
    tickets: int
    total: int = 0
```

**Nodes:** normal functions. Each one gets the state and returns what it changed.

```python
def ticket_price(state):
    return {"total": state.tickets * 300}     # 2 x 300 = 600

def add_fee(state):
    return {"total": state.total + 30}        # 600 + 30 = 630
```

**Graph:** add the nodes, connect them, compile.

```python
graph = StateGraph(State)
graph.add_node("ticket_price", ticket_price)
graph.add_node("add_fee", add_fee)
graph.add_edge(START, "ticket_price")
graph.add_edge("ticket_price", "add_fee")
graph.add_edge("add_fee", END)

app = graph.compile()
```

**Run:**

```python
app.invoke({"tickets": 2})
# {'tickets': 2, 'total': 630}
```

| Step | total |
|------|-------|
| Start | 0 |
| After `ticket_price` | 600 |
| After `add_fee` | 630 |

`add_fee` used the total that `ticket_price` wrote. Nodes share data **only through the state**.

---

## 3. File 02: Router (Conditional Edge)

Enough seats? Book them (and reduce the seats). Not enough? Housefull.

```
          enough seats ──► book ──────► END
START ──►
          not enough  ──► housefull ──► END
```

```python
class State(BaseModel):
    seats_left: int
    tickets: int
    message: str = ""

def book(state):
    return {
        "seats_left": state.seats_left - state.tickets,
        "message": f"Booked {state.tickets} tickets!",
    }
```

`check_seats` is the **router**. It is **not** a node (no `add_node`); it only returns the **name** of the next node:

```python
def check_seats(state):
    if state.seats_left >= state.tickets:
        return "book"
    else:
        return "housefull"

graph.add_conditional_edges(START, check_seats)
```

```python
app.invoke({"seats_left": 5, "tickets": 2})
# {'seats_left': 3, 'tickets': 2, 'message': 'Booked 2 tickets!'}

app.invoke({"seats_left": 1, "tickets": 2})
# {'seats_left': 1, 'tickets': 2, 'message': 'Sorry, only 1 seats left!'}
```

| | Code | Next node |
|---|---|---|
| Normal edge | `add_edge("a", "b")` | Always `b` |
| Conditional edge | `add_conditional_edges("a", function)` | Whatever the function returns |

---

## 4. File 03: LLM Chatbot with Memory

```
START ──► chatbot ──► END
```

The whole graph is **one node**. That node sends the messages to the LLM and adds the reply.

**The node:**

```python
def chatbot(state: MessagesState):
    reply = llm.invoke(state["messages"])
    return {"messages": [reply]}
```

`MessagesState` is a ready-made state with **one field: `messages`**, the list of chat messages. When a node returns new messages, they are **added** to the list (not replaced).

**Memory:**

```python
app = graph.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "1"}}
```

| Piece | Meaning |
|-------|---------|
| `InMemorySaver()` | After every run, saves the messages |
| `thread_id` | Which conversation to save to. Same id = same memory |

**The loop:** we send **only the new question**. The old messages come from memory.

```python
result = app.invoke({"messages": [HumanMessage(question)]}, config)
print("Bot:", result["messages"][-1].content)
```

```
You: Hi, my name is Ravi.
Bot: Nice to meet you, Ravi!
You: What is my name?
Bot: Your name is Ravi.
```

---

## 5. Next: Episode 20

The chatbot in file 03 can only talk. In [Episode 20](<../Episode 20/NOTES.md>) we give it **tools** (building the Episode 17 agent by hand) and make the graph **stop and ask a human** before an important step.
