# Episode 17 — Notes: Building an Agent with `create_agent()`

These notes cover the theory behind the programs in this folder:

| File | What it shows |
|------|---------------|
| [01_create_agent.py](01_create_agent.py) | Your first agent: the Episode 16 tools + `create_agent()`, and the messages it produces |
| [02_project.py](02_project.py) | A real assistant: live weather, currency conversion and Google search, in a chat loop |
| [03_agent_with_memory.py](03_agent_with_memory.py) | The same assistant with **memory**: `InMemorySaver` + `thread_id` |

In Episode 15 we said an agent is **an LLM + tools + a loop + memory**. Episode 16 gave us the **tools**. This episode adds the **loop** and the **memory**.

```
                ┌──────────────────────────────────────────┐
                ▼                                          │
 question ──► MODEL ──► tool_calls? ── yes ──► TOOLS ──────┘
                             │                (run them, add ToolMessages)
                             no
                             │
                             ▼
                        final answer
```

---

## 1. Setup

1. **Ollama running** with `llama3.2` (from [Episode 2](<../Episode 02/NOTES.md>)):

   ```bash
   ollama pull llama3.2
   ```

2. **The packages** inside your virtual environment:

   ```bash
   source .venv/bin/activate
   pip install -qU langchain langchain-ollama python-dotenv httpx
   ```

| Package | Used for | First seen in |
|---------|----------|---------------|
| `langchain` (v1) | `create_agent` (`from langchain.agents import create_agent`), `@tool`, `HumanMessage` | Episode 16 |
| `langgraph` | `InMemorySaver` (`from langgraph.checkpoint.memory import InMemorySaver`) | **New** (installed with `langchain` v1) |
| `httpx` | Calling the weather, currency and search APIs | **New** (installed with `langchain-ollama`) |
| `python-dotenv` | Reading the SerpAPI key from `.env` | Episode 8 |

3. **APIs used by the project (`02` and `03`):**

| Tool | API | Key needed? |
|------|-----|-------------|
| `get_weather` | [Open-Meteo](https://open-meteo.com/) (geocoding + forecast) | No |
| `convert_currency` | [Frankfurter](https://frankfurter.dev/) | No |
| `google_search` | [SerpAPI](https://serpapi.com/) | **Yes**, free plan is enough |

Add the SerpAPI key to the `.env` file in the project root (the name must match `os.getenv("serp_api_key")` in the code):

```
serp_api_key=your_key_here
```

`01_create_agent.py` needs no internet and no key.

---

## 2. From Episode 16 to an Agent: the Loop

At the end of Episode 16 we did one round **by hand**:

```python
ai_message = llm_with_tools.invoke(messages)        # 1. model asks for tools
messages.append(ai_message)
for tool in ai_message.tool_calls:                  # 2. our code runs them
    result = tools[tool["name"]].invoke(tool["args"])
    messages.append(ToolMessage(content=str(result), tool_call_id=tool["id"]))
print(llm_with_tools.invoke(messages).content)      # 3. model writes the answer
```

That works for **one** round. But what if the answer to the first tool makes the model want **another** tool? ("What's the weather where the RCB captain was born?" needs search → then weather.) We would have to keep checking: *did the model ask for more tools? Then run them and call the model again.*

That "keep going until there are no more tool calls" is **the loop**, and a model + tools + this loop is an **agent**. It's the ReAct pattern from Episode 15:

| ReAct step | In the code |
|------------|-------------|
| **Thought + Action** | The model returns an `AIMessage` with `tool_calls` |
| **Observation** | We run the tool and add a `ToolMessage` |
| *(repeat)* | Call the model again with all the messages |
| **Final answer** | The model returns an `AIMessage` with **no** `tool_calls` |

`create_agent()` writes this loop for us.

---

## 3. `create_agent()`

```python
from langchain.agents import create_agent

agent = create_agent(
    model=llm,
    tools=[multiply, get_current_time],
    system_prompt=(
        "You are a helpful assistant. Use the multiply tool for any multiplication "
        "and the get_current_time tool when asked about the time in a city. "
        "Keep answers short."
    ),
)
```

| Parameter | What it is |
|-----------|-----------|
| `model` | Any chat model (`ChatOllama`, `ChatGroq`, `ChatBedrockConverse`…). You can also pass a string like `"ollama:llama3.2"` |
| `tools` | The list of tools. `create_agent()` calls `.bind_tools()` for you |
| `system_prompt` | The instructions, added as a system message before every model call |
| `checkpointer` | Memory (section 6) |

Notice what we **don't** write anymore: no `.bind_tools()`, no `for tool_call in ...`, no `ToolMessage(...)`. The agent does all of it.

### Input and output

```python
response = agent.invoke(
    {"messages": [HumanMessage("What time is it in Tokyo? Also, what is 23.5 times 4?")]}
)
print(response["messages"][-1].content)
```

- **Input** is a dictionary with a `"messages"` list, not a plain string.
- **Output** is the agent's **state**: a dictionary with the **full list of messages**, including every tool call and tool result.
- The final answer is the **last** message: `response["messages"][-1].content`.

> `create_agent()` is built on **LangGraph** (Episode 18). The agent is a small graph with two nodes, `model` and `tools`, and the loop between them. It replaces the older `AgentExecutor` and `create_react_agent`, which you will still see in old tutorials.

---

## 4. Reading the Agent's Messages

Uncomment the `for message in response["messages"]` loop in `01_create_agent.py` to see each step. A real run with `llama3.2` (shortened):

```
HumanMessage  'What time is it in Tokyo? Also, what is 23.5 times 4?'

AIMessage     content=''
              tool_calls=[{'name': 'get_current_time', 'args': {'city': 'Tokyo'}},
                          {'name': 'multiply',         'args': {'a': 23, 'b': 4}}]

ToolMessage   name='get_current_time'  content='Thursday 12:08 AM (UTC+0900)'
ToolMessage   name='multiply'          content='92.0'

AIMessage     'The current time in Tokyo is Thursday 12:08 AM (UTC+0900).
               23.5 times 4 is 92.0.'
```

What to notice:

1. **Two tools in one step.** The question had two parts, so the model asked for both tools in a **single** `AIMessage`. The agent ran both, then called the model once more.
2. **The model picked the right tools** by reading their names and docstrings, just like in Episode 16.
3. **Look at the `args`: `'a': 23`.** The model dropped the `.5`. The tool did its job perfectly (23 × 4 = 92), but the model gave it the **wrong input**, so the final answer is wrong (23.5 × 4 = **94**). The agent doesn't know anything went wrong.

> **Lesson:** an agent is only as good as the arguments the model writes. Small local models make mistakes like this. Always print the messages when an answer looks strange: the bug is usually in a `tool_calls` entry, not in your tool.

---

## 5. The Project: a Real Assistant (`02_project.py`)

Same `create_agent()`, but now the tools talk to the **real world**:

| Tool | What it does | Why the model can't do it alone |
|------|--------------|--------------------------------|
| `get_weather(city)` | City → latitude/longitude (geocoding) → current temperature, humidity, wind | It has no live data |
| `convert_currency(amount, from_currency, to_currency)` | Today's exchange rate | Rates change every day |
| `google_search(query)` | Top 5 Google results (+ the answer box, if there is one) | Its knowledge stopped at its training date |

### Good habits in these tools

- **Clear docstrings** say *when* to use the tool, e.g. `google_search`: *"Use this for anything current or recent: who holds a position NOW (CM, PM, CEO, captain)…"*. Remember: the model only sees the name, docstring and arguments.
- **Return a message instead of crashing** when something goes wrong: `"Sorry, I couldn't find a city called {city}."`, `"Google search is not set up: serp_api_key is missing from .env."`. The model reads this as an Observation and can tell the user, or try another tool.
- **Return short text, not raw JSON.** The tool turns the API's big JSON into one clean line. Less text = fewer tokens and less confusion for the model.
- **`timeout=10`** on every request, so a slow API can't hang the agent forever.

### The system prompt routes the tools

```
- Weather -> get_weather
- Money conversion -> convert_currency
- Anything current or recent (who is the CM/PM/CEO now, news, latest events) -> google_search
Your own knowledge is OUT OF DATE. Never answer from memory.
Answer ONLY from what the tools return. If a tool fails, call google_search.
```

Without this, `llama3.2` often answers "Who is the CM of Karnataka?" from its old training data instead of searching. With a small model, **spelling out which tool to use for what** makes a big difference.

### The chat loop has no memory

```python
while True:
    user_query = input("\n🙎‍♂️: ")
    response = agent.invoke({"messages": [HumanMessage(user_query)]})
    print(response["messages"][-1].content)
```

Every `invoke` starts with **only** the new message. So:

```
🙎‍♂️: What's the weather in Bengaluru?
Bengaluru, India: 24°C, humidity 70%, wind 12 km/h
🙎‍♂️: And in Mysuru?
???  ← the agent has no idea what "And" refers to
```

That's what `03` fixes.

---

## 6. Memory: `InMemorySaver` + `thread_id` (`03_agent_with_memory.py`)

Two changes from `02`:

```python
from langgraph.checkpoint.memory import InMemorySaver

memory = InMemorySaver()

agent = create_agent(
    model=llm,
    tools=[get_weather, convert_currency, google_search],
    checkpointer=memory,                       # 1. give the agent a checkpointer
    system_prompt=...,
)

config = {"configurable": {"thread_id": "user1_varshan"}}

response = agent.invoke({"messages": [HumanMessage(user_query)]}, config)   # 2. pass the thread_id
```

| Piece | What it does |
|-------|--------------|
| **Checkpointer** (`InMemorySaver`) | After every step, saves the agent's state (all the messages) |
| **`thread_id`** | The name of one conversation. Same `thread_id` → the agent loads the old messages first and adds the new one to them |

So we still send **only the new message**. The checkpointer adds the history for us.

A real run (with the offline tools from `01`) shows the history growing:

| Call | `thread_id` | Messages in the state |
|------|-------------|-----------------------|
| "What time is it in Tokyo?" | `user1_varshan` | 4 (human, AI tool call, tool result, AI answer) |
| "And in London?" | `user1_varshan` | **8**: the 4 old ones + 4 new ones |
| "And in London?" | `user2` | 4: a **new** conversation, no history |

### One `thread_id` per conversation

In a real app, each user (or each chat window) gets their own `thread_id`, so one user's chat never leaks into another's. It's the same idea as the session IDs in a website.

You can look inside a thread any time:

```python
state = agent.get_state(config)
print(len(state.values["messages"]))
```

### Limits of `InMemorySaver`

- It lives in **RAM**: stop the program and every conversation is gone. To save to disk, use a database checkpointer like `SqliteSaver` (from `langgraph-checkpoint-sqlite`).
- The history **keeps growing**. Every message (including long Google results) is sent to the model on every turn, so long chats get slower and can go past the model's context window. Trimming or summarising old messages is covered with LangGraph.

> This replaces the old `ConversationBufferMemory` and `RunnableWithMessageHistory`. In LangChain v1, memory = a checkpointer.

---

## 7. Where Agents Break

| Problem | Example from this episode | What helps |
|---------|---------------------------|------------|
| **Wrong arguments** | `multiply(a=23, b=4)` for "23.5 times 4" | Print the messages, clear type hints, a bigger model |
| **Wrong tool / no tool** | Answering "Who is the CM?" from old knowledge | Clear docstrings + a system prompt that routes tools |
| **A tool raises an exception** | With no internet, `httpx.get` raises `ConnectTimeout` and the **whole agent crashes** | Catch errors inside the tool and return a message (`try/except httpx.HTTPError`) |
| **Small model, too many tools** | `llama3.2` gets less reliable as you add tools | Fewer, well-described tools, or a cloud model from [Episode 8](<../Episode 08/NOTES.md>) |
| **Endless loop** | The model keeps calling tools and never answers | LangGraph stops after a step limit and raises `GraphRecursionError`; set it with `config={"recursion_limit": 10}` |

---

## 8. What's Next

`create_agent()` hides the graph: a `model` node, a `tools` node and a loop. In **Episode 18** we open the box with **LangGraph**: state, nodes and edges, and we rebuild this exact agent ourselves.

---

## Exercise

1. In `01`, uncomment the `for message in response["messages"]` loop. Find the `AIMessage` with `tool_calls`. Did your model write `23.5` or `23`?
2. Change the `multiply` docstring to *"Multiply two numbers. Keep all decimals exactly as the user wrote them."* Run again. Does it fix the `23.5` problem?
3. In `02`, ask *"What's the weather in Mysuru?"*, then *"Convert 50 USD to INR"*, then *"Who is the current CM of Karnataka?"*. Which tool does each question use?
4. In `03`, say *"My name is ___"*, then ask *"What's my name?"*. Now change the `thread_id` and ask again. What does it forget?
5. Wrap the `httpx.get` calls in `get_weather` with `try/except httpx.HTTPError` and return `"Sorry, the weather service is not reachable."`. Turn off your Wi-Fi and ask for the weather: does the agent still crash?
6. Add your own tool (ideas: `get_cricket_score`, `get_news`, `get_joke`) and add a line for it in the system prompt.
