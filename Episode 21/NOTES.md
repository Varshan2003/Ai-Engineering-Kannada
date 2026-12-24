# Episode 21 — Notes: Multi-Agent Systems

| File | What it shows |
|------|---------------|
| [01_blog_team.py](01_blog_team.py) | **Project:** a blog team. A supervisor sends work to a researcher, a writer and a reviewer, and **you** give the final yes before anything is published. |

Until now, **one** agent did everything. In this episode we split the work between a **team of agents**, each with one job, connect them with LangGraph, and keep a **human in the loop**.

---

## 1. Run It

Ollama must be running with `llama3.2`, and you need internet (the researcher calls the Wikipedia API). From the main course folder:

```bash
source .venv/bin/activate
pip install -qU langchain langchain-ollama langgraph httpx
ollama pull llama3.2
python "Episode 21/01_blog_team.py"
```

Type a topic, such as `Mysore Palace`, `Hampi` or `Jog Falls`. When the draft is ready, the program stops and asks you:

```
Publish? Type 'yes', or what to change:
```

Type `yes` to publish, or type feedback like `make it shorter` to send it back to the writer.

---

## 2. Why More Than One Agent?

One agent with one prompt works well for small jobs. It starts to fail when the job gets big:

| Problem with one big agent | How a team fixes it |
|----------------------------|---------------------|
| One long prompt with many rules, and the LLM forgets some | Each agent gets a short prompt for **one** job |
| Many tools, and the LLM picks the wrong one | Each agent gets only the tools **it** needs |
| Hard to tell which part went wrong | You can see and test each agent on its own |

It's the same in a newspaper office: a reporter, a writer and an editor each do one job well, and the chief editor decides who works next.

---

## 3. The Big Picture

```
                         START
                           │
                           ▼
        ┌─────────────► supervisor ◄─────────────┐
        │          (decides who works next)      │
        │         ┌────────┼─────────┬────────┐  │
        │         ▼        ▼         ▼        ▼  │
        │   researcher  writer   reviewer   human│
        │         │        │         │        │  │
        └─────────┴────────┴─────────┴────────┘──┘
                  everyone reports back
                           │
              supervisor: "finish" (only after your yes)
                           ▼
                          END
```

This shape is called **hub and spokes**. The supervisor is the hub. Every worker reports back to it.

| Who | Job | How it is built |
|-----|-----|-----------------|
| `supervisor` | Picks who works next | Plain Python rules |
| `researcher` | Finds 5 facts | `create_agent()` + the Wikipedia API tool |
| `writer` | Writes the post, and fixes it after feedback | LLM |
| `reviewer` | Replies `APPROVED`, or says what to fix | LLM |
| `human` | Gives the final yes, or feedback | **You**, through `interrupt()` |

---

## 4. Build It Step by Step

### Step 1: The tool, a live API

`search_wikipedia` calls Wikipedia's free API (no key needed) and returns short summaries of the top 2 pages. Wikipedia asks every app to send a `User-Agent` header with its name.

### Step 2: The shared state, the team's notebook

The agents **never talk to each other directly**. They read and write one shared state:

```python
class TeamState(BaseModel):
    topic: str
    research: str = ""        # the researcher writes this
    draft: str = ""           # the writer writes this
    feedback: str = ""        # the reviewer or you write this
    approved: bool = False    # the reviewer says the draft is good
    published: bool = False   # you said yes
    reviews: int = 0
    next: str = ""            # the supervisor writes who works next
```

The researcher writes `research`, and the writer reads it. The reviewer writes `feedback`, and the writer reads that too.

### Step 3: The workers

**The researcher** is a whole agent inside one node:

```python
researcher_agent = create_agent(model=llm, tools=[search_wikipedia], system_prompt="...")

def researcher(state: TeamState):
    result = researcher_agent.invoke({"messages": [HumanMessage(state.topic)]})
    return {"research": result["messages"][-1].content}
```

The Episode 17 agent loop (think → call the tool → read the result → answer) runs **inside** the node. The graph only sees the final answer.

**The writer** writes the post from the facts. If there is feedback, it gets its last draft and the feedback, and fixes it. Then it **clears** `feedback`, because that feedback is now done.

**The reviewer** replies `APPROVED`, or one line about what to fix:

```python
answer = llm.invoke(task).content
if "APPROVED" in answer.upper():
    return {"approved": True, "reviews": state.reviews + 1}
return {"feedback": answer, "reviews": state.reviews + 1}
```

After `MAX_REVIEWS = 2` reviews, it stops checking and lets you decide, so the writer and the reviewer can't argue forever.

### Step 4: The human, with `interrupt()`

```python
def human(state: TeamState):
    answer = interrupt(state.draft)
    if answer.strip().lower() in ("yes", "y"):
        return {"published": True}
    return {"feedback": answer, "approved": False, "reviews": 0}
```

| Line | What happens |
|------|--------------|
| `interrupt(state.draft)` | The graph **pauses** here and hands the draft to our program |
| `app.invoke(...)` returns | The result has an `__interrupt__` key with the draft in it |
| `Command(resume=answer)` | We restart the graph. `interrupt()` now **returns** your answer |
| `yes` | `published = True`, and the supervisor finishes |
| Anything else | Your words become `feedback`, so the supervisor sends them to the writer |

**The checkpointer:** a paused graph must **save** its state while it waits for you, so `interrupt()` needs one:

```python
app = graph.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "blog-1"}}
```

The `thread_id` tells LangGraph **which** paused run to resume, the same idea as the chatbot memory in [Episode 19](<../Episode 19/>).

**The loop that talks to you:**

```python
result = app.invoke({"topic": topic}, config=config)

while "__interrupt__" in result:                   # the graph is waiting for you
    print(result["__interrupt__"][0].value)        # the draft
    answer = input("Publish? Type 'yes', or what to change: ")
    result = app.invoke(Command(resume=answer), config=config)
```

**Why a human?** Publishing is hard to undo, and the LLM reviewer can be wrong. Anything that goes out to the world (posting, paying, sending an email) should get a human yes.

### Step 5: The supervisor

```python
def supervisor(state: TeamState):
    if not state.research:
        who = "researcher"
    elif state.published:
        who = "finish"
    elif not state.draft or state.feedback:
        who = "writer"        # no draft yet, or someone asked for changes
    elif not state.approved:
        who = "reviewer"
    else:
        who = "human"
    return {"next": who}
```

Read it top to bottom, like a manager looking at the notebook: no research? → researcher. You said yes? → finish. No draft, or changes asked for? → writer. Not approved? → reviewer. Approved? → ask the human.

**Why plain Python and not an LLM?** For a team with a clear order, rules are fast, free and never wrong. We tried an LLM supervisor with `llama3.2`: it sometimes sent the draft back to the writer again and again, and never to the reviewer. In big systems, with many workers and no clear order, a strong LLM supervisor makes sense (see Try It Yourself).

### Step 6: Connect everything

```python
graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route, ["researcher", "writer", "reviewer", "human", END])
for worker in ["researcher", "writer", "reviewer", "human"]:
    graph.add_edge(worker, "supervisor")
```

The only conditional edge is from the supervisor. Every worker, including the human, has a normal edge **back** to the supervisor. That loop is what makes it a team.

**One safety line:** `num_predict=512` stops every LLM answer at 512 tokens. A blog post needs about 200. In our tests, `llama3.2` once wrote over 5,000 tokens without stopping, and the program looked frozen.

---

## 5. What Happens When You Run It

```
Topic (e.g. Mysore Palace): Hampi
   supervisor -> researcher
   supervisor -> writer
   supervisor -> reviewer
   supervisor -> human

**Uncovering the Ancient Secrets of Hampi**
...
Publish? Type 'yes', or what to change: Make it shorter, under 80 words
   supervisor -> writer        ◄── your feedback goes to the writer
   supervisor -> reviewer      ◄── the new draft is checked again
   supervisor -> human         ◄── and comes back to you

Publish? Type 'yes', or what to change: yes
   supervisor -> finish

✅ Published!
```

---

## 6. The Cost of a Team

| | One agent | Our team |
|---|---|---|
| LLM calls for one blog post | ~2 | ~4 (more with each round of feedback) |
| Time | Fast | Slower |
| Debugging | One prompt to fix | Several prompts, and how they work together |
| Quality on big jobs | Gets confused | Each part does its one job better |

**Rule of thumb:** start with one agent. Move to a team only when one agent clearly fails.

### Other team shapes

| Pattern | Who decides the order | Example |
|---------|----------------------|---------|
| **Pipeline** | Fixed in code: A → B → C | Research → write, always |
| **Supervisor** (our project) | A manager node | Our blog team |
| **Handoff** | Each agent passes the work on, with no manager | A support bot passes you from "billing" to "technical" |

---

## 7. Try It Yourself

1. **Easy:** change the writer's prompt to write an Instagram caption instead of a blog post.
2. **Medium:** make the reviewer stricter (for example, "must mention the year it was built") and watch the feedback loop run.
3. **Hard:** add a `translator` worker that translates the post into Kannada **after** your yes. Add a field to the state, a rule to the supervisor, and the node and its edge back.
4. **Challenge:** replace the supervisor's rules with an LLM that picks who works next (a structured-output form with `Literal["researcher", "writer", "reviewer", "human", "finish"]`, like Episode 20). How often does `llama3.2` pick wrong?
