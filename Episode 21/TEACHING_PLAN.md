# Episode 21: Teaching Plan, Multi-Agent Systems

This is the teacher's guide for recording the episode. Students use [NOTES.md](NOTES.md).

**Program:** one file, [01_blog_team.py](01_blog_team.py) (about 145 lines)
**Length:** about 45–50 minutes
**Before you record:** open the Ollama app (or run `ollama serve`), activate the course `.venv`, run the program once so the model is loaded, and check the internet works (the researcher calls Wikipedia).

---

## What students must take away

By the end, a student should be able to say:

1. **Why** a team of agents beats one big agent for big jobs, and **when not** to use one
2. Agents in LangGraph **don't talk to each other**. They share one **state**.
3. An agent can live **inside a node**, so a `create_agent()` agent becomes one team member.
4. The **supervisor pattern**: one manager node, workers that report back, a loop
5. **Human in the loop**: `interrupt()` pauses the graph, and `Command(resume=...)` continues it. Nothing goes out without a human yes.
6. Teams **cost more**: more LLM calls, slower, harder to debug

If they remember only one line: **"Each agent does one job. The state connects them. The human has the final say."**

---

## Episode flow

| # | Section | Time | Show |
|---|---------|------|------|
| 1 | Hook: the demo first | 4 min | Run the program and give feedback live |
| 2 | Recap: what we already know | 3 min | Whiteboard |
| 3 | Why more than one agent? | 5 min | Whiteboard |
| 4 | The big picture | 3 min | Diagram page |
| 5 | Build it: tool, state, workers | 12 min | Live code |
| 6 | Human in the loop | 10 min | Live code + demo |
| 7 | The supervisor and the graph | 6 min | Live code |
| 8 | Costs and other patterns | 4 min | Table |
| 9 | Recap, homework, next episode | 3 min | — |

---

## 1. Hook: the demo first (4 min)

Run the program with **Mysore Palace** before explaining anything.

1. Point at the `supervisor -> ...` lines: "Watch the manager hand out the work."
2. When it asks *"Publish?"*, **don't** type yes. Type: `Make it shorter, under 80 words, and end with a question to the reader`
3. Show the new, shorter draft coming back to you. Then type `yes`.

**Say:** "Till now we built one agent. Today we build a **team**: a researcher, a writer, an editor and a manager. And **you** are on the team too: nothing gets published without your yes."

---

## 2. Recap: what we already know (3 min)

| Today we use | Learned in |
|--------------|------------|
| `create_agent()` with a tool | Episode 17 |
| State, nodes, edges, `add_conditional_edges` | Episode 19 |
| Checkpointer + `thread_id` | Episode 19 |
| A router function that returns a node name | Episode 20 |

**The only new thing:** `interrupt()` and `Command(resume=...)`.

**Say:** "Nothing new to install. Today is about **how to combine** what you know."

---

## 3. Why more than one agent? (5 min)

**Analogy:** a newspaper office. A reporter, a writer and an editor each do one job, the chief editor decides who works next, and the owner signs off before printing.

**Draw on the whiteboard:**

```
ONE BIG AGENT                    A TEAM
┌──────────────────┐        researcher  writer  reviewer  human
│ 30 rules         │             ▲        ▲        ▲        ▲
│ 10 tools         │             └────── supervisor ────────┘
│ forgets things   │
└──────────────────┘
```

**The 3 problems with one big agent:**
1. A long prompt with many rules, and the LLM forgets some
2. Many tools, and it picks the wrong one
3. When it fails, you can't tell which part failed

**Important:** say "start with one agent, and move to a team only when one agent fails".

---

## 4. The big picture (3 min)

Show the diagram page (hub and spokes). **Say:** "The supervisor is the hub. Every worker reports back to it. Even the human is just one more node."

---

## 5. Build it: tool, state, workers (12 min)

Live code `01_blog_team.py` from the top:

| Step | Code | What to say |
|------|------|-------------|
| a | `num_predict=512` | "A safety cap. Small models sometimes never stop writing. When I tested this, `llama3.2` once wrote 5,000+ tokens and the program looked frozen." |
| b | `search_wikipedia` | "A live API. No key needed. Wikipedia asks every app to send a `User-Agent`." Open the URL in a browser to show the JSON. |
| c | `TeamState` | **The key idea.** "The agents never talk to each other. The researcher writes `research`, the writer reads it. Read the comments: each field says who writes it." |
| d | `researcher` | "Episode 17's agent, unchanged. A whole agent runs **inside one node**." |
| e | `writer` | "No tools. It fixes the draft when there is feedback, then **clears** `feedback`, because that job is done." |
| f | `reviewer` | "Replies `APPROVED` or one line to fix. After 2 reviews it lets the human decide, so the writer and reviewer can't argue forever." |

---

## 6. Human in the loop (10 min)

**Start with the why:** "Publishing is hard to undo. The reviewer is an LLM, and it can be wrong. Anything that goes out to the world (posting, paying, sending an email) should get a human yes."

| Step | Code | What to teach |
|------|------|---------------|
| 1 | `answer = interrupt(state.draft)` | "The graph **pauses** right here, hands the draft to our program and waits." |
| 2 | The `yes` check | `yes` → `published = True`. Anything else becomes `feedback`, so it goes to the writer. |
| 3 | `InMemorySaver()` + `thread_id` | "A paused graph must **save** its state while it waits. The `thread_id` says which paused run to resume." Link to the Episode 19 chatbot memory. |
| 4 | The `while "__interrupt__" in result` loop | "`invoke` comes back early with `__interrupt__`. We show the draft, ask you, and resume with `Command(resume=answer)`. Now `interrupt()` returns your answer." |

**Draw the timeline:**

```
invoke ──► researcher ► writer ► reviewer ► human ──┐ PAUSE (state saved)
you type "make it shorter"                          │
Command(resume=...) ──► writer ► reviewer ► human ──┘ PAUSE
you type "yes" ──► published = True ► finish ✅
```

**Demo:** run it, give feedback once, then say yes.

---

## 7. The supervisor and the graph (6 min)

| Step | Code | What to teach |
|------|------|---------------|
| 1 | `supervisor` | Read the `if / elif` lines out loud, like a manager reading the notebook. "No research? Researcher. You said yes? Finish. Changes asked for? Writer." |
| 2 | Why rules, not an LLM | "For a team with a clear order, rules are fast, free and never wrong. When I tried an LLM supervisor with `llama3.2`, it sometimes sent the draft back to the writer again and again. With many workers and no clear order, a strong LLM supervisor makes sense." That's the challenge exercise. |
| 3 | `route` + the graph | Only the supervisor has a conditional edge. Every worker, including `human`, has a normal edge **back**. "That loop is what makes it a team." |

---

## 8. Costs and other patterns (4 min)

Count the LLM calls for one run: researcher ×2 (decide + answer), writer ×1, reviewer ×1 → **about 4 calls**. Each round of your feedback adds 2 more. "One agent would take 2."

| Pattern | Who decides the order | Example |
|---------|----------------------|---------|
| Pipeline | Fixed in code | Research → write, always |
| Supervisor | A manager node | Our blog team |
| Handoff | Each agent passes the work on, with no manager | Support bot: billing → technical |

---

## 9. Recap, homework, next episode (3 min)

**Recap with the one-liner:** "Each agent does one job. The state connects them. The human has the final say."

**Homework** (from NOTES.md):
1. Easy: make the writer write an Instagram caption instead
2. Medium: make the reviewer stricter and watch the loop
3. Hard: add a `translator` worker that translates the post into Kannada after your yes
4. Challenge: replace the supervisor's rules with an LLM

**Tease Episode 22:** "Every tool so far worked only inside our own Python program. What if Claude Desktop, or any AI app, could use **our** tools? In the final episode we turn the Episode 20 movie booking agent into an MCP server, and Claude books the tickets."

---

## Common student mistakes

| Mistake | What happens | Fix |
|---------|--------------|-----|
| Ollama not running | `ConnectionError` or `Connection refused` | Open the Ollama app, or `ollama serve` |
| No internet | The researcher gets no facts, and the writer makes things up | Check the connection |
| Running Wikipedia many times quickly | `Wikipedia did not answer` | Wait a minute |
| Compiling without a checkpointer | `interrupt()` fails: there is nowhere to save the paused state | `graph.compile(checkpointer=InMemorySaver())` |
| Resuming without the same `config` | LangGraph can't find the paused run | Pass the same `thread_id` to both `invoke` calls |
| Resuming with `app.invoke(answer)` | It starts a **new** run instead of resuming | `app.invoke(Command(resume=answer), config=config)` |
| Writer doesn't clear `feedback` | The supervisor sends it to the writer forever | Return `"feedback": ""` from the writer |
| Forgetting the edge back to the supervisor | The graph ends after that worker | `graph.add_edge("translator", "supervisor")` |

---

## Quick quiz (for the end or the community post)

1. Do agents in our team send messages to each other? *(No, they share the state.)*
2. What does `interrupt()` do, and what does it return? *(It pauses the graph. After `Command(resume=...)`, it returns the human's answer.)*
3. Why does `interrupt()` need a checkpointer? *(The paused state must be saved while it waits.)*
4. Why does the writer clear `feedback`? *(So the supervisor knows the changes are done and sends the new draft to the reviewer.)*
5. When should you **not** build a multi-agent system? *(When one agent already works. Teams cost more calls and are harder to debug.)*
