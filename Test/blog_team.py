import httpx

from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import START, END, StateGraph
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

# num_predict stops every answer at 512 tokens, so a small model can never write forever
llm = ChatOllama(model="llama3.2", temperature=0, num_predict=512)

MAX_REVIEWS = 2   # after 2 reviews, the reviewer lets you decide


# ---------- 1. The tool: a live API ----------

@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia and return short summaries of the top 2 pages, e.g. 'Mysore Palace'."""
    response = httpx.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": 2,
                "prop": "extracts", "exintro": 1, "explaintext": 1, "format": "json"},
        headers={"User-Agent": "AI-Engineering-Course/1.0"},  # Wikipedia asks every app to name itself
        timeout=10,
    )
    if response.status_code != 200:
        return "Wikipedia did not answer. Try again in a minute."
    pages = response.json().get("query", {}).get("pages", {})
    return "\n\n".join(page["extract"] for page in pages.values()) or "No results."


# ---------- 2. The shared state: the team's notebook ----------

class TeamState(BaseModel):
    topic: str
    research: str = ""        # the researcher writes this
    draft: str = ""           # the writer writes this
    feedback: str = ""        # the reviewer or you write this
    approved: bool = False    # the reviewer says the draft is good
    published: bool = False   # you said yes
    reviews: int = 0
    next: str = ""            # the supervisor writes who works next


# ---------- 3. The workers ----------

# The researcher: an agent with a tool (Episode 17), inside one node
researcher_agent = create_agent(
    model=llm,
    tools=[search_wikipedia],
    system_prompt="You are a researcher. Call search_wikipedia, then write 5 short "
                  "bullet points of facts from the results. Only the bullet points.",
)

def researcher(state: TeamState):
    result = researcher_agent.invoke({"messages": [HumanMessage(state.topic)]})
    return {"research": result["messages"][-1].content}


# The writer: writes the post, or fixes it using the feedback
def writer(state: TeamState):
    task = f"Write a blog post of about 120 words, with a title, using ONLY these facts:\n{state.research}"
    if state.feedback:
        task += f"\n\nYour last draft:\n{state.draft}\n\nFix this: {state.feedback}"
    draft = llm.invoke(task).content
    return {"draft": draft, "feedback": "", "approved": False}


# The reviewer: replies APPROVED, or says what to fix
def reviewer(state: TeamState):
    if state.reviews >= MAX_REVIEWS:
        return {"approved": True}   # enough rounds: let the human decide

    task = (f"Facts:\n{state.research}\n\nBlog post:\n{state.draft}\n\n"
            "Is every fact in the post from the facts list, and is it about 120 words with a title? "
            "If yes, reply only APPROVED. If not, say in one line what to fix.")
    answer = llm.invoke(task).content
    if "APPROVED" in answer.upper():
        return {"approved": True, "reviews": state.reviews + 1}
    return {"feedback": answer, "reviews": state.reviews + 1}


# The human: YOU. interrupt() pauses the graph until you answer.
def human(state: TeamState):
    answer = interrupt(state.draft)
    if answer.strip().lower() in ("yes", "y"):
        return {"published": True}
    return {"feedback": answer, "approved": False, "reviews": 0}


# ---------- 4. The supervisor: decides who works next ----------

def supervisor(state: TeamState):
    if not state.research:
        next = "researcher"
    elif state.published:
        next = "finish"
    elif not state.draft or state.feedback:
        next = "writer"        # no draft yet, or someone asked for changes
    elif not state.approved:
        next = "reviewer"
    else:
        next = "human"
    print(f"   supervisor -> {next}")
    return {"next": next}


def route(state: TeamState):
    return END if state.next == "finish" else state.next


# ---------- 5. The graph: a hub and spokes ----------

graph = StateGraph(TeamState)
graph.add_node("supervisor", supervisor)
graph.add_node("researcher", researcher)
graph.add_node("writer", writer)
graph.add_node("reviewer", reviewer)
graph.add_node("human", human)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route, ["researcher", "writer", "reviewer", "human", END])
for worker in ["researcher", "writer", "reviewer", "human"]:
    graph.add_edge(worker, "supervisor")   # every worker reports back

app = graph.compile(checkpointer=InMemorySaver())   # interrupt() needs a checkpointer


# ---------- 6. Run the team ----------

config = {"configurable": {"thread_id": "blog-1"}}
topic = input("Topic (e.g. Mysore Palace): ")

result = app.invoke({"topic": topic}, config=config)

while "__interrupt__" in result:   # the graph is paused at the human node
    print("\n" + result["__interrupt__"][0].value)
    answer = input("\nPublish? Type 'yes', or what to change: ")
    result = app.invoke(Command(resume=answer), config=config)

print("\n✅ Published!")
