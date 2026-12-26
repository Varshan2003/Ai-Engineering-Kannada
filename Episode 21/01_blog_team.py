import httpx

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langchain.messages import HumanMessage
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from pydantic import BaseModel

llm = ChatOllama(model="llama3.2", temperature=0)

MAX_REVIEWS = 2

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

research_agent = create_agent(
    model=llm,
    tools = [search_wikipedia],
    system_prompt="You are a researcher. Call search_wikipedia, then write 5 short "
                  "bullet points of facts from the results. Only the bullet points."
)

class TeamState(BaseModel):
    topic: str
    research: str = ""
    draft: str = ""
    feedback: str = ""
    approved: bool = False
    published: bool = False
    reviews: int = 0
    next: str = ""

def researcher(state: TeamState):
    result = research_agent.invoke({"messages": [HumanMessage(state.topic)]})
    return {"research": result["messages"][-1].content}

def writer(state: TeamState):
    task = f"Write a blog post of about 120 words, with a title, using ONLY these facts:\n{state.research}"
    if state.feedback:
        task+=f"\n\n your last draft: {state.draft}. \n\n Fix This: {state.feedback}"
    draft = llm.invoke(task).content
    return {"draft": draft, "feedback": "", "approved": False}

def reviewer(state: TeamState):
    if state.reviews >= MAX_REVIEWS:
        return {"approved": True}
    task = (f"Facts:\n{state.research}\n\nBlog post:\n{state.draft}\n\n"
            "Is every fact in the post from the facts list, and is it about 120 words with a title? "
            "If yes, reply only APPROVED. If not, say in one line what to fix.")
    answer = llm.invoke(task).content
    if answer.strip().upper().startswith("APPROVED"):
        return {"approved": True, "reviews": state.reviews + 1}
    return {"feedback": answer, "reviews": state.reviews + 1}

def human(state: TeamState):
    answer = interrupt(state.draft)
    if answer.strip().lower() in ("yes", "y"):
        return {"published": True}
    return {"feedback": answer, "approved": False, "reviews": 0}


def supervisor(state: TeamState):
    if not state.research:
        next = "researcher"
    elif state.published:
        next = "finish"
    elif not state.draft or state.feedback:
        next = "writer"
    elif not state.approved:
        next = "reviewer"
    else:
        next = "human"
    print(f"supervisor -> {next}")
    return {"next": next}

def router(state: TeamState):
    return END if state.next == "finish" else state.next

graph = StateGraph(TeamState)
graph.add_node("supervisor", supervisor)
graph.add_node("researcher", researcher)
graph.add_node("writer", writer)
graph.add_node("reviewer", reviewer)
graph.add_node("human", human)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", router, ["researcher", "writer", "reviewer", "human", END])

for worker in ["researcher", "writer", "reviewer", "human"]:
    graph.add_edge(worker, "supervisor") 

app = graph.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "blog-1"}}

topic = input("Topic (e.g. Mysore Palace): ")

result = app.invoke({"topic": topic}, config=config)

while "__interrupt__" in result:
    print(f"\n {result["__interrupt__"][0].value}")
    answer = input("\n Publish?")
    result = app.invoke(Command(resume=answer), config=config)

print("Published")