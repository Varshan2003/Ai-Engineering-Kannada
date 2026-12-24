import httpx

from typing import Literal

from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import START, END, StateGraph
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

llm = ChatOllama(model="llama3.2", temperature=0)

MAX_STEPS = 12       # safety limit: every step is an LLM call, and calls cost time and money
MAX_REVISIONS = 2    # after 2 reviews without approval, the human decides

@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia and return short summaries of the top 2 pages, e.g. 'Mysore Palace'."""
    if not query.strip():
        return "Please give a search query."
    response = httpx.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": 2,
                "prop": "extracts", "exintro": 1, "explaintext": 1, "format": "json"},
        headers={"User-Agent": "AI-Engineering-Course/1.0"},  # Wikipedia asks every app to name itself
        timeout=10,
    )
    if response.status_code != 200:
        return f"Wikipedia did not answer (status {response.status_code}). Try again in a minute."
    pages = response.json().get("query", {}).get("pages", {})
    return "\n\n".join(f"[{page['title']}]\n{page['extract']}" for page in pages.values()) or "No results."


# ---------- 2. The shared state: the team's notebook ----------

class TeamState(BaseModel):
    topic: str
    research: str = ""
    draft: str = ""
    feedback: str = ""
    reviewed: bool = False        # has the reviewer seen the LATEST draft?
    approved: bool = False        # did the reviewer approve it?
    human_approved: bool = False  # did YOU approve it?
    revisions: int = 0
    steps: int = 0
    next_agent: str = ""


# ---------- 3. The workers ----------

# Worker 1: the researcher, an agent with a tool (Episode 17), living inside one node
researcher_agent = create_agent(
    model=llm,
    tools=[search_wikipedia],
    system_prompt=(
        "You are a researcher. ALWAYS call search_wikipedia first. "
        "Then write 5 short bullet points of facts from the results. "
        "Use only facts from the search results. No introduction, only the bullet points."
    ),
)

def researcher(state: TeamState):
    result = researcher_agent.invoke({"messages": [HumanMessage(f"Research this topic: {state.topic}")]})
    return {"research": result["messages"][-1].content}


# Worker 2: the writer, an LLM with one job and no tools
WRITER_PROMPT = """You are a writer for a travel and culture blog.
Write a short blog post of about 120 words, using ONLY the research notes.
Give it a catchy title. Simple English, friendly tone.
If there is feedback, fix every point in it."""

def writer(state: TeamState):
    task = f"Topic: {state.topic}\n\nResearch notes:\n{state.research}"
    if state.feedback:
        task += f"\n\nYour previous draft:\n{state.draft}\n\nFeedback:\n{state.feedback}"
    draft = llm.invoke([SystemMessage(WRITER_PROMPT), HumanMessage(task)]).content
    return {"draft": draft, "reviewed": False, "approved": False}


# Worker 3: the reviewer, an LLM that fills a form
class Review(BaseModel):
    approved: bool = Field(description="true if the post is good enough to publish")
    feedback: str = Field(description="What to fix, in 1-3 short points. Empty if approved.")

REVIEWER_PROMPT = """You are a strict editor. Check the blog post against the research notes.
Approve it only if ALL of these are true:
- every fact in the post is in the research notes
- it has a title
- it is about 120 words (not more than 180)
Otherwise, do not approve, and say exactly what to fix."""

def reviewer(state: TeamState):
    task = f"Research notes:\n{state.research}\n\nBlog post:\n{state.draft}"
    review = llm.with_structured_output(Review).invoke([SystemMessage(REVIEWER_PROMPT), HumanMessage(task)])
    feedback = "" if review.approved else review.feedback
    return {"reviewed": True, "approved": review.approved, "feedback": feedback,
            "revisions": state.revisions + 1}


def human(state: TeamState):
    answer = interrupt({"draft": state.draft, "reviewer_feedback": state.feedback})
    if answer.strip().lower() in ("yes", "y", "ok", "publish"):
        return {"human_approved": True}
    # Your feedback goes to the writer, and the team gets a fresh 2 tries
    return {"feedback": f"The human editor says: {answer}", "reviewed": True, "approved": False,
            "revisions": 0}


