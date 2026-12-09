import os
import httpx

from langchain.tools import tool
from langchain_ollama import ChatOllama
from langchain.messages import HumanMessage
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from dotenv import load_dotenv

load_dotenv()

@tool
def get_weather(city: str) -> str:
    """Get the current weather in a city, e.g. 'Bengaluru' or 'Tokyo'."""
    geo = httpx.get("https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": city, "count": 1}, timeout=10).json()
    if not geo.get("results"):
        return f"Sorry, I couldn't find a city called {city}."
    place = geo["results"][0]

    weather = httpx.get("https://api.open-meteo.com/v1/forecast",
                        params={"latitude": place["latitude"], "longitude": place["longitude"],
                                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m"},
                        timeout=10).json()["current"]
    return (f"{place['name']}, {place.get('country', '')}: {weather['temperature_2m']}°C, "
            f"humidity {weather['relative_humidity_2m']}%, wind {weather['wind_speed_10m']} km/h")


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert money between currencies using today's exchange rate, e.g. 100 USD to INR."""
    response = httpx.get("https://api.frankfurter.dev/v1/latest",
                         params={"amount": amount, "from": from_currency.upper(),
                                 "to": to_currency.upper()},
                         timeout=10)
    if response.status_code != 200:
        return f"Sorry, I couldn't convert {from_currency} to {to_currency}."
    data = response.json()
    converted = data["rates"][to_currency.upper()]
    return f"{amount} {from_currency.upper()} = {converted} {to_currency.upper()} (rate date: {data['date']})"


@tool
def google_search(query: str) -> str:
    """Search Google. Use this for anything current or recent: who holds a position NOW
    (CM, PM, CEO, captain), news, latest events, prices, scores - and whenever another tool fails."""
    api_key = os.getenv("serp_api_key")
    if not api_key:
        return "Google search is not set up: serp_api_key is missing from .env."
    response = httpx.get("https://serpapi.com/search",
                         params={"engine": "google", "q": query, "num": 5, "api_key": api_key},
                         timeout=20)
    if response.status_code != 200:
        return f"Sorry, Google search failed (status {response.status_code})."
    data = response.json()

    lines = []
    if "answer_box" in data:
        box = data["answer_box"]
        answer = box.get("answer") or box.get("snippet") or box.get("result")
        if answer:
            lines.append(f"Answer: {answer}")
    for result in data.get("organic_results", [])[:5]:
        lines.append(f"- {result['title']}: {result.get('snippet', '')} ({result['link']})")
    return "\n".join(lines) or f"No Google results for {query}."



llm = ChatOllama(model="llama3.2", temperature=0)

question = "What's the current time in Japan"

messages = [HumanMessage(question)]

memory = InMemorySaver()

agent = create_agent(
    model = llm,
    tools= [get_weather, convert_currency, google_search],
    checkpointer=memory,
    system_prompt=(
        "You are a helpful assistant with tools. Pick the tool like this:\n"
        "- Weather -> get_weather\n"
        "- Money conversion -> convert_currency\n"
        "- Anything current or recent (who is the CM/PM/CEO now, news, latest events) -> google_search\n"
        "- Facts about people, places or things -> google_search\n"
        "Your own knowledge is OUT OF DATE. Never answer from memory. "
        "Answer ONLY from what the tools return. If a tool fails, call google_search. "
        "Keep answers short."
    )
)

config = {"configurable": {"thread_id": "user1_varshan"}}

while True:
    user_query = input("\n🙎‍♂️: ")

    response = agent.invoke({"messages": [HumanMessage(user_query)]}, config)

    print(response["messages"][-1].content)




