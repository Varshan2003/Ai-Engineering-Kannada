from langchain.tools import tool
from datetime import datetime
from zoneinfo import ZoneInfo
from langchain_ollama import ChatOllama
from langchain.messages import HumanMessage
from langchain.agents import create_agent

@tool
def multiply(a: float, b: float):
    """Multiply two Numbers. use this for multiplication"""
    return a*b

# print(multiply.name)
# print(multiply.description)
# print(multiply.args)

CITY_TIMEZONES = {
    "bengaluru": "Asia/Kolkata",
    "tokyo": "Asia/Tokyo",
    "london": "Europe/London",
    "new york": "America/New_York",
}

@tool
def get_current_time(city: str) -> str:
    """Get the current local time in a city, e.g. 'Tokyo' or 'Bengaluru'."""
    timezone = CITY_TIMEZONES.get(city.lower())
    if timezone is None:
        return f"Sorry, I don't know the time zone for {city}."
    now = datetime.now(ZoneInfo(timezone))
    return now.strftime("%A %I:%M %p (UTC%z)")

llm = ChatOllama(model="llama3.2", temperature=0)

question = "What's the current time in Japan"

messages = [HumanMessage(question)]

agent = create_agent(
    model = llm,
    tools= [multiply, get_current_time],
    system_prompt= (
        "You are a helpful assistant. Use the multiply tool for any multiplication "
        "and the get_current_time tool when asked about the time in a city. "
        "Keep answers short."
    )
)

response = agent.invoke(
    {"messages": [HumanMessage("What time is it in Tokyo? Also, what is 23.5 times 4?")]}
)

# print(response)

# for message in response["messages"]:
#     print("\n\n")
#     print(message)

print(response["messages"][-1].content)


