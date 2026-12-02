from langchain.tools import tool
from datetime import datetime
from zoneinfo import ZoneInfo
from langchain_ollama import ChatOllama
from langchain.messages import HumanMessage, AIMessage, ToolMessage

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

tools = [get_current_time, multiply]

llm_with_tools = llm.bind_tools(tools)

question = "What's the current time in Japan"

messages = [HumanMessage(question)]

print(llm_with_tools.invoke(messages))
ai_message = llm_with_tools.invoke(messages)
messages.append(ai_message)

tools = {"multiply": multiply, "get_current_time": get_current_time}
for tool in ai_message.tool_calls:
    func = tools[tool["name"]]
    result = func.invoke(tool["args"])
    messages.append(ToolMessage(content=str(result) , tool_call_id = tool["id"]))

print(llm_with_tools.invoke(messages).content)

