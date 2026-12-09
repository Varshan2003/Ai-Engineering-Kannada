# Episode 16 — Notes: Tool Calling

These notes cover the theory behind the program in this folder:

| File | What it shows |
|------|---------------|
| [01_tool_calling.py](01_tool_calling.py) | Making tools, giving them to the model with `.bind_tools()`, and reading the model's **tool call** |

In Episode 15 we said an agent is **an LLM + tools + a loop + memory**. This episode is about the **tools**: how a model that can only write text can still ask for a Python function to be run.

```
                        tool descriptions
                     (name, description, args)
                               │
                               ▼
 "What is 23847 × 19.5?" ──► LLM ──► AIMessage
                                       content    = ''
                                       tool_calls = [{'name': 'multiply',
                                                      'args': {'a': 23847, 'b': 19.5}}]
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
   pip install -qU langchain langchain-ollama
   ```

| Package | Used for | First seen in |
|---------|----------|---------------|
| `langchain-ollama` | `ChatOllama` | Episode 4 |
| `langchain-core` | `@tool` (`from langchain_core.tools import tool`) | Episode 4 (installed with `langchain-ollama`) |
| `langchain` (v1) | `HumanMessage` (`from langchain.messages import HumanMessage`) | **New** |

> **`langchain_core` or `langchain`?** The current LangChain docs import from the `langchain` v1 package: `from langchain.tools import tool` and `from langchain.messages import HumanMessage`. These are the **same classes** as in `langchain_core`, so `from langchain_core.tools import tool` and `from langchain.tools import tool` give you exactly the same `@tool`.

No API key is needed.

---

## 2. The Problem: an LLM Can Only Write Text

| Question | Why the model can't answer it alone |
|----------|--------------------------------------|
| "What is 23847 × 19.5?" | It predicts digits that *look* right, it doesn't calculate. (`llama3.2` says **463,111.5**. The real answer is **465,016.5**) |
| "What time is it in Tokyo?" | It has no clock. Its knowledge stopped at its training date |

The fix: give the model **tools**, normal Python functions it can ask us to run.

---

## 3. Making a Tool with `@tool`

```python
from langchain_core.tools import tool

@tool
def multiply(a: float, b: float):
    """Multiply two numbers. Use this for any multiplication."""
    return a*b
```

`@tool` turns a normal function into a **tool object** the model can be told about:

| Part of your function | Becomes |
|-----------------------|---------|
| Function name `multiply` | Tool **name** |
| Docstring | Tool **description**: the model uses it to decide *when* to call the tool |
| Type hints `a: float, b: float` | The **input schema**: the arguments the model must fill in |

Uncomment the three `print` lines in the program to see it:

```python
print(multiply.name)          # multiply
print(multiply.description)   # Multiply two numbers. Use this for any multiplication.
print(multiply.args)          # {'a': {'title': 'A', 'type': 'number'}, 'b': {'title': 'B', 'type': 'number'}}
```

**The model never sees your code**, only this description. That's why both matter:

- **No docstring** → `@tool` refuses: `ValueError: Function must have a docstring if description not provided.`
- **No type hints** → `args` becomes `{'a': {'title': 'A'}, 'b': {'title': 'B'}}`, with no `"type"`, so the model doesn't know these should be numbers.

> Need a different name? `@tool("calculator")`. Need a different description? `@tool("calculator", description="...")`.

### A plain function works too

`get_current_time` in the program has **no** `@tool`:

```python
def get_current_time(city: str) -> str:
    """Get the current local time in a city, e.g. 'Tokyo' or 'Bengaluru'."""
    ...
```

It still works, because `.bind_tools()` accepts plain functions and builds the description the same way: name from the function name, description from the docstring, arguments from the type hints. This is what the model receives for it:

```json
{"type": "function",
 "function": {"name": "get_current_time",
              "description": "Get the current local time in a city, e.g. 'Tokyo' or 'Bengaluru'.",
              "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}}}
```

| | `@tool` function (`multiply`) | Plain function (`get_current_time`) |
|---|---|---|
| Works with `.bind_tools()` | ✅ | ✅ |
| Has `.name`, `.description`, `.args` | ✅ | ❌ (it's just a function) |
| Can run a tool call with `.invoke(tool_call)` | ✅ | ❌ |

So for anything beyond a quick test, use `@tool`.

---

## 4. Giving the Tools to the Model: `.bind_tools()`

```python
llm = ChatOllama(model="llama3.2", temperature=0)
llm_with_tools = llm.bind_tools([multiply, get_current_time])
```

`.bind_tools()` returns a **new model** that sends the tool descriptions along with every request. The original `llm` is unchanged and still has no tools.

`temperature=0` keeps the model's choices steady, which matters when it has to pick a tool and fill in exact numbers.

---

## 5. The Model's Reply: `tool_calls`

```python
messages = [HumanMessage(question)]
ai_msg = llm_with_tools.invoke(messages)
print(ai_msg)
```

The output (shortened):

```
content=''
tool_calls=[{'name': 'multiply', 'args': {'a': 23847, 'b': 19.5}, 'id': '17ced1c0-...', 'type': 'tool_call'}]
invalid_tool_calls=[]
usage_metadata={'input_tokens': 230, 'output_tokens': 19, 'total_tokens': 249}
```

What it means:

| Field | Meaning |
|-------|---------|
| `content=''` | **No text answer.** The model didn't answer the question |
| `tool_calls` | Instead, it asks: *"please run `multiply` with `a=23847`, `b=19.5`"* |
| `name` | Which tool to run (it picked `multiply`, not `get_current_time`, by reading the descriptions) |
| `args` | The arguments, as a dictionary, matching the schema from the type hints |
| `id` | A unique id for this request. The result we send back later must carry the same id |
| `invalid_tool_calls` | Tool calls the model wrote but LangChain couldn't parse (e.g. broken JSON) |
| `input_tokens: 230` | The question is only a few words, so most of these tokens are the **tool descriptions**. More tools means more tokens on every call |

To use it in code:

```python
for tool_call in ai_msg.tool_calls:
    print(tool_call["name"], tool_call["args"])
```

### The key idea

> **The model did not run anything.** It only wrote a structured request.
> **The model decides, your code does.**

This is the same idea as structured output in [Episode 7](<../Episode 07/NOTES.md>): the model fills in a schema instead of writing free text. With tool calling, the schema is "which function, with which arguments".

---

## 6. Choosing a Model for Tools

- The model must be trained for tool calling. `llama3.2` works for simple cases. Look for the **tools** tag on [ollama.com/search](https://ollama.com/search?c=tools).
- **Small models overuse tools.** Bind `multiply` to `llama3.2` and say *"Say hello to me."*, and you get `multiply(a=2, b=3)`: it made up a reason to use the only tool it had. Bigger models are much better at answering normally when no tool fits.
- A cloud model from [Episode 8](<../Episode 08/NOTES.md>) (Groq or Bedrock) is more reliable with many tools. `.bind_tools()` and `tool_calls` work the same way on every provider.

---

## 7. What's Next

Right now we have only the model's **request**. Nobody has run `multiply` yet, so the user still has no answer. The next steps:

1. **Our code runs the tool**: `multiply.invoke(tool_call)` runs the function and wraps the result in a `ToolMessage` with the matching `tool_call_id`
2. **Send it back** to the model in the message list (a new message role: `tool`)
3. The model writes the **final answer**: *"23847 × 19.5 = 465016.5"*

And when a question needs several tools one after another, we repeat this in a **loop**. That loop is an agent: **Episode 17** builds one with `create_agent()`.

---

## Exercise

1. Change the question to *"What time is it in Tokyo?"* Which tool does the model pick now? What are the `args`?
2. Ask *"Say hello to me."* Does the model still call a tool?
3. Add `@tool` to `get_current_time` and print its `.name`, `.description` and `.args`.
4. Remove the type hints from `multiply` and print `multiply.args`. What's missing?
5. Add a `get_weather(city: str)` function (a fake dictionary of cities → weather is fine), bind it, and ask *"What's the weather in Tokyo, and what time is it there?"* Print `ai_msg.tool_calls`. Does the model ask for both tools at once?
