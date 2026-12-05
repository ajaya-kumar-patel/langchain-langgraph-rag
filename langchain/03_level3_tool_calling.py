from langchain_core.tools import tool
from langchain_ollama import ChatOllama


@tool
def multiply_numbers(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


@tool
def is_even(number: int) -> bool:
    """Check whether a number is even."""
    return number % 2 == 0

model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

model_with_tools = model.bind_tools(
    [multiply_numbers, is_even]
)

response = model_with_tools.invoke(
    "Is 10 an even number?"
)

print(response)
print("\n\n", response.tool_calls)

# For learning purposes, let's manually execute the tool call.
tool_call = response.tool_calls[0]
result = is_even.invoke(tool_call["args"])
print("\n\n",result)


