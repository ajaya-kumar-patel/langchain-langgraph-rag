from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_ollama import ChatOllama


# -------------------------
# Tools
# -------------------------
@tool
def multiply_numbers(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


@tool
def is_even(number: int) -> bool:
    """Check whether a number is even."""
    return number % 2 == 0


tools = [multiply_numbers, is_even]
# -------------------------
# LLM
# -------------------------

model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

model_with_tools = model.bind_tools(tools)


# -------------------------
# User question
# -------------------------
question = "Is 20 an even number?"

messages = [
    HumanMessage(content=question)
]


# -------------------------
# First LLM call
# -------------------------
response = model_with_tools.invoke(messages)
messages.append(response)


# -------------------------
# Execute tool
# -------------------------
for tool_call in response.tool_calls:

    if tool_call["name"] == "is_even":
        result = is_even.invoke(
            tool_call["args"]
        )

    elif tool_call["name"] == "multiply_numbers":
        result = multiply_numbers.invoke(
            tool_call["args"]
        )

    else:
        raise ValueError(
            f"Unknown tool: {tool_call['name']}"
        )

    tool_message = ToolMessage(
        content=str(result),
        tool_call_id=tool_call["id"]
    )

    messages.append(tool_message)


# -------------------------
# Final LLM call
# -------------------------
final_response = model_with_tools.invoke(messages)

print(final_response.content)