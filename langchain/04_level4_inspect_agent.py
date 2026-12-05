from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain.agents import create_agent


# ============================================================
# TOOLS
# ============================================================
@tool
def multiply_numbers(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


@tool
def is_even(number: int) -> bool:
    """Check whether a number is even."""
    return number % 2 == 0


# ============================================================
# MODEL
# ============================================================

model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# ============================================================
# AGENT
# ============================================================

agent = create_agent(
    model=model,
    tools=[multiply_numbers, is_even]
)


# ============================================================
# RUN AGENT
# ============================================================

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content":
                "Calculate 7 multiplied by 8 and tell me "
                "whether the result is even."
        }
    ]
})


# ============================================================
# INSPECT MESSAGES
# ============================================================

for message in result["messages"]:
    print("\n--------------------------------")
    print("MESSAGE TYPE:", type(message).__name__)
    print("CONTENT:", message.content)

    if hasattr(message, "tool_calls") and message.tool_calls:
        print("TOOL CALLS:", message.tool_calls)


"""
HumanMessage
    │
    │ User question
    ↓
AIMessage
    │
    │ tool_call:
    │ multiply_numbers(7, 8)
    ↓
ToolMessage
    │
    │ result = 56
    ↓
AIMessage
    │
    │ tool_call:
    │ is_even(56)
    ↓
ToolMessage
    │
    │ result = True
    ↓
AIMessage
    │
    │ final answer
    ↓
"7 × 8 = 56, and 56 is even."
"""