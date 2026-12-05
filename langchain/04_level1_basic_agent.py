from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain.agents import create_agent


@tool
def is_even(number: int) -> bool:
    """Check whether a number is even."""
    return number % 2 == 0


model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


agent = create_agent(
    model=model,
    tools=[is_even]
)


result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "Is 20 an even number?"
        }
    ]
})

print(result)
print("\n")
print(result["messages"][-1].content)


# ============================================================
# IMPORTANT OBSERVATION: LEVEL 3 vs LEVEL 4
# ============================================================
#
# Level 3 — Manual Tool Calling:
#
# We manually manage the tool-calling loop:
#
#     LLM
#      ↓
#     tool_calls
#      ↓
#     Execute tool
#      ↓
#     ToolMessage
#      ↓
#     LLM
#      ↓
#     Final Answer
#
# Example:
#
#     for tool_call in response.tool_calls:
#         ...
#         result = tool.invoke(...)
#
#
# Level 4 — Agent:
#
# The Agent manages this loop automatically.
#
#     User
#      ↓
#     Agent
#      ↓
#     LLM decides tool
#      ↓
#     Tool executes
#      ↓
#     Result
#      ↓
#     LLM decides again
#      ↓
#     Final Answer
#
# We simply call:
#
#     agent.invoke(...)
#
# The Agent handles the tool-calling loop internally.
#
# REMEMBER:
#
# Level 3 → We manage the loop.
# Level 4 → Agent manages the loop.
# ============================================================