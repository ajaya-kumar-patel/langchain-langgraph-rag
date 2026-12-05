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
# TEST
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


print(result["messages"][-1].content)