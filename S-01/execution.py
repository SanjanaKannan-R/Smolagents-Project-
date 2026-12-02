
from smolagents import CodeAgent, LiteLLMModel, tool

model = LiteLLMModel(
    model_id="ollama_chat/qwen2.5:3b",
    api_base="http://localhost:11434",
    api_key="ollama",
    temperature=0.1
)

@tool
def calculate_subtotal(
    price1: float,
    price2: float,
    price3: float
) -> float:
    """Calculate the subtotal of three items.

    Args:
        price1: Price of the first item.
        price2: Price of the second item.
        price3: Price of the third item.
    """
    return price1 + price2 + price3

@tool
def apply_discount(
    subtotal: float,
    discount_percent: float
) -> float:
    """Apply a percentage discount to a subtotal.

    Args:
        subtotal: Total price before discount.
        discount_percent: Discount percentage to apply.
    """
    discount = subtotal * discount_percent / 100
    return subtotal - discount

agent = CodeAgent(
    tools=[calculate_subtotal, apply_discount],
    model=model,
    max_steps=5,
    verbosity_level=2
)

# Multi-step task
task = """
A customer purchases three items:
Item 1 = Rs. 1200
Item 2 = Rs. 800
Item 3 = Rs. 500

Calculate the subtotal using the calculate_subtotal tool.
Then apply a 10 percent discount using the apply_discount tool.

Show the subtotal, discount amount, and final payable amount.
Use both tools in the correct order.
"""

result = agent.run(task)

print("\n========== FINAL RESULT ==========")
print(result)
