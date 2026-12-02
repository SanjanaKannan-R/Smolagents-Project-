
from smolagents import CodeAgent, ToolCallingAgent, tool
from model_config import get_model

model = get_model()

@tool
def convert_temperature(celsius: float) -> float:
    """Convert Celsius to Fahrenheit.

    Args:
        celsius: Temperature in Celsius.
    """
    return (celsius * 9 / 5) + 32
code_agent = CodeAgent(
    tools=[convert_temperature],
    model=model,
    max_steps=5,
    verbosity_level=1
)

tool_agent = ToolCallingAgent(
    tools=[convert_temperature],
    model=model,
    max_steps=5,
    verbosity_level=1
)

task = "Convert 25 degrees Celsius to Fahrenheit using the available tool."

print("\n========== CODE AGENT ==========")
code_result = code_agent.run(task)
print("Result:", code_result)

print("\n========== TOOL CALLING AGENT ==========")
tool_result = tool_agent.run(task)
print("Result:", tool_result)
