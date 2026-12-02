
from smolagents import LiteLLMModel
model = LiteLLMModel(
    model_id="ollama_chat/qwen2.5:3b",
    api_base="http://localhost:11434",
    api_key="ollama",
    temperature=0.2
)
prompt = "Explain Artificial Intelligence in three sentences."

response = model.generate(prompt)
print("Prompt:", prompt)
print("\nLLM Response:")
print(response)
