
from smolagents import LiteLLMModel

def get_model():
    model = LiteLLMModel(
        model_id="ollama_chat/qwen2.5:3b",
        api_base="http://localhost:11434",
        api_key="ollama",
        temperature=0.2
    )
    return model
