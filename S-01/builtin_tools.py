import gradio as gr
import requests

from smolagents import (
    CodeAgent,
    DuckDuckGoSearchTool,
    VisitWebpageTool
)

from model_config import get_model
model = get_model()

search_tool = DuckDuckGoSearchTool(max_results=5)
visit_tool = VisitWebpageTool(max_output_length=10000)

agent = CodeAgent(
    tools=[search_tool, visit_tool],
    model=model,
    max_steps=5,
    verbosity_level=0
)

conversation = [
    {
        "role": "system",
        "content": "You are a helpful AI assistant. Answer clearly and simply."
    }
]

def general_response(message):

    conversation.append({
        "role": "user",
        "content": message
    })

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen2.5:3b",
            "messages": conversation,
            "stream": False
        },
        timeout=120
    )

    response.raise_for_status()

    answer = response.json()["message"]["content"]

    conversation.append({
        "role": "assistant",
        "content": answer
    })

    return answer

def chatbot(message, history):

    text = message.strip()
    lower_message = text.lower()

    greetings = [
        "hi", "hello", "hey",
        "good morning", "good afternoon",
        "good evening"
    ]

    if lower_message in greetings:
        return "Hello! I'm your AI Research Assistant. How can I help you?"

    if lower_message in ["thanks", "thank you"]:
        return "You're welcome! Feel free to ask me anything."

    research_keywords = [
        "latest", "recent", "current",
        "today", "news", "search",
        "find online", "website",
        "webpage", "research",
        "summarize this link"
    ]

    needs_research = any(
        keyword in lower_message
        for keyword in research_keywords
    )

    try:

        if needs_research:
            prompt = f"""
            You are an AI Research Assistant.

            Research the user's question using web search
            and webpage retrieval tools when necessary.

            User question: {text}
            """

            return str(agent.run(prompt))

        else:
            return general_response(text)

    except Exception as e:
        return f"Error: {e}"

demo = gr.ChatInterface(
    fn=chatbot,
    title="AI Research Assistant",
    description="Ask general questions or research topics using the web.",
    textbox=gr.Textbox(
        placeholder="Ask me anything...",
        container=False
    )
)

demo.launch()
