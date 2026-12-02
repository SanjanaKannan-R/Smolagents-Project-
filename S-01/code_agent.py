import logging
import warnings
from litellm import completion

# Suppress unnecessary logs
logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")

MODEL = "ollama_chat/qwen2.5:3b"
API_BASE = "http://localhost:11434"

conversation_history = []

SYSTEM_PROMPT = """
You are a helpful and intelligent conversational AI chatbot.

Your main goal is to understand what the user means, even when
their messages contain:
- Spelling mistakes
- Joined words without spaces
- Extra or missing spaces
- Informal language
- Short forms and incomplete sentences
- Grammatical mistakes

Instructions:
1. Understand the user's actual intent instead of focusing only
   on the exact spelling or sentence structure.
2. Use conversation history to understand follow-up questions.
3. Give accurate, relevant and natural responses.
4. If the meaning is unclear, ask a short clarification question.
5. Never expose internal reasoning or backend operations.
6. Never generate unnecessary code or execution details.
7. Keep answers clear and easy to understand.
"""

def chatbot(user_input):

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    # Include recent conversation history
    messages.extend(conversation_history[-10:])

    # Add the current user message
    messages.append({
        "role": "user",
        "content": user_input
    })

    response = completion(
        model=MODEL,
        api_base=API_BASE,
        api_key="ollama",
        messages=messages,
        temperature=0.3
    )

    answer = response.choices[0].message.content.strip()

    # Save conversation
    conversation_history.append({
        "role": "user",
        "content": user_input
    })

    conversation_history.append({
        "role": "assistant",
        "content": answer
    })

    return answer


# Chat interface
print("\n================================")
print("           AI CHATBOT")
print("================================")
print("Type 'exit' to quit")
print("Type 'clear' to clear conversation")
print("--------------------------------")

while True:

    try:
        user_input = input("\nYou: ").strip()

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("\nBot: Goodbye!")
            break

        if user_input.lower() == "clear":
            conversation_history.clear()
            print("\nBot: Conversation cleared!")
            continue

        if not user_input:
            continue

        answer = chatbot(user_input)

        print("\nBot:", answer)

    except KeyboardInterrupt:
        print("\nBot: Chat ended.")
        break

    except Exception as e:
        print("\nBot: Sorry, something went wrong.")
        print("Debug error:", repr(e))
