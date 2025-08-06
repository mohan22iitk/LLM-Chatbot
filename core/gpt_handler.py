import requests
from config import PERSONA, MAX_HISTORY


OLLAMA_MODEL = "mistral"  

def build_prompt(user_input, chat_history):
    """
    Builds a full conversation prompt using persona, chat history, and user input.
    """
    messages = [{"role": "system", "content": PERSONA}]
    messages.extend(chat_history[-MAX_HISTORY:])
    messages.append({"role": "user", "content": user_input})
    return messages

def query_gpt(messages):
    """
    Sends the prompt to Ollama's local API and returns the response.
    """
    try:
        # Build prompt text as Ollama expects a plain string prompt
        full_prompt = "\n".join(
            [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
        ) + "\nAssistant:"

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": full_prompt,
                "stream": False
            }
        )
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()

    except Exception as e:
        print("[OLLAMA ERROR]:", e)
        return None
