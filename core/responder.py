import random
import json

def load_intents(path="data/Intent.json"):
    with open(path, "r") as f:
        data = json.load(f)
    return data["intents"]


def replace_placeholders(response: str, user_data: dict) -> str:
    for key, value in user_data.items():
        if value:
            for ph in [f"{{{key}}}", f"<{key.upper()}>", f"%%{key.upper()}%%"]:
                response = response.replace(ph, value)
    return response

def get_response(intent_name: str, intents: list, user_data: dict) -> str:
    for intent in intents:
        if intent["intent"].lower() == intent_name.lower():
            response = random.choice(intent["responses"])
            return replace_placeholders(response, user_data)
    return "Sorry, I don't understand."
