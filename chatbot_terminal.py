import json
import random
import pickle

from model.vectorizer import load_vectorizer
from model.model import encode_labels
from model.dataset_loading import load_data_from_local

from core.entity_extractor import extract_entities, get_user_data
from core.responder import get_response, load_intents
from core.gpt_handler import build_prompt, query_gpt
from core.intent_predictor import predict_intent
from core.entity_extractor import load_entities


# ========== GLOBAL MEMORY ==========
chat_history = []


# ========== MAIN CHAT FUNCTION ==========

def chat():
    print("Chatbot is ready! Type 'exit' to quit.\n")

    # Load resources
    intents = load_intents()
    entities_config = load_entities()
    vectorizer = load_vectorizer("vectorizer.pkl")

    with open("svm_model.pkl", "rb") as f:
        model = pickle.load(f)

    texts, labels, _ = load_data_from_local()
    _, label_encoder = encode_labels(labels)

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            print("Chatbot: Goodbye!")
            break

        # 1. Extract entities (name, age, city)
        entity_response = extract_entities(user_input, entities_config)
        if entity_response:
            print(f"Chatbot: {entity_response}\n")
            chat_history.append({"role": "user", "content": user_input})
            chat_history.append({"role": "assistant", "content": entity_response})
            continue

        # 2. Try Mistral for main response
        messages = build_prompt(user_input, chat_history)
        gpt_response = query_gpt(messages)

        if gpt_response:
            print(f"Chatbot: {gpt_response}\n")
            chat_history.append({"role": "user", "content": user_input})
            chat_history.append({"role": "assistant", "content": gpt_response})
            continue

        # 3. Fallback to ML-based response
        print("[Fallback to ML Model]")
        predicted_intent = predict_intent(user_input, vectorizer, model, label_encoder)
        response = get_response(predicted_intent, intents, get_user_data())
        print(f"Chatbot: {response}\n")
        chat_history.append({"role": "user", "content": user_input})
        chat_history.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    chat()
