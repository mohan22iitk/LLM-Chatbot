import streamlit as st
import pickle

from core.entity_extractor import extract_entities, load_entities, get_user_data
from core.responder import get_response, load_intents
from core.gpt_handler import build_prompt, query_gpt

from model.vectorizer import load_vectorizer
from model.model import load_model, encode_labels
from model.dataset_loading import load_data_from_local

# ------------ Chat history and session state initialization ------------
if "user_data" not in st.session_state:
    st.session_state.user_data = {}
if "history" not in st.session_state:
    st.session_state.history = []

# ------------ Page setup ------------
st.set_page_config(page_title="Chatbot", layout="centered")
st.title("waveX")

# ------------ Sidebar (Profile + Clear) ------------
with st.sidebar:
    st.header("👤 Profile")
    st.write(f"**Name:** {st.session_state.user_data.get('name', '—')}")
    st.write(f"**Age:** {st.session_state.user_data.get('age', '—')}")
    st.write(f"**City:** {st.session_state.user_data.get('city', '—')}")


    if st.button("🗑️ Clear Chat"):
        st.session_state.history.clear()
        # st.session_state.chat_history.clear()
        st.session_state.user_data.clear()
        st.rerun()

# ------------ Load models and resources ------------
vectorizer = load_vectorizer("vectorizer.pkl")
svm_model = load_model("svm_model.pkl")
texts, labels, intents = load_data_from_local()
_, label_encoder = encode_labels(labels)
entities_config = load_entities()

# ------------ Display previous messages ------------
for msg in st.session_state.history:
    st.chat_message(msg["role"]).markdown(msg["content"])

# ------------ Chat input and processing ------------
user_input = st.chat_input("Ask me anything...")

if user_input:
    st.chat_message("user").markdown(user_input)

    # Step 1: Entity extraction
    entity_response = extract_entities(user_input, entities_config)
    if entity_response:
        st.chat_message("assistant").markdown(entity_response)
        st.session_state.history.append({"role": "user", "content": user_input})
        st.session_state.history.append({"role": "assistant", "content": entity_response})
        st.rerun()
    else:
        response = None

        # Step 2: GPT/Ollama first
        messages = build_prompt(user_input, st.session_state.history)
        response = query_gpt(messages)

        # Step 3: ML fallback
        if not response:
            X = vectorizer.transform([user_input.lower()])
            predicted = svm_model.predict(X)
            intent = label_encoder.inverse_transform(predicted)[0]
            response = get_response(intent, intents, get_user_data())

        # Final response output
        st.chat_message("assistant").markdown(response)
        st.session_state.history.append({"role": "user", "content": user_input})
        st.session_state.history.append({"role": "assistant", "content": response})
