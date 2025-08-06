import re
import random
import json
import streamlit as st
from core.responder import replace_placeholders


def load_entities(path="data/entities.json"):
    with open(path, "r") as f:
        return json.load(f)


def extract_entities(user_input, entities_config):
    for entity_type, entity_block in entities_config.items():
        patterns = entity_block.get("patterns", [])
        responses = entity_block.get("responses", [])

        for pattern in patterns:
            match = re.search(pattern, user_input, re.IGNORECASE)
            if match:
                value = match.group(1).strip().capitalize()

                entity_key_map = {"HUMAN": "name", "AGE": "age", "CITY": "city"}
                placeholder_key = entity_key_map.get(entity_type, entity_type.lower())

                # Store directly in session state
                st.session_state.user_data[placeholder_key] = value

                if responses:
                    reply = random.choice(responses)
                    return replace_placeholders(reply, st.session_state.user_data)
                else:
                    return f"Thanks for sharing your {placeholder_key}: {value}"
    return None


def get_user_data():
    return st.session_state.user_data
