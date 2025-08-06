import os
import json
from typing import List, Tuple, Dict, Any, Optional


def load_data_from_local(path: Optional[str] = None) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    
    if path is None:
        path = "data/Intent.json"

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r") as f:
        data = json.load(f)

    texts, labels = [], []
    for intent in data["intents"]:
        for sentence in intent["text"]:
            texts.append(sentence)
            labels.append(intent["intent"])

    return texts, labels, data["intents"]
