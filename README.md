# LLM-Chatbot

A personalized chatbot combining classic ML techniques with modern LLMs using **TF-IDF**, **SVM**, **Entity Extraction**, and **Ollama (Mistral)**. It supports both predefined responses and open-ended conversation, offering smart, context-aware replies.

---

## Features

- **Intent Recognition**: Uses TF-IDF + SVM to detect what the user wants.
- **Entity Extraction**: Captures personal info like name, age, city from user input.
- **LLM Integration**: Uses local LLMs (like Mistral) through Ollama for dynamic, natural responses.
- **Fallback Mechanism**: If LLM fails, the chatbot falls back to intent-based response.
- **Streamlit UI**: Clean and interactive UI with chat history and user profile display.

---

## Project Structure

```
LLM-Chatbot/
├── core/                  # Core logic (entity extraction, responders, LLM prompt handling)
├── data/                  # JSON files (intents, entity patterns)
├── model/                 # Training and utility scripts
├── app.py                 # Streamlit chatbot UI
├── chatbot_terminal.py    # Terminal-based chatbot interface
├── config.py              # Global config and persona definition
├── main.py                # Script to train model and generate .pkl files
```

---

## Chatbot Workflow

```
User Input ➜
    ├─ Entity Extraction (name, age, city)
    ├─ Prompt Builder (Persona + Chat History + User Message)
    ├─ LLM Response (via Ollama → Mistral)
    └─ Fallback (SVM intent classifier + fixed responses)

Output ➜ Response + Update Chat History + Profile
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/mohan22iitk/LLM-Chatbot
cd LLM-Chatbot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model (Intent Recognition)

```bash
python main.py
```

Generates the following files locally:

- `vectorizer.pkl`
- `label_encoder.pkl`
- `svm_model.pkl`

> **Note**: These files are not pushed to GitHub. You must run `main.py` yourself.

### 4. Launch the chatbot UI (Streamlit)

```bash
streamlit run app.py
```

### 5. (Optional) Run in terminal

```bash
python chatbot_terminal.py
```

---

##  Configuration

- Change the chatbot **persona** and **chat history limit** in `config.py`.
- To use a different **LLM** via Ollama, update `OLLAMA_MODEL` in `gpt_handler.py`:

```python
OLLAMA_MODEL = "mistral"  # try 'llama3', 'zephyr', 'phi', etc.
```

- To use **OpenAI** models instead:
  - Add your key to `.env`:
    ```env
    OPENAI_API_KEY=your_key_here
    ```
  - Update `gpt_handler.py` to send requests to OpenAI's API.

---

##  Requirements

```txt
streamlit
scikit-learn
requests
python-dotenv
```

---


## 💡 Notes

- The model training is handled by `main.py` and saves all required files locally.
- You can use any LLM through Ollama or even connect OpenAI with API key config.

---

Created by Mohan