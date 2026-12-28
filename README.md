# llm-doc-assistant

My first LLM project

# llm-doc-assistant

An interactive AI Chatbot built with Python, Gemini API, and FastAPI.

## Features

- **Terminal & Web Chat:** Run in the terminal (`main.py`) or browser (`app.py` with FastAPI).
- **Conversation Memory:** Maintains multi-turn context with configurable `max_history`, `temperature`, and `max_output_tokens`.
- **Chat Commands:** Supports `/help`, `/reset` (clear memory), and `exit`/`quit`.
- **Live Tools (Function Calling):**
  - `weather.py` — Fetches real-time weather using Open-Meteo.
  - `search.py` — Performs live web searches using `ddgs`.

## Project Structure

- `main.py` — Terminal chatbot entry point
- `app.py` — FastAPI web UI and `/chat` API
- `chatbot.py` — `ChatBot` class (Gemini API, memory, tools, error handling)
- `weather.py` — Live weather lookup helper
- `search.py` — Live web search helper
- `requirements.txt` — Python dependencies

## Setup & Run

### 1. Create and activate a virtual environment (Git Bash)

```bash
python -m venv .venv
source .venv/Scripts/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your Gemini API key:

```bash
cp .env.example .env
```

Open `.env` and add:

```env
LLM_API_KEY=your_gemini_api_key_here
LLM_MODEL=gemini-3.5-flash-lite
```

### 4. Run the terminal chatbot

```bash
python main.py
```

### 5. Or run the FastAPI Web UI

```bash
uvicorn app:app --reload
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.