# LLM Document Assistant

An AI chatbot built with Python, FastAPI, and the Google Gemini API. It supports document retrieval, live tools, conversation memory, and both web and terminal interfaces.

## Features

- **Two Ways to Chat:** A clean, responsive web UI (`app.py` + `static/index.html`) and an interactive terminal chatbot (`main.py`).
- **Document Upload & Extraction:** Reads text from `.pdf`, `.txt`, `.md`, `.docx`, and `.pptx` files.
- **RAG Pipeline:** Splits documents into chunks, generates Gemini embeddings, and retrieves the most relevant chunks using cosine similarity.
- **Conversation Memory:** Keeps recent chat turns for follow-up questions.
- **Live Tools:** Includes weather lookup and live web search through function calling.
- **Safe API Handling:** Keeps secrets in `.env` and redacts API keys from error messages.

## Tech Stack

- Python, FastAPI, Uvicorn, Pydantic
- HTML, CSS, JavaScript
- `pypdf`, `python-docx`, `python-pptx`, `python-multipart`
- Google Gemini REST API and embeddings
- `python-dotenv`, `requests`, `SQLAlchemy`, `ddgs`

## Project Structure

```text
llm-doc-assistant/
├── main.py              # Gemini helper and terminal entry point
├── app.py               # FastAPI web backend
├── chatbot.py           # ChatBot class, memory, and live tools
├── documents.py         # Text extraction and validation
├── rag.py               # Chunking, embeddings, and retrieval
├── search.py            # Live web search helper
├── weather.py           # Live weather lookup helper
├── static/index.html    # Web chat interface
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
└── README.md            # Project documentation
```

## Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Set your Gemini API key in `.env`:

```env
LLM_API_KEY=your_api_key_here
LLM_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=gemini-embedding-001
```

Never commit `.env` or real API keys.

## Run

Web app:

```powershell
uvicorn app:app --reload
```

- Web UI: `http://127.0.0.1:8000`
- API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

Terminal chat:

```powershell
python main.py
```
