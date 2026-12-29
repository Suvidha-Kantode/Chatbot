# LLM Document Assistant

An integrated **Retrieval-Augmented Generation (RAG)** chatbot built with Python, FastAPI, SQLAlchemy (SQLite), and the Google Gemini API. Upload documents and chat through either the **3-column web UI** or the **terminal (CLI)**.

## Features

- **Unified FastAPI Backend (`app.py`):** Single backend combining Gemini, RAG retrieval, document uploads, SQLite persistence, and chat history endpoints.
- **Modern Web UI (`static/`):** 3-column interface with chat history sidebar, drag-and-drop Knowledge Base panel, history search drawer, citations, loading indicator, and error banner.
- **Terminal Chatbot (`cli_chat.py`):** Interactive CLI reusing the same `main.py`, `documents.py`, and `rag.py` modules.
- **Multi-Format Document Extraction (`documents.py`):** Supports `.pdf` (`pypdf`), `.docx` (`python-docx`), `.pptx` (`python-pptx`), `.txt`, `.md`, and common code/config files (`.py`, `.json`, `.csv`, `.html`, `.css`, `.js`, `.yml`, `.yaml`).
- **RAG Pipeline (`rag.py`):** Overlapping chunking, Gemini embeddings (`gemini-embedding-001`), cosine similarity search, and hybrid RAG prompting (plus optional keyword-overlap helper for `docs/`).
- **Persistent SQLite Database (`database/`):** Stores `conversations`, `messages`, `documents`, and `document_chunks` (with embeddings) via SQLAlchemy so chats and uploaded docs survive restarts.
- **Persistent Chat History (`history/`):** REST API (`/conversations`) for creating, listing, reading, renaming, and deleting conversations.
- **Safe API Handling:** API keys stay in `.env`, are sent via the `x-goog-api-key` header (never in URLs or frontend code), and are redacted from error messages.

## Tech Stack

- **Backend:** Python 3.12, FastAPI, Uvicorn, Pydantic
- **Database:** SQLite (`db.sqlite3`) + SQLAlchemy
- **Frontend:** HTML, CSS, JavaScript (`static/index.html`, `static/styles.css`, `static/app.js`)
- **Document Parsing:** `pypdf`, `python-multipart`, `python-docx`, `python-pptx`
- **LLM & Embeddings:** Google Gemini REST API (`gemini-3.5-flash-lite`, `gemini-embedding-001`) via `requests`
- **Config:** `python-dotenv`

*(Additional branch modules `embeddings.py`, `pdf_utils.py`, `vector_store.py`, `chatbot.py`, `search.py`, and `weather.py` are preserved in the repository for optional experiments with ChromaDB, PyMuPDF, and live tools.)*

## Project Structure

```text
llm-doc-assistant/
├── app.py                   # Integrated FastAPI backend (UI, docs, RAG, DB, history)
├── main.py                  # Gemini API helper (_call_gemini, ask_llm) and quick CLI test
├── documents.py             # Multi-format text extraction and validation
├── rag.py                   # Chunking, Gemini embeddings, similarity search, RAG prompt
├── cli_chat.py              # Terminal (CLI) chatbot
├── database/
│   ├── connection.py        # SQLAlchemy engine, SessionLocal, Base, get_db, init_db
│   ├── models.py            # Conversation, Message, Document, DocumentChunk tables
│   └── crud.py              # Reusable CRUD helpers
├── history/
│   ├── history_service.py   # Service layer wrapping database CRUD
│   └── routes.py            # /conversations FastAPI router
├── static/
│   ├── index.html           # 3-column web UI
│   ├── styles.css           # Responsive styles
│   └── app.js               # Frontend logic wired to SQLite /conversations, /documents, /upload, /chat
├── tests/
│   └── test_database.py     # Unit tests for SQLAlchemy models and CRUD
├── docs/                    # Sample demo docs
├── requirements.txt         # Project dependencies
├── .env.example             # Environment variable template (no real secrets)
├── .gitignore
└── README.md
```

## Setup

### 1. Create and activate a virtual environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, you can run commands directly with `.\venv\Scripts\python -m ...`.)*

### 2. Install dependencies
```powershell
.\venv\Scripts\python -m pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and fill in your Gemini API key:

```env
LLM_API_KEY=your_api_key_here
LLM_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=gemini-embedding-001
DATABASE_URL=sqlite:///db.sqlite3
```

Never commit `.env` or real API keys.

## Running the App

### Web Application (FastAPI)
```powershell
.\venv\Scripts\python -m uvicorn app:app --reload
```
- **Web UI:** `http://127.0.0.1:8000`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`
- **Documents:** `http://127.0.0.1:8000/documents`
- **Conversations:** `http://127.0.0.1:8000/conversations`

### Terminal Chatbot (CLI)
```powershell
.\venv\Scripts\python cli_chat.py
```

### Quick Gemini Test
```powershell
.\venv\Scripts\python main.py
```

### Database Unit Tests
```powershell
.\venv\Scripts\python -m unittest tests.test_database -v
```

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the 3-column web UI |
| `GET` | `/health` | Backend health check |
| `GET` | `/documents` | Lists documents and stored chunk count from SQLite |
| `POST` | `/upload` | Extracts, chunks, embeds, and saves a document in SQLite |
| `POST` | `/upload-folder` | Uploads and indexes multiple files/folder contents |
| `DELETE` | `/documents/{filename}` | Deletes a document and cascades its chunks |
| `POST` | `/chat` | Runs SQLite RAG + Gemini and persists user/assistant messages |
| `POST` | `/conversations` | Creates a new conversation |
| `GET` | `/conversations` | Lists saved conversations |
| `GET` | `/conversations/{id}` | Gets a conversation with all messages |
| `PATCH` | `/conversations/{id}` | Renames a conversation |
| `DELETE` | `/conversations/{id}` | Deletes a conversation and cascades its messages |

## Notes

- Scanned image-only PDFs return a `400` error explaining that no readable text was found.
- `.env`, `venv/`, `db.sqlite3`, `uploads/`, and `chroma_db/` are ignored by Git.
