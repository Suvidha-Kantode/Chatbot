# LLM Document Assistant

A beginner-friendly **Retrieval-Augmented Generation (RAG)** chatbot built with Python, FastAPI, and the Google Gemini API. You can upload `.pdf`, `.txt`, or `.md` documents and ask questions about them through either a **web browser interface** or the **terminal (CLI)**.

## Features

- **Two Ways to Chat:** Clean, responsive web UI (`app.py` + `static/index.html`) and interactive terminal chatbot (`cli_chat.py`).
- **Document Upload & Extraction:** Reads text from `.pdf`, `.txt`, and `.md` files and rejects unsupported, empty, or unreadable documents.
- **RAG Pipeline:** Splits documents into overlapping chunks, generates vector embeddings with `gemini-embedding-001`, and retrieves the most relevant chunks using cosine similarity.
- **Hybrid Q&A:** Answers from the uploaded document when available, and uses Gemini's general knowledge for unanswered questions (such as question banks) or general topics.
- **Conversation History:** Remembers recent messages (last 6 turns) so follow-up questions work naturally.
- **Safe API Handling:** Sends the Gemini API key in the `x-goog-api-key` HTTP header (never in URLs or frontend code), stores secrets in `.env`, and redacts keys from error messages.

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, Pydantic
- **Frontend:** HTML, CSS, JavaScript (served directly by FastAPI — no Node.js required)
- **Document Parsing:** `pypdf`, `python-multipart`
- **LLM & Embeddings:** Google Gemini REST API via `requests`
  - Generation model: `gemini-3.5-flash-lite`
  - Embedding model: `gemini-embedding-001`
- **Config:** `python-dotenv`

## Project Structure

```text
llm-doc-assistant/
├── main.py              # Gemini text generation helper (ask_llm) and quick test script
├── documents.py         # Text extraction and validation for .txt, .md, and .pdf files
├── rag.py               # Chunking, embeddings, cosine similarity search, and prompt builder
├── app.py               # FastAPI web backend (/, /health, /upload, /chat)
├── cli_chat.py          # Interactive terminal (CLI) chatbot
├── static/
│   └── index.html       # Clean, responsive chat interface
├── requirements.txt     # Python dependencies
├── .env.example         # Template for environment variables (no real secrets)
├── .gitignore           # Keeps .env and venv/ out of Git
└── README.md            # Project documentation
```

## How It Works (RAG Flow)

1. **Extract:** Uploaded files are validated and converted to plain text (`documents.py`).
2. **Chunk & Embed:** Text is split into overlapping chunks (`chunk_size=1000`, `overlap=150`) and converted into embedding vectors using `gemini-embedding-001` (`rag.py`).
3. **Retrieve:** When you ask a question, it is embedded and compared against stored chunks with cosine similarity to pick the top 3 matches.
4. **Generate:** The matched excerpts, recent conversation history, and your question are sent to Gemini via `ask_llm()` (`main.py`).

## Setup Instructions

### 1. Clone the repository and switch to the folder
```powershell
git clone <your-repo-url>
cd llm-doc-assistant
```

### 2. Create and activate a virtual environment
```powershell
python -m venv venv
venv\Scripts\activate
```
*(On macOS/Linux: `source venv/bin/activate`)*

### 3. Install dependencies
```powershell
pip install -r requirements.txt
```

### 4. Configure environment variables
Copy `.env.example` to `.env` and add your own Gemini API key:

```text
LLM_API_KEY=your_api_key_here
LLM_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=gemini-embedding-001
```

> **Security note:** Never commit your `.env` file or paste real API keys into `.env.example` or frontend code.

## Running the App

### Option 1: Web Chatbot (Recommended)
```powershell
uvicorn app:app --reload
```
- **Chat UI:** Open `http://127.0.0.1:8000`
- **API Docs:** Open `http://127.0.0.1:8000/docs`
- **Health Check:** Open `http://127.0.0.1:8000/health`

### Option 2: Terminal Chatbot (CLI)
```powershell
python cli_chat.py
```

Available terminal commands:
| Command | Action |
| --- | --- |
| `/upload <file_path>` | Load a `.pdf`, `.txt`, or `.md` file |
| `/clear` | Clear conversation history |
| `/help` | Show available commands |
| `/exit` | Quit the chatbot |

### Option 3: Quick Gemini API Test
```powershell
python main.py
```

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the web chat interface |
| `GET` | `/health` | Returns backend status JSON |
| `POST` | `/upload` | Uploads and processes a `.pdf`, `.txt`, or `.md` file |
| `POST` | `/chat` | Sends a question (and recent history) and returns an answer + sources |

## Current Limitations

- **In-memory storage:** Uploaded documents and conversation history reset when the server restarts or the page is refreshed.
- **Text-based PDFs only:** Scanned image-only PDFs require OCR and will return a readable error message.
- **Single-user learning setup:** Designed for local learning and demonstration rather than multi-user production hosting.
