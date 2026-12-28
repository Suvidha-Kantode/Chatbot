# LLM Doc Assistant

A beginner-friendly **Document Q&A Chatbot** powered by **Google Gemini**, **FastAPI**, **PyMuPDF**, **Gemini Embeddings**, and **ChromaDB (RAG)**.

## Features

- Upload PDF documents straight from the web UI (paperclip icon button)
- Validate uploads (`.pdf` extension, `%PDF` magic bytes, non-empty, max 10 MB, safe filenames)
- Extract PDF text page by page using **PyMuPDF** (`pymupdf`)
- Split text into overlapping word chunks with page metadata
- Generate semantic embeddings with **Gemini Embeddings API** (`gemini-embedding-001`)
- Store and search embeddings persistently in **ChromaDB** (`chroma_db/`)
- Grounded RAG answers from **Gemini 2.5 Flash** with **source filename & page citations**
- Clearly states when an answer isn't found in the uploaded documents
- Uploaded documents bar showing indexed status + delete (`×`) button
- Multi-turn conversation history, loading indicator, Clear Chat, and friendly error handling
- Preserved terminal chatbot mode (`python main.py`)
- API keys kept safely in `.env` (never exposed to the frontend)

## Project Structure

```text
llm-doc-assistant/
├── static/
│   ├── index.html       # Chat UI, docs bar & paperclip PDF upload button
│   ├── styles.css       # Responsive styling
│   └── app.js           # Fetch API calls for chat, upload, document list & citations
├── main.py              # FastAPI backend, RAG chat endpoint, PDF upload & terminal mode
├── pdf_utils.py         # PyMuPDF page extraction & overlapping word chunking
├── embeddings.py        # Gemini Embeddings API helper (gemini-embedding-001)
├── vector_store.py      # ChromaDB persistent storage, indexing & semantic search
├── uploads/             # Uploaded PDFs (auto-created, ignored by Git)
├── chroma_db/           # Local ChromaDB vector database (auto-created, ignored by Git)
├── .env                 # Local secret config (ignored by Git)
├── .env.example         # Template for environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

1. **Create and activate a virtual environment**

   Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Copy `.env.example` to `.env` and add your Google Gemini API key:
   ```env
   LLM_API_KEY=your_actual_gemini_api_key_here
   LLM_MODEL=gemini-2.5-flash
   LLM_EMBED_MODEL=gemini-embedding-001
   ```

## How to Run

### Web RAG Chatbot (FastAPI)
```bash
uvicorn main:app --reload
```
Then open:
- Chat UI: http://127.0.0.1:8000
- Health Check: http://127.0.0.1:8000/health
- Documents List: http://127.0.0.1:8000/documents
- API Docs (Swagger UI): http://127.0.0.1:8000/docs

### How to Use
1. Click the **paperclip icon** next to the message box and pick a text-based `.pdf` file.
2. Wait for **`Ready! Indexed <filename> (<N> chunks).`** (a green badge appears in the Documents bar).
   - *Tip: PDFs you uploaded before ChromaDB was added show `re-upload to index`—just upload them once using the paperclip icon (or run `python vector_store.py` to index the smallest PDF).*
3. Ask questions about your PDF! Answers include citations like `Sources: your_file.pdf (p. 2)`.
4. Click `×` on a document pill to remove it from both `uploads/` and ChromaDB.

### Terminal Chatbot (preserved)
```bash
python main.py
```

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the chatbot web page |
| `GET` | `/health` | Returns `{"status": "ok"}` when the backend is running |
| `GET` | `/documents` | Lists uploaded PDFs, indexed sources, and total ChromaDB chunks |
| `POST` | `/upload` | Validates, saves, extracts, chunks, embeds, and indexes a PDF |
| `DELETE` | `/documents/{filename}` | Deletes a PDF from `uploads/` and removes its chunks from ChromaDB |
| `POST` | `/chat` | Runs semantic search in ChromaDB and answers via Gemini with citations |

## Notes

- Scanned image-only PDFs (with no selectable text) cannot be extracted without OCR and will return a `400` message.
- Keep `LLM_API_KEY` private—`.env`, `uploads/`, and `chroma_db/` are ignored by Git.
