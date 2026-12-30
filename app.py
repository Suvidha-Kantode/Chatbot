from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from database import crud
from database.connection import get_db, init_db
from documents import SUPPORTED_EXTENSIONS, extract_text
from history.routes import router as history_router
from main import ask_llm
from rag import build_rag_prompt, chunk_text, get_embedding, retrieve_top_chunks

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules"}
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="LLM Document Assistant", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(history_router)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant", "model"]
    text: str = Field(..., max_length=20000)


class ChatRequest(BaseModel):
    message: str | None = Field(default=None, max_length=10000)
    question: str | None = Field(default=None, max_length=10000)
    conversation_id: int | None = None
    history: list[HistoryMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    conversation_id: int
    reply: str
    answer: str
    sources: list[str] = Field(default_factory=list)
    retrieval_mode: str = "none"


def _make_title(text: str) -> str:
    clean = " ".join(text.split())
    return clean[:40] + "..." if len(clean) > 40 else (clean or "New Chat")


def _process_and_store_document(
    db: Session,
    filename: str,
    content: bytes,
) -> dict[str, str | int]:
    """Validate, extract, chunk, embed, and persist a document inside SQLite."""
    safe_filename = Path(filename).name
    if not safe_filename:
        raise ValueError("No filename provided.")

    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise ValueError("File is too large (max 10 MB).")

    text = extract_text(safe_filename, content)
    file_type = Path(safe_filename).suffix.lower()

    # Remove older records with the same filename so stale chunks never linger
    existing_docs = [d for d in crud.list_documents(db) if d.filename == safe_filename]
    for old_doc in existing_docs:
        crud.delete_document(db, old_doc.id)

    document = crud.create_document(
        db,
        filename=safe_filename,
        file_type=file_type,
        file_path=None,
        processing_status="uploaded",
    )

    chunks = chunk_text(text)
    try:
        embedded_chunks = [
            {
                "text": chunk,
                "embedding": get_embedding(chunk, task_type="RETRIEVAL_DOCUMENT"),
            }
            for chunk in chunks
        ]
    except (ValueError, RuntimeError) as exc:
        crud.update_document_status(db, document.id, "failed")
        raise RuntimeError(str(exc)) from None

    saved_chunks = crud.save_document_chunks(db, document.id, embedded_chunks)

    return {
        "document_id": document.id,
        "filename": safe_filename,
        "file_type": file_type,
        "size_bytes": len(content),
        "characters": len(text),
        "chunks_indexed": len(saved_chunks),
        "chunks_stored": len(saved_chunks),
        "preview": text[:200],
        "message": f"Uploaded and indexed {safe_filename} ({len(saved_chunks)} chunks).",
    }


@app.get("/")
def serve_frontend() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "message": "LLM Document Assistant backend is running."}


@app.get("/documents")
def list_documents(db: Session = Depends(get_db)) -> dict[str, object]:
    docs = crud.list_documents(db)
    total_chunks = len(crud.get_all_vector_chunks(db))
    return {
        "documents": [d.filename for d in docs],
        "indexed_sources": [
            d.filename for d in docs if d.processing_status == "processed"
        ],
        "total_chunks": total_chunks,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "items": [
            {
                "id": d.id,
                "filename": d.filename,
                "file_type": d.file_type,
                "processing_status": d.processing_status,
                "created_at": d.created_at.isoformat(),
            }
            for d in docs
        ],
    }


@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, str | int]:
    filename = file.filename or ""
    content = await file.read()

    try:
        return _process_and_store_document(db, filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None


@app.post("/upload-folder")
async def upload_folder(
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    loaded_files: list[str] = []
    skipped_files: list[str] = []

    for file in files:
        filename = file.filename or ""
        parts = set(filename.replace("\\", "/").split("/"))
        if parts & SKIP_DIRS:
            continue

        content = await file.read()
        try:
            result = _process_and_store_document(db, filename, content)
            loaded_files.append(str(result["filename"]))
        except (ValueError, RuntimeError) as exc:
            skipped_files.append(f"{filename} ({exc})")

    summary = f"Loaded and indexed {len(loaded_files)} file(s)."
    if skipped_files:
        summary += f" Skipped {len(skipped_files)} file(s)."

    return {
        "count": len(loaded_files),
        "loaded_files": loaded_files,
        "skipped_files": skipped_files,
        "message": summary,
    }


@app.delete("/documents/{filename}")
def remove_document(
    filename: str,
    db: Session = Depends(get_db),
) -> dict[str, object]:
    safe_filename = Path(filename).name
    matches = [d for d in crud.list_documents(db) if d.filename == safe_filename]
    if not matches:
        raise HTTPException(status_code=404, detail="Document not found.")

    for doc in matches:
        crud.delete_document(db, doc.id)

    return {
        "message": f"Removed {safe_filename}.",
        "filename": safe_filename,
        "total_chunks": len(crud.get_all_vector_chunks(db)),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    user_text = (request.message or request.question or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    if request.conversation_id is not None:
        conversation = crud.get_conversation(db, request.conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
    else:
        conversation = crud.create_conversation(db, title=_make_title(user_text))

    # Load recent messages from SQLite so history persists across restarts
    db_messages = crud.get_messages(db, conversation.id, limit=6)
    if db_messages:
        history_dicts = [
            {"role": msg.role, "text": msg.content} for msg in db_messages
        ]
    else:
        history_dicts = [
            {
                "role": "assistant" if item.role == "model" else item.role,
                "text": item.text,
            }
            for item in request.history[-6:]
        ]

    try:
        vector_chunks = crud.get_all_vector_chunks(db)
        if vector_chunks:
            matched_chunks = retrieve_top_chunks(user_text, vector_chunks, top_k=3)
            sources = sorted({str(item["source"]) for item in matched_chunks})
            retrieval_mode = "sqlite_rag"
        else:
            matched_chunks = []
            sources = []
            retrieval_mode = "none"

        rag_prompt = build_rag_prompt(user_text, matched_chunks, history=history_dicts)
        answer = ask_llm(rag_prompt)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None

    # Save both turns to SQLite only after Gemini replies successfully
    is_first_message = len(db_messages) == 0
    if is_first_message and conversation.title in {"New Chat", "New Conversation"}:
        crud.rename_conversation(db, conversation.id, _make_title(user_text))

    crud.add_message(db, conversation.id, "user", user_text)
    crud.add_message(db, conversation.id, "assistant", answer)

    return ChatResponse(
        conversation_id=conversation.id,
        reply=answer,
        answer=answer,
        sources=sources,
        retrieval_mode=retrieval_mode,
    )
