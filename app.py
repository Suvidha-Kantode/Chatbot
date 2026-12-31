import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from database import crud
from database.connection import SessionLocal, get_db, init_db
from documents import SUPPORTED_EXTENSIONS, extract_text
from history.routes import router as history_router
from main import ask_llm, stream_llm
from rag import build_rag_prompt, chunk_text, get_embeddings_batch, retrieve_top_chunks

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules"}
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

_VECTOR_CACHE_LOCK = threading.Lock()
_VECTOR_CACHE: list[dict] | None = None


def _invalidate_vector_cache() -> None:
    global _VECTOR_CACHE
    with _VECTOR_CACHE_LOCK:
        _VECTOR_CACHE = None


def _get_cached_vector_chunks(db: Session) -> list[dict]:
    global _VECTOR_CACHE
    with _VECTOR_CACHE_LOCK:
        if _VECTOR_CACHE is not None:
            return _VECTOR_CACHE
        chunks = crud.get_all_vector_chunks(db)
        _VECTOR_CACHE = chunks
        return chunks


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
    if existing_docs:
        _invalidate_vector_cache()

    document = crud.create_document(
        db,
        filename=safe_filename,
        file_type=file_type,
        file_path=None,
        processing_status="uploaded",
    )

    chunks = chunk_text(text)
    try:
        vectors = get_embeddings_batch(chunks, task_type="RETRIEVAL_DOCUMENT")
        embedded_chunks = [
            {"text": chunk, "embedding": vec}
            for chunk, vec in zip(chunks, vectors)
        ]
    except (ValueError, RuntimeError) as exc:
        crud.update_document_status(db, document.id, "failed")
        raise RuntimeError(str(exc)) from None

    saved_chunks = crud.save_document_chunks(db, document.id, embedded_chunks)
    _invalidate_vector_cache()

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
    total_chunks = len(_get_cached_vector_chunks(db))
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
    _invalidate_vector_cache()

    return {
        "message": f"Removed {safe_filename}.",
        "filename": safe_filename,
        "total_chunks": len(_get_cached_vector_chunks(db)),
    }


def _prepare_chat_context(request: ChatRequest, db: Session) -> dict:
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

    vector_chunks = _get_cached_vector_chunks(db)
    if vector_chunks:
        matched_chunks = retrieve_top_chunks(user_text, vector_chunks, top_k=3)
        sources = sorted({str(item["source"]) for item in matched_chunks})
        retrieval_mode = "sqlite_rag"
    else:
        matched_chunks = []
        sources = []
        retrieval_mode = "none"

    rag_prompt = build_rag_prompt(user_text, matched_chunks, history=history_dicts)
    return {
        "user_text": user_text,
        "conversation_id": conversation.id,
        "conversation_title": conversation.title,
        "is_first_message": len(db_messages) == 0,
        "sources": sources,
        "retrieval_mode": retrieval_mode,
        "rag_prompt": rag_prompt,
    }


def _persist_chat_turn(
    db: Session,
    conversation_id: int,
    conversation_title: str,
    is_first_message: bool,
    user_text: str,
    answer: str,
) -> None:
    if is_first_message and conversation_title in {"New Chat", "New Conversation"}:
        crud.rename_conversation(db, conversation_id, _make_title(user_text))

    crud.add_message(db, conversation_id, "user", user_text)
    crud.add_message(db, conversation_id, "assistant", answer)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    try:
        ctx = _prepare_chat_context(request, db)
        answer = ask_llm(ctx["rag_prompt"])
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None

    # Save both turns to SQLite only after Gemini replies successfully
    _persist_chat_turn(
        db,
        ctx["conversation_id"],
        ctx["conversation_title"],
        ctx["is_first_message"],
        ctx["user_text"],
        answer,
    )

    return ChatResponse(
        conversation_id=ctx["conversation_id"],
        reply=answer,
        answer=answer,
        sources=sources,
        retrieval_mode=retrieval_mode,
    )


@app.post("/chat/stream")
def chat_stream(request: ChatRequest, db: Session = Depends(get_db)) -> StreamingResponse:
    try:
        ctx = _prepare_chat_context(request, db)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None

    conversation_id = ctx["conversation_id"]
    conversation_title = ctx["conversation_title"]
    is_first_message = ctx["is_first_message"]
    user_text = ctx["user_text"]
    sources = ctx["sources"]
    retrieval_mode = ctx["retrieval_mode"]
    rag_prompt = ctx["rag_prompt"]

    def event_generator():
        meta_payload = {
            "type": "meta",
            "conversation_id": conversation_id,
            "sources": sources,
            "retrieval_mode": retrieval_mode,
        }
        yield f"data: {json.dumps(meta_payload)}\n\n"

        chunks: list[str] = []
        try:
            for delta in stream_llm(rag_prompt):
                chunks.append(delta)
                yield f"data: {json.dumps({'type': 'delta', 'text': delta})}\n\n"
        except (ValueError, RuntimeError) as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
            return

        answer = "".join(chunks).strip()
        if not answer:
            yield f"data: {json.dumps({'type': 'error', 'detail': 'Gemini API returned an empty answer.'})}\n\n"
            return

        with SessionLocal() as stream_db:
            _persist_chat_turn(
                stream_db,
                conversation_id,
                conversation_title,
                is_first_message,
                user_text,
                answer,
            )
        yield f"data: {json.dumps({'type': 'done', 'conversation_id': conversation_id, 'sources': sources})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
