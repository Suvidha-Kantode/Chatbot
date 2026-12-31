import json
import os
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Literal, Optional
from chatbot import ChatBot

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from database.connection import init_db
from history import history_service
from database import crud
from database.connection import SessionLocal
from history.routes import router as history_router
from vector_store import (
    delete_source,
    get_indexed_count,
    index_pdf,
    list_indexed_sources,
    semantic_search,
)

load_dotenv()

_SESSION = requests.Session()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="LLM Doc Assistant", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(history_router)


class ChatMessage(BaseModel):
    role: Literal["user", "model"]
    text: str = Field(..., max_length=20000)


class Citation(BaseModel):
    source: str
    page: int
    score: float


class ChatRequest(BaseModel):
    message: str = Field(..., max_length=10000)
    history: List[ChatMessage] = Field(default_factory=list)
    conversation_id: Optional[int] = None


class ChatResponse(BaseModel):
    reply: str
    sources: List[str] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    retrieval_mode: str = "none"
    conversation_id: Optional[int] = None


def _call_gemini(contents: List[Dict]) -> str:
    """Send conversation contents to Gemini and return the reply text."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()

    if not api_key:
        raise ValueError("LLM_API_KEY is missing in .env")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {"contents": contents}

    response = _SESSION.post(
        url,
        params={"key": api_key},
        json=payload,
        timeout=30,
    )

    if not response.ok:
        detail = response.reason
        try:
            err_data = response.json()
            detail = err_data.get("error", {}).get("message", detail)
        except ValueError:
            pass
        raise RuntimeError(f"Gemini API error ({response.status_code}): {detail}")

    data = response.json()

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini returned no reply.")

    parts = candidates[0].get("content", {}).get("parts") or []
    if not parts or "text" not in parts[0]:
        raise RuntimeError("Gemini returned an unexpected response format.")

    return parts[0]["text"]


def ask_llm(prompt: str) -> str:
    """Single-turn helper (kept in case you want a one-off question)."""
    return _call_gemini([{"role": "user", "parts": [{"text": prompt}]}])


def _stream_gemini(contents: List[Dict]) -> Iterator[str]:
    """Stream text chunks from Gemini using Server-Sent Events."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()

    if not api_key:
        raise ValueError("LLM_API_KEY is missing in .env")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent"
    payload = {"contents": contents}

    try:
        response = _SESSION.post(
            url,
            params={"key": api_key, "alt": "sse"},
            json=payload,
            timeout=60,
            stream=True,
        )
    except requests.Timeout:
        raise RuntimeError("Gemini API request timed out. Please try again.") from None
    except requests.RequestException:
        raise RuntimeError(
            "Could not connect to the Gemini API. Check your internet connection."
        ) from None

    if not response.ok:
        detail = response.reason
        try:
            err_data = response.json()
            detail = err_data.get("error", {}).get("message", detail)
        except ValueError:
            pass
        response.close()
        raise RuntimeError(f"Gemini API error ({response.status_code}): {detail}")

    try:
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                chunk_data = json.loads(data_str)
            except ValueError:
                continue
            candidates = chunk_data.get("candidates") or []
            if not candidates:
                continue
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(part.get("text", "") for part in parts if "text" in part)
            if text:
                yield text
    finally:
        response.close()


def stream_llm(prompt: str) -> Iterator[str]:
    """Stream a single-turn text prompt reply from Gemini."""
    return _stream_gemini([{"role": "user", "parts": [{"text": prompt}]}])


def _build_rag_prompt(
    question: str,
    matches: List[Dict[str, object]],
    has_documents: bool,
) -> str:
    """Build a prompt grounded in retrieved PDF chunks from ChromaDB."""
    if not has_documents:
        return question

    if not matches:
        return (
            "You are a document-based assistant. The user has uploaded PDF documents, "
            "and semantic search found NO relevant passages for the question below. "
            "Only answer if it is a simple greeting (like 'hi' or 'hello') or a direct "
            "follow-up already answered in the conversation history. "
            "For any other question—even general knowledge facts—do NOT answer from "
            "outside knowledge; reply clearly: 'I could not find this information in the "
            "uploaded documents.'\n\n"
            f"Question: {question}"
        )

    context_blocks = [
        f"[Source: {m['source']}, Page {m['page']}]\n{m['text']}" for m in matches
    ]
    context_text = "\n\n".join(context_blocks)

    return (
        "You are a helpful document assistant. Answer the user's question using ONLY "
        "the uploaded PDF context below (and prior conversation history when relevant). "
        "If the context does not contain the answer, clearly say that you could not find "
        "the answer in the uploaded documents. Keep answers clear and accurate.\n\n"
        f"PDF Context:\n{context_text}\n\n"
        f"Question: {question}"
    )


def _format_citations(matches: List[Dict[str, object]]) -> List[Citation]:
    """Deduplicate retrieved chunks by (source, page) while keeping best score."""
    seen: Dict[tuple, Citation] = {}
    for match in matches:
        key = (str(match["source"]), int(match["page"]))
        score = float(match["score"])
        if key not in seen or score > seen[key].score:
            seen[key] = Citation(source=key[0], page=key[1], score=score)
    return list(seen.values())


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the chatbot HTML page."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
def health_check() -> Dict[str, str]:
    """Quick endpoint to confirm the backend server is running."""
    return {"status": "ok"}


@app.get("/documents")
def list_documents() -> Dict[str, object]:
    """List uploaded PDFs and total chunks indexed in ChromaDB."""
    uploaded_files = sorted(p.name for p in UPLOADS_DIR.glob("*.pdf"))
    indexed_sources = list_indexed_sources()
    return {
        "documents": uploaded_files,
        "indexed_sources": indexed_sources,
        "total_chunks": get_indexed_count(),
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)) -> Dict[str, object]:
    """Validate, save, extract, chunk, embed, and index an uploaded PDF."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file name provided.")

    # Strip any folder path (e.g. "../../evil.pdf" -> "evil.pdf")
    safe_filename = Path(file.filename).name
    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are allowed.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(contents) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="File is too large (max 10 MB).")

    if not contents.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Invalid PDF file.")

    destination = UPLOADS_DIR / safe_filename
    destination.write_bytes(contents)

    try:
        chunks_indexed = index_pdf(destination)
    except ValueError as err:
        raise HTTPException(status_code=500, detail=str(err))
    except requests.Timeout:
        raise HTTPException(
            status_code=504,
            detail="Embedding request timed out while indexing the PDF. Please try again.",
        )
    except (requests.RequestException, RuntimeError) as err:
        raise HTTPException(status_code=502, detail=str(err))

    if chunks_indexed == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="No readable text found in this PDF (it may be a scanned image).",
        )
    with SessionLocal() as db:
        crud.create_document(
            db,
            filename=safe_filename,
            file_type="pdf",
            file_path=str(destination),
            processing_status="processed",
        )

    return {
        "message": "PDF uploaded and indexed successfully.",
        "filename": safe_filename,
        "size_bytes": len(contents),
        "chunks_indexed": chunks_indexed,
    }


@app.delete("/documents/{filename}")
def remove_document(filename: str) -> Dict[str, object]:
    """Delete an uploaded PDF from disk and remove its chunks from ChromaDB."""
    safe_filename = Path(filename).name
    file_path = UPLOADS_DIR / safe_filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Document not found.")

    file_path.unlink()
    delete_source(safe_filename)
    return {
        "message": f"Removed {safe_filename}.",
        "filename": safe_filename,
        "total_chunks": get_indexed_count(),
    }


_TRIVIAL_GREETINGS = {
    "hi",
    "hello",
    "hey",
    "thanks",
    "thank you",
    "ok",
    "okay",
    "bye",
}


def _is_trivial_greeting(text: str) -> bool:
    normalized = " ".join(text.lower().strip("!?., ").split())
    return normalized in _TRIVIAL_GREETINGS


def _prepare_chat_bot(
    request: ChatRequest,
) -> tuple[str, dict | None, list[str], list[Citation], str, ChatBot]:
    clean_message = request.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    conv = None
    # Skip remote DB read before streaming when the client already sent history
    if request.conversation_id is not None and not request.history:
        conv = history_service.get_conversation(request.conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")

    try:
        if _is_trivial_greeting(clean_message):
            matches = []
        else:
            matches = semantic_search(clean_message, top_k=4)
    except ValueError as err:
        raise HTTPException(status_code=500, detail=str(err))
    except requests.Timeout:
        raise HTTPException(
            status_code=504,
            detail="Embedding request timed out. Please try again.",
        )
    except (requests.RequestException, RuntimeError) as err:
        raise HTTPException(status_code=502, detail=str(err))

    citations = _format_citations(matches)
    sources = [f"{c.source} (p. {c.page})" for c in citations]
    retrieval_mode = "chromadb" if matches else "none"

    bot = ChatBot(
        system_instruction=(
            "You are a friendly, concise AI assistant. "
            "If uploaded document excerpts are provided, use them as helpful context. "
            "If the document is a question bank or does not contain the answer, "
            "answer the question using your own knowledge or web_search."
        ),
        temperature=0.5,
    )

    if request.history:
        for item in request.history:
            text = item.text.strip()
            if text:
                bot.history.append({"role": item.role, "parts": [{"text": text}]})
    elif conv is not None:
        for msg in conv.get("messages", []):
            role = "model" if msg["role"] == "assistant" else "user"
            text = str(msg["content"]).strip()
            if text:
                bot.history.append({"role": role, "parts": [{"text": text}]})

    if matches:
        doc_text = "\n\n".join(
            f"[{m.get('source', 'doc')} p.{m.get('page', '?')}] {m.get('text', '')}"
            for m in matches
        )
        bot.set_documents(doc_text)

    return clean_message, conv, sources, citations, retrieval_mode, bot


def _save_chat_turn(
    conv: dict | None,
    clean_message: str,
    reply: str,
    fallback_conversation_id: int | None,
) -> int | None:
    saved_conversation_id = fallback_conversation_id
    if conv is None and fallback_conversation_id is not None:
        history_service.add_message(fallback_conversation_id, "user", clean_message)
        history_service.add_message(fallback_conversation_id, "assistant", reply)
        return fallback_conversation_id

    if conv is None:
        convs = history_service.list_conversations()
        if convs:
            conv = history_service.get_conversation(convs[0]["id"])
        else:
            title = clean_message if len(clean_message) <= 28 else f"{clean_message[:28]}..."
            conv = history_service.create_conversation(title)

    if conv is not None:
        history_service.add_message(conv["id"], "user", clean_message)
        history_service.add_message(conv["id"], "assistant", reply)
        if conv["title"] in {"New Chat", "New Conversation"} and not conv.get("messages"):
            title = clean_message if len(clean_message) <= 28 else f"{clean_message[:28]}..."
            history_service.rename_conversation(conv["id"], title)
        saved_conversation_id = conv["id"]

    return saved_conversation_id


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest) -> ChatResponse:
    """Handle multi-turn RAG chat requests using ChromaDB + ChatBot + SQLite history."""
    clean_message, conv, sources, citations, retrieval_mode, bot = _prepare_chat_bot(request)
    reply = bot.ask(clean_message)
    saved_conversation_id = _save_chat_turn(conv, clean_message, reply, request.conversation_id)

    return ChatResponse(
        reply=reply,
        sources=sources,
        citations=citations,
        retrieval_mode=retrieval_mode,
        conversation_id=saved_conversation_id,
    )


@app.post("/chat/stream")
def chat_stream_endpoint(request: ChatRequest) -> StreamingResponse:
    """Stream RAG + tool-calling chat replies as Server-Sent Events."""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    def event_generator():
        try:
            clean_message, conv, sources, _citations, retrieval_mode, bot = _prepare_chat_bot(
                request
            )
        except HTTPException as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': exc.detail})}\n\n"
            return

        meta_payload = {
            "type": "meta",
            "conversation_id": conv["id"] if conv is not None else request.conversation_id,
            "sources": sources,
            "retrieval_mode": retrieval_mode,
        }
        yield f"data: {json.dumps(meta_payload)}\n\n"

        chunks: list[str] = []
        for delta in bot.stream_ask(clean_message):
            chunks.append(delta)
            yield f"data: {json.dumps({'type': 'delta', 'text': delta})}\n\n"

        reply = "".join(chunks).strip()
        if not reply:
            yield f"data: {json.dumps({'type': 'error', 'detail': 'Gemini API returned an empty answer.'})}\n\n"
            return

        saved_conversation_id = _save_chat_turn(
            conv, clean_message, reply, request.conversation_id
        )
        yield f"data: {json.dumps({'type': 'done', 'conversation_id': saved_conversation_id, 'sources': sources})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def main() -> None:
    print("Gemini Terminal Chatbot")
    print("Type 'clear' to reset chat, or 'exit' to quit.\n")

    history: List[Dict] = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not user_input:
            continue

        command = user_input.lower()
        if command in ("exit", "quit"):
            print("Bye!")
            break

        if command == "clear":
            history.clear()
            print("Chat history cleared.\n")
            continue

        # Add your message temporarily so we only save it if Gemini replies
        request_contents = history + [
            {"role": "user", "parts": [{"text": user_input}]}
        ]

        try:
            reply = _call_gemini(request_contents)
        except requests.Timeout:
            print("Error: Request timed out. Please try again.\n")
            continue
        except (requests.RequestException, ValueError, RuntimeError) as err:
            print(f"Error: {err}\n")
            continue

        print(f"AI: {reply}\n")

        # Save both turns so Gemini remembers the conversation
        history.append({"role": "user", "parts": [{"text": user_input}]})
        history.append({"role": "model", "parts": [{"text": reply}]})


if __name__ == "__main__":
    main()
