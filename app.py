from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from documents import extract_text
from main import ask_llm
from rag import build_rag_prompt, chunk_text, get_embedding, retrieve_top_chunks

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="LLM Document Assistant")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# In-memory vector store: each item has {"source", "text", "embedding"}
vector_store: list[dict] = []


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class ChatRequest(BaseModel):
    question: str
    history: list[HistoryMessage] = []


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


@app.get("/")
def serve_frontend() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "message": "LLM Document Assistant backend is running."}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, str | int]:
    filename = file.filename or ""
    content = await file.read()

    try:
        text = extract_text(filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    chunks = chunk_text(text)

    try:
        new_items = [
            {
                "source": filename,
                "text": chunk,
                "embedding": get_embedding(chunk, task_type="RETRIEVAL_DOCUMENT"),
            }
            for chunk in chunks
        ]
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from None

    # Replace old chunks if the same file is uploaded again
    global vector_store
    vector_store = [item for item in vector_store if item["source"] != filename]
    vector_store.extend(new_items)

    return {
        "filename": filename,
        "characters": len(text),
        "chunks_stored": len(new_items),
        "preview": text[:200],
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    history_dicts = [msg.model_dump() for msg in request.history[-6:]]

    try:
        if vector_store:
            matched_chunks = retrieve_top_chunks(question, vector_store, top_k=3)
            sources = sorted({item["source"] for item in matched_chunks})
        else:
            matched_chunks = []
            sources = []

        rag_prompt = build_rag_prompt(question, matched_chunks, history=history_dicts)
        answer = ask_llm(rag_prompt)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from None

    return ChatResponse(answer=answer, sources=sources)