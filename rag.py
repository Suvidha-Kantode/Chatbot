import math
import os
import requests
from dotenv import load_dotenv

load_dotenv()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def get_embedding(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip()

    if not api_key:
        raise ValueError("LLM_API_KEY is missing in .env")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "model": f"models/{model}",
        "content": {"parts": [{"text": text}]},
        "taskType": task_type,
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=30,
        )
    except requests.Timeout:
        raise RuntimeError("Gemini embedding request timed out. Please try again.") from None
    except requests.RequestException:
        raise RuntimeError(
            "Could not connect to the Gemini embedding API. Check your internet connection."
        ) from None

    if not response.ok:
        error_message = "Embedding request failed."
        try:
            error_data = response.json()
            if isinstance(error_data, dict):
                error_message = error_data.get("error", {}).get("message", error_message)
        except ValueError:
            error_message = response.text.strip()[:300] or error_message

        error_message = error_message.replace(api_key, "[REDACTED]")
        raise RuntimeError(f"Gemini embedding error ({response.status_code}): {error_message}")

    try:
        data = response.json()
    except ValueError:
        raise RuntimeError("Gemini embedding API returned invalid JSON.") from None

    values = data.get("embedding", {}).get("values")
    if not values or not isinstance(values, list):
        raise RuntimeError("Gemini embedding API returned no embedding vector.")

    return values


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    magnitude_a = math.sqrt(sum(a * a for a in vec_a))
    magnitude_b = math.sqrt(sum(b * b for b in vec_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def retrieve_top_chunks(
    question: str, chunks: list[dict], top_k: int = 3
) -> list[dict]:
    if not chunks:
        return []

    question_embedding = get_embedding(question, task_type="RETRIEVAL_QUERY")

    scored: list[tuple[float, dict]] = []
    for item in chunks:
        score = cosine_similarity(question_embedding, item["embedding"])
        scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def format_history(history: list[dict] | None) -> str:
    if not history:
        return ""

    lines: list[str] = []
    for msg in history[-6:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        text = str(msg.get("text", "")).strip()
        if text:
            lines.append(f"{role}: {text}")

    return "\n".join(lines)


def build_rag_prompt(
    question: str,
    matched_chunks: list[dict],
    history: list[dict] | None = None,
) -> str:
    history_text = format_history(history)
    history_section = (
        f"Recent conversation:\n{history_text}\n\n" if history_text else ""
    )

    if not matched_chunks:
        return (
            "You are a helpful, friendly Document Assistant.\n"
            "No document has been uploaded yet. Answer the user's question helpfully using "
            "your general knowledge, and briefly mention that they can upload a PDF, TXT, or MD "
            "file anytime for document-specific answers.\n\n"
            f"{history_section}"
            f"User question: {question}"
        )

    context_parts = [
        f"[Excerpt {i} from {item['source']}]\n{item['text']}"
        for i, item in enumerate(matched_chunks, start=1)
    ]
    context = "\n\n".join(context_parts)

    return (
        "You are a helpful, friendly Document Assistant.\n"
        "Use the recent conversation (if provided) to understand follow-up questions.\n"
        "First check the document excerpts below to see if they help answer the user's question:\n"
        "1. If the answer is directly inside the excerpts, answer clearly using them.\n"
        "2. If the excerpts only contain questions (like a question bank) or ask you to solve/explain something, "
        "answer clearly using your general knowledge and briefly note that the solution is from general knowledge.\n"
        "3. If the user's question is unrelated to the uploaded document, still answer it helpfully using your "
        "general knowledge and briefly mention that it is outside the uploaded document.\n\n"
        f"{history_section}"
        f"Document excerpts:\n{context}\n\n"
        f"User question: {question}"
    )