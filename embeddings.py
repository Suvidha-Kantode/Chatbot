import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import List

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_EMBED_MODEL = "gemini-embedding-001"
_SESSION = requests.Session()
_EMBED_BATCH_SIZE = 100
_EMBED_MAX_WORKERS = 4


def _get_embed_config() -> tuple[str, str]:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise ValueError("LLM_API_KEY is missing in .env")

    embed_model = os.getenv("LLM_EMBED_MODEL", DEFAULT_EMBED_MODEL).strip() or DEFAULT_EMBED_MODEL
    return api_key, embed_model


@lru_cache(maxsize=128)
def _cached_query_embedding(clean_text: str, embed_model: str) -> tuple[float, ...]:
    return tuple(_request_single_embedding(clean_text, "RETRIEVAL_QUERY", embed_model))


def _request_single_embedding(
    clean_text: str, task_type: str, embed_model: str | None = None
) -> List[float]:
    api_key, default_model = _get_embed_config()
    model = embed_model or default_model
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"

    payload = {
        "model": f"models/{model}",
        "content": {"parts": [{"text": clean_text}]},
        "taskType": task_type,
    }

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
        raise RuntimeError(f"Gemini Embedding API error ({response.status_code}): {detail}")

    data = response.json()
    values = data.get("embedding", {}).get("values")
    if not isinstance(values, list) or not values:
        raise RuntimeError("Gemini returned an empty embedding vector.")

    return values


def embed_text(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> List[float]:
    """Turn text into a numeric embedding vector using the Gemini Embeddings API."""
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Cannot embed empty text.")

    if task_type == "RETRIEVAL_QUERY":
        _, model = _get_embed_config()
        return list(_cached_query_embedding(clean_text, model))

    return _request_single_embedding(clean_text, task_type)


def _embed_batch(
    batch: List[str], task_type: str, model: str, api_key: str
) -> List[List[float]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
    payload = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
            }
            for text in batch
        ]
    }

    response = _SESSION.post(
        url,
        params={"key": api_key},
        json=payload,
        timeout=60,
    )

    if not response.ok:
        detail = response.reason
        try:
            err_data = response.json()
            detail = err_data.get("error", {}).get("message", detail)
        except ValueError:
            pass
        raise RuntimeError(f"Gemini Embedding API error ({response.status_code}): {detail}")

    data = response.json()
    embeddings = data.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(batch):
        raise RuntimeError("Gemini returned an unexpected batch embedding count.")

    vectors: List[List[float]] = []
    for item in embeddings:
        values = item.get("values") if isinstance(item, dict) else None
        if not isinstance(values, list) or not values:
            raise RuntimeError("Gemini returned an empty embedding vector.")
        vectors.append(values)

    return vectors


def embed_texts_batch(
    texts: List[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = _EMBED_BATCH_SIZE,
    max_workers: int = _EMBED_MAX_WORKERS,
) -> List[List[float]]:
    """Embed many texts via Gemini batchEmbedContents with thread concurrency."""
    clean_texts = [t.strip() for t in texts]
    if any(not t for t in clean_texts):
        raise ValueError("Cannot embed empty text.")
    if not clean_texts:
        return []

    api_key, model = _get_embed_config()
    batches = [
        clean_texts[i : i + batch_size]
        for i in range(0, len(clean_texts), batch_size)
    ]

    if len(batches) == 1:
        return _embed_batch(batches[0], task_type, model, api_key)

    workers = min(max_workers, len(batches))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(
            executor.map(
                lambda b: _embed_batch(b, task_type, model, api_key),
                batches,
            )
        )

    all_vectors: List[List[float]] = []
    for group in results:
        all_vectors.extend(group)
    return all_vectors


if __name__ == "__main__":
    sample = "A preposition is a word placed before a noun or pronoun."
    vector = embed_text(sample, task_type="RETRIEVAL_DOCUMENT")
    print(f"Model: {os.getenv('LLM_EMBED_MODEL', DEFAULT_EMBED_MODEL)}")
    print(f"Vector length: {len(vector)}")
    print(f"First 5 numbers: {vector[:5]}")
