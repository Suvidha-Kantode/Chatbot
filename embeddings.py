import os
from typing import List

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_EMBED_MODEL = "gemini-embedding-001"


def embed_text(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> List[float]:
    """Turn text into a numeric embedding vector using the Gemini Embeddings API."""
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Cannot embed empty text.")

    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise ValueError("LLM_API_KEY is missing in .env")

    embed_model = os.getenv("LLM_EMBED_MODEL", DEFAULT_EMBED_MODEL).strip() or DEFAULT_EMBED_MODEL
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{embed_model}:embedContent"

    payload = {
        "model": f"models/{embed_model}",
        "content": {"parts": [{"text": clean_text}]},
        "taskType": task_type,
    }

    response = requests.post(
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


if __name__ == "__main__":
    sample = "A preposition is a word placed before a noun or pronoun."
    vector = embed_text(sample, task_type="RETRIEVAL_DOCUMENT")
    print(f"Model: {os.getenv('LLM_EMBED_MODEL', DEFAULT_EMBED_MODEL)}")
    print(f"Vector length: {len(vector)}")
    print(f"First 5 numbers: {vector[:5]}")
