import os
import requests
from dotenv import load_dotenv

load_dotenv()


def ask_llm(prompt: str) -> str:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()

    if not api_key:
        raise ValueError("LLM_API_KEY is missing in .env")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [
            {"parts": [{"text": prompt}]}
        ]
    }
    response = requests.post(
        url,
        params={"key": api_key},
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def main() -> None:
    answer = ask_llm("Explain RAG in 2 short lines.")
    print(answer)


if __name__ == "__main__":
    main()