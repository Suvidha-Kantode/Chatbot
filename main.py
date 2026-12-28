import os
import requests
from dotenv import load_dotenv
from chatbot import ChatBot

load_dotenv()


def ask_llm(prompt: str) -> str:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip()

    if not api_key:
        raise ValueError("LLM_API_KEY is missing in .env")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "contents": [
            {"parts": [{"text": prompt}]}
        ]
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=30,
        )
    except requests.Timeout:
        raise RuntimeError("Gemini API request timed out. Please try again.") from None
    except requests.RequestException:
        raise RuntimeError(
            "Could not connect to the Gemini API. Check your internet connection."
        ) from None

    if not response.ok:
        error_message = "Request failed."
        try:
            error_data = response.json()
            if isinstance(error_data, dict):
                error_message = error_data.get("error", {}).get("message", error_message)
        except ValueError:
            error_message = response.text.strip()[:300] or error_message

        # Safety net: hide the key if an error message ever echoes it back
        error_message = error_message.replace(api_key, "[REDACTED]")
        raise RuntimeError(f"Gemini API error ({response.status_code}): {error_message}")

    try:
        data = response.json()
    except ValueError:
        raise RuntimeError("Gemini API returned invalid JSON.") from None

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini API returned no answer candidates.")

    parts = candidates[0].get("content", {}).get("parts") or []
    text_parts = [part.get("text", "") for part in parts if "text" in part]
    answer = "".join(text_parts).strip()

    if not answer:
        raise RuntimeError("Gemini API returned an empty answer.")

    return answer


def main() -> None:
    try:
        answer = ask_llm("Explain RAG in 2 short lines.")
        print(answer)
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}")


if __name__ == "__main__":
    main()