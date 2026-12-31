import json
import os
import time 
from collections.abc import Iterator
from datetime import date
import requests
from search import web_search
from weather import get_weather

TOOLS = [
    {
        "functionDeclarations": [
            {
                "name": "get_weather",
                "description": "Get the current live weather for a city.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "city": {
                            "type": "STRING",
                            "description": "City name, e.g. Nagpur or Mumbai",
                        }
                    },
                    "required": ["city"],
                },
            },
            {
                "name": "web_search",
                "description": (
                    "Search the live web for current events, dates, news, "
                    "prices, or any real-time information."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "query": {
                            "type": "STRING",
                            "description": "Search query, e.g. Khasdar Mahotsav Nagpur 2027",
                        }
                    },
                    "required": ["query"],
                },
            },
        ]
    }
]

TOOL_FUNCTIONS = {
    "get_weather": get_weather,
    "web_search": web_search,
}


class ChatBot:
    def __init__(
        self,
        system_instruction: str = "You are a helpful, concise AI assistant.",
        temperature: float = 0.7,
        max_output_tokens: int = 2048,
        max_history: int = 20,
    ) -> None:
        self.api_key = os.getenv("LLM_API_KEY", "").strip()
        self.model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip()

        if not self.api_key:
            raise ValueError("LLM_API_KEY is missing in .env")

        self.system_instruction = system_instruction
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_history = max_history
        self.history: list[dict] = []
        self.session = requests.Session()
        self.doc_context: str = ""
        self.url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )

    def reset(self) -> None:
        self.history.clear()

    def set_documents(self, docs_text: str) -> None:
        self.doc_context = docs_text

    def _build_payload(self) -> dict:
        full_instruction = (
            f"{self.system_instruction}\n"
            f"Today's date is {date.today().isoformat()}. "
            "For any current or upcoming events, dates, or news, always use web_search."
        )
        if self.doc_context:
            full_instruction += (
                "\n\nUse the following uploaded document excerpts as context. "
                "If the document only lists questions (like a question bank) "
                "without answers, answer those questions yourself using your own knowledge:\n"
                + self.doc_context
            )
        return {
            "system_instruction": {"parts": [{"text": full_instruction}]},
            "contents": self.history[-self.max_history :],
            "tools": TOOLS,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }

    def _call_api(self) -> dict:
        payload = self._build_payload()
        headers = {"x-goog-api-key": self.api_key}
        for attempt in range(3):
            response = self.session.post(
                self.url,
                headers=headers,
                json=payload,
                timeout=30,
            )
            if response.status_code == 503 and attempt < 2:
                time.sleep(1.5)
                continue
            response.raise_for_status()
            return response.json()
        return {}

    def _execute_tool_parts(self, parts: list[dict]) -> list[dict]:
        response_parts: list[dict] = []
        for part in parts:
            call = part.get("functionCall")
            if not call:
                continue
            fn_name = call["name"]
            args = call.get("args", {})
            fn = TOOL_FUNCTIONS.get(fn_name)
            tool_result = fn(**args) if fn else f"Unknown tool: {fn_name}"
            response_parts.append(
                {
                    "functionResponse": {
                        "name": fn_name,
                        "id": call.get("id"),
                        "response": {"result": tool_result},
                    }
                }
            )
        return response_parts

    def stream_ask(self, user_message: str) -> Iterator[str]:
        """Stream reply chunks from Gemini while supporting tool calls."""
        start_len = len(self.history)
        self.history.append({"role": "user", "parts": [{"text": user_message}]})
        stream_url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:streamGenerateContent"
        )

        full_reply_parts: list[str] = []
        try:
            for _ in range(3):
                payload = self._build_payload()

                response = self.session.post(
                    stream_url,
                    params={"alt": "sse"},
                    headers={"x-goog-api-key": self.api_key},
                    json=payload,
                    timeout=60,
                    stream=True,
                )
                response.raise_for_status()

                tool_parts: list[dict] = []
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
                        for part in parts:
                            if "functionCall" in part:
                                tool_parts.append(part)
                            elif "text" in part and part["text"]:
                                full_reply_parts.append(part["text"])
                                yield part["text"]
                finally:
                    response.close()

                if tool_parts:
                    self.history.append({"role": "model", "parts": tool_parts})
                    self.history.append(
                        {"role": "user", "parts": self._execute_tool_parts(tool_parts)}
                    )
                    continue

                reply = "".join(full_reply_parts)
                self.history.append({"role": "model", "parts": [{"text": reply}]})
                return
        except requests.exceptions.Timeout:
            del self.history[start_len:]
            yield "Sorry, the request timed out. Please try again."
        except requests.exceptions.RequestException as err:
            del self.history[start_len:]
            yield f"API/Network error: {err}"
        except (KeyError, IndexError, ValueError):
            del self.history[start_len:]
            yield "Sorry, I received an unexpected response format from the AI."

    def ask(self, user_message: str) -> str:
        start_len = len(self.history)
        self.history.append({"role": "user", "parts": [{"text": user_message}]})

        try:
            parts = []
            for _ in range(4):
                data = self._call_api()
                parts = data["candidates"][0]["content"]["parts"]
                call_part = next((p for p in parts if "functionCall" in p), None)

                if not call_part:
                    break

                call = call_part["functionCall"]
                fn_name = call["name"]
                args = call.get("args", {})
                fn = TOOL_FUNCTIONS.get(fn_name)
                tool_result = fn(**args) if fn else f"Unknown tool: {fn_name}"

                self.history.append({"role": "model", "parts": parts})
                self.history.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": fn_name,
                                    "id": call.get("id"),
                                    "response": {"result": tool_result},
                                }
                            }
                        ],
                    }
                )

            text_parts = [p["text"] for p in parts if "text" in p]
            reply = "\n".join(text_parts).strip()
            if not reply:
                raise ValueError("Empty text response from AI")

            self.history.append({"role": "model", "parts": [{"text": reply}]})
            return reply
        except requests.exceptions.Timeout:
            del self.history[start_len:]
            return "Sorry, the request timed out. Please try again."
        except requests.exceptions.RequestException:
            del self.history[start_len:]
            return "Sorry, the AI service is temporarily unavailable. Please try again in a moment."
        except (KeyError, IndexError, ValueError):
            del self.history[start_len:]
            return "Sorry, I received an unexpected response format from the AI."