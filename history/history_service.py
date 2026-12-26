import json
from datetime import datetime, timezone
from pathlib import Path

DATA_FILE = Path("chat_history.json")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_data() -> dict:
    if not DATA_FILE.exists():
        return {"next_conv_id": 1, "next_msg_id": 1, "conversations": []}
    with DATA_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_data(data: dict) -> None:
    with DATA_FILE.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def create_conversation(title: str = "New Chat") -> dict:
    data = _load_data()
    now = _now()
    conv = {
        "id": data["next_conv_id"],
        "title": title.strip() or "New Chat",
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    data["next_conv_id"] += 1
    data["conversations"].append(conv)
    _save_data(data)
    return conv


def list_conversations() -> list[dict]:
    data = _load_data()
    summaries = [
        {
            "id": c["id"],
            "title": c["title"],
            "created_at": c["created_at"],
            "updated_at": c["updated_at"],
        }
        for c in data["conversations"]
    ]
    return sorted(summaries, key=lambda c: c["updated_at"], reverse=True)


def get_conversation(conversation_id: int) -> dict | None:
    data = _load_data()
    for conv in data["conversations"]:
        if conv["id"] == conversation_id:
            return conv
    return None


def add_message(conversation_id: int, role: str, content: str) -> dict | None:
    data = _load_data()
    for conv in data["conversations"]:
        if conv["id"] == conversation_id:
            msg = {
                "id": data["next_msg_id"],
                "conversation_id": conversation_id,
                "role": role,
                "content": content,
                "created_at": _now(),
            }
            data["next_msg_id"] += 1
            conv["messages"].append(msg)
            conv["updated_at"] = msg["created_at"]
            _save_data(data)
            return msg
    return None


def rename_conversation(conversation_id: int, new_title: str) -> dict | None:
    data = _load_data()
    for conv in data["conversations"]:
        if conv["id"] == conversation_id:
            conv["title"] = new_title.strip() or conv["title"]
            conv["updated_at"] = _now()
            _save_data(data)
            return conv
    return None


def delete_conversation(conversation_id: int) -> bool:
    data = _load_data()
    before = len(data["conversations"])
    data["conversations"] = [
        c for c in data["conversations"] if c["id"] != conversation_id
    ]
    if len(data["conversations"]) == before:
        return False
    _save_data(data)
    return True