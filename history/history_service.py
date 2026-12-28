from database import crud
from database.connection import SessionLocal, init_db
from database.models import Conversation, Message

init_db()


def _msg_to_dict(msg: Message) -> dict:
    return {
        "id": msg.id,
        "conversation_id": msg.conversation_id,
        "role": msg.role,
        "content": msg.content,
        "created_at": msg.created_at.isoformat(),
    }


def _conv_to_dict(
    conv: Conversation,
    include_messages: bool = False,
    messages: list[Message] | None = None,
) -> dict:
    data = {
        "id": conv.id,
        "title": conv.title,
        "created_at": conv.created_at.isoformat(),
        "updated_at": conv.updated_at.isoformat(),
    }
    if include_messages:
        data["messages"] = [_msg_to_dict(m) for m in (messages or [])]
    return data


def create_conversation(title: str = "New Chat") -> dict:
    with SessionLocal() as db:
        conv = crud.create_conversation(db, title=title)
        return _conv_to_dict(conv, include_messages=True, messages=[])


def list_conversations() -> list[dict]:
    with SessionLocal() as db:
        convs = crud.list_conversations(db)
        return [_conv_to_dict(c) for c in convs]


def get_conversation(conversation_id: int) -> dict | None:
    with SessionLocal() as db:
        conv = crud.get_conversation(db, conversation_id)
        if conv is None:
            return None
        msgs = crud.get_messages(db, conversation_id)
        return _conv_to_dict(conv, include_messages=True, messages=msgs)


def add_message(conversation_id: int, role: str, content: str) -> dict | None:
    with SessionLocal() as db:
        if crud.get_conversation(db, conversation_id) is None:
            return None
        msg = crud.add_message(db, conversation_id, role, content)
        return _msg_to_dict(msg)


def rename_conversation(conversation_id: int, new_title: str) -> dict | None:
    with SessionLocal() as db:
        conv = crud.rename_conversation(db, conversation_id, new_title)
        if conv is None:
            return None
        return _conv_to_dict(conv)


def delete_conversation(conversation_id: int) -> bool:
    with SessionLocal() as db:
        return crud.delete_conversation(db, conversation_id)