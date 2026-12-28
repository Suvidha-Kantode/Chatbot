from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from history import history_service

router = APIRouter(prefix="/conversations", tags=["Chat History"])


class ConversationCreate(BaseModel):
    title: str = "New Chat"


class ConversationRename(BaseModel):
    title: str


@router.post("")
def create_conversation(body: ConversationCreate) -> dict:
    return history_service.create_conversation(body.title)


@router.get("")
def list_conversations() -> list[dict]:
    return history_service.list_conversations()


@router.get("/{conversation_id}")
def get_conversation(conversation_id: int) -> dict:
    conv = history_service.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@router.patch("/{conversation_id}")
def rename_conversation(conversation_id: int, body: ConversationRename) -> dict:
    conv = history_service.rename_conversation(conversation_id, body.title)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@router.delete("/{conversation_id}")
def delete_conversation(conversation_id: int) -> dict[str, bool]:
    deleted = history_service.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": True}