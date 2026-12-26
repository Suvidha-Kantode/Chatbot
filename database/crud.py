import json

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from database.models import Conversation, Document, DocumentChunk, Message, utc_now

VALID_ROLES = {"user", "assistant"}
VALID_DOCUMENT_STATUSES = {"uploaded", "processed", "failed"}


# --- Conversations ---

def create_conversation(db: Session, title: str = "New Conversation") -> Conversation:
    clean_title = title.strip() or "New Conversation"
    conversation = Conversation(title=clean_title)
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def get_conversation(db: Session, conversation_id: int) -> Conversation | None:
    return db.get(Conversation, conversation_id)


def list_conversations(db: Session) -> list[Conversation]:
    stmt = select(Conversation).order_by(
        Conversation.updated_at.desc(), Conversation.id.desc()
    )
    return list(db.scalars(stmt).all())


def rename_conversation(
    db: Session, conversation_id: int, new_title: str
) -> Conversation | None:
    clean_title = new_title.strip()
    if not clean_title:
        raise ValueError("Conversation title cannot be empty.")

    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        return None

    conversation.title = clean_title
    conversation.updated_at = utc_now()
    db.commit()
    db.refresh(conversation)
    return conversation


def delete_conversation(db: Session, conversation_id: int) -> bool:
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        return False

    db.delete(conversation)
    db.commit()
    return True


# --- Messages ---

def add_message(
    db: Session, conversation_id: int, role: str, content: str
) -> Message:
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Must be 'user' or 'assistant'.")

    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        raise ValueError(f"Conversation {conversation_id} not found.")

    clean_content = content.strip()
    if not clean_content:
        raise ValueError("Message content cannot be empty.")

    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=clean_content,
    )
    conversation.updated_at = utc_now()
    db.add(message)
    db.commit()
    db.refresh(message)
    return message


def get_messages(
    db: Session, conversation_id: int, limit: int | None = None
) -> list[Message]:
    if limit is not None:
        if limit <= 0:
            return []
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(limit)
        )
        return list(reversed(db.scalars(stmt).all()))

    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc(), Message.id.asc())
    )
    return list(db.scalars(stmt).all())


# --- Documents ---

def create_document(
    db: Session,
    filename: str,
    file_type: str,
    file_path: str | None = None,
    processing_status: str = "uploaded",
) -> Document:
    if processing_status not in VALID_DOCUMENT_STATUSES:
        raise ValueError(f"Invalid processing_status '{processing_status}'.")

    clean_filename = filename.strip()
    if not clean_filename:
        raise ValueError("Filename cannot be empty.")

    document = Document(
        filename=clean_filename,
        file_type=file_type.strip().lower(),
        file_path=file_path,
        processing_status=processing_status,
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


def get_document(db: Session, document_id: int) -> Document | None:
    return db.get(Document, document_id)


def list_documents(db: Session) -> list[Document]:
    stmt = select(Document).order_by(Document.created_at.desc(), Document.id.desc())
    return list(db.scalars(stmt).all())


def update_document_status(
    db: Session, document_id: int, status: str
) -> Document | None:
    if status not in VALID_DOCUMENT_STATUSES:
        raise ValueError(f"Invalid processing_status '{status}'.")

    document = db.get(Document, document_id)
    if document is None:
        return None

    document.processing_status = status
    db.commit()
    db.refresh(document)
    return document


def delete_document(db: Session, document_id: int) -> bool:
    document = db.get(Document, document_id)
    if document is None:
        return False

    db.delete(document)
    db.commit()
    return True


# --- Document Chunks (RAG Persistence) ---

def save_document_chunks(
    db: Session, document_id: int, chunks: list[dict]
) -> list[DocumentChunk]:
    document = db.get(Document, document_id)
    if document is None:
        raise ValueError(f"Document {document_id} not found.")

    # Replace old chunks if the document is re-processed
    db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))

    saved_chunks: list[DocumentChunk] = []
    for index, item in enumerate(chunks):
        chunk = DocumentChunk(
            document_id=document_id,
            chunk_index=index,
            content=item["text"],
            embedding_json=json.dumps(item["embedding"]),
        )
        db.add(chunk)
        saved_chunks.append(chunk)

    document.processing_status = "processed"
    db.commit()
    for chunk in saved_chunks:
        db.refresh(chunk)

    return saved_chunks


def get_all_vector_chunks(db: Session) -> list[dict]:
    stmt = (
        select(DocumentChunk, Document.filename)
        .join(Document, DocumentChunk.document_id == Document.id)
        .order_by(Document.id.asc(), DocumentChunk.chunk_index.asc())
    )
    rows = db.execute(stmt).all()
    return [
        {
            "source": filename,
            "text": chunk.content,
            "embedding": json.loads(chunk.embedding_json),
        }
        for chunk, filename in rows
    ]