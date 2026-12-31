import threading
from pathlib import Path
from typing import Dict, List

import chromadb

from embeddings import embed_text, embed_texts_batch
from pdf_utils import UPLOADS_DIR, chunk_pages, extract_pages_from_pdf

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "documents"

# Lower distance = closer meaning. 0.40 (similarity >= 0.60) keeps relevant
# gemini-embedding-001 matches (~0.65-0.85) and drops unrelated queries (~0.50-0.55).
MAX_COSINE_DISTANCE = 0.40

_CHROMA_LOCK = threading.Lock()
_CLIENT = None
_COLLECTION = None


def get_collection():
    """Open (or reuse) the persistent ChromaDB collection using cosine distance."""
    global _CLIENT, _COLLECTION
    with _CHROMA_LOCK:
        if _COLLECTION is None:
            _CLIENT = chromadb.PersistentClient(path=str(CHROMA_DIR))
            _COLLECTION = _CLIENT.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return _COLLECTION


def delete_source(source_name: str) -> None:
    """Remove all stored chunks belonging to a given PDF filename."""
    collection = get_collection()
    if collection.count() == 0:
        return
    collection.delete(where={"source": source_name})


def store_chunks(chunks: List[Dict[str, object]], batch_size: int = 100) -> int:
    """Embed chunks with Gemini in batches and upsert them into ChromaDB."""
    if not chunks:
        return 0

    collection = get_collection()
    all_texts = [str(chunk["text"]) for chunk in chunks]
    all_embeddings = embed_texts_batch(
        all_texts,
        task_type="RETRIEVAL_DOCUMENT",
        batch_size=batch_size,
    )

    total_stored = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        batch_embeddings = all_embeddings[start : start + batch_size]

        ids = [str(chunk["id"]) for chunk in batch]
        documents = [str(chunk["text"]) for chunk in batch]
        metadatas = [
            {
                "source": str(chunk["source"]),
                "page": int(chunk["page"]),
            }
            for chunk in batch
        ]

        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=batch_embeddings,
        )
        total_stored += len(ids)

    return total_stored


def index_pdf(pdf_path: Path) -> int:
    """Extract, chunk, embed, and store a PDF file in ChromaDB (replacing old chunks)."""
    pages = extract_pages_from_pdf(pdf_path)
    chunks = chunk_pages(pages)
    if not chunks:
        return 0

    # Replace any previous version of the same PDF so stale pages never linger
    delete_source(pdf_path.name)
    return store_chunks(chunks)


def get_indexed_count() -> int:
    """Return total number of chunks currently stored in ChromaDB."""
    return get_collection().count()


def list_indexed_sources() -> List[str]:
    """Return sorted unique PDF filenames currently indexed in ChromaDB."""
    collection = get_collection()
    if collection.count() == 0:
        return []

    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []
    sources = {str(meta["source"]) for meta in metadatas if meta and "source" in meta}
    return sorted(sources)


def semantic_search(
    query: str,
    top_k: int = 4,
    max_distance: float = MAX_COSINE_DISTANCE,
) -> List[Dict[str, object]]:
    """Find the most semantically similar chunks in ChromaDB for a user question."""
    clean_query = query.strip()
    if not clean_query:
        return []

    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []

    query_embedding = embed_text(clean_query, task_type="RETRIEVAL_QUERY")
    n_results = min(top_k, count)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    matches: List[Dict[str, object]] = []
    for doc_text, meta, distance in zip(docs, metas, distances):
        if distance is None or distance > max_distance:
            continue

        matches.append(
            {
                "source": str((meta or {}).get("source", "unknown.pdf")),
                "page": int((meta or {}).get("page", 0)),
                "text": str(doc_text),
                "distance": round(float(distance), 4),
                "score": round(1.0 - float(distance), 4),
            }
        )

    return matches


if __name__ == "__main__":
    pdf_files = sorted(UPLOADS_DIR.glob("*.pdf"), key=lambda p: p.stat().st_size)
    if not pdf_files:
        print("No PDF files found in uploads/. Upload a PDF first!")
    else:
        sample_pdf = pdf_files[0]
        print(f"Indexing: {sample_pdf.name} ...")
        stored = index_pdf(sample_pdf)
        print(f"Stored {stored} chunks from {sample_pdf.name}")
        print(f"Total chunks in ChromaDB: {get_indexed_count()}\n")

        test_query = "What is a preposition?"
        print(f"Test semantic search: {test_query}")
        results = semantic_search(test_query, top_k=2)
        if not results:
            print("  No matching chunks found.")
        else:
            for i, match in enumerate(results, start=1):
                print(
                    f"  Match {i}: {match['source']} (page {match['page']}, score={match['score']})"
                )
                print(f"    {match['text'][:180]}...\n")
