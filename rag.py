import re
from pathlib import Path
from typing import Dict, List, Set

DOCS_DIR = Path(__file__).resolve().parent / "docs"
SUPPORTED_EXTENSIONS = {".txt", ".md"}

# Small words ignored during search so "what is the..." doesn't match everything
STOP_WORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "many", "me", "my", "of",
    "on", "or", "our", "that", "the", "this", "to", "what", "when", "where",
    "who", "why", "with", "your",
}


def _tokenize(text: str) -> Set[str]:
    """Turn text into lowercase keywords, ignoring stop words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {word for word in words if word not in STOP_WORDS}


def chunk_text(text: str, chunk_size: int = 40, overlap: int = 10) -> List[str]:
    """Split text into overlapping word chunks."""
    words = text.split()
    if not words:
        return []

    # Small chunk_size (40) is intentional so short demo docs split into multiple chunks
    chunks: List[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break

    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> List[Dict[str, str]]:
    """Read all .txt and .md files in docs/ and return chunks with source names."""
    if not docs_dir.exists():
        return []

    all_chunks: List[Dict[str, str]] = []
    for file_path in sorted(docs_dir.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        content = file_path.read_text(encoding="utf-8").strip()
        for chunk in chunk_text(content):
            all_chunks.append({"source": file_path.name, "text": chunk})

    return all_chunks


def retrieve_relevant_chunks(
    query: str,
    top_k: int = 3,
    docs_dir: Path = DOCS_DIR,
) -> List[Dict[str, str]]:
    """Return the top_k chunks whose keywords overlap most with the query."""
    query_words = _tokenize(query)
    if not query_words:
        return []

    scored_chunks = []
    for chunk in load_chunks(docs_dir):
        chunk_words = _tokenize(chunk["text"])
        score = len(query_words & chunk_words)  # Number of shared keywords
        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored_chunks[:top_k]]


if __name__ == "__main__":
    test_query = "Who leads Project Aurora?"
    print(f"Query: {test_query}\n")

    results = retrieve_relevant_chunks(test_query, top_k=2)
    if not results:
        print("No matching chunks found.")
    else:
        for i, item in enumerate(results, start=1):
            print(f"Match {i} ({item['source']}):")
            print(f"  {item['text']}\n")