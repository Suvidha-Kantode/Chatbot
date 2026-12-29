from pathlib import Path

from documents import extract_text
from main import ask_llm
from rag import build_rag_prompt, chunk_text, get_embedding, retrieve_top_chunks


def print_help() -> None:
    print("\nCommands:")
    print("  /upload <file_path>  - Load a .pdf, .txt, or .md file")
    print("  /clear               - Clear conversation history")
    print("  /help                - Show available commands")
    print("  /exit                - Quit the chatbot\n")


def load_document(raw_path: str, vector_store: list[dict]) -> list[dict]:
    cleaned_path = raw_path.strip().strip('"').strip("'")
    if not cleaned_path:
        print("Usage: /upload path\\to\\your_file.pdf")
        return vector_store

    file_path = Path(cleaned_path)
    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        return vector_store
    if not file_path.is_file():
        print(f"Error: Path is not a file: {file_path}")
        return vector_store

    try:
        content = file_path.read_bytes()
    except OSError:
        print(f"Error: Could not read file: {file_path}")
        return vector_store

    try:
        text = extract_text(file_path.name, content)
    except ValueError as exc:
        print(f"Error: {exc}")
        return vector_store

    chunks = chunk_text(text)
    print(f"Processing '{file_path.name}' ({len(chunks)} chunks)...")

    try:
        new_items = [
            {
                "source": file_path.name,
                "text": chunk,
                "embedding": get_embedding(chunk, task_type="RETRIEVAL_DOCUMENT"),
            }
            for chunk in chunks
        ]
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}")
        return vector_store

    # Replace old chunks if the same file is loaded again
    updated_store = [item for item in vector_store if item["source"] != file_path.name]
    updated_store.extend(new_items)
    print(f"Ready! Loaded '{file_path.name}' ({len(new_items)} searchable chunks).")
    return updated_store


def main() -> None:
    vector_store: list[dict] = []
    history: list[dict] = []

    print("=== LLM Document Assistant (Terminal) ===")
    print("Ask any question, or use /upload <file_path> to load a document.")
    print_help()

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        lower_input = user_input.lower()
        if lower_input in {"/exit", "exit", "quit"}:
            print("Goodbye!")
            break

        if lower_input == "/help":
            print_help()
            continue

        if lower_input == "/clear":
            history.clear()
            print("Conversation history cleared.\n")
            continue

        if lower_input.startswith("/upload"):
            raw_path = user_input[len("/upload"):]
            vector_store = load_document(raw_path, vector_store)
            print()
            continue

        try:
            if vector_store:
                matched_chunks = retrieve_top_chunks(user_input, vector_store, top_k=3)
                sources = sorted({item["source"] for item in matched_chunks})
            else:
                matched_chunks = []
                sources = []

            rag_prompt = build_rag_prompt(
                user_input, matched_chunks, history=history[-6:]
            )
            answer = ask_llm(rag_prompt)
        except (ValueError, RuntimeError) as exc:
            print(f"\nError: {exc}\n")
            continue

        print(f"\nAssistant: {answer}")
        if sources:
            print(f"Sources: {', '.join(sources)}")
        print()

        # Save to memory only after a successful reply
        history.append({"role": "user", "text": user_input})
        history.append({"role": "assistant", "text": answer})


if __name__ == "__main__":
    main()