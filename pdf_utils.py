from pathlib import Path
from typing import Dict, List

import pymupdf

UPLOADS_DIR = Path(__file__).resolve().parent / "uploads"


def extract_pages_from_pdf(pdf_path: Path) -> List[Dict[str, object]]:
    """Extract text page by page from a PDF file using PyMuPDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: List[Dict[str, object]] = []

    with pymupdf.open(str(pdf_path)) as doc:
        for page_index, page in enumerate(doc):
            text = page.get_text("text").strip()
            if not text:
                continue

            pages.append(
                {
                    "source": pdf_path.name,
                    "page": page_index + 1,  # 1-based for humans
                    "text": text,
                }
            )

    return pages


def chunk_pages(
    pages: List[Dict[str, object]],
    chunk_size: int = 200,
    overlap: int = 40,
) -> List[Dict[str, object]]:
    """Split extracted PDF pages into overlapping chunks with metadata."""
    chunks: List[Dict[str, object]] = []
    step = max(1, chunk_size - overlap)

    for page_item in pages:
        source = str(page_item["source"])
        page_num = int(page_item["page"])
        words = str(page_item["text"]).split()

        if not words:
            continue

        chunk_index = 0
        for start in range(0, len(words), step):
            chunk_text = " ".join(words[start : start + chunk_size]).strip()
            if chunk_text:
                chunks.append(
                    {
                        "id": f"{source}::p{page_num}::c{chunk_index}",
                        "source": source,
                        "page": page_num,
                        "text": chunk_text,
                    }
                )
                chunk_index += 1

            if start + chunk_size >= len(words):
                break

    return chunks


if __name__ == "__main__":
    pdf_files = sorted(UPLOADS_DIR.glob("*.pdf"))
    if not pdf_files:
        print("No PDF files found in uploads/. Upload a PDF first!")
    else:
        sample_pdf = pdf_files[0]
        print(f"Reading: {sample_pdf.name}\n")

        extracted_pages = extract_pages_from_pdf(sample_pdf)
        chunks = chunk_pages(extracted_pages)
        print(f"Total pages extracted: {len(extracted_pages)}")
        print(f"Total chunks created:  {len(chunks)}\n")

        for item in chunks[:2]:  # Preview first 2 chunks
            print(f"[{item['id']}] (page {item['page']}, {len(item['text'].split())} words)")
            print(f"  {item['text'][:200]}...\n")
