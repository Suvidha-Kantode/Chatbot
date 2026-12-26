from io import BytesIO
from pathlib import Path
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def extract_text(filename: str, content: bytes) -> str:
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type '{extension or 'unknown'}'. Supported types: {supported}"
        )

    if not content:
        raise ValueError("The uploaded file is empty.")

    if extension in {".txt", ".md"}:
        text = content.decode("utf-8", errors="replace")
    else:
        try:
            reader = PdfReader(BytesIO(content))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages)
        except Exception:
            raise ValueError("Could not read text from the PDF file.") from None

    text = text.strip()
    if not text:
        raise ValueError(
            "No readable text was found in this document (it may be empty or scanned)."
        )

    return text