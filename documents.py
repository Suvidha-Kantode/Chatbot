from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".py",
    ".json",
    ".csv",
    ".html",
    ".css",
    ".js",
    ".yml",
    ".yaml",
}
BINARY_EXTENSIONS = {".pdf", ".docx", ".pptx"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | BINARY_EXTENSIONS


def extract_text(filename: str, content: bytes) -> str:
    """Extract readable text from PDF, DOCX, PPTX, TXT, MD, and common code files."""
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type '{extension or 'unknown'}'. Supported types: {supported}"
        )

    if not content:
        raise ValueError("The uploaded file is empty.")

    if extension in TEXT_EXTENSIONS:
        text = content.decode("utf-8", errors="replace")
    elif extension == ".pdf":
        try:
            import pymupdf

            with pymupdf.open(stream=content, filetype="pdf") as doc:
                text = "\n".join(page.get_text("text") or "" for page in doc)
        except ImportError:
            try:
                reader = PdfReader(BytesIO(content))
                pages = [page.extract_text() or "" for page in reader.pages]
                text = "\n".join(pages)
            except Exception:
                raise ValueError("Could not read text from the PDF file.") from None
        except Exception:
            raise ValueError("Could not read text from the PDF file.") from None
    elif extension == ".docx":
        try:
            from docx import Document
        except ImportError:
            raise ValueError(
                "DOCX support requires 'python-docx'. Install it with: pip install python-docx"
            ) from None
        try:
            doc = Document(BytesIO(content))
            text = "\n".join(p.text for p in doc.paragraphs if p.text)
        except Exception:
            raise ValueError("Could not read text from the DOCX file.") from None
    else:  # .pptx
        try:
            from pptx import Presentation
        except ImportError:
            raise ValueError(
                "PPTX support requires 'python-pptx'. Install it with: pip install python-pptx"
            ) from None
        try:
            prs = Presentation(BytesIO(content))
            texts: list[str] = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if shape.has_text_frame and shape.text:
                        texts.append(shape.text)
            text = "\n".join(texts)
        except Exception:
            raise ValueError("Could not read text from the PPTX file.") from None

    text = text.strip()
    if not text:
        raise ValueError(
            "No readable text was found in this document (it may be empty or scanned)."
        )

    return text
