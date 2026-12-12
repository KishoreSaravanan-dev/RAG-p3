from pathlib import Path
import hashlib
import re
from typing import List, Dict

from PyPDF2 import PdfReader


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def load_document(path: Path) -> Dict:
    path = Path(path)
    suffix = path.suffix.lower()
    pages = []
    if suffix == ".pdf":
        try:
            reader = PdfReader(str(path))
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                pages.append({"page": i, "text": clean_text(text)})
        except Exception as exc:
            raise ValueError(f"Could not read PDF '{path.name}': {exc}")
    elif suffix in {".txt", ".md", ".markdown"}:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="replace")
        pages = [{"page": 1, "text": clean_text(text)}]
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    full_text = "\n\n".join(p["text"] for p in pages if p["text"])
    if not full_text:
        raise ValueError(f"Document '{path.name}' contains no extractable text")
    return {
        "name": path.name,
        "path": str(path),
        "size": path.stat().st_size,
        "hash": file_hash(path),
        "pages": pages,
        "text": full_text,
        "page_count": len(pages) if suffix == ".pdf" else 1,
    }
