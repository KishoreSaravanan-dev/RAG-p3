from pathlib import Path
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter


def make_chunks(document: Dict, chunk_size: int = 800, overlap: int = 120) -> List[Dict]:
    overlap = min(overlap, max(0, chunk_size - 1))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for page in document["pages"]:
        text = page["text"]
        if not text:
            continue
        for position, chunk_text in enumerate(splitter.split_text(text)):
            chunk_text = chunk_text.strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "source": document["name"],
                    "source_path": document["path"],
                    "page": page["page"] if document["page_count"] > 1 or document["path"].lower().endswith(".pdf") else None,
                    "document_hash": document["hash"],
                    "position": position,
                })
    return chunks
