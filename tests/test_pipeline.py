from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.document_loader import load_document
from src.chunker import make_chunks


def test_document_loading_and_chunking():
    path = Path(__file__).resolve().parents[1] / "data" / "sample_documents" / "02_attendance_policy.md"
    doc = load_document(path)
    chunks = make_chunks(doc, 800, 120)
    assert doc["name"] == "02_attendance_policy.md"
    assert chunks
    assert "75 percent" in " ".join(c["text"] for c in chunks)


def test_empty_pdf_path_rejected(tmp_path):
    path = tmp_path / "unsupported.csv"
    path.write_text("a,b\n1,2", encoding="utf-8")
    try:
        load_document(path)
        assert False
    except ValueError:
        assert True
